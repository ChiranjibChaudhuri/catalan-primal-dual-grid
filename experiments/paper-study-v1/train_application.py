"""Run all nine frozen FP32 CUDA HexConv fits from prepared pickle-free NPZs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from application_data import weighted_rmse, reconstruct_source, selected_epoch, backward_loss_value

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
CACHE = REPO / "target/paper-study-cache"
GRIDS = ("catalan-a7-r2-intrinsic", "catalan-a7-r2-legacy", "h3-r2")
SEEDS = (11, 29, 47)


def release_unused_device_cache(device):
    """Leave live tensors intact while releasing cached buffers between fits."""
    device.synchronize()
    device.allocator.free_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="CUDA")
    parser.add_argument("--resume", action="store_true", help="skip completed exact-protocol runs")
    args = parser.parse_args()
    sys.path.insert(0, str(REPO/"gpu"))
    from tinygrad import Tensor, Device
    from tinygrad.helpers import Context
    from tinygrad.nn.optim import SGD
    from catalan_dggs_gpu import Stencil, HexConv
    import importlib.metadata

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    protocol_hash = digest(ROOT/"PROTOCOL.md")
    provenance = json.loads((ROOT/"application-provenance.json").read_text())
    if provenance["protocol_sha256"] != protocol_hash:
        raise ValueError("preparation protocol hash changed")
    for name, expected in provenance["processed_npz_sha256"].items():
        if digest(CACHE/"processed"/name) != expected:
            raise ValueError("processed data cache hash mismatch")
    with np.load(CACHE/"processed/source.npz", allow_pickle=False) as z:
        shared = {k: z[k] for k in z.files}
    mean, std = float(shared["mean"]), float(shared["std"])
    train_frames = np.flatnonzero(shared["train_frames"])
    val_frames = np.flatnonzero(shared["validation_frames"])
    test_frames = np.flatnonzero(shared["test_frames"])
    checkpoint_dir = CACHE/"checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_path = ROOT/"application-results.json"
    if args.resume and result_path.exists():
        report = json.loads(result_path.read_text())
        if report["protocol_sha256"] != protocol_hash:
            raise ValueError("resume protocol mismatch")
    else:
        report = {"schema": "paper-study-application-results-v1", "protocol_sha256": protocol_hash,
                  "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
                  "architecture": {"operator": "existing native isotropic self-plus-neighbor HexConv",
                      "widths": [5, 12, 12, 1], "activation": "ReLU after layers 1 and 2", "residual": "add input temperature",
                      "dtype": "float32", "epochs": 6, "batch_size": 8, "learning_rate": .03, "optimizer": "tinygrad SGD",
                      "initialization": "existing HexConv normal initialization with seeds seed,seed+1,seed+2"},
                  "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                  "tinygrad": importlib.metadata.version("tinygrad"), "device": args.device},
                  "scope": provenance["scope"], "runs": [], "baselines": {g["grid"]: g["baselines"] for g in provenance["grids"]}}

    def save_report():
        result_path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    report["execution_note"] = "Backpropagate before loss scalar materialization for tinygrad0.14 chained Tensor.call; initial pre-step failed attempt retained. No scientific protocol changes. See application-deviations.md."

    for name in GRIDS:
        with np.load(CACHE/"processed"/(name+".npz"), allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        n = len(data["indices"])
        config = hashlib.sha256((name + protocol_hash).encode()).hexdigest()
        stencil = Stencil.from_document({"schema": "catalan-hex-stencil-v1", "layout": "center-plus-native-neighbor-slots-v1",
                    "configuration": config, "level": 2, "inputRanks": [str(i) for i in range(n)],
                    "outputRanks": [str(i) for i in range(n)], "indices": data["indices"].tolist(),
                    "degrees": data["degrees"].astype(int).tolist()})
        for seed in SEEDS:
            if any(r["grid"] == name and r["seed"] == seed and r["status"] == "complete" for r in report["runs"]):
                continue
            # Leave room for the CUDA driver's module JIT rather than retaining
            # unused buffers from independent fits up to the device limit.
            release_unused_device_cache(Device[args.device])
            start = time.perf_counter()
            rng = np.random.default_rng(seed)
            layers = [HexConv(stencil, a, b, mode="isotropic", device=args.device, dtype="float32", seed=seed+i)
                      for i, (a, b) in enumerate(zip((5, 12, 12), (12, 12, 1)))]
            parameters = [p for layer in layers for p in layer.parameters()]
            parameter_count = sum(int(np.prod(p.shape)) for p in parameters)
            if parameter_count != 457:
                raise ValueError("architecture parameter count changed")
            optimizer = SGD(parameters, lr=.03)

            def predict(x):
                return layers[2](layers[1](layers[0](x).relu()).relu())[:, :, 0] + x[:, :, 0]

            def source_predictions(frame_numbers):
                predictions = []
                with Context(TRAINING=0):
                    for offset in range(0, len(frame_numbers), 8):
                        frame_batch = frame_numbers[offset:offset+8]
                        x = Tensor(data["features"][frame_batch], device=args.device).realize()
                        predictions.append(predict(x).numpy())
                node_values = np.concatenate(predictions)
                return reconstruct_source(node_values, data["evaluation_indices"], data["evaluation_weights"])*std + mean

            history = []
            best_validation = float("inf")
            checkpoint = checkpoint_dir/f"{name}-seed{seed}.npz"
            print(f"Starting {name} seed {seed}, {parameter_count} parameters", flush=True)
            try:
                for epoch in range(6):
                    numerator, denominator = 0., 0.
                    shuffled = rng.permutation(train_frames)
                    with Context(TRAINING=1):
                        for offset in range(0, len(shuffled), 8):
                            frame_batch = shuffled[offset:offset+8]
                            x = Tensor(data["features"][frame_batch], device=args.device).realize()
                            target = Tensor(data["targets"][frame_batch], device=args.device).realize()
                            host_weights = data["loss_weights"][frame_batch]
                            weight = Tensor(host_weights, device=args.device).realize()
                            weight_sum = float(host_weights.sum(dtype=np.float64))
                            optimizer.zero_grad()
                            loss = ((predict(x)-target).square()*weight).sum()/weight_sum
                            value = backward_loss_value(loss)
                            if not np.isfinite(value):
                                raise FloatingPointError("nonfinite training loss")
                            optimizer.step()
                            numerator += value*weight_sum
                            denominator += weight_sum
                    validation = source_predictions(val_frames)
                    score = weighted_rmse(validation, shared["source_truth"][val_frames],
                               ~shared["source_observed"][val_frames] & shared["validation_region"][None, :], shared["source_weights"])
                    history.append({"epoch": epoch+1, "training_weighted_mse_normalized": numerator/denominator,
                                    "validation_hidden_source_rmse_K": score})
                    if score < best_validation:
                        best_validation = score
                        np.savez_compressed(checkpoint, **{f"parameter_{i}": p.numpy() for i, p in enumerate(parameters)})
                    print(f"{name} seed {seed} epoch {epoch+1}/6 validation {score:.6f} K", flush=True)
                choice = selected_epoch([e["validation_hidden_source_rmse_K"] for e in history])
                with np.load(checkpoint, allow_pickle=False) as z:
                    for i, parameter in enumerate(parameters):
                        parameter.assign(Tensor(z[f"parameter_{i}"], device=args.device)).realize()
                # The held-out test field is scored once, after validation selection.
                test_prediction = source_predictions(test_frames)
                eligible = ~shared["source_observed"][test_frames] & shared["test_region"][None, :]
                test_score = weighted_rmse(test_prediction, shared["source_truth"][test_frames], eligible, shared["source_weights"])
                per_frame = [weighted_rmse(p[None, :], t[None, :], e[None, :], shared["source_weights"])
                             for p, t, e in zip(test_prediction, shared["source_truth"][test_frames], eligible)]
                prediction_file = checkpoint_dir/f"{name}-seed{seed}-test-predictions.npz"
                np.savez_compressed(prediction_file, source_prediction_K=test_prediction, test_dates=shared["dates"][test_frames])
                Device[args.device].synchronize()
                run = {"grid": name, "seed": seed, "status": "complete", "parameter_count": parameter_count,
                       "epochs": history, "selected_epoch": choice+1,
                       "validation_hidden_source_rmse_K": history[choice]["validation_hidden_source_rmse_K"],
                       "test_hidden_source_rmse_K": test_score, "test_frame_rmse_K": per_frame,
                       "test_hidden_source_count": int(eligible.sum()), "wall_seconds": time.perf_counter()-start,
                       "checkpoint_sha256": digest(checkpoint), "test_prediction_sha256": digest(prediction_file)}
                report["runs"].append(run)
                save_report()
            except Exception as exc:
                report["runs"].append({"grid": name, "seed": seed, "status": "failed", "epochs": history,
                                       "error": repr(exc), "wall_seconds": time.perf_counter()-start})
                save_report()
                raise
    report["summary"] = []
    for name in GRIDS:
        values = [r["test_hidden_source_rmse_K"] for r in report["runs"] if r["grid"] == name and r["status"] == "complete"]
        report["summary"].append({"grid": name, "optimizer_seed_count": len(values), "test_rmse_mean_K": float(np.mean(values)),
            "test_rmse_sample_sd_K": float(np.std(values, ddof=1)), "test_rmse_min_K": float(np.min(values)), "test_rmse_max_K": float(np.max(values))})
    report["uncertainty_scope"] = "spread across three optimizer initializations/shuffles on one fixed grid and the same 53 test dates; not independent grid realizations or climate uncertainty"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["status"] = "complete"
    report["implementation_sha256"] = {p: digest(ROOT/p) for p in ("application_data.py", "prepare_application.py", "train_application.py", "test_application.py")}
    save_report()
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
