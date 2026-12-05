"""Fetch verified public Zarr bytes and prepare the frozen study (host Python)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import urllib.request

import numpy as np
from scipy.spatial import cKDTree
from application_data import (decode_chunk, weekly_dates, physical_mask, normalization,
                              spherical_centers, bilinear_plan, node_features, interpolate,
                              evaluation_plan, buffered_training_mask, regions, weighted_rmse, receptive_fields)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
CACHE = REPO / "target/paper-study-cache"
URL = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
GRIDS = ("catalan-a7-r2-intrinsic", "catalan-a7-r2-legacy", "h3-r2")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    raw = CACHE / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "application-source-manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"objects": []}
    records = {x["key"]: x for x in previous["objects"]}

    def fetch(key):
        path = raw / key
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and key in records:
            data = path.read_bytes()
            if sha256(data) != records[key]["sha256"]:
                raise ValueError(f"cached source hash mismatch: {key}")
            return data
        error = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(URL + "/" + key, timeout=90) as response:
                    data = response.read()
                path.write_bytes(data)
                records[key] = {"key": key, "url": URL + "/" + key, "bytes": len(data),
                                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "sha256": sha256(data)}
                return data
            except Exception as exc:
                error = exc
                time.sleep(attempt+1)
        raise RuntimeError(f"failed to retrieve {key}") from error

    metadata_bytes = fetch(".zmetadata")
    metadata = json.loads(metadata_bytes)
    if metadata["zarr_consolidated_format"] != 1:
        raise ValueError("unsupported consolidated metadata")
    meta = metadata["metadata"]
    attrs = meta["2m_temperature/.zattrs"]
    if attrs["_ARRAY_DIMENSIONS"] != ["time", "longitude", "latitude"] or attrs["units"] != "K":
        raise ValueError("unexpected variable dimensions/units")
    spec = meta["2m_temperature/.zarray"]
    if spec["shape"] != [93544, 64, 32] or spec["chunks"] != [100, 64, 32]:
        raise ValueError("public source shape/chunking changed")
    lon = decode_chunk(fetch("longitude/0"), meta["longitude/.zarray"])
    lat = decode_chunk(fetch("latitude/0"), meta["latitude/.zarray"])
    tspec = meta["time/.zarray"]
    tattrs = meta["time/.zattrs"]
    if tattrs["calendar"] != "proleptic_gregorian" or not tattrs["units"].startswith("hours since "):
        raise ValueError("unsupported source calendar/time units")
    origin = np.datetime64(tattrs["units"][len("hours since "):], "h")
    tparts = [decode_chunk(fetch(f"time/{i}"), tspec)
              for i in range(int(np.ceil(tspec["shape"][0]/tspec["chunks"][0])))]
    times = origin + np.concatenate(tparts)[:tspec["shape"][0]].astype("timedelta64[h]")
    dates = weekly_dates()
    wanted = dates.astype("datetime64[h]")
    frame_indices = np.searchsorted(times, wanted)
    if not np.array_equal(times[frame_indices], wanted):
        raise ValueError("some fixed weekly midnight frames are absent")
    keys = [f"2m_temperature/{i}.0.0" for i in sorted(set(frame_indices//spec["chunks"][0]))]
    print(f"Downloading/checking {len(keys)} temperature chunks for {len(dates)} frames", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, keys))
    manifest = {"schema": "paper-study-source-v1", "dataset_url": URL,
                "data_guide_url": "https://weatherbench2.readthedocs.io/en/latest/data-guide.html",
                "protocol_sha256": sha256((ROOT/"PROTOCOL.md").read_bytes()),
                "objects": [records[k] for k in sorted(records)]}
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    if args.download_only:
        return
    chunks = {k: decode_chunk((raw/k).read_bytes(), spec) for k in keys}
    fields = np.stack([chunks[f"2m_temperature/{i//100}.0.0"][i%100] for i in frame_indices])
    if not np.isfinite(fields).all():
        raise ValueError("temperature frames contain missing/nonfinite values")
    masks = np.stack([physical_mask(d, fields.shape[1:]) for d in dates])
    year = dates.astype("datetime64[Y]").astype(int) + 1970
    train, val, test = year <= 2018, year == 2019, year == 2020
    mean, std, count = normalization(fields[train], masks[train], lon)
    slon, slat = np.meshgrid(lon, lat, indexing="ij")
    source_centers = spherical_centers(slon.ravel(), slat.ravel())
    source_weights = np.cos(np.deg2rad(slat)).ravel()
    _, val_region, test_region = regions(slon.ravel())
    truth = fields.reshape(len(fields), -1)
    hidden = ~masks.reshape(len(fields), -1)
    nearest = np.empty_like(truth)
    for i in range(len(fields)):
        observed = np.flatnonzero(~hidden[i])
        _, j = cKDTree(source_centers[observed]).query(source_centers, k=1)
        nearest[i] = truth[i, observed[j]]
    shared = dict(dates=dates.astype(str), frame_indices=frame_indices, longitude=lon, latitude=lat,
                  source_truth=truth, source_observed=~hidden, source_weights=source_weights,
                  validation_region=val_region, test_region=test_region, train_frames=train,
                  validation_frames=val, test_frames=test, mean=np.array(mean), std=np.array(std),
                  nearest_observed_source=nearest)
    processed = CACHE / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(processed/"source.npz", **shared)
    grid_records = []
    for name in GRIDS:
        grid_path = ROOT / "grids" / (name+".npz")
        with np.load(grid_path, allow_pickle=False) as z:
            centers, areas, indices, degrees = (z[k] for k in ("centers", "areas", "indices", "degrees"))
            grid_metadata = json.loads(z["metadata"].item())
        if centers.shape != (5882, 3) or indices.shape != (5882, 7):
            raise ValueError("grid count does not match protocol")
        qlon = np.rad2deg(np.arctan2(centers[:, 1], centers[:, 0])) % 360.
        qlat = np.rad2deg(np.arcsin(np.clip(centers[:, 2], -1, 1)))
        plan = bilinear_plan(lon, lat, qlon, qlat)
        features = np.stack([node_features(f, m, plan, centers, mean, std) for f, m in zip(fields, masks)])
        targets = np.stack([interpolate((f-mean)/std, plan) for f in fields]).astype(np.float32)
        train_nodes = buffered_training_mask(indices, degrees, qlon)
        evaluation_indices, evaluation_weights = evaluation_plan(centers, source_centers)
        loss_weights = (train_nodes[None, :] & (features[:, :, 1] < .95))*areas[None, :]
        if np.any(loss_weights[train].sum(axis=1) <= 0):
            raise ValueError("an application training frame has no eligible nodes")
        np.savez_compressed(processed/(name+".npz"), features=features, targets=targets,
                            loss_weights=loss_weights.astype(np.float32), train_nodes=train_nodes,
                            evaluation_indices=evaluation_indices, evaluation_weights=evaluation_weights,
                            indices=indices, degrees=degrees)
        decoded = np.sum(features[:, evaluation_indices, 0]*evaluation_weights[None, :, :], axis=-1)*std+mean
        baseline = {"raw_interpolated_input": {}, "nearest_observed_source": {}}
        for label, frame_mask, region in (("validation", val, val_region), ("test", test, test_region)):
            eligible = hidden[frame_mask] & region[None, :]
            for bname, prediction in (("raw_interpolated_input", decoded), ("nearest_observed_source", nearest)):
                baseline[bname][label+"_rmse_K"] = weighted_rmse(prediction[frame_mask], truth[frame_mask], eligible, source_weights)
        angular = []
        for n in range(len(centers)):
            angular.extend(np.arccos(np.clip(centers[indices[n, 1:int(degrees[n])+1]] @ centers[n], -1, 1)).tolist())
        counts, radii = receptive_fields(indices, degrees, centers)
        grid_records.append({"grid": name, "grid_npz_sha256": sha256(grid_path.read_bytes()),
                             "metadata": grid_metadata, "training_nodes_after_buffer": int(train_nodes.sum()),
                             "eligible_training_node_frames": int(np.count_nonzero(loss_weights[train])),
                             "neighbor_angle_radians": {"mean": float(np.mean(angular)), "std": float(np.std(angular)),
                                "min": float(np.min(angular)), "max": float(np.max(angular)),
                                "quantiles": np.quantile(angular, [.05, .5, .95]).tolist()},
                             "three_hop_receptive_field": {"node_count_min": int(counts.min()), "node_count_mean": float(counts.mean()),
                                "node_count_max": int(counts.max()), "angular_radius_radians_min": float(radii.min()),
                                "angular_radius_radians_mean": float(radii.mean()), "angular_radius_radians_max": float(radii.max()),
                                "angular_radius_radians_sd": float(radii.std()), "angular_radius_radians_quantiles": np.quantile(radii, [.05, .5, .95]).tolist()},
                             "baselines": baseline})
        print(f"Prepared {name}: {train_nodes.sum()} training nodes after buffer", flush=True)
    provenance = {"schema": "paper-study-application-v1", "protocol_sha256": manifest["protocol_sha256"],
                  "prepared_utc": datetime.now(timezone.utc).isoformat(), "source_manifest_sha256": sha256(manifest_path.read_bytes()),
                  "host_environment": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": importlib.metadata.version("scipy"), "numcodecs": importlib.metadata.version("numcodecs")},
                  "variable": "2m_temperature", "units": "K", "source_array_dimensions": attrs["_ARRAY_DIMENSIONS"],
                  "source_codec": spec["compressor"], "source_dtype": spec["dtype"], "source_order": spec["order"],
                  "coordinate_values": {"longitude": lon.tolist(), "latitude": lat.tolist()},
                  "time_units": tattrs["units"], "frames": {"train": int(train.sum()), "validation": int(val.sum()), "test": int(test.sum())},
                  "dates": dates.astype(str).tolist(), "source_frame_indices": frame_indices.tolist(),
                  "normalization": {"mean_K": mean, "std_K": std, "allowed_observed_count": count,
                                    "scope": "observed 2016-2018 source values in training longitude region only"},
                  "mask_algorithm": "PCG64(1729+days since 1970-01-01), permutation first floor(N/2) observed",
                  "scope": "controlled reanalysis reconstruction with native isotropic self-plus-neighbor HexConv; no equivalence to an external hierarchy model",
                  "processed_npz_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(processed.glob("*.npz"))},
                  "grids": grid_records}
    (ROOT/"application-provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print("Preparation complete", flush=True)


if __name__ == "__main__":
    main()
