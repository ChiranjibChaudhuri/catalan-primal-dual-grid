"""Small, independently testable operations for the prospective ERA5 study.

Numcodecs and SciPy are imported only by host preparation paths. The scoring
and interpolation paths also run in the existing NumPy/tinygrad CUDA venv.
"""
import numpy as np


def decode_chunk(payload, metadata):
    from numcodecs import get_codec
    if metadata.get("zarr_format") != 2 or metadata.get("filters"):
        raise ValueError("only unfiltered Zarr v2 chunks are supported")
    order = metadata.get("order")
    if order not in ("C", "F"):
        raise ValueError("invalid array order")
    codec = metadata.get("compressor")
    raw = payload if codec is None else get_codec(codec).decode(payload)
    dtype = np.dtype(metadata["dtype"])
    shape = tuple(metadata["chunks"])
    if len(raw) != int(np.prod(shape))*dtype.itemsize:
        raise ValueError("decoded chunk byte count differs from declared chunk shape")
    return np.frombuffer(raw, dtype=dtype).reshape(shape, order=order)


def weekly_dates():
    return np.concatenate([np.arange(np.datetime64(f"{y}-01-01"), np.datetime64(f"{y+1}-01-01"),
                                    np.timedelta64(7, "D")) for y in range(2016, 2021)])


def physical_mask(date, shape):
    days = int((np.datetime64(date, "D") - np.datetime64("1970-01-01")).astype(int))
    n = int(np.prod(shape))
    observed = np.zeros(n, dtype=bool)
    observed[np.random.Generator(np.random.PCG64(1729 + days)).permutation(n)[:n//2]] = True
    return observed.reshape(shape)


def regions(longitude):
    lon = np.asarray(longitude) % 360.
    test = (lon >= 0.) & (lon < 60.)
    val = (lon >= 120.) & (lon < 180.)
    return ~(test | val), val, test


def buffered_training_mask(indices, degrees, longitude, hops=3, center_first=True):
    train, _, _ = regions(longitude)
    reserved = ~train
    slots = np.arange(indices.shape[1])[None, :]
    active = (slots <= degrees[:, None]) if center_first else (slots < degrees[:, None])
    for _ in range(hops):
        reserved = reserved | np.any(reserved[indices] & active, axis=1)
    return train & ~reserved


def bilinear_plan(longitude, latitude, query_longitude, query_latitude):
    """Four flattened lon/lat indices and convex weights, preserving source order."""
    lon, lat = np.asarray(longitude), np.asarray(latitude)
    ilon, ilat = np.argsort(lon % 360.), np.argsort(lat)
    sx, sy = lon[ilon] % 360., lat[ilat]
    if len(lon) < 2 or len(lat) < 2 or np.any(np.diff(sx) <= 0) or np.any(np.diff(sy) <= 0):
        raise ValueError("source coordinates must be distinct one-dimensional axes")
    qx = (np.asarray(query_longitude) - sx[0]) % 360. + sx[0]
    qy = np.clip(query_latitude, sy[0], sy[-1])
    lo = np.searchsorted(sx, qx, side="right") - 1
    hi = (lo + 1) % len(lon)
    dx = ((sx[hi] - sx[lo]) % 360.)
    tx = (qx - sx[lo])/dx
    ly = np.clip(np.searchsorted(sy, qy, side="right") - 1, 0, len(lat)-2)
    hy = ly + 1
    ty = (qy - sy[ly])/(sy[hy] - sy[ly])
    indices = np.stack([ilon[lo]*len(lat)+ilat[ly], ilon[hi]*len(lat)+ilat[ly],
                        ilon[lo]*len(lat)+ilat[hy], ilon[hi]*len(lat)+ilat[hy]], axis=-1)
    weights = np.stack([(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty], axis=-1)
    return indices, weights


def interpolate(values, plan):
    indices, weights = plan
    return np.sum(np.asarray(values).reshape(-1)[indices] * weights, axis=-1)


def node_features(field, observed, plan, centers, mean, std):
    fraction = interpolate(observed.astype(np.float64), plan)
    numerator = interpolate(np.where(observed, (field-mean)/std, 0.), plan)
    temperature = np.divide(numerator, fraction, out=np.zeros_like(numerator), where=fraction > 0.)
    return np.column_stack([temperature, fraction, centers]).astype(np.float32)


def normalization(fields, observed, longitude):
    allowed = observed & regions(longitude)[0][None, :, None]
    values = fields[allowed].astype(np.float64)
    return float(values.mean()), float(values.std()), int(values.size)


def spherical_centers(longitude, latitude):
    x, y = np.deg2rad(longitude), np.deg2rad(latitude)
    return np.column_stack([np.cos(y)*np.cos(x), np.cos(y)*np.sin(x), np.sin(y)])


def evaluation_plan(nodes, source_centers):
    from scipy.spatial import cKDTree
    distance, indices = cKDTree(nodes).query(source_centers, k=3)
    exact = distance[:, 0] <= 1e-12
    weights = 1./np.maximum(distance, 1e-100)**2
    weights /= weights.sum(axis=1, keepdims=True)
    weights[exact] = [1., 0., 0.]
    return indices, weights


def weighted_rmse(prediction, truth, eligible, weights):
    w = np.broadcast_to(weights, np.shape(truth)) * eligible
    if w.sum() <= 0:
        raise ValueError("no eligible scoring points")
    return float(np.sqrt(np.sum((np.asarray(prediction, np.float64)-truth)**2*w)/w.sum()))


def reconstruct_source(node_values, indices, weights):
    return np.sum(np.asarray(node_values)[:, indices]*weights[None, :, :], axis=-1)


def selected_epoch(validation_scores):
    scores = np.asarray(validation_scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("all validation epoch scores must be finite")
    return int(np.argmin(scores))


def backward_loss_value(loss):
    """Preserve chained Tensor.call graphs: backward before materializing loss."""
    loss.backward()
    return float(loss.item())


def receptive_fields(indices, degrees, centers, hops=3, center_first=True):
    """Per-node graph-ball cardinality and largest physical angular distance."""
    counts = np.empty(len(centers), dtype=np.int32)
    radii = np.empty(len(centers), dtype=np.float64)
    for i in range(len(centers)):
        reached = {i}
        frontier = {i}
        for _ in range(hops):
            following = set()
            for j in frontier:
                start = 1 if center_first else 0
                following.update(indices[j, start:int(degrees[j])+start].tolist())
            frontier = following - reached
            reached.update(frontier)
        counts[i] = len(reached)
        radii[i] = np.arccos(np.clip(centers[list(reached)] @ centers[i], -1., 1.)).max()
    return counts, radii
