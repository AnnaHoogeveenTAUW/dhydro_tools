from dataclasses import dataclass

import numpy as np

from ._map import location_indices

_WORKING_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class Peaks:
    speed: np.ndarray
    time_index: np.ndarray | None
    valid_count: np.ndarray | None


def read_fourier_peaks(header, mesh, source):
    """Read precomputed maxima with the same masking and units as map speeds."""
    var = header[source.names[0]]
    metadata = var.__dict__
    fill = var.get_fill_value()
    var.set_auto_maskandscale(False)
    speed = np.full(mesh.size, np.nan)
    indices = location_indices(header[source.index_set], mesh.size) if source.index_set else None
    block_size = _WORKING_BYTES // 40
    for start in range(0, len(var), block_size):
        area = slice(start, min(start + block_size, len(var)))
        positions = indices[area] if indices is not None else np.arange(area.start, area.stop)
        values = decode_values(var[area], metadata, fill, source.factors[0])
        _check_magnitude(values, var.name, positions)
        speed[positions] = values
    return Peaks(speed, None, None)


def reduce_velocity(path, header, size, source, time, *, block_shape=None, unmarked_missing=None):
    """Reduce only the selected velocity variables over bounded NetCDF slabs."""
    import xarray as xr

    shape = (len(time.values), len(header.dimensions[source.spatial_dimension]))
    time_block, spatial_block = block_shape or _block_shape(header, source, time, shape)
    if min(time_block, spatial_block) < 1:
        raise ValueError("Velocity block sizes must be positive")

    peak = Peaks(
        np.full(size, np.nan),
        np.full(size, -1, dtype="int64"),
        np.zeros(size, dtype="int64"),
    )
    indices = location_indices(header[source.index_set], size) if source.index_set else None
    attrs = [header[name].__dict__ for name in source.names]
    fills = [header[name].get_fill_value() for name in source.names]
    with xr.open_dataset(
        path, engine="netcdf4", chunks=None, cache=False, decode_cf=False,
        drop_variables=set(header.variables) - set(source.names),
    ) as data:
        for space_start in range(0, shape[1], spatial_block):
            space = slice(space_start, min(space_start + spatial_block, shape[1]))
            positions = indices[space] if indices is not None else np.arange(space.start, space.stop)
            for time_start in range(0, shape[0], time_block):
                times = slice(time_start, min(time_start + time_block, shape[0]))
                samples = [
                    _read_block(data[name], time.dimension, times, space, metadata, fill, factor, unmarked_missing)
                    for name, metadata, fill, factor in zip(source.names, attrs, fills, source.factors)
                ]
                speed = _speed(samples, source, positions)
                _accumulate(peak, speed, positions, time_start)
    return peak


def _block_shape(header, source, time, shape):
    # Allow for two packed and decoded arrays, masks, the norm and reductions.
    bytes_per_sample = 64 if len(source.names) == 2 else 40
    time_block = min(128, shape[0])
    space_block = max(1, _WORKING_BYTES // (time_block * bytes_per_sample))
    var = header[source.names[0]]
    chunks = var.chunking()
    if isinstance(chunks, (list, tuple)):
        time_chunk = chunks[var.dimensions.index(time.dimension)]
        if time_chunk <= time_block:
            time_block -= time_block % time_chunk
        space_block = max(1, _WORKING_BYTES // (time_block * bytes_per_sample))
        space_chunk = chunks[var.dimensions.index(source.spatial_dimension)]
        if space_chunk <= space_block:
            space_block -= space_block % space_chunk
    return time_block, min(space_block, max(1, shape[1]))


def _read_block(var, time_dimension, times, space, metadata, fill, factor, unmarked_missing):
    spatial_dimension, = set(var.dims) - {time_dimension}
    # Slice before transposing. A backend array may load eagerly on transpose.
    block = var.isel({time_dimension: times, spatial_dimension: space}).values
    if var.dims[0] != time_dimension:
        block = block.T
    return decode_values(block, metadata, fill, factor, unmarked_missing=unmarked_missing)


def decode_values(raw, metadata, fill, factor, *, unmarked_missing=None):
    """Mask packed values before applying CF scale, offset and unit conversion."""
    unsigned = raw.dtype.kind == "i" and str(metadata.get("_Unsigned", "")).lower() == "true"

    def packed_attribute(value):
        if not unsigned:
            return np.asarray(value)
        mask = (1 << (raw.dtype.itemsize * 8)) - 1
        return np.asarray([int(item) & mask for item in np.atleast_1d(value)], dtype=packed.dtype)

    packed = raw.view(raw.dtype.str.replace("i", "u")) if unsigned else raw
    valid = np.isfinite(packed)
    for missing in (fill, metadata.get("missing_value"), unmarked_missing):
        if missing is not None:
            for marker in np.atleast_1d(packed_attribute(missing)):
                valid &= packed != marker
    limits = metadata.get("valid_range")
    lower, upper = limits if limits is not None else (
        metadata.get("valid_min"), metadata.get("valid_max"),
    )
    if lower is not None:
        valid &= packed >= packed_attribute(lower)
    if upper is not None:
        valid &= packed <= packed_attribute(upper)
    values = packed.astype("float64")
    values[~valid] = np.nan
    with np.errstate(over="ignore", invalid="ignore"):
        values *= metadata.get("scale_factor", 1.0)
        values += metadata.get("add_offset", 0.0)
        values *= factor
    values[~np.isfinite(values)] = np.nan
    return values


def _speed(samples, source, positions):
    speed = samples[0]
    if source.operation == "absolute":
        np.abs(speed, out=speed)
    elif source.operation == "hypot":
        with np.errstate(over="ignore"):
            np.hypot(speed, samples[1], out=speed)
    elif source.operation != "signed":
        _check_magnitude(speed, source.names[0], positions)
    return speed


def _check_magnitude(speed, name, positions):
    negative = speed < 0
    if negative.any():
        column = np.unravel_index(negative.argmax(), negative.shape)[-1]
        raise ValueError(f"{name}: negative magnitude at source index {positions[column]}")


def _accumulate(peak, speed, positions, time_start):
    valid = np.isfinite(speed)
    peak.valid_count[positions] += valid.sum(axis=0)
    speed[~valid] = -np.inf
    block_indices = speed.argmax(axis=0)
    block_peaks = speed[block_indices, np.arange(len(positions))]
    previous = peak.speed[positions]
    # Strict improvement preserves the first chronological occurrence across slabs.
    improved = np.isfinite(block_peaks) & (np.isnan(previous) | (block_peaks > previous))
    winning = positions[improved]
    peak.speed[winning] = block_peaks[improved]
    peak.time_index[winning] = time_start + block_indices[improved]
