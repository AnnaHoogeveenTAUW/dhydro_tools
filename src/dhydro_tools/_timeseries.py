import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date

from ._history import station_velocity_source
from ._locations import Site, incident_edges, locate_history, locate_mesh, select_location
from ._map import (
    Velocity,
    _speed_factor,
    _time_coordinate,
    _unsupported_quantity,
    _velocity_binding,
    location_indices,
    read_time_axis,
    velocity_source,
)
from ._mesh_geometry import _check_coordinate_semantics
from ._model import result_files
from ._network import _metres_per_unit, _read_crs
from ._velocity import decode_values

_TIME_BLOCK = 8192
_COLUMNS = {"water": "water_level", "bed": "bed_level",
            "velocity": "velocity_m_s", "discharge": "discharge_m3_s"}
_LABELS = {"water": "Water level", "bed": "Bed level",
           "velocity": "Absolute velocity", "discharge": "Discharge"}
_UNITS = {"water": "m", "bed": "m", "velocity": "m/s", "discharge": "m³/s"}
_CALENDARS = {"gregorian": "standard", "365_day": "noleap", "366_day": "all_leap"}
_STRUCTURE_LEGACY = {"pump", "weirgen", "orifice", "bridge", "culvert", "cmpstru"}


def read_fm_timeseries(
    input_path, *, station=None, structure=None, node_id=None, edge_id=None, face_id=None,
    layer=None, source_index=None, xy=None, structure_type=None, domain=None,
    right_axis="velocity", signed_velocity=False, crs=None, native_id_only=False,
) -> pd.DataFrame:
    """Read stored D-Flow FM series at one location from an MDU or NetCDF file."""
    from .results import Results

    selection = select_location(
        station, structure, node_id, edge_id, face_id, layer, source_index, xy, structure_type, domain,
        native_id_only=native_id_only,
    )
    _check_quantity(right_axis, signed_velocity)
    path = Path(input_path)
    mdu = None
    if path.suffix.casefold() == ".mdu":
        mdu = path
        files = result_files(path)
        path = files[selection.source]
        if not path.is_file():
            fourier = " FOUR stores maxima only." if files["fou"].is_file() else ""
            raise FileNotFoundError(f"{selection.source.upper()} time-series file not found: {path}.{fourier}")
    elif path.suffix.casefold() != ".nc":
        raise ValueError(f"{path}: expected an MDU or a MAP/HIS NetCDF (.nc) file")
    if re.search(r"_fou\.nc$", path.name, re.IGNORECASE):
        raise ValueError(f"{path.name}: FOUR stores maxima only. Use a MAP or HIS time-series file")
    run = Results.read(path, crs=crs, source=selection.source)
    return read_selected(run, selection, right_axis, signed_velocity, mdu=mdu)


def _check_quantity(right_axis, signed_velocity):
    if right_axis not in ("velocity", "discharge"):
        raise ValueError("right_axis must be 'velocity' or 'discharge'")
    if signed_velocity and right_axis != "velocity":
        raise ValueError("signed_velocity applies to the velocity right axis")


def read_selected(run, selection, right_axis, signed_velocity, *, mdu=None):
    """Locate one element and read only its requested samples and profiles."""
    _check_quantity(right_axis, signed_velocity)
    if run._source_type == "fou":
        raise ValueError("FOUR stores maxima only. Use MAP or HIS time-series output")
    if run._source_type != selection.source:
        raise ValueError(f"The selected location requires a {selection.source.upper()} result file")
    run._check_source()
    with Dataset(run._path, mode="r") as dataset:
        if re.search(r"_fou\.nc$", run._path.name, re.IGNORECASE) or any(
            re.search(r"_fourier\d+_", name, re.IGNORECASE) for name in dataset.variables
        ):
            raise ValueError(f"{run._path.name}: FOUR stores maxima only. Use MAP or HIS time-series output")
        series, location, clocks = _extract(dataset, selection, right_axis, signed_velocity, run._crs, mdu=mdu)
        frame = _result_frame(series, location, clocks)
    run._check_source()
    return frame


@dataclass(frozen=True)
class _Series:
    name: str
    metadata: dict
    data: np.ndarray | None = None
    clock: str = ""


def _extract(dataset, selection, right_axis, signed, requested_crs, *, mdu=None):
    if selection.source == "map":
        site, profiles, location, spatial, axes = locate_mesh(dataset, selection, mdu=mdu)
    else:
        if getattr(dataset, "featureType", "").casefold() not in ("", "timeseries", "timeseriesprofile"):
            raise ValueError(f"{dataset.filepath()}: expected HIS time-series features")
        site, location, spatial, axes = locate_history(dataset, selection)
        profiles = {"upstream": site, "downstream": site} if site.kind == "structure" else {"": site}

    clocks = {}
    series = []
    for side, profile in profiles.items():
        for quantity in ("bed", "water"):
            series.append(_read_series(dataset, profile, quantity, side, clocks, False))
    right = _read_series(dataset, site, right_axis, "", clocks, signed)
    series.append(right)
    if right.data is None and site.kind == "node" and (signed or right_axis == "discharge"):
        candidates = incident_edges(dataset, site)
        location["incident_edges"] = candidates
        if candidates:
            selectors = ", ".join(str(item["id"]) if item["id"] is not None
                                  else f"source_index={item['source_index']}" for item in candidates)
            right.metadata["message"] += f". Select an incident edge explicitly: {selectors}"

    fields = [dataset[name] for item in series for name in item.metadata["variables"]]
    crs = _read_crs(dataset, [*spatial, *fields], requested_crs, required=False)
    if crs is not None:
        _check_coordinate_semantics(crs, axes)
    elif selection.kind == "xy" and _geographic_xy(dataset, site):
        raise ValueError("XY containment requires a projected MAP grid")
    if selection.kind == "xy" and crs is not None and crs.is_geographic:
        raise ValueError("XY containment requires a projected MAP grid")
    location.update(source=selection.source, file=dataset.filepath(),
                    crs=crs.to_string() if crs is not None else None, right_axis=right_axis)
    if selection.layer is not None:
        location["layer"] = selection.layer
    if not clocks:
        axis = _default_clock(dataset, site.dimension)
        clocks[axis.name] = read_time_axis(axis)
    return series, location, clocks


def _geographic_xy(dataset, site):
    from ._mesh_geometry import _axes

    topology = dataset[site.mesh.topology]
    for var in (*_axes(dataset, topology, "node"), *_axes(dataset, topology, "face")):
        if (getattr(var, "standard_name", "").lower() in {"longitude", "latitude", "grid_longitude", "grid_latitude"}
                or getattr(var, "units", "").lower().startswith("degree")):
            return True
    return False


def _read_series(dataset, site, quantity, side, clocks, signed):
    if quantity in ("bed", "water"):
        name = f"{_COLUMNS[quantity]}{('_' + side) if side else ''}_m"
    else:
        name = _COLUMNS[quantity]
    info = {"quantity": quantity, "side": side, "units": _UNITS[quantity], "label": _LABELS[quantity],
            "variables": (), "source_units": (), "method": None, "status": "unavailable",
            "direction": None, "source_index": site.index, "location_id": site.identifier,
            "location_kind": site.kind, "message": None}

    if quantity == "velocity" and site.kind != "structure":
        if signed and site.kind != "edge":
            return _missing_series(name, info, "signed velocity requires a native oriented series")
        source, reason = (
            velocity_source(dataset, site.mesh) if site.mesh is not None
            else station_velocity_source(dataset, site.dimension)
        )
        if source is None:
            return _missing_series(name, info, reason)
        operation = "signed" if signed else source.operation
        position = _sample_position(dataset, site, source.index_set)
        if position is None:
            return _missing_series(name, info, "location is outside the velocity output subset")
        fields = [dataset[name] for name in source.names]
        factors, dimension, clock = source.factors, source.spatial_dimension, source.time
    else:
        field, binding, factor, clock, reason = _scalar_field(dataset, site, quantity, side)
        if field is None:
            return _missing_series(name, info, reason)
        dimension, index_set = binding
        position = _sample_position(dataset, site, index_set)
        if position is None:
            return _missing_series(name, info, f"location is outside the {field.name} output subset")
        fields, factors = (field,), (factor,)
        operation = ("signed" if signed else "absolute") if quantity == "velocity" else "native"

    if not clock and any(field.ndim != 1 for field in fields):
        raise ValueError(f"{fields[0].name}: missing CF time coordinate")
    if clock and clock not in clocks:
        clocks[clock] = read_time_axis(dataset[clock])
    time_axis = clocks.get(clock)
    sentinel = -999 if site.prefix in _STRUCTURE_LEGACY else None
    samples = [_sample(field, dimension, position, time_axis, factor, sentinel)
               for field, factor in zip(fields, factors)]
    data = samples[0]
    if operation == "absolute":
        data = np.abs(data)
    elif operation == "hypot":
        with np.errstate(over="ignore", invalid="ignore"):
            data = np.hypot(*samples)
        data[~np.isfinite(data)] = np.nan
    elif operation == "magnitude" and np.any(data < 0):
        raise ValueError(f"{fields[0].name}: negative speed magnitude at source index {site.index}")

    info.update(variables=tuple(field.name for field in fields),
                source_units=tuple(getattr(field, "units", "") for field in fields),
                method=operation, status="available" if np.isfinite(data).any() else "masked")
    if quantity in ("bed", "water"):
        info["vertical_datum"] = _vertical_datum(dataset, fields[0])
    if quantity == "velocity":
        if site.kind == "edge":
            direction = "along 1D link" if site.mesh.domain == "1d" else "normal to 2D edge"
        elif site.kind == "structure":
            direction = "through structure"
        else:
            direction = "horizontal magnitude"
        info.update(direction=direction, label=f"{'Signed velocity' if signed else 'Speed'} ({direction})")
    if quantity == "discharge":
        if fields[0].name.casefold() == "discharge_magnitude":
            info.update(direction="magnitude", label="Discharge magnitude")
        elif site.kind in ("edge", "structure"):
            info.update(direction="signed", label="Signed discharge")
    if info["status"] == "masked":
        info["message"] = f"{_series_label(info)}: all stored values are missing"
    return _Series(name, info, data, clock)


def _missing_series(name, info, reason):
    info["message"] = f"{_series_label(info)}: {reason}"
    return _Series(name, info)


def _series_label(info):
    label = info["label"]
    if info["side"]:
        label += f" ({info['side']})"
    return label


def node_waterlevel_source(dataset, mesh):
    """Resolve the same current water-level field used by node time-series plots."""
    site = Site("node", mesh.dimension, 0, None, mesh=mesh)
    field, binding, factor, clock, reason = _scalar_field(dataset, site, "water", "")
    if field is None:
        return None, reason
    dimension, index_set = binding
    return Velocity((field.name,), "signed", dimension, clock, (field.units,), (factor,), index_set), ""


def _scalar_field(dataset, site, quantity, side):
    if site.mesh is not None:
        mesh = site.mesh
        suffix = {"bed": "flowelem_bl", "water": "s1", "discharge": "q1"}[quantity]
        names = {f"{mesh.topology}_{suffix}".casefold()}
        standards = {
            "bed": set(),
            "water": {"sea_surface_height", "water_surface_height_above_reference_datum"},
            "discharge": {"water_volume_transport_in_river_channel"},
        }[quantity]
        if quantity == "discharge" and site.kind != "edge":
            names.clear()
    elif site.kind == "station":
        names = {{"bed": "bedlevel", "water": "waterlevel", "discharge": "discharge_magnitude"}[quantity]}
        standards = set()
    else:
        side_suffix = "up" if side == "upstream" else "dn"
        discharge = "structure_discharge" if site.prefix == "pump" else "discharge"
        suffix = {"bed": "bl" + side_suffix, "water": "s1" + side_suffix,
                  "velocity": "velocity", "discharge": discharge}[quantity]
        names = {f"{site.prefix}_{suffix}"}
        standards = set()

    candidates = []
    rejected = []
    for field in dataset.variables.values():
        if field.name.casefold() not in names and getattr(field, "standard_name", "").lower() not in standards:
            continue
        binding = (_velocity_binding(dataset, field, site.mesh) if site.mesh is not None
                   else (site.dimension, None) if site.dimension in field.dimensions else None)
        if binding is None:
            continue
        dimension, _ = binding
        clock = _time_coordinate(dataset, field, dimension)
        factor = _unit_factor(quantity, getattr(field, "units", ""))
        issue = ""
        if factor is None:
            issue = f"unsupported units {getattr(field, 'units', '')!r}"
        elif quantity == "bed" and field.dimensions == (dimension,) and field.dtype.kind in "iuf":
            pass
        else:
            issue = _unsupported_quantity(field, clock, dimension)
        if issue:
            rejected.append(f"{field.name}: {issue}")
        else:
            candidates.append((field, binding, factor, clock))
    # FM can write both the current s1 and previous solver value s0 with the same CF name.
    named = [entry for entry in candidates if entry[0].name.casefold() in names]
    candidates = named or [
        entry for entry in candidates if not entry[0].name.casefold().endswith(("_s0", "_q0"))
    ]
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous {quantity} fields: {', '.join(field.name for field, *_ in candidates)}")
    if candidates:
        return (*candidates[0], "")
    return (None, None, None, "", "; ".join(rejected) or "no stored series at this location")


def _unit_factor(quantity, units):
    if quantity == "velocity":
        return _speed_factor(units)
    if quantity == "discharge":
        key = re.sub(r"[\s*^]", "", units.lower()).replace("−", "-").replace("³", "3")
        return {"m3/s": 1.0, "m3s-1": 1.0, "l/s": 0.001, "ls-1": 0.001,
                "ft3/s": 0.028316846592, "ft3s-1": 0.028316846592}.get(key)
    try:
        return _metres_per_unit(units)
    except ValueError:
        return None


def _sample_position(dataset, site, index_set):
    if index_set is None:
        return site.index
    matches = np.flatnonzero(location_indices(dataset[index_set], site.mesh.size) == site.index)
    return int(matches[0]) if matches.size else None


def _sample(field, dimension, position, time, factor, sentinel):
    metadata = field.__dict__
    fill = field.get_fill_value()
    field.set_auto_maskandscale(False)
    try:
        if time is None:
            raw = np.atleast_1d(field[position])
            return decode_values(raw, metadata, fill, factor, unmarked_missing=sentinel)
        result = np.empty(len(time.values))
        for start in range(0, len(result), _TIME_BLOCK):
            window = slice(start, min(start + _TIME_BLOCK, len(result)))
            index = tuple(position if axis == dimension else window for axis in field.dimensions)
            result[window] = decode_values(np.asarray(field[index]), metadata, fill, factor, unmarked_missing=sentinel)
        return result
    finally:
        field.set_auto_maskandscale(True)


def _default_clock(dataset, dimension):
    fields = {name for field in dataset.variables.values() if dimension in field.dimensions and field.ndim == 2
              and (name := _time_coordinate(dataset, field, dimension))}
    if not fields:
        fields = {var.name for var in dataset.variables.values() if var.ndim == 1
                  and " since " in getattr(var, "units", "").lower()
                  and getattr(var, "axis", "T").upper() == "T"}
    if len(fields) != 1:
        raise ValueError(f"{dataset.filepath()}: expected one CF time axis for {dimension}")
    return dataset[fields.pop()]


def _vertical_datum(dataset, field):
    for owner in (field, dataset):
        for key in ("vertical_datum", "vertical_datum_name", "vertical_reference"):
            value = getattr(owner, key, None)
            if value:
                return str(value)
    return None


def _result_frame(series, location, clocks):
    calendars = {_CALENDARS.get(clock.calendar, clock.calendar) for clock in clocks.values()}
    if len(calendars) != 1:
        raise ValueError(f"Incompatible CF time calendars: {', '.join(sorted(calendars))}")
    calendar, = calendars
    indices = {}
    for name, clock in clocks.items():
        if calendar in ("standard", "proleptic_gregorian") and clock.timestamps[0] >= "1582-10-15":
            try:
                indices[name] = pd.to_datetime(clock.timestamps, format="ISO8601", utc=True)
                continue
            except (ValueError, OverflowError):
                pass
        indices[name] = pd.Index(num2date(clock.values, clock.units, calendar))
    if any(not isinstance(index, pd.DatetimeIndex) for index in indices.values()):
        indices = {name: pd.Index(num2date(clock.values, clock.units, calendar))
                   for name, clock in clocks.items()}
    index = next(iter(indices.values()))
    for other in list(indices.values())[1:]:
        index = index.union(other, sort=True)
    index = index.rename("time")
    positions = {name: index.get_indexer(axis) for name, axis in indices.items()}
    frame = pd.DataFrame(index=index)
    for item in series:
        info = item.metadata
        if item.data is None:
            frame[item.name] = np.nan
        elif not item.clock:
            frame[item.name] = float(item.data[0])
        else:
            frame[item.name] = pd.Series(item.data, index=indices[item.clock]).reindex(index)
        info.update(clock=item.clock or None,
                    sample_positions=positions[item.clock].tolist() if item.clock else None)
    frame.attrs = {
        "location": location,
        "series": {item.name: item.metadata for item in series},
        "messages": tuple(item.metadata["message"] for item in series if item.metadata["message"]),
        "time": {"calendar": calendar, "axes": {
            name: {"units": axis.units, "calendar": axis.calendar, "offsets": axis.values.tolist(),
                   "sample_positions": positions[name].tolist()} for name, axis in clocks.items()
        }},
    }
    return frame
