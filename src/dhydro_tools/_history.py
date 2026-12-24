from dataclasses import dataclass

import numpy as np
import shapely

from ._map import (
    _STANDARD_QUANTITIES,
    TimeAxis,
    Velocity,
    _instantaneous_velocity,
    _select_velocity,
    _speed_factor,
    _time_coordinate,
    read_time,
    variable,
)
from ._mesh_geometry import _axes, _check_coordinate_semantics, _identifier, _read_xy
from ._network import _read_crs
from ._velocity import Peaks, reduce_velocity

_STRUCTURE_TYPES = {"weirgen": "weir", "cmpstru": "compound"}
_STATION_QUANTITIES = {"x_velocity": "x", "y_velocity": "y", "velocity_magnitude": "magnitude"}


@dataclass(frozen=True)
class StructurePeaks:
    structure_type: str
    variable: str
    units: str
    ids: object
    geometries: np.ndarray
    time: TimeAxis
    peaks: Peaks
    geometry_unwritten: bool


def _structure_identifiers(variables):
    identifiers = {}
    for name, var in variables.items():
        prefix, _, suffix = name.rpartition("_")
        if not prefix or prefix == "station":
            continue
        if suffix == "id" or (
            suffix == "name" and f"{prefix}_id" not in variables
            and getattr(var, "cf_role", "").casefold() == "timeseries_id"
        ):
            identifiers[prefix] = var
    return identifiers


def read_structure_peaks(header, path, requested_crs):
    """Reduce named structure speed series and retain their HIS geometries."""
    groups = []
    identifiers = _structure_identifiers({name.casefold(): var for name, var in header.variables.items()})
    spatial_variables = []
    xy_variables = []
    time_axes = {}
    for name, var in header.variables.items():
        prefix, separator, quantity = name.lower().rpartition("_")
        ids_var = identifiers.get(prefix)
        if not (separator and quantity == "velocity") or ids_var is None:
            continue
        dimension = ids_var.dimensions[0] if ids_var.ndim else None
        time_name = _time_coordinate(header, var, dimension)
        if var.ndim != 2 or dimension not in var.dimensions or not time_name:
            raise ValueError(f"{path.name}: {name} must use a structure dimension and a CF time axis")
        size = len(header.dimensions[dimension])
        if not size:
            continue
        units = getattr(var, "units", "")
        factor = _speed_factor(units)
        if factor is None or not isinstance(var.dtype, np.dtype) or var.dtype.kind not in "iuf":
            raise ValueError(f"{path.name}: {name} needs numeric values and speed units, got {units!r}")
        ids = _identifier(ids_var, dimension, slice(0, size))
        if ids.isna().any():
            raise ValueError(f"{path.name}: {name} has missing structure IDs")

        source = Velocity((name,), "absolute", dimension, time_name, (units,), (factor,), None)
        if time_name not in time_axes:
            time_axes[time_name] = read_time(header, source)
        time = time_axes[time_name]
        # D-Flow FM HIS structure fields can store -999 without a CF fill attribute.
        peaks = reduce_velocity(path, header, size, source, time, unmarked_missing=-999)
        shapes, container, axes = _feature_geometries(header, var, dimension, slice(0, size))
        groups.append(StructurePeaks(
            _STRUCTURE_TYPES.get(prefix, prefix), name, units, ids, shapes, time, peaks,
            container is not None and not axes,
        ))
        spatial_variables.extend([var, container, *axes])
        xy_variables.extend(axes)

    crs = None
    if groups:
        crs = _read_crs(header, spatial_variables, requested_crs)
        _check_coordinate_semantics(crs, xy_variables)
    return groups, crs


@dataclass(frozen=True)
class StationPeaks:
    source: Velocity
    ids: object
    names: object
    geometries: np.ndarray
    crs: object
    time: TimeAxis
    peaks: Peaks


def read_station_peaks(header, path, requested_crs):
    """Reduce station velocity series and keep the original station locations."""
    variables = {name.casefold(): var for name, var in header.variables.items()}
    name_var = variables.get("station_name")
    id_var = variables.get("station_id", name_var)
    if id_var is None or not id_var.ndim:
        return None, "no observation station IDs"
    dimension = id_var.dimensions[0]
    size = len(header.dimensions[dimension])
    source, reason = station_velocity_source(header, dimension)
    if source is None or not size:
        return None, reason or "no observation station velocity series"

    section = slice(0, size)
    ids = _identifier(id_var, dimension, section)
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{path.name}: observation station IDs must be present and unique")
    names = _identifier(name_var, dimension, section) if name_var is not None else None
    fields = [header[name] for name in source.names]
    shapes, container, axes = station_geometries(header, path, fields, dimension, section)
    crs = _read_crs(header, [*fields, container, *axes], requested_crs)
    _check_coordinate_semantics(crs, axes)
    time = read_time(header, source)
    peaks = reduce_velocity(path, header, size, source, time)
    return StationPeaks(source, ids, names, shapes, crs, time, peaks), ""


def station_velocity_source(header, dimension):
    """Find the native speed magnitude or compatible velocity components."""
    candidates = {}
    rejected = []
    for var in header.variables.values():
        if dimension not in var.dimensions:
            continue
        standard = getattr(var, "standard_name", "").lower()
        kind = _STANDARD_QUANTITIES.get(standard, _STATION_QUANTITIES.get(var.name.casefold()))
        if kind is None:
            continue
        source, reason = _instantaneous_velocity(header, var, kind, dimension)
        if source is None:
            rejected.append(f"{var.name}: {reason}")
        else:
            candidates.setdefault(kind, []).append(source)
    source = _select_velocity(header, "HIS stations", candidates, rejected)
    if source is None:
        detail = ". " + "; ".join(rejected) if rejected else ""
        return None, f"no observation station velocity series{detail}"
    return source, ""


def station_geometries(header, path, fields, dimension, section):
    """Read station points from their CF geometry or declared coordinate pair."""
    geometry_var = next((var for var in fields if getattr(var, "geometry", "")), None)
    if geometry_var is not None:
        shapes, container, axes = _feature_geometries(header, geometry_var, dimension, section)
        if container.geometry_type.lower() != "point" or any(shape is None for shape in shapes):
            raise ValueError(f"{container.name}: expected one point per observation station")
    else:
        container = None
        declared_axes = [xy for var in fields if (xy := _axes(header, var, ""))]
        axes = declared_axes[0] if declared_axes else ()
        if not axes:
            variables = {name.casefold(): var for name, var in header.variables.items()}
            axes = tuple(variables.get(f"station_{axis}_coordinate") for axis in "xy")
        if any(var is None or var.dimensions != (dimension,) for var in axes):
            raise ValueError(f"{path.name}: missing XY coordinates on the observation station dimension")
        coordinates = _read_xy(axes, section)
        if any(other[0].dimensions != (dimension,) or not np.array_equal(coordinates, _read_xy(other, section))
               for other in declared_axes[1:]):
            raise ValueError(f"{path.name}: observation station velocity components have different coordinates")
        if not np.isfinite(coordinates).all():
            raise ValueError(f"{path.name}: invalid observation station coordinates")
        shapes = shapely.points(coordinates)
    return shapes, container, axes


def _feature_geometries(dataset, var, dimension, section):
    size = section.stop - section.start
    name = getattr(var, "geometry", "")
    if not name:
        return np.full(size, None, dtype=object), None, ()

    container = variable(dataset, name)
    axes = _axes(dataset, container, "node", required=True)
    shape_type = getattr(container, "geometry_type", "").lower()
    count_name = getattr(container, "node_count", "")
    if count_name:
        count_var = variable(dataset, count_name)
        prefix = np.ma.asarray(count_var[:section.stop])
        if count_var.dimensions != (dimension,) or prefix.dtype.kind not in "iu":
            raise ValueError(f"{name}: invalid node counts on {dimension}")
        if (shape_type == "line" and not getattr(container, "part_node_count", "")
                and len(prefix) and np.ma.getmaskarray(prefix).all()
                and np.ma.getmaskarray(count_var[:]).all()
                and axes[0].ndim == 1 and axes[0].dimensions == axes[1].dimensions
                and all(np.ma.getmaskarray(axis[:]).all() for axis in axes)):
            return np.full(size, None, dtype=object), container, ()
        if prefix.mask.any() or (prefix < 0).any():
            raise ValueError(f"{name}: invalid node counts on {dimension}")
        start = int(prefix[:section.start].sum())
        counts = prefix[section.start:]
    elif shape_type == "point" and axes[0].dimensions == (dimension,):
        counts = np.ones(size, dtype="int64")
        start = section.start
    else:
        raise ValueError(f"{name}: missing geometry node counts")
    stop = start + int(counts.sum())
    if section.stop == len(dataset.dimensions[dimension]) and stop != len(axes[0]):
        raise ValueError(f"{name}: invalid total node count")
    xy = _read_xy(axes, slice(start, stop))
    if len(xy) != stop - start or not np.isfinite(xy).all():
        raise ValueError(f"{name}: invalid geometry coordinates or node counts")

    if shape_type not in {"line", "point"} or getattr(container, "part_node_count", ""):
        raise ValueError(f"{name}: expected single-part line or point geometry")
    bounds = np.r_[0, np.cumsum(counts, dtype="int64")]
    shapes = np.full(size, None, dtype=object)
    for index in np.flatnonzero(counts):
        coordinates = xy[bounds[index]:bounds[index + 1]]
        if shape_type == "point" and len(coordinates) == 1:
            shapes[index] = shapely.Point(coordinates[0])
        elif shape_type == "line" and len(coordinates) >= 2:
            line = shapely.LineString(coordinates)
            if line.is_valid and line.length > 0:
                shapes[index] = line
        if shapes[index] is None:
            raise ValueError(f"{name}: invalid geometry for feature index {section.start + index}")
    return shapes, container, axes
