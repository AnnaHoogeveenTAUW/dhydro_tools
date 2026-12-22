import re
from dataclasses import dataclass

import numpy as np
from netCDF4 import num2date


@dataclass(frozen=True)
class Mesh:
    domain: str
    topology: str
    location: str
    dimension: str
    size: int


@dataclass(frozen=True)
class Velocity:
    names: tuple[str, ...]
    operation: str
    spatial_dimension: str
    time: str
    units: tuple[str, ...]
    factors: tuple[float, ...]
    index_set: str | None


@dataclass(frozen=True)
class TimeAxis:
    dimension: str
    values: np.ndarray
    timestamps: np.ndarray
    units: str
    calendar: str


def variable(dataset, name):
    """Resolve a declared NetCDF reference, accepting unambiguous case variants."""
    if name in dataset.variables:
        return dataset[name]
    matches = [var for key, var in dataset.variables.items() if key.lower() == name.lower()]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous NetCDF variable {name!r}")
    return matches[0]


def mesh_variable(dataset, owner, attribute, *suffixes):
    """Resolve a topology reference or its conventional D-Flow FM name."""
    declared = getattr(owner, attribute, "")
    if declared:
        return variable(dataset, declared)
    if owner is not None:
        names = {f"{owner.name}_{suffix}".lower() for suffix in suffixes}
        return next((var for name, var in dataset.variables.items() if name.lower() in names), None)
    return None


def computational_topologies(dataset):
    """Find computational meshes, excluding the separate 1D branch network."""
    topologies = [
        var for var in dataset.variables.values()
        if getattr(var, "cf_role", "").lower() == "mesh_topology"
        and getattr(var, "topology_dimension", 0) in (1, 2)
    ]
    networks = {getattr(var, "coordinate_space", "").lower() for var in topologies}
    return [
        var for var in topologies if var.name.lower() not in networks
        and var.name.lower() != "network1d"
    ]


def mesh_description(dataset, topology, location):
    """Identify the dimension shared by a mesh's geometry and its results."""
    domain = f"{topology.topology_dimension}d"
    dimension = getattr(topology, f"{location}_dimension", "")
    if not dimension:
        connectivity = None if location == "node" else mesh_variable(
            dataset, topology, f"{location}_node_connectivity", f"{location}_nodes"
        )
        if connectivity is not None and connectivity.ndim == 2:
            dimension = connectivity.dimensions[0]
        else:
            coordinates = getattr(topology, f"{location}_coordinates", "").split()
            dims = {
                var.dimensions[0] for var in (variable(dataset, name) for name in coordinates)
                if var.ndim == 1
            }
            if len(dims) == 1:
                dimension, = dims
    if dimension not in dataset.dimensions:
        raise ValueError(f"{topology.name}: missing {location} dimension")
    return Mesh(domain, topology.name, location, dimension, len(dataset.dimensions[dimension]))


def fourier_velocity_source(dataset, mesh):
    """Find the solver's stored speed maximum on 1D nodes or 2D faces."""
    candidates = []
    rejected = []
    for var in dataset.variables.values():
        label = getattr(var, "long_name", "").lower()
        standard = getattr(var, "standard_name", "").lower()
        named_maximum = re.search(r"_fourier\d+_max$", var.name, re.IGNORECASE)
        described_maximum = re.match(r"maximum\s+\d+:", label) and label.endswith("maximum value")
        if not (named_maximum or described_maximum):
            continue
        if standard != "sea_water_speed" and "velocity magnitude" not in label:
            continue
        binding = _velocity_binding(dataset, var, mesh)
        if binding is None:
            continue
        dimension, index_set = binding
        units = getattr(var, "units", "")
        factor = _speed_factor(units)
        if var.dimensions != (dimension,) or not isinstance(var.dtype, np.dtype) or var.dtype.kind not in "iuf":
            rejected.append(f"{var.name}: expected a numeric maximum per {mesh.location}")
        elif factor is None:
            rejected.append(f"{var.name}: unsupported velocity units {units!r}")
        else:
            candidates.append(Velocity(
                (var.name,), "magnitude", dimension, "", (units,), (factor,), index_set,
            ))
    if len(candidates) > 1:
        names = ", ".join(candidate.names[0] for candidate in candidates)
        raise ValueError(f"{mesh.topology}: ambiguous FOUR velocity maxima ({names})")
    if candidates:
        return candidates[0], ""
    reason = f"{mesh.domain}: no FOUR velocity magnitude maximum at {mesh.location}s on {mesh.topology}"
    if rejected:
        reason += f". Rejected: {'; '.join(rejected)}"
    return None, reason


def fourier_waterdepth_source(dataset, mesh):
    """Find the solver's stored maximum water depth on 2D faces."""
    candidates = []
    rejected = []
    for var in dataset.variables.values():
        label = getattr(var, "long_name", "").lower()
        standard = getattr(var, "standard_name", "").lower()
        named_maximum = re.search(r"_fourier\d+_max(?:_depth)?$", var.name, re.IGNORECASE)
        described_maximum = re.match(r"maximum\s+\d+:", label) and label.endswith(
            ("maximum value", "maximum depth value")
        )
        if not (named_maximum or described_maximum):
            continue
        if standard not in ("sea_water_depth", "sea_floor_depth_below_sea_surface"):
            if "water depth" not in label and "waterdepth" not in var.name.lower():
                continue
        binding = _velocity_binding(dataset, var, mesh)
        if binding is None:
            continue
        dimension, index_set = binding
        units = getattr(var, "units", "")
        factor = _length_factor(units)
        if var.dimensions != (dimension,) or not isinstance(var.dtype, np.dtype) or var.dtype.kind not in "iuf":
            rejected.append(f"{var.name}: expected a numeric maximum per {mesh.location}")
        elif factor is None:
            rejected.append(f"{var.name}: unsupported water depth units {units!r}")
        else:
            candidates.append(Velocity(
                (var.name,), "magnitude", dimension, "", (units,), (factor,), index_set,
            ))
    if len(candidates) > 1:
        names = ", ".join(candidate.names[0] for candidate in candidates)
        raise ValueError(f"{mesh.topology}: ambiguous FOUR water depth maxima ({names})")
    if candidates:
        return candidates[0], ""
    reason = f"{mesh.domain}: no FOUR water depth maximum at {mesh.location}s on {mesh.topology}"
    if rejected:
        reason += f". Rejected: {'; '.join(rejected)}"
    return None, reason


_FM_QUANTITIES = {"u1": "absolute", "ucmag": "magnitude", "ucx": "x", "ucy": "y"}
_STANDARD_QUANTITIES = {
    "sea_water_speed": "magnitude",
    "sea_water_x_velocity": "x",
    "sea_water_y_velocity": "y",
    "eastward_sea_water_velocity": "east",
    "northward_sea_water_velocity": "north",
}


def velocity_source(dataset, mesh):
    """Select a complete instantaneous quantity and report rejected candidates."""
    along_link = mesh.location == "edge"
    wanted = {"absolute"} if along_link else {"magnitude", "x", "y", "east", "north"}
    candidates = {}
    rejected = []
    related = []
    for var in dataset.variables.values():
        suffix = var.name.lower().rsplit("_", 1)[-1]
        standard = getattr(var, "standard_name", "").lower()
        kind = _STANDARD_QUANTITIES.get(standard, _FM_QUANTITIES.get(suffix))
        if (
            var.name.lower().startswith(mesh.topology.lower() + "_") and var.ndim >= 2
            and suffix in (*_FM_QUANTITIES, "u0", "unorm", "q1")
        ):
            quantity = getattr(var, "standard_name", "") or getattr(var, "long_name", "")
            details = ", ".join(filter(None, (quantity, getattr(var, "units", ""))))
            related.append(f"{var.name} ({details})" if details else var.name)
        if kind not in wanted:
            continue
        binding = _velocity_binding(dataset, var, mesh)
        if binding is None:
            continue
        dimension, index_set = binding
        source, problem = _instantaneous_velocity(dataset, var, kind, dimension, index_set)
        if problem:
            rejected.append(f"{var.name}: {problem}")
            continue
        candidates.setdefault(kind, []).append(source)

    selected = _select_velocity(dataset, mesh.topology, candidates, rejected, along_link=along_link)
    if selected is not None:
        return selected, ""

    product = "longitudinal edge velocity" if along_link else f"horizontal {mesh.location} speed"
    switches = (
        "Wrimap_velocity_component_u1" if along_link
        else "Wrimap_velocity_magnitude or Wrimap_velocity_vector"
    )
    reason = f"{mesh.domain}: no suitable {product} on {mesh.topology}; check {switches}"
    if rejected:
        reason += f". Rejected: {'; '.join(rejected)}"
    if related:
        reason += f". Found: {', '.join(related)}"
    return None, reason


def _instantaneous_velocity(dataset, var, kind, dimension, index_set=None):
    time = _time_coordinate(dataset, var, dimension)
    units = getattr(var, "units", "")
    factor = _speed_factor(units)
    problem = _unsupported_quantity(var, time, dimension)
    if factor is None:
        problem = f"unsupported velocity units {units!r}"
    if problem:
        return None, problem
    return Velocity((var.name,), kind, dimension, time, (units,), (factor,), index_set), ""


def _select_velocity(dataset, location, candidates, rejected, *, along_link=False):
    def unique(kind):
        matching = candidates.get(kind, [])
        if len(matching) > 1:
            names = ", ".join(candidate.names[0] for candidate in matching)
            raise ValueError(f"{location}: ambiguous {kind} velocity ({names})")
        return next(iter(matching), None)

    scalar = unique("absolute" if along_link else "magnitude")
    if scalar is not None:
        return scalar
    pairs = []
    for x, y in (("x", "y"), ("east", "north")):
        if x not in candidates or y not in candidates:
            continue
        first, second = unique(x), unique(y)
        if (first.spatial_dimension, first.time, first.index_set) != (
            second.spatial_dimension, second.time, second.index_set,
        ):
            rejected.append(f"{first.names[0]} and {second.names[0]} have different spatial or time coordinates")
            continue
        first_grid = getattr(dataset[first.names[0]], "grid_mapping", "").strip()
        second_grid = getattr(dataset[second.names[0]], "grid_mapping", "").strip()
        if first_grid and second_grid and first_grid != second_grid:
            rejected.append(f"{first.names[0]} and {second.names[0]} have different grid mappings")
            continue
        first_geometry = getattr(dataset[first.names[0]], "geometry", "").strip()
        second_geometry = getattr(dataset[second.names[0]], "geometry", "").strip()
        if first_geometry and second_geometry and first_geometry != second_geometry:
            raise ValueError(f"{first.names[0]} and {second.names[0]} have different geometries")
        pairs.append(Velocity(
            first.names + second.names, "hypot", first.spatial_dimension, first.time,
            first.units + second.units, first.factors + second.factors, first.index_set,
        ))
    if len(pairs) > 1:
        raise ValueError(f"{location}: ambiguous horizontal velocity component pairs")
    return next(iter(pairs), None)


def _velocity_binding(dataset, var, mesh):
    explicit = getattr(var, "mesh", "")
    location = getattr(var, "location", "").lower()
    prefix = var.name.lower().startswith(mesh.topology.lower() + "_")
    index_name = getattr(var, "location_index_set", "")
    dimension = mesh.dimension
    if index_name:
        if explicit and explicit.lower() != mesh.topology.lower():
            return None
        index_set = variable(dataset, index_name)
        mesh_name = getattr(index_set, "mesh", "")
        if mesh_name.lower() != mesh.topology.lower():
            if explicit or prefix or not mesh_name:
                raise ValueError(f"{var.name}: contradictory location index set {index_name}")
            return None
        index_location = getattr(index_set, "location", "").lower()
        if index_set.ndim != 1 or not index_location or location and location != index_location:
            raise ValueError(f"{var.name}: invalid location index set {index_name}")
        location = index_location
        dimension, = index_set.dimensions
        index_name = index_set.name
    elif explicit and explicit.lower() != mesh.topology.lower():
        if prefix and mesh.dimension in var.dimensions:
            raise ValueError(f"{var.name}: mesh {explicit!r} conflicts with {mesh.topology}")
        return None
    if location and location != mesh.location:
        if dimension in var.dimensions and (prefix or explicit):
            raise ValueError(f"{var.name}: location {location!r} conflicts with {mesh.location} dimension")
        return None
    if dimension in var.dimensions:
        return dimension, index_name or None
    if (explicit or prefix or index_name) and (location == mesh.location or not location):
        raise ValueError(f"{var.name}: missing {mesh.location} dimension {dimension!r}")
    return None


def _time_coordinate(dataset, var, spatial_dimension):
    dimensions = set(var.dimensions) - {spatial_dimension}
    mentioned = getattr(var, "coordinates", "").split()
    for names in (mentioned, dimensions, dataset.variables):
        matching = [
            dataset[name] for name in names if name in dataset.variables
            and dataset[name].ndim == 1 and dataset[name].dimensions[0] in dimensions
            and (
                name.lower() == "time"
                or getattr(dataset[name], "axis", "").upper() == "T"
                or getattr(dataset[name], "standard_name", "").lower() == "time"
                or " since " in getattr(dataset[name], "units", "").lower()
            )
        ]
        if len(matching) > 1:
            raise ValueError(f"{var.name}: ambiguous time coordinates")
        if matching:
            return matching[0].name
    return ""


def _unsupported_quantity(var, time, spatial_dimension):
    if not isinstance(var.dtype, np.dtype) or var.dtype.kind not in "iuf":
        return "velocity data must be numeric"
    if var.ndim != 2 or var.dimensions.count(spatial_dimension) != 1:
        return f"unsupported dimensions {var.dimensions}"
    methods = getattr(var, "cell_methods", "")
    time_dimension, = set(var.dimensions) - {spatial_dimension}
    for axis, method in re.findall(r"(\w+)\s*:\s*(\w+)", methods.lower()):
        if axis in {"time", time.lower(), time_dimension.lower()} and method != "point":
            return "time-aggregated velocity"
        if axis in {"depth", "height", "z"} and method != "mean":
            return f"unsupported vertical cell method {method!r}"
    if getattr(var, "climatology", ""):
        return "climatological velocity"
    return ""


def _speed_factor(units):
    normalized = re.sub(r"[\s*^]", "", units.lower()).replace("−", "-")
    for length, factor in (("m", 1.0), ("cm", 0.01), ("mm", 0.001), ("km", 1000.0)):
        if normalized in (f"{length}/s", f"{length}s-1"):
            return factor
    if normalized in ("km/h", "kmh-1", "km/hr", "kmhr-1"):
        return 1000.0 / 3600.0
    return None


def _length_factor(units):
    normalized = re.sub(r"[\s*^]", "", units.lower()).replace("−", "-")
    return {"m": 1.0, "cm": 0.01, "mm": 0.001, "km": 1000.0}.get(normalized)


def read_time(dataset, source):
    """Validate the original CF time axis and format peak times for export."""
    if not source.time:
        raise ValueError(f"{', '.join(source.names)}: missing CF time coordinate")
    return read_time_axis(dataset[source.time])


def read_time_axis(time):
    """Validate a CF time coordinate and retain its original offsets."""
    values = time[:]
    if (
        not len(values) or np.ma.getmaskarray(values).any()
        or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
        or not np.all(values[1:] > values[:-1])
    ):
        raise ValueError(f"{time.name}: expected finite, strictly increasing CF time coordinates")
    if values.dtype.kind == "u" and values[-1] > np.iinfo("int64").max:
        raise ValueError(f"{time.name}: time offsets exceed the supported integer range")
    units = getattr(time, "units", "")
    calendar = getattr(time, "calendar", "standard").lower()
    if getattr(time, "climatology", ""):
        raise ValueError(f"{time.name}: a climatology does not identify simulation times")
    try:
        dates = num2date(values, units=units, calendar=calendar)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{time.name}: invalid CF time units or calendar: {error}") from error
    utc = "Z" if calendar in {"standard", "gregorian", "proleptic_gregorian", "julian"} else ""
    timestamps = np.asarray([date.isoformat() + utc for date in dates], dtype=object)
    return TimeAxis(time.dimensions[0], np.asarray(values), timestamps, units, calendar)


def location_indices(index_set, count):
    """Map a declared velocity subset to unique zero-based mesh positions."""
    values = np.ma.asarray(index_set[:])
    if values.dtype.kind not in "iu" or np.ma.getmaskarray(values).any():
        raise ValueError(f"{index_set.name}: missing or noninteger location indices")
    indices = np.asarray(values, dtype="int64") - index_origin(index_set)
    if np.any((indices < 0) | (indices >= count)) or len(np.unique(indices)) != len(indices):
        raise ValueError(f"{index_set.name}: location indices must be unique and in range")
    return indices


def index_origin(var):
    origin = getattr(var, "start_index", 0)
    if origin not in (0, 1):
        raise ValueError(f"{var.name}: expected a zero- or one-based start_index")
    return int(origin)
