from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
from pyproj import CRS
from pyproj.exceptions import CRSError
from shapely.geometry import LineString, Point
from shapely.ops import substring


class MissingSourceCRS(ValueError):
    pass


@dataclass(frozen=True)
class Branch:
    branch_id: str
    start_node_id: str
    end_node_id: str
    length: float
    length_units: str
    long_name: str | None
    geometry: LineString

    def checked_offset(self, offset, offset_units):
        """Validate an offset and return it in the branch's length units."""
        if offset_units != self.length_units:
            offset *= _metres_per_unit(offset_units) / _metres_per_unit(
                self.length_units
            )
        if not isfinite(offset) or offset < 0:
            raise ValueError(f"invalid offset {offset} on branch {self.branch_id!r}")
        if offset > self.length and not isclose(
            offset, self.length, rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(
                f"offset {offset} exceeds length {self.length} on branch "
                f"{self.branch_id!r}"
            )
        return offset

    def position(self, offset, offset_units, crs):
        """Locate an offset as a fraction of the branch's model length."""
        offset = self.checked_offset(offset, offset_units)
        if offset == 0:
            return Point(self.geometry.coords[0])
        if offset >= self.length:
            return Point(self.geometry.coords[-1])

        fraction = offset / self.length
        if not crs.is_geographic:
            return self.geometry.interpolate(fraction, normalized=True)

        # Use the ellipsoid for distance along a geographic branch.
        geod = crs.get_geod()
        xy = np.asarray(self.geometry.coords)
        degrees = _degrees_per_unit(crs)
        xy *= degrees
        azimuth, _, lengths = geod.inv(
            xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1]
        )
        cumulative = np.cumsum(lengths)
        if not isfinite(cumulative[-1]) or cumulative[-1] == 0:
            raise ValueError(f"invalid geographic geometry for branch {self.branch_id!r}")
        distance = fraction * cumulative[-1]
        segment = int(np.searchsorted(cumulative, distance))
        segment_start = cumulative[segment - 1] if segment else 0
        x, y, _ = geod.fwd(
            *xy[segment], azimuth[segment], distance - segment_start
        )
        return Point(np.array([x, y]) / degrees)

    def structure_segment(self, chainage):
        """Return a short segment centered on a structure chainage in metres."""
        center = self.checked_offset(chainage, "m")
        half_length = 5 / _metres_per_unit(self.length_units)
        start = max(0, center - half_length) / self.length
        end = min(self.length, center + half_length) / self.length
        return substring(self.geometry, start, end, normalized=True)


def _read_branches(dataset):
    mesh = _mesh_topology(dataset)
    topologies = [
        variable for variable in dataset.variables.values()
        if getattr(variable, "cf_role", None) == "mesh_topology"
        and getattr(variable, "topology_dimension", None) == 1
        and hasattr(variable, "edge_geometry")
    ]
    network_name = getattr(mesh, "coordinate_space", None)
    net = dataset.variables.get(network_name) if network_name else None
    if net is None:
        net = next(iter(topologies), None)
    if net is None:
        net = _variable(dataset, None, "network1d", "network", required=False)
    prefixes = (net.name,) if net is not None else ("network1d", "network")
    geom = _variable(
        dataset, getattr(net, "edge_geometry", None),
        *(prefix + "_geometry" for prefix in prefixes), required=False,
    )
    x, y = _xy_variables(dataset, geom, prefixes, "geom")
    if x is None or y is None:
        raise ValueError("missing 1D branch geometry coordinates")

    ids = _ids(_network_variable(dataset, net, prefixes, "branch_id",
                                 "branch_id", "branch_ids"))
    node_ids = _ids(_network_variable(dataset, net, prefixes, "node_id",
                                      "node_id", "node_ids"))
    if "" in node_ids or len(set(node_ids)) != len(node_ids):
        raise ValueError("1D network node IDs must be nonempty and unique")
    edge = _network_variable(dataset, net, prefixes, "edge_node_connectivity",
                             "edge_nodes")
    edges = _indices(edge, len(node_ids))
    edge_dimension = getattr(net, "edge_dimension", None)
    if edge_dimension and edge.dimensions[-1] == edge_dimension:
        edges = edges.T
    lengths = _network_variable(dataset, net, prefixes, "edge_length",
                                "edge_length", "branch_length", "branch_lengths")
    counts = _network_variable(dataset, geom, prefixes, "node_count",
                               "geom_node_count", "part_node_count")
    names = _long_names(dataset, net, prefixes, "branch", len(ids))
    xy = np.column_stack((_numbers(x), _numbers(y)))
    units = getattr(lengths, "units", "m")

    branches = {}
    cursor = 0
    for branch_id, endpoints, length, count, name in zip(
        ids, edges, _numbers(lengths), _integers(counts), names, strict=True
    ):
        vertices = xy[cursor:cursor + count]
        cursor += count
        if len(endpoints) != 2 or len(vertices) != count or count < 2:
            raise ValueError(f"invalid connectivity or geometry for branch {branch_id!r}")
        if not np.isfinite(vertices).all() or not isfinite(length) or length <= 0:
            raise ValueError(f"invalid coordinates or length for branch {branch_id!r}")
        line = LineString(vertices)
        if line.length == 0:
            raise ValueError(f"zero-length geometry for branch {branch_id!r}")
        if not branch_id:
            raise ValueError("missing branch ID")
        if branch_id in branches:
            raise ValueError(f"duplicate branch ID {branch_id!r}")
        branches[branch_id] = Branch(
            branch_id, node_ids[endpoints[0]], node_ids[endpoints[1]], float(length),
            units, name, line,
        )
    if cursor != len(xy):
        raise ValueError("branch coordinate count does not match the branch geometries")
    net_xy = _xy_variables(dataset, net, prefixes, "node")
    return branches, [net, geom, *net_xy, x, y]


def _read_nodes(dataset, mesh, xy, branches, crs):
    prefixes = (mesh.name,) if mesh is not None else ("mesh1d",)
    ids = _ids(_network_variable(dataset, mesh, prefixes, "node_id", "node_id", "node_ids"))
    names = _long_names(dataset, mesh, prefixes, "node", len(ids))
    branch_refs, offsets = _mesh_branch_coordinates(dataset, mesh, prefixes, xy)
    branch_ids = list(branches)
    units = getattr(offsets, "units", "m")
    if all(variable is not None for variable in xy):
        x, y = map(_numbers, xy)
    else:
        x = y = np.full(len(ids), np.nan)

    nodes = []
    seen = set()
    for node_id, branch_index, offset, name, x_coord, y_coord in zip(
        ids, _indices(branch_refs, len(branches)), _numbers(offsets), names, x, y,
        strict=True,
    ):
        if not node_id:
            raise ValueError("missing computational node ID")
        if node_id in seen:
            raise ValueError(f"duplicate computational node ID {node_id!r}")
        seen.add(node_id)
        branch_id = branch_ids[branch_index]
        branch = branches[branch_id]
        try:
            if isfinite(x_coord) and isfinite(y_coord):
                branch.checked_offset(offset, units)
                point = Point(x_coord, y_coord)
            else:
                point = branch.position(offset, units, crs)
        except ValueError as error:
            raise ValueError(f"Computational node {node_id!r}: {error}") from error
        nodes.append({
            "node_id": node_id, "branch_id": branch_id, "offset": float(offset),
            "offset_units": units, "long_name": name, "geometry": point,
        })
    return nodes


def _mesh_topology(dataset):
    return next(
        (
            variable for variable in dataset.variables.values()
            if getattr(variable, "cf_role", None) == "mesh_topology"
            and getattr(variable, "topology_dimension", None) == 1
            and hasattr(variable, "coordinate_space")
        ),
        dataset.variables.get("mesh1d"),
    )


def _mesh_xy(dataset, mesh):
    prefixes = (mesh.name,) if mesh is not None else ("mesh1d",)
    return _xy_variables(dataset, mesh, prefixes, "node", allow_ordinal=False)


def _mesh_branch_coordinates(dataset, mesh, prefixes, xy):
    axes = {variable.name for variable in xy if variable is not None}
    declared = [
        dataset.variables[name]
        for name in getattr(mesh, "node_coordinates", "").split()
        if name in dataset.variables and name not in axes
    ]
    if len(declared) >= 2:
        return declared[:2]
    return (
        _network_variable(dataset, mesh, prefixes, "node_branch",
                          "node_branch", "nodes_branch_id", "node_branch_id"),
        _network_variable(dataset, mesh, prefixes, "node_offset",
                          "node_offset", "nodes_branch_offset", "node_branch_offset"),
    )


def _xy_variables(dataset, topology, prefixes, suffix, *, allow_ordinal=True):
    declared = [
        dataset.variables[name]
        for name in getattr(topology, "node_coordinates", "").split()
        if name in dataset.variables
    ]
    axes = {}
    for variable in declared:
        standard_name = getattr(variable, "standard_name", "")
        for axis, names in (
            ("x", {"projection_x_coordinate", "longitude", "grid_longitude"}),
            ("y", {"projection_y_coordinate", "latitude", "grid_latitude"}),
        ):
            if (getattr(variable, "axis", "").lower() == axis
                or standard_name in names or variable.name.endswith("_" + axis)):
                axes[axis] = variable
    if allow_ordinal and not axes and len(declared) >= 2:
        axes.update(zip("xy", declared[:2]))
    if not allow_ordinal and not axes and len(declared) == 4:
        axes.update(zip("xy", declared[2:]))
    return tuple(
        axes[axis] if axis in axes else _variable(
            dataset, None,
            *(f"{prefix}_{suffix}_{axis}" for prefix in prefixes), required=False,
        )
        for axis in "xy"
    )


def _network_variable(dataset, topology, prefixes, attribute, *suffixes, required=True):
    return _variable(
        dataset, getattr(topology, attribute, None),
        *(f"{prefix}_{suffix}" for prefix in prefixes for suffix in suffixes),
        required=required,
    )


def _variable(dataset, declared, *fallbacks, required=True):
    names = (declared,) if declared else fallbacks
    for name in names:
        if name in dataset.variables:
            return dataset.variables[name]
    if required:
        raise ValueError(f"missing NetCDF variable ({', '.join(names)})")
    return None


def _long_names(dataset, topology, prefixes, feature, count):
    variable = _network_variable(
        dataset, topology, prefixes, f"{feature}_long_name",
        f"{feature}_long_name", f"{feature}_long_names", required=False,
    )
    return _ids(variable) if variable is not None else [None] * count


def _ids(variable):
    array = variable[:]
    if np.ma.isMaskedArray(array):
        array = array.filled(b"" if array.dtype.kind == "S" else "")
    if array.ndim == 2 and array.dtype.kind == "S":
        array = [b"".join(row) for row in array]
    return [
        (value.decode("utf-8") if isinstance(value, bytes) else str(value))
        .rstrip("\x00 ")
        for value in array
    ]


def _numbers(variable):
    return np.ma.asarray(variable[:], dtype=float).filled(np.nan)


def _integers(variable):
    values = _numbers(variable)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{variable.name} contains missing or noninteger values")
    return values.astype(np.int64)


def _indices(variable, count):
    indices = _integers(variable) - int(getattr(variable, "start_index", 0))
    if np.any((indices < 0) | (indices >= count)):
        raise ValueError(f"{variable.name} contains out-of-range references")
    return indices


def _read_crs(dataset, spatial_variables, requested, *, required=True):
    source_crs = []
    for variable in spatial_variables:
        if variable is None:
            continue
        source_crs.extend(_metadata_crs(variable.__dict__))
        # CF allows both a single grid_mapping name and mappings with axis lists.
        mapping = getattr(variable, "grid_mapping", "").split()
        mappings = [word[:-1] for word in mapping if word.endswith(":")] or mapping
        for name in mappings:
            if name in dataset.variables:
                source_crs.extend(_metadata_crs(dataset.variables[name].__dict__))

    source_crs.extend(_metadata_crs(dataset.__dict__))
    if not source_crs:
        for name in ("projected_coordinate_system", "geographic_coordinate_system"):
            if name in dataset.variables:
                source_crs.extend(_metadata_crs(dataset.variables[name].__dict__))

    explicit = CRS.from_user_input(requested) if requested is not None else None
    if not source_crs:
        if explicit is None and required:
            raise MissingSourceCRS("source CRS is unknown; supply crs= or --crs")
        return explicit
    original = source_crs[0]
    if any(not original.equals(other, ignore_axis_order=True) for other in source_crs[1:]):
        raise ValueError("source CRS declarations conflict")
    if explicit is not None and not original.equals(explicit, ignore_axis_order=True):
        raise ValueError(f"requested CRS {explicit.to_string()} conflicts with source "
                         f"CRS {original.to_string()}")
    return original


def _metadata_crs(metadata):
    attributes = {key.lower(): value for key, value in metadata.items()}
    candidates = []
    for key in ("crs_wkt", "spatial_ref", "epsg_code", "epsg"):
        value = attributes.get(key)
        if isinstance(value, np.integer):
            value = int(value)
        if value is not None:
            try:
                candidates.append(CRS.from_user_input(value))
            except CRSError:
                continue
    mapping = metadata.get("grid_mapping_name", "")
    has_datum = any(
        metadata.get(key) for key in ("horizontal_datum_name", "geographic_crs_name")
    )
    has_ellipsoid = "semi_major_axis" in metadata and any(
        key in metadata for key in ("inverse_flattening", "semi_minor_axis")
    )
    if not candidates and mapping and not mapping.lower().startswith("unknown") and (
        has_datum or has_ellipsoid or "earth_radius" in metadata
    ):
        try:
            candidates.append(CRS.from_cf(metadata))
        except CRSError:
            pass
    return candidates


def _degrees_per_unit(crs):
    horizontal_axes = sorted(
        crs.axis_info[:2], key=lambda axis: axis.direction in ("north", "south")
    )
    return np.rad2deg([axis.unit_conversion_factor for axis in horizontal_axes])


def _metres_per_unit(units):
    conversions = {
        "m": 1.0, "metre": 1.0, "meter": 1.0,
        "km": 1000.0, "kilometre": 1000.0, "kilometer": 1000.0,
        "cm": 0.01, "centimetre": 0.01, "centimeter": 0.01,
        "mm": 0.001, "millimetre": 0.001, "millimeter": 0.001,
        "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
        "us-ft": 1200 / 3937,
    }
    key = units.strip().lower()
    if key not in conversions:
        key = key.removesuffix("s")
    if key not in conversions:
        raise ValueError(f"unsupported length unit {units!r}")
    return conversions[key]
