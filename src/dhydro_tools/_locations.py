from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
import pandas as pd
import shapely
from netCDF4 import Dataset

from ._history import _STRUCTURE_TYPES, _feature_geometries, _structure_identifiers, station_geometries
from ._map import computational_topologies, mesh_description, mesh_variable
from ._mesh_geometry import (
    _axes,
    _check_endpoints,
    _connectivity,
    _coordinate_bounds,
    _identifier,
    _polygons,
    _read_xy,
    _rows,
)
from ._model import model_files
from ._network import _ids, _indices, _mesh_branch_coordinates, _mesh_xy, _metres_per_unit, _numbers


def _node_branch_positions(dataset, topology, mesh):
    network = dataset.variables.get(getattr(topology, "coordinate_space", "network1d"))
    branch_ids = mesh_variable(dataset, network, "branch_id", "branch_id", "branch_ids") if network is not None else None
    if branch_ids is None:
        raise ValueError(f"{topology.name}: missing network branch IDs for node matching")
    ids = np.asarray(_ids(branch_ids))
    refs, offsets = _mesh_branch_coordinates(dataset, topology, (topology.name,), _mesh_xy(dataset, topology))
    if refs.dimensions != (mesh.dimension,) or offsets.dimensions != (mesh.dimension,):
        raise ValueError(f"{topology.name}: branch positions must use the node dimension")
    return ids[_indices(refs, len(ids))], _numbers(offsets) * _metres_per_unit(getattr(offsets, "units", "m"))


def _match_model_node(dataset, mdu, node_id):
    network_path, *_ = model_files(mdu)
    positions = []
    with Dataset(network_path, mode="r") as network:
        for topology in computational_topologies(network):
            if topology.topology_dimension != 1:
                continue
            mesh = mesh_description(network, topology, "node")
            indices = _id_matches(_mesh_ids(network, topology, "node")[:1], mesh.dimension, mesh.size, node_id)
            if indices:
                branches, offsets = _node_branch_positions(network, topology, mesh)
                positions.extend((branches[i], offsets[i]) for i in indices)
    if len(positions) != 1 or not positions[0][0] or not np.isfinite(positions[0][1]):
        raise ValueError(f"No unique model branch position for node {node_id!r}")
    branch, offset = positions[0]
    candidates = []
    for topology in computational_topologies(dataset):
        if topology.topology_dimension != 1:
            continue
        mesh = mesh_description(dataset, topology, "node")
        native, _ = _mesh_ids(dataset, topology, "node")
        branches, offsets = _node_branch_positions(dataset, topology, mesh)
        for index in np.flatnonzero((branches == branch) & np.isclose(offsets, offset, atol=1e-6, rtol=0)):
            site = _mesh_site(dataset, topology, mesh, int(index))
            candidates.append((site, _native_id(native, mesh.dimension, int(index))))
    if len(candidates) == 1 and candidates[0][1] is None:
        return replace(candidates[0][0], identifier=node_id)
    reason = "multiple MAP nodes match" if len(candidates) > 1 else "no eligible MAP node matches"
    raise ValueError(f"No MAP node for {node_id!r}: {reason} by model branch ID and offset")

MAP_LAYERS = {
    "map_maximum_velocity_1d_edges": ("1d", "edge"),
    "map_maximum_velocity_1d_nodes": ("1d", "node"),
    "map_maximum_waterlevel_1d_nodes": ("1d", "node"),
    "map_maximum_velocity_2d_faces": ("2d", "face"),
}
STATION_LAYER = "his_maximum_velocity_observation_points"
STRUCTURE_LAYER = "his_maximum_velocity_structures"
STRUCTURE_POINTS = "his_maximum_velocity_structure_points"
HIS_LAYERS = (STATION_LAYER, STRUCTURE_LAYER, STRUCTURE_POINTS)
_BATCH = 8192
_XY_CACHE_POINTS = 2_000_000
_STRUCTURE_SUFFIXES = (
    "_velocity", "_discharge", "_structure_discharge", "_s1up", "_s1dn", "_blup", "_bldn",
)


@dataclass(frozen=True)
class Selection:
    kind: str
    value: object
    layer: str | None = None
    structure_type: str | None = None
    domain: str | None = None
    native_id_only: bool = False

    @property
    def source(self):
        return "his" if self.kind in ("station", "structure") else "map"


def select_location(station, structure, node_id, edge_id, face_id, layer, source_index, xy, structure_type, domain,
                    *, native_id_only=False):
    """Validate mutually exclusive selectors before opening source files."""
    if (layer is None) != (source_index is None):
        raise ValueError("Provide both layer and source_index")
    choices = {"station": station, "structure": structure, "node": node_id,
               "edge": edge_id, "face": face_id, "xy": xy, "index": source_index}
    selected = [(kind, value) for kind, value in choices.items() if value is not None]
    if len(selected) != 1:
        raise ValueError("Select exactly one station, structure, node_id, edge_id, face_id, layer/index or XY")
    kind, value = selected[0]
    if type(native_id_only) is not bool or native_id_only and kind not in ("node", "edge", "face"):
        raise ValueError("native_id_only applies to mesh IDs")
    if kind == "index":
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError("source_index must be a nonnegative integer")
        if layer in HIS_LAYERS:
            kind = "station" if layer == STATION_LAYER else "structure"
        elif layer in MAP_LAYERS:
            domain_name, kind = MAP_LAYERS[layer]
        else:
            supported = ", ".join((*MAP_LAYERS, *HIS_LAYERS))
            raise ValueError(f"{layer!r}: unsupported time-series layer. Select a MAP or HIS layer: {supported}")
    if structure_type is not None and kind != "structure":
        raise ValueError("structure_type applies to HIS structure selections")
    if domain is not None and (edge_id is None or domain not in ("1d", "2d")):
        raise ValueError("domain must be '1d' or '2d' and applies to edge_id")
    if layer in MAP_LAYERS:
        domain = domain_name
    if kind == "xy":
        try:
            values = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("xy must contain two finite coordinates") from error
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("xy must contain two finite coordinates")
        value = tuple(map(float, values))
    return Selection(kind, value, layer, structure_type, domain, native_id_only)


@dataclass(frozen=True)
class Site:
    kind: str
    dimension: str
    index: int
    identifier: object
    mesh: object = None
    prefix: str = ""


def locate_mesh(dataset, selection, *, mdu=None):
    """Resolve the MAP element and the native elevation sites around it."""
    location = "face" if selection.kind == "xy" else selection.kind
    domain = selection.domain or {"node": "1d", "face": "2d"}.get(location)
    candidates = []
    for topology in computational_topologies(dataset):
        if domain is not None and f"{topology.topology_dimension}d" != domain:
            continue
        ids = _mesh_ids(dataset, topology, location)
        if selection.native_id_only:
            ids = ids[:1]
        if selection.kind != "xy" and selection.layer is None and not any(var is not None for var in ids):
            continue
        mesh = mesh_description(dataset, topology, location)
        if selection.kind == "xy":
            indices = _containing_faces(dataset, topology, mesh, selection.value)
        elif selection.layer is not None:
            indices = [selection.value] if selection.value < mesh.size else []
        else:
            indices = _id_matches(ids, mesh.dimension, mesh.size, selection.value)
        candidates.extend(_mesh_site(dataset, topology, mesh, index) for index in indices)

    matched_by_position = not candidates and mdu is not None and selection.kind == "node" and selection.layer is None
    if matched_by_position:
        candidates = [_match_model_node(dataset, mdu, selection.value)]
    if not candidates:
        if selection.kind == "xy":
            raise ValueError(f"No 2D face contains XY {selection.value}. For 1D use node_id or edge_id")
        raise ValueError(f"No MAP {location} for {selection.value!r}. Check the native ID or layer/source_index")
    if len(candidates) != 1:
        matches = ", ".join(f"{site.mesh.topology} source_index={site.index}" for site in candidates)
        raise ValueError(f"Ambiguous {selection.kind} {selection.value!r}. Candidates: {matches}")

    site, = candidates
    topology = dataset[site.mesh.topology]
    axes = tuple(var for var in _axes(dataset, topology, site.kind) if var.dimensions == (site.dimension,))
    metadata = _site_info(site)
    if matched_by_position:
        metadata["method"] = "model branch ID and offset"
    if len(axes) == 2:
        values = _read_xy(axes, slice(site.index, site.index + 1))[0]
        if np.isfinite(values).all():
            metadata["xy"] = tuple(map(float, values))
        metadata["xy_units"] = tuple(getattr(axis, "units", None) for axis in axes)
    if selection.kind == "xy":
        metadata.update(requested_xy=selection.value, method="2D cell containment")
    profiles = _edge_profiles(dataset, topology, site) if site.kind == "edge" else {"": site}
    if site.kind == "edge":
        metadata["profiles"] = {side: _site_info(neighbour) for side, neighbour in profiles.items()}
    return site, profiles, metadata, (topology, *axes), axes


def _mesh_ids(dataset, topology, location):
    return (
        mesh_variable(dataset, topology, f"{location}_id", f"{location}_id", f"{location}_ids"),
        mesh_variable(dataset, topology, f"{location}_global_id",
                      f"{location}_global_id", f"global_{location}_id"),
    )


def _id_matches(variables, dimension, size, wanted):
    indices = set()
    for var in variables:
        if var is None:
            continue
        for start in range(0, size, _BATCH):
            values = _identifier(var, dimension, slice(start, min(start + _BATCH, size)))
            indices.update(start + offset for offset in np.flatnonzero(
                (values.astype("string") == str(wanted)).fillna(False)
            ))
    return sorted(map(int, indices))


def _native_id(var, dimension, index):
    value = _identifier(var, dimension, slice(index, index + 1))[0]
    if pd.isna(value):
        return None
    return int(value) if isinstance(value, Integral) else str(value)


def _mesh_site(dataset, topology, mesh, index):
    ids = _mesh_ids(dataset, topology, mesh.location)
    native = next((value for var in ids if (value := _native_id(var, mesh.dimension, index)) is not None), None)
    return Site(mesh.location, mesh.dimension, int(index), native, mesh)


def _site_info(site):
    info = {"kind": site.kind, "id": site.identifier, "source_index": site.index}
    if site.mesh is not None:
        info.update(domain=site.mesh.domain, mesh=site.mesh.topology)
    return info


def _containing_faces(dataset, topology, mesh, xy):
    connectivity = mesh_variable(dataset, topology, "face_node_connectivity", "face_nodes")
    nodes = _axes(dataset, topology, "node") if connectivity is not None else ()
    bounds = None if connectivity is not None else _coordinate_bounds(dataset, _axes(dataset, topology, "face"))
    if len(nodes) != 2 and bounds is None:
        raise ValueError(f"{topology.name}: no native 2D face polygons for XY selection")
    # A bounded static cache avoids repeated scattered reads of compressed coordinates.
    cached = _read_xy(nodes) if nodes and len(nodes[0]) <= _XY_CACHE_POINTS else None
    point = shapely.Point(*xy)
    hits = []
    for start in range(0, mesh.size, _BATCH):
        section = slice(start, min(start + _BATCH, mesh.size))
        if connectivity is not None:
            indices = _connectivity(connectivity, mesh.dimension, section, len(nodes[0]))
            valid = indices >= 0
            positions = np.maximum(indices, 0)
            if cached is not None:
                corners = cached[positions]
            else:
                unique, inverse = np.unique(positions, return_inverse=True)
                xy_rows = np.empty((len(unique), 2))
                for block in np.unique(unique // _BATCH):
                    begin = block * _BATCH
                    selected = unique // _BATCH == block
                    xy_rows[selected] = _read_xy(nodes, slice(begin, begin + _BATCH))[unique[selected] - begin]
                corners = xy_rows[inverse.reshape(indices.shape)]
        else:
            x, y = [_rows(var, mesh.dimension, section) for var in bounds]
            valid = ~np.ma.getmaskarray(x)
            if x.shape != y.shape or not np.array_equal(valid, ~np.ma.getmaskarray(y)):
                raise ValueError(f"{topology.name}: inconsistent face coordinate bounds")
            corners = np.stack((np.asarray(x), np.asarray(y)), axis=-1)
        low = np.where(valid[..., None], corners, np.inf).min(axis=1)
        high = np.where(valid[..., None], corners, -np.inf).max(axis=1)
        nearby = np.flatnonzero(((low <= xy) & (xy <= high)).all(axis=1))
        for row in nearby:
            polygon, = _polygons(corners[row:row+1], valid[row:row+1], slice(start + row, start + row + 1))
            if not polygon.is_valid or polygon.area == 0:
                raise ValueError(f"{topology.name}: invalid face polygon at source index {start + row}")
            if polygon.covers(point):
                hits.append(start + row)
    return hits


def _edge_profiles(dataset, topology, site):
    location = "node" if site.mesh.domain == "1d" else "face"
    conn = mesh_variable(dataset, topology, f"edge_{location}_connectivity", f"edge_{location}s")
    if conn is None:
        if location == "node":
            raise ValueError(f"{topology.name}: missing 1D edge-node connectivity")
        return {}
    mesh = mesh_description(dataset, topology, location)
    section = slice(site.index, site.index + 1)
    ends = _connectivity(conn, site.dimension, section, mesh.size)
    if location == "node":
        _check_endpoints(conn, ends, section)
    elif ends.shape != (1, 2):
        raise ValueError(f"{conn.name}: expected two adjacent face positions")
    return {
        side: _mesh_site(dataset, topology, mesh, index)
        for side, index in zip(("start", "end"), ends[0]) if index >= 0
    }


def incident_edges(dataset, node):
    """Find explicit 1D link selectors when a node has no native flux."""
    topology = dataset[node.mesh.topology]
    conn = mesh_variable(dataset, topology, "edge_node_connectivity", "edge_nodes")
    if conn is None:
        return []
    mesh = mesh_description(dataset, topology, "edge")
    indices = []
    for start in range(0, mesh.size, _BATCH):
        extents = slice(start, min(start + _BATCH, mesh.size))
        ends = _connectivity(conn, mesh.dimension, extents, node.mesh.size)
        indices.extend(start + int(offset) for offset in np.flatnonzero((ends == node.index).any(axis=1)))
    return [_site_info(_mesh_site(dataset, topology, mesh, index)) for index in indices]


def locate_history(dataset, selection):
    """Resolve one HIS station or a type-scoped structure row."""
    names = {name.casefold(): var for name, var in dataset.variables.items()}
    if selection.kind == "station":
        ids = names.get("station_id", names.get("station_name"))
        var = [("", ids)] if ids is not None else []
    else:
        var = [(prefix, ids) for prefix, ids in _structure_identifiers(names).items()
               if any(prefix + suffix in names for suffix in _STRUCTURE_SUFFIXES)]
    matches = []
    for prefix, ids in var:
        structure_type = _STRUCTURE_TYPES.get(prefix, prefix)
        if not ids.ndim or (selection.structure_type is not None
                            and selection.structure_type.casefold() != structure_type.casefold()):
            continue
        dimension = ids.dimensions[0]
        size = len(dataset.dimensions[dimension])
        if selection.layer is not None:
            indices = [selection.value] if selection.value < size else []
        else:
            indices = _id_matches((ids,), dimension, size, selection.value)
        for index in indices:
            site = Site(selection.kind, dimension, index, _native_id(ids, dimension, index), prefix=prefix)
            geometry, spatial, axes = _history_geometry(dataset, names, site)
            if selection.layer in (STRUCTURE_LAYER, STRUCTURE_POINTS):
                points = geometry is not None and geometry.geom_type == "Point"
                if points != (selection.layer == STRUCTURE_POINTS):
                    continue
            matches.append((site, geometry, spatial, axes))
    if not matches:
        raise ValueError(f"No HIS {selection.kind} for {selection.value!r}. Check the ID or layer/source_index")
    if len(matches) > 1:
        kinds = ", ".join(_STRUCTURE_TYPES.get(site.prefix, site.prefix) for site, *_ in matches)
        raise ValueError(f"Ambiguous HIS {selection.kind} {selection.value!r}. Candidate groups: {kinds}. "
                         "For different structure groups use structure_type")
    (site, geometry, spatial, axes), = matches
    metadata = _site_info(site)
    if site.prefix:
        metadata["structure_type"] = _STRUCTURE_TYPES.get(site.prefix, site.prefix)
    if geometry is not None:
        metadata["geometry_wkt"] = geometry.wkt
        if geometry.geom_type == "Point":
            metadata["xy"] = (geometry.x, geometry.y)
        metadata["xy_units"] = tuple(getattr(axis, "units", None) for axis in axes)
    return site, metadata, spatial, axes


def _history_geometry(dataset, names, site):
    section = slice(site.index, site.index + 1)
    if site.kind == "station":
        fields = [var for var in names.values() if site.dimension in var.dimensions]
        geometry_fields = [var for var in fields if getattr(var, "geometry", "")]
        coordinate_fields = [var for var in fields if getattr(var, "coordinates", "")]
        native_xy = all(f"station_{axis}_coordinate" in names for axis in "xy")
        if not (geometry_fields or coordinate_fields or native_xy):
            return None, (), ()
        shapes, container, axes = station_geometries(
            dataset, dataset.filepath(), geometry_fields or coordinate_fields, site.dimension, section,
        )
        field = next(iter(geometry_fields or coordinate_fields), None)
    else:
        field = next((names[site.prefix + suffix] for suffix in _STRUCTURE_SUFFIXES
                      if site.prefix + suffix in names
                      and getattr(names[site.prefix + suffix], "geometry", "")), None)
        shapes, container, axes = _feature_geometries(dataset, field, site.dimension, section)
    return shapes[0], (field, container, *axes), axes
