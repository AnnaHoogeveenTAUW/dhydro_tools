import re

import numpy as np
import pandas as pd
import shapely
from geopandas import GeoDataFrame
from netCDF4 import Dataset

from ._map import computational_topologies, index_origin, mesh_description, mesh_variable, variable
from ._mesh_geometry import MeshGeometry, _identifier, _read_xy
from ._network import MissingSourceCRS, _mesh_topology, _mesh_xy, _read_branches, _read_crs, _read_nodes


def read_model_network(path, crs=None):
    """Read the present mesh domains and their contacts from one open network."""
    try:
        with Dataset(path, mode="r") as dataset:
            mesh1d = _mesh_topology(dataset)
            has_1d = mesh1d is not None or any(
                name.casefold().startswith(("mesh1d_", "network1d_", "network_"))
                for name in dataset.variables
            )
            branches, spatial = _read_branches(dataset) if has_1d else ({}, [])
            node_xy = _mesh_xy(dataset, mesh1d) if has_1d else ()
            spatial = [*spatial, mesh1d, *node_xy]

            geometry, height = _face_geometry(dataset, spatial, crs)
            if not has_1d and geometry is None:
                raise ValueError("network has no 1D schematization or 2D cells")
            source_crs = (
                _read_crs(dataset, spatial, crs) if geometry is None else geometry.crs
            )
            nodes = _read_nodes(dataset, mesh1d, node_xy, branches, source_crs) if has_1d else []
            faces = _read_faces(geometry, height) if geometry is not None else None
            links = _read_links(dataset, mesh1d, nodes, geometry, faces, source_crs)
    except MissingSourceCRS as error:
        raise MissingSourceCRS(f"Network {path}: {error}") from error
    except (OSError, ValueError) as error:
        raise ValueError(f"Network {path}: {error}") from error
    return branches, nodes, source_crs, faces, links, has_1d


def _face_geometry(dataset, spatial, crs):
    topologies = [var for var in computational_topologies(dataset) if var.topology_dimension == 2]
    if len(topologies) > 1:
        names = ", ".join(var.name for var in topologies)
        raise ValueError(f"multiple 2D mesh topologies: {names}")
    topology = topologies[0] if topologies else _named_variable(dataset, "mesh2d")
    if topology is None or getattr(topology, "topology_dimension", None) != 2:
        return None, None
    mesh = mesh_description(dataset, topology, "face")
    if not mesh.size:
        return None, None
    height = _face_height(dataset, topology, mesh.dimension)
    geometry = MeshGeometry(dataset, mesh, None, crs, additional_spatial=[*spatial, height])
    return geometry, height


def _face_height(dataset, topology, dimension):
    coordinates = [
        variable(dataset, name) for name in getattr(topology, "face_coordinates", "").split()
    ]
    height_fields = [
        field for field in coordinates
        if getattr(field, "axis", "").upper() == "Z"
        or getattr(field, "standard_name", "").lower() == "altitude"
        or field.name.lower().endswith("_z")
    ]
    if len(height_fields) > 1:
        raise ValueError(f"{topology.name}: ambiguous face elevations")
    height = height_fields[0] if height_fields else mesh_variable(dataset, topology, "face_z", "face_z")
    if height is not None and (
        height.dimensions != (dimension,) or np.dtype(height.dtype).kind not in "iuf"
    ):
        raise ValueError(f"{height.name}: expected one numeric bed elevation per face")
    return height


def _read_faces(geometry, height):
    mesh = geometry.mesh
    polygons, identifiers = geometry.batch(slice(0, mesh.size))
    units = None
    if height is None:
        bed_level = np.full(mesh.size, np.nan)
    else:
        bed_level = np.ma.asarray(height[:], dtype=float).filled(np.nan)
        bed_level[~np.isfinite(bed_level)] = np.nan
        units = getattr(height, "units", None) or None

    return GeoDataFrame(
        {
            "source_index": np.arange(mesh.size, dtype="int64"),
            **identifiers,
            "bed_level": bed_level,
            "bed_level_units": pd.Series(units, index=pd.RangeIndex(mesh.size), dtype="string"),
        },
        geometry=polygons, crs=geometry.crs,
    )


def _read_links(dataset, mesh1d, nodes, face_geometry, faces, crs):
    names = {
        name
        for owner in dataset.variables.values()
        for name in getattr(owner, "mesh_contact", "").split()
    }
    if len(names) > 1:
        raise ValueError(f"multiple mesh contact arrays: {', '.join(sorted(names))}")
    contact = variable(dataset, names.pop()) if names else _named_variable(dataset, "link1d2d")
    if contact is None:
        return None
    pairs, dimension = _contact_rows(contact)
    if not len(pairs):
        return None

    face_mesh = face_geometry.mesh.topology if face_geometry is not None else "mesh2d"
    expected = [
        f"{mesh1d.name if mesh1d is not None else 'mesh1d'}:node".casefold(),
        f"{face_mesh}:face".casefold(),
    ]
    roles = re.sub(r"\s*:\s*", ":", getattr(contact, "contact", "").casefold()).split()
    if not roles and contact.name.casefold() == "link1d2d":
        roles = expected
    if sorted(roles) != sorted(expected):
        raise ValueError(
            f"{contact.name}: expected contacts between {' and '.join(expected)}, got {roles}"
        )
    section = slice(0, len(pairs))
    ids = _identifier(
        mesh_variable(dataset, contact, "contact_ids", "ids", "id", "contact_id"), dimension, section
    )
    node_indices, face_indices = _contact_indices(
        contact, pairs[:, [roles.index(role) for role in expected]], len(nodes),
        0 if faces is None else len(faces), ids,
    )
    starts = [nodes[index]["geometry"] for index in node_indices]
    ends = _face_endpoints(face_geometry, faces.geometry.array, face_indices)
    start_xy = shapely.get_coordinates(starts)
    distinct = np.any(start_xy != ends, axis=1)
    lines = np.full(len(pairs), None, dtype=object)
    lines[distinct] = shapely.linestrings(np.stack((start_xy[distinct], ends[distinct]), axis=1))
    long_name = mesh_variable(
        dataset, contact, "contact_long_names", "long_names", "long_name", "contact_long_name",
    )
    contact_type = mesh_variable(dataset, contact, "contact_type", "contact_type")
    if contact_type is not None and (
        contact_type.dimensions != (dimension,) or np.dtype(contact_type.dtype).kind not in "iu"
    ):
        raise ValueError(f"{contact_type.name}: expected one integer contact type per link")

    return GeoDataFrame(
        {
            "source_index": np.arange(len(pairs), dtype="int64"),
            "link_id": ids,
            "long_name": _identifier(long_name, dimension, section),
            "contact_type": pd.array(_identifier(contact_type, dimension, section), dtype="Int64"),
            "node_id": pd.array([nodes[index]["node_id"] for index in node_indices], dtype="string"),
            "face_source_index": face_indices,
            "face_id": faces["element_id"].array.take(face_indices),
        },
        geometry=lines, crs=crs,
    )


def _named_variable(dataset, name):
    if any(key.casefold() == name.casefold() for key in dataset.variables):
        return variable(dataset, name)
    return None


def _contact_rows(contact):
    if contact.ndim != 2 or np.dtype(contact.dtype).kind not in "iu":
        raise ValueError(f"{contact.name}: expected a two-dimensional integer contact array")
    # The named pair dimension disambiguates a transposed table with two links.
    named = [axis for axis, name in enumerate(contact.dimensions) if name.casefold() == "two"]
    pairs = named or [axis for axis in (1, 0) if contact.shape[axis] == 2]
    if not pairs or contact.shape[pairs[0]] != 2:
        raise ValueError(f"{contact.name}: expected two endpoints per contact")
    axis = pairs[0]
    return np.moveaxis(np.ma.asarray(contact[:]), axis, 1), contact.dimensions[1 - axis]


def _contact_indices(contact, pairs, node_count, face_count, ids):
    origin = index_origin(contact)
    values = np.asarray(pairs)
    invalid = np.ma.getmaskarray(pairs) | (values < origin)
    invalid[:, 0] |= values[:, 0] >= node_count + origin
    invalid[:, 1] |= values[:, 1] >= face_count + origin
    if invalid.any():
        row, column = np.argwhere(invalid)[0]
        link = f" ({ids[row]!r})" if not pd.isna(ids[row]) else ""
        endpoint = "1D node" if column == 0 else "2D face"
        raise ValueError(f"{contact.name}: invalid {endpoint} reference at source index {row}{link}")
    return (values.astype("int64") - origin).T


def _face_endpoints(geometry, polygons, indices):
    if geometry.centre_xy:
        if any(axis.dimensions != (geometry.mesh.dimension,) for axis in geometry.centre_xy):
            raise ValueError(f"{geometry.mesh.topology}: face centers must use the face dimension")
        ends = _read_xy(geometry.centre_xy)[indices]
    else:
        ends = np.full((len(indices), 2), np.nan)
    missing = ~np.isfinite(ends).all(axis=1)
    ends[missing] = shapely.get_coordinates(shapely.point_on_surface(polygons[indices[missing]]))
    return ends
