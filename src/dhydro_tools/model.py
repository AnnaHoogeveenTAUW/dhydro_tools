from collections.abc import Mapping
from pathlib import Path

from geopandas import GeoDataFrame
from pyproj import CRS

from ._frames import (
    branch_frame, empty_links_1d2d, empty_mesh2d_faces, node_frame, observation_frame, structure_frame,
)
from ._geopackage import geopackage_destination, write_geopackage
from ._model import model_files
from ._model_mesh import read_model_network
from ._observations import read_observation_points
from ._structures import read_structures, structure_result_lines


class Model:
    """Inspect an existing D-Flow FM schematization opened with Model.read."""

    def __init__(
        self, branches, nodes, structures, crs, *,
        observation_points=(), mesh2d_faces=None, links_1d2d=None, has_1d=True,
    ):
        self._branches = branches
        self._nodes = nodes
        self._crs = crs
        self._structures = structures
        self._observation_points = observation_points
        self._faces = mesh2d_faces if mesh2d_faces is not None else empty_mesh2d_faces(crs)
        self._links = links_1d2d if links_1d2d is not None else empty_links_1d2d(crs)
        self._has_1d = has_1d

    @classmethod
    def read(cls, mdu_path, *, crs=None) -> "Model":
        """Read the network, 2D cells, contacts, structures and observations from an MDU.

        Supply the source CRS if the network does not declare it.
        """
        network, structure_paths, observation_paths, directory, relative = model_files(mdu_path)
        branches, nodes, source_crs, faces, links, has_1d = read_model_network(network, crs)
        structures = read_structures(structure_paths, branches, source_crs, directory, relative)
        observations = read_observation_points(observation_paths, branches, source_crs)
        return cls(
            branches, nodes, structures, source_crs, observation_points=observations,
            mesh2d_faces=faces, links_1d2d=links, has_1d=has_1d,
        )

    @property
    def crs(self) -> CRS:
        """Return the source coordinate reference system."""
        return self._crs

    @property
    def branches(self) -> GeoDataFrame:
        """Return a working table of the branches in source order."""
        return branch_frame(self._branches, self.crs)

    @property
    def computational_nodes(self) -> GeoDataFrame:
        """Return a working table of the computational nodes in source order."""
        return node_frame(self._nodes, self.crs)

    @property
    def mesh2d_faces(self) -> GeoDataFrame:
        """Return a working table of 2D cells with their stored bed elevations and units."""
        return self._faces.copy()

    @property
    def links_1d2d(self) -> GeoDataFrame:
        """Return a working table of the links between 1D nodes and 2D cells."""
        return self._links.copy()

    @property
    def observation_points(self) -> GeoDataFrame:
        """Return a working table of the configured observation points."""
        return observation_frame(self._observation_points, self.crs)

    @property
    def structures(self) -> Mapping[str, GeoDataFrame]:
        """Look up a fresh working table by normalized structure type."""
        return _StructureTables(self._structures, self.crs)

    def _structure_result_lines(self):
        return structure_result_lines(self._structures, self._branches)

    def to_geopackage(self, output_path) -> Path:
        """Export the inspected model data to a new styled GeoPackage."""
        path = geopackage_destination(output_path)
        write_geopackage(
            path, self._branches, self._nodes, self._structures, self.crs,
            observation_points=self._observation_points, mesh2d_faces=self._faces,
            links_1d2d=self._links, has_1d=self._has_1d,
        )
        return path


class _StructureTables(Mapping[str, GeoDataFrame]):
    def __init__(self, records, crs):
        self._records = records
        self._crs = crs

    def __getitem__(self, structure_type):
        return structure_frame(self._records[structure_type], self._crs)

    def __iter__(self):
        return iter(self._records)

    def __len__(self):
        return len(self._records)

    def __contains__(self, structure_type):
        return structure_type in self._records
