import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from pyogrio import read_dataframe
from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

from dhydro_tools import Classification, Results, export_fm_results
from dhydro_tools._velocity import reduce_velocity


def _variable(dataset, name, dtype, dims=(), values=None, fill=None, **attrs):
    var = dataset.createVariable(name, dtype, dims, fill_value=fill)
    if values is not None:
        var[:] = values
    var.setncatts(attrs)
    return var


def _make_map(path, *, one_d=True, two_d=True, velocity_2d="vector"):
    with Dataset(path, "w") as data:
        data.epsg = 28992
        data.createDimension("outputs", 3)
        _variable(data, "clock", "i8", ("outputs",), [0, 1, 2],
                  standard_name="time", units="hours since 2023-11-10 09:00:00 +01:00")
        if one_d:
            _edges(data)
        if two_d:
            _faces(data, velocity_2d)


def _edges(data):
    for name, size in (("links", 3), ("knots", 4), ("pair", 2), ("branches", 1)):
        data.createDimension(name, size)
    _variable(data, "BranchNetwork", "i4", cf_role="mesh_topology",
              topology_dimension=1, branch_id="branch_names")
    _variable(data, "branch_names", str, ("branches",), np.array(["B1"], dtype=object))
    _variable(data, "ReachMesh", "i4", cf_role="mesh_topology", topology_dimension=1,
              edge_node_connectivity="ends", node_coordinates="north east",
              coordinate_space="BranchNetwork", edge_dimension="links", node_id="knot_names")
    _variable(data, "east", "f8", ("knots",), [0, 1, 2, 3], axis="X", units="m")
    _variable(data, "north", "f8", ("knots",), [0, 0, 0, 0], axis="Y", units="m")
    _variable(data, "ends", "i4", ("pair", "links"), [[1, 2, 3], [2, 3, 4]], start_index=1)
    _variable(data, "knot_names", str, ("knots",), np.array(["A", "B", "C", "D"], dtype=object))
    _variable(data, "ReachMesh_edge_branch", "i4", ("links",), [0, 0, 0], start_index=0)
    _variable(data, "ReachMesh_edge_offset", "f8", ("links",), [.5, 1.5, 2.5], units="m")
    _variable(data, "ReachMesh_edge_id", "i8", ("links",), [91, 94, 103])
    _variable(
        data, "REACHMESH_U1", "i2", ("links", "outputs"),
        [[-123, -122, -123], [300, -700, 700], [-999, 0, -999]],
        fill=-999, missing_value=-123, valid_range=np.array([-720, 720], dtype="int16"),
        scale_factor=np.float64(1), units="cm s-1", mesh="reachmesh", location="EDGE",
    )
    _variable(data, "ReachMesh_u0", "f8", ("outputs", "links"), np.full((3, 3), 99), units="m/s")
    _variable(data, "contact_u1", "f8", ("outputs", "links"),
              np.full((3, 3), 200), mesh="contacts", location="contact", units="m/s")


def _faces(data, velocity):
    for name, size in (("cells", 3), ("corners", 6), ("width", 4)):
        data.createDimension(name, size)
    _variable(data, "Floodplain", "i4", cf_role="mesh_topology", topology_dimension=2,
              face_node_connectivity="vertices", node_coordinates="x y", face_dimension="cells")
    _variable(data, "x", "f8", ("corners",), [0, 1, 1, 0, 2, 2], axis="X", units="m")
    _variable(data, "y", "f8", ("corners",), [0, 0, 1, 1, 0, 1], axis="Y", units="m")
    _variable(data, "vertices", "i4", ("cells", "width"),
              [[0, 1, 3, -99], [1, 4, 5, 2], [1, 2, 3, -99]], fill=-99)
    _variable(data, "Floodplain_u1", "f8", ("outputs", "cells"),
              np.full((3, 3), 12), mesh="Floodplain", location="edge", units="m/s")
    if velocity in ("vector", "both"):
        _variable(data, "u", "f8", ("outputs", "cells"), [[3, -99, 0], [0, 20, 0], [0, 0, 0]],
                  fill=-99, mesh="Floodplain", location="face", units="m/s",
                  standard_name="eastward_sea_water_velocity")
        _variable(data, "v", "f8", ("cells", "outputs"), [[4000, 6000, 0], [0, -99, -99], [0, 0, 0]],
                  fill=-99, mesh="Floodplain", location="face", units="mm/s",
                  standard_name="northward_sea_water_velocity")
    if velocity in ("scalar", "both"):
        _variable(data, "Floodplain_ucmag", "f8", ("outputs", "cells"),
                  [[1, 0, 10], [2, 0, 20], [3, 0, 30]],
                  mesh="Floodplain", location="face", units="m/s")


def _map_node_velocities(data, *, scalar=False):
    attrs = {"mesh": "ReachMesh", "location": "node", "units": "m/s"}
    _variable(data, "ReachMesh_ucx", "f8", ("outputs", "knots"),
              [[3, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], **attrs)
    _variable(data, "ReachMesh_ucy", "f8", ("outputs", "knots"),
              [[4, 0, 0, 0], [6, 0, 0, 0], [0, 0, 0, 0]], **attrs)
    if scalar:
        _variable(data, "ReachMesh_ucmag", "f8", ("outputs", "knots"),
                  [[1, 0, 0, 0], [4, 0, 0, 0], [2, 0, 0, 0]], **attrs)


def _make_fourier(path, *, face_maxima=True, face_waterdepth_maxima=False):
    _make_map(path, velocity_2d=None)
    with Dataset(path, "a") as data:
        # FOUR must work independently of the MAP time axis.
        data["clock"][:] = np.ma.masked_all(3, dtype="int64")
        _variable(data, "ReachMesh_node_branch", "i4", ("knots",), [1, 1, 1, 1], start_index=1)
        _variable(data, "ReachMesh_node_offset", "f8", ("knots",), [0, 1, 2, 3], units="m")
        period = {
            "reference_date_in_yyyymmdd": 20210710,
            "starttime_min_max_analysis_in_minutes_since_reference_date": 60.,
            "stoptime_min_max_analysis_in_minutes_since_reference_date": 12960.,
        }
        _variable(
            data, "ReachMesh_fourier007_max", "i2", ("knots",),
            [650, 0, -999, 2100], fill=-999, mesh="reachmesh", location="node",
            standard_name="sea_water_speed", units="cm s-1", scale_factor=2.,
            **period,
        )
        _variable(data, "ReachMesh_fourier004_max", "f8", ("links",), [200, 200, 200],
                  mesh="ReachMesh", location="edge", units="m3/s",
                  long_name="Maximum 004: discharge through flow link, maximum value")
        if face_maxima:
            _variable(data, "Floodplain_fourier009_max", "f8", ("cells",), [2.4, 10., 21.],
                      mesh="Floodplain", location="face", units="m/s",
                      long_name="Maximum 009: velocity magnitude, maximum value", **period)
        if face_waterdepth_maxima:
            _variable(data, "Floodplain_fourier010_max_depth", "f8", ("cells",), [0.03, 0.07, 1.2],
                      mesh="Floodplain", location="face", units="m",
                      long_name="Maximum 010: water level, maximum depth value",
                      standard_name="sea_floor_depth_below_sea_surface", **period)


class ResultsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "example_map.nc"

    def test_map_node_velocity_is_a_distinct_native_product(self):
        for scalar, speed in ((False, 6), (True, 4)):
            path = self.root / f"nodes_{scalar}_map.nc"
            _make_map(path, two_d=False)
            with Dataset(path, "a") as data:
                _map_node_velocities(data, scalar=scalar)
                if scalar:
                    data.renameVariable("REACHMESH_U1", "disabled")
            with patch("dhydro_tools._velocity._block_shape", return_value=(1, 2)):
                if scalar:
                    with self.assertWarnsRegex(UserWarning, "no suitable longitudinal edge velocity"):
                        peaks = Results.read(path).maximum_velocity(domain="1d")
                    with self.assertRaisesRegex(ValueError, "available layers"):
                        peaks.to_geodataframe(domain="1d")
                else:
                    peaks = Results.read(path).maximum_velocity(domain="1d")
                    self.assertEqual(peaks.to_geodataframe(domain="1d").max_velocity_m_s[1], 7)
            nodes = peaks.to_geodataframe("map_maximum_velocity_1d_nodes")
            self.assertEqual(nodes.loc[0, "max_velocity_m_s"], speed)
            self.assertEqual(nodes.loc[0, "time_index"], 1)
            self.assertEqual(nodes.element_id.tolist(), ["A", "B", "C", "D"])
            self.assertTrue(all(nodes.geom_type == "Point"))

    def test_direct_export_works_from_python_and_the_cli(self):
        _make_map(self.source)
        with Dataset(self.source, "a") as data:
            data.delncattr("epsg")

        python_path = self.root / "python.gpkg"
        cli_path = self.root / "cli.gpkg"
        self.assertEqual(
            export_fm_results(self.source, python_path, crs="EPSG:28992", domain="1d"),
            python_path,
        )
        completed = subprocess.run(
            [sys.executable, "-m", "dhydro_tools._results_cli", str(self.source), str(cli_path),
             "--crs", "EPSG:28992", "--domain", "1d"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(Path(completed.stdout.strip()), cli_path)
        for path in (python_path, cli_path):
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    db.execute("SELECT f_table_name FROM layer_styles WHERE useAsDefault = 1").fetchall(),
                    [("map_maximum_velocity_1d_edges",)],
                )
                self.assertEqual(
                    db.execute("SELECT max_velocity_m_s FROM map_maximum_velocity_1d_edges WHERE source_index = 1").fetchone(),
                    (7.0,),
                )

    def test_fourier_exports_node_and_face_maxima_and_unavailable_times(self):
        source = self.root / "example_fou.nc"
        _make_fourier(source)
        result = Results.read(source, source="fou").maximum_velocity()
        self.assertEqual(result.domains, ("1d", "2d"))
        nodes = result.to_geodataframe("1d")
        self.assertEqual(nodes.geom_type.tolist(), ["Point"] * 4)
        self.assertEqual(nodes.geometry.x.tolist(), [0., 1., 2., 3.])
        self.assertEqual(nodes.element_id.tolist(), ["A", "B", "C", "D"])
        self.assertEqual(nodes.branch_id.tolist(), ["B1"] * 4)
        self.assertEqual(nodes.class_id.tolist(), [3, 1, 0, 4])
        self.assertEqual(nodes.loc[0, "max_velocity_m_s"], 13.)
        self.assertTrue(pd.isna(nodes.loc[2, "max_velocity_m_s"]))
        self.assertTrue(nodes[["time_of_max", "time_index", "source_time_value", "valid_count"]].isna().all().all())

        with patch("dhydro_tools.results._GEOMETRY_BATCH_SIZE", 2):
            output = export_fm_results(source, self.root / "fourier.gpkg", source="fou")
        with closing(sqlite3.connect(output)) as db:
            self.assertEqual(
                db.execute("SELECT table_name, geometry_type_name FROM gpkg_geometry_columns ORDER BY table_name")
                .fetchall(),
                [("fou_maximum_velocity_1d_nodes", "POINT"), ("fou_maximum_velocity_2d_faces", "POLYGON")],
            )
            self.assertEqual(
                db.execute("SELECT max(max_velocity_m_s), count(time_of_max), count(valid_count) "
                           "FROM fou_maximum_velocity_2d_faces").fetchone(),
                (21., 0, 0),
            )
            qml, = db.execute("SELECT styleQML FROM layer_styles WHERE f_table_name = 'fou_maximum_velocity_1d_nodes' "
                              "AND useAsDefault = 1").fetchone()
            self.assertIsNotNone(ET.fromstring(qml).find(".//symbol[@type='marker']"))
            self.assertEqual(
                db.execute("SELECT source_type, source_file, location, operation, analysis_reference_date, "
                           "analysis_start_minutes, analysis_stop_minutes, time_steps "
                           "FROM result_summary ORDER BY domain").fetchall(),
                [("fou", source.name, location, "stored_maximum", 20210710, 60., 12960., None)
                 for location in ("node", "face")],
            )

    def test_fourier_cli_and_missing_domain(self):
        source = self.root / "example_fou.nc"
        _make_fourier(source, face_maxima=False)
        with self.assertWarnsRegex(UserWarning, "2d: no FOUR velocity magnitude maximum"):
            result = Results.read(source, source="fou").maximum_velocity()
        self.assertEqual(result.domains, ("1d",))
        with self.assertRaisesRegex(ValueError, "2d: no FOUR velocity magnitude maximum"):
            Results.read(source, source="fou").maximum_velocity("2d")
        output = self.root / "fourier_cli.gpkg"
        completed = subprocess.run(
            [sys.executable, "-m", "dhydro_tools._results_cli", str(source), str(output),
             "--source", "fou", "--domain", "1d"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(Path(completed.stdout.strip()), output)
        self.assertEqual(len(read_dataframe(output, layer="fou_maximum_velocity_1d_nodes")), 4)

    def test_fourier_exports_optional_face_waterdepth_maxima(self):
        source = self.root / "example_fou.nc"
        _make_fourier(source, face_maxima=False, face_waterdepth_maxima=True)
        result = Results.read(source, source="fou").maximum_velocity()
        depth = result.to_geodataframe("fou_maximum_waterdepth_2d_faces")
        self.assertEqual(depth.max_waterdepth_m.tolist(), [0.03, 0.07, 1.2])
        self.assertEqual(depth.class_id.tolist(), [1, 2, 8])
        self.assertEqual(depth.class_label.tolist(), ["0–0.05 m", "> 0.05–0.1 m", "> 1 m"])

        output = export_fm_results(source, self.root / "fourier_waterdepth.gpkg", source="fou")
        with closing(sqlite3.connect(output)) as db:
            self.assertEqual(
                db.execute("SELECT output_units FROM result_summary WHERE layer_name = 'fou_maximum_waterdepth_2d_faces'")
                .fetchone(),
                ("m",),
            )
            qml, = db.execute(
                "SELECT styleQML FROM layer_styles WHERE f_table_name = 'fou_maximum_waterdepth_2d_faces' "
                "AND useAsDefault = 1"
            ).fetchone()
            self.assertIn("84,39,143,255", qml)

    def test_fourier_refuses_ambiguous_maxima(self):
        source = self.root / "example_fou.nc"
        _make_fourier(source)
        with Dataset(source, "a") as data:
            _variable(data, "ReachMesh_fourier010_max", "f8", ("knots",), [0, 10, 20, 50],
                      mesh="ReachMesh", location="node", standard_name="sea_water_speed", units="m/s")
        with self.assertRaisesRegex(ValueError, "ambiguous FOUR velocity maxima"):
            Results.read(source, source="fou").maximum_velocity()

    def test_signed_velocity_reduces_across_tiles_and_reads_only_1d(self):
        _make_map(self.source)
        reads = []
        original = NetCDF4ArrayWrapper._getitem

        def capture(wrapper, key):
            reads.append((wrapper.variable_name, key))
            return original(wrapper, key)

        for shape in [(1, 2), (2, 1), (3, 3)]:
            with self.subTest(shape=shape):
                reads.clear()
                with (
                    patch.object(NetCDF4ArrayWrapper, "_getitem", capture),
                    patch("dhydro_tools.results.reduce_velocity",
                          side_effect=partial(reduce_velocity, block_shape=shape)),
                ):
                    result = Results.read(self.source).maximum_velocity("1d")
                self.assertEqual(result.domains, ("1d",))
                self.assertEqual(result.messages, ())
                self.assertTrue(reads)
                for name, key in reads:
                    self.assertEqual(name, "REACHMESH_U1")
                    self.assertEqual(len(key), 2)
                    for indices, length in zip(key, shape[::-1]):
                        self.assertLessEqual(len(range(3)[indices]), length)
                edges = result.to_geodataframe("1d")
                raw = np.array([[np.nan, 3, np.nan], [1.22, -7, 0], [np.nan, 7, np.nan]])
                np.testing.assert_array_equal(edges.max_velocity_m_s, np.nanmax(abs(raw), axis=0))
                self.assertEqual(edges.time_index.tolist(), [1, 1, 1])
                self.assertEqual(edges.time_of_max.tolist(), ["2023-11-10T09:00:00Z"] * 3)
                self.assertEqual(edges.valid_count.tolist(), [1, 3, 1])
                self.assertEqual(edges.class_id.tolist(), [1, 2, 1])
                self.assertEqual(edges.branch_id.tolist(), ["B1"] * 3)
                self.assertEqual(edges.element_id.tolist(), [91, 94, 103])
                self.assertEqual((edges.start_node_id[1], edges.end_node_id[1]), ("B", "C"))
                self.assertEqual(list(edges.geometry.iloc[1].coords), [(1, 0), (2, 0)])

    def test_vector_cell_peaks_and_preferred_magnitude(self):
        for quantity in ("vector", "both"):
            path = self.root / f"{quantity}_map.nc"
            _make_map(path, one_d=False, velocity_2d=quantity)
            result = Results.read(path).maximum_velocity()
            self.assertEqual(result.domains, ("2d",))
            cells = result.to_geodataframe("2d")
            self.assertEqual(cells.geometry.area.tolist(), [.5, 1, .5])
            self.assertEqual(cells.source_index.tolist(), [0, 1, 2])
            self.assertTrue(cells.element_id.isna().all())
            if quantity == "vector":
                self.assertEqual(cells.max_velocity_m_s[0], 6)
                self.assertEqual(cells.time_index[0], 1)
                self.assertTrue(pd.isna(cells.max_velocity_m_s[1]))
                self.assertTrue(pd.isna(cells.time_of_max[1]))
                self.assertEqual(cells.class_id.tolist(), [2, 0, 1])
                self.assertEqual(cells.valid_count.tolist(), [3, 0, 3])
                self.assertEqual(cells.time_index[2], 0)
            else:
                self.assertEqual(cells.max_velocity_m_s.tolist(), [3, 0, 30])
            written = result.to_geopackage(self.root / f"{quantity}.gpkg")
            self.assertEqual(len(read_dataframe(written, layer="map_maximum_velocity_2d_faces")), 3)

    def test_batched_styled_export_matches_python_and_keeps_source(self):
        _make_map(self.source)
        original = self.source.read_bytes()
        result = Results.read(self.source).maximum_velocity()
        legend = Classification(upper_bounds=[4], labels=["Up to 4", 'Over 4 & "check"'],
                                colors=["#013304", "#abcdef"])
        frame = result.to_geodataframe("2d", classification=legend)
        after_edit = result.to_geodataframe("2d", classification=legend)
        frame.loc[0, "max_velocity_m_s"] = -111
        with patch("dhydro_tools.results._GEOMETRY_BATCH_SIZE", 1):
            output = result.to_geopackage(self.root / "peaks.gpkg", classification=legend)
        stored = read_dataframe(output, layer="map_maximum_velocity_2d_faces")
        pd.testing.assert_series_equal(stored.max_velocity_m_s, after_edit.max_velocity_m_s)
        self.assertEqual(stored.class_id.tolist(), [2, 0, 1])
        self.assertEqual(stored.geometry.to_wkt().tolist(), after_edit.geometry.to_wkt().tolist())
        self.assertEqual(stored.crs.to_epsg(), 28992)
        with closing(sqlite3.connect(output)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            styles = db.execute("SELECT f_table_name, styleQML FROM layer_styles WHERE useAsDefault").fetchall()
            self.assertEqual({name for name, _ in styles}, {"map_maximum_velocity_1d_edges", "map_maximum_velocity_2d_faces"})
            for _, style in styles:
                renderer = ET.fromstring(style).find("renderer-v2")
                self.assertEqual(renderer.attrib["attr"], "class_id")
                categories = renderer.findall("categories/category")
                self.assertEqual([cat.get("label") for cat in categories], [*legend.labels, legend.nodata_label])
                self.assertEqual([cat.get("type") for cat in categories], ["long"] * 3)
            rows = db.execute("SELECT domain, mesh, time_steps, calendar FROM result_summary WHERE status = 'available'").fetchall()
            self.assertEqual(rows, [("1d", "ReachMesh", 3, "standard"), ("2d", "Floodplain", 3, "standard")])
        self.assertEqual(self.source.read_bytes(), original)

    def test_subset_and_all_missing_first_batch_keep_native_indices(self):
        _make_map(self.source, one_d=False, velocity_2d=None)
        with Dataset(self.source, "a") as data:
            data.createDimension("subset", 2)
            _variable(data, "indices", "i4", ("subset",), [3, 2], start_index=1,
                      cf_role="location_index_set", mesh="Floodplain", location="face")
            _variable(data, "speed", "f8", ("outputs", "subset"),
                      [[6, -99], [4, 8], [5, 2]], fill=-99, standard_name="sea_water_speed",
                      location_index_set="indices", units="m/s")
        result = Results.read(self.source).maximum_velocity()
        with patch("dhydro_tools.results._GEOMETRY_BATCH_SIZE", 1):
            output = result.to_geopackage(self.root / "subset.gpkg")
        with closing(sqlite3.connect(output)) as db:
            rows = db.execute("SELECT source_index, max_velocity_m_s, source_time_value, valid_count "
                              "FROM map_maximum_velocity_2d_faces ORDER BY source_index").fetchall()
        self.assertEqual(rows, [(0, None, None, 0), (1, 8, 1, 2), (2, 6, 0, 3)])

    def test_partial_availability_and_bad_units(self):
        _make_map(self.source, velocity_2d="scalar")
        with Dataset(self.source, "a") as data:
            data["Floodplain_ucmag"].units = "m3/s"
        with self.assertWarnsRegex(UserWarning, r"2d.*Floodplain_ucmag.*m3/s"):
            result = Results.read(self.source).maximum_velocity()
        self.assertEqual(result.domains, ("1d",))
        self.assertIn("m3/s", result.messages[0])
        output = result.to_geopackage(self.root / "partial.gpkg")
        summary = read_dataframe(output, layer="result_summary")
        self.assertEqual(summary.status.tolist(), ["available", "unavailable", "unavailable"])
        self.assertEqual(summary.message[2], result.messages[0])
        with self.assertRaisesRegex(ValueError, "no suitable horizontal face speed"):
            Results.read(self.source).maximum_velocity("2d")

    def test_explicit_native_edges_take_precedence_over_straight_endpoints(self):
        _make_map(self.source, two_d=False)
        with Dataset(self.source, "a") as data:
            data.createDimension("edge_vertices", 7)
            data["ReachMesh"].edge_geometry = "NativeLinks"
            _variable(data, "NativeLinks", "i4", geometry_type="line",
                      node_coordinates="link_x link_y", node_count="node_counts")
            _variable(data, "node_counts", "i4", ("links",), [2, 3, 2])
            _variable(data, "link_x", "f8", ("edge_vertices",), [0, 1, 1, 1.5, 2, 2, 3])
            _variable(data, "link_y", "f8", ("edge_vertices",), [0, 0, 0, 0.5, 0, 0, 0])
        edges = Results.read(self.source).maximum_velocity().to_geodataframe("1d")
        self.assertEqual(list(edges.geometry.iloc[1].coords), [(1, 0), (1.5, .5), (2, 0)])
        self.assertEqual((edges.start_node_id[1], edges.end_node_id[1]), ("B", "C"))

    def test_packed_unsigned_range_offset_and_implicit_fill(self):
        _make_map(self.source, two_d=False)
        with Dataset(self.source, "a") as data:
            data.renameVariable("REACHMESH_U1", "original_speed")
            # Signed storage uses its default fill (-32767). Other values
            # represent raw unsigned integers above 32768.
            _variable(data, "ReachMesh_u1", "i2", ("outputs", "links"),
                      [[-4, -32767, -4], [-2, -2, -3], [-1, -32767, -1]],
                      _Unsigned="true", valid_range=np.array([-32767, -2], dtype="int16"),
                      scale_factor=np.float64(.25), add_offset=np.float64(-16383),
                      units="km/h")
        edges = Results.read(self.source).maximum_velocity().to_geodataframe("1d")
        np.testing.assert_allclose(edges.max_velocity_m_s, [.5 / 3.6, .5 / 3.6, .25 / 3.6])
        self.assertEqual(edges.valid_count.tolist(), [2, 1, 2])
        self.assertEqual(edges.time_index.tolist(), [1, 1, 1])

    def test_dimension_conflicts_and_unmerged_partitions(self):
        _make_map(self.source)
        with Dataset(self.source, "a") as data:
            data["Floodplain"].face_dimension = "broken_dimension"
        self.assertEqual(Results.read(self.source).maximum_velocity("1d").domains, ("1d",))
        with self.assertRaisesRegex(ValueError, "missing face dimension"):
            Results.read(self.source).maximum_velocity()
        partition = self.root / "example_0000_map.nc"
        self.source.rename(partition)
        with self.assertRaisesRegex(ValueError, "partitions merged"):
            Results.read(partition)

    def test_rejects_bad_time_and_supports_model_calendar(self):
        _make_map(self.source, two_d=False)
        with Dataset(self.source, "a") as data:
            data["clock"][:] = [0, 0, 2]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            Results.read(self.source).maximum_velocity()
        with Dataset(self.source, "a") as data:
            data["clock"][:] = np.ma.masked_all(3, dtype="int64")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            Results.read(self.source).maximum_velocity()
        with Dataset(self.source, "a") as data:
            data["clock"].calendar = "360_day"
            data["clock"].units = "days since 2023-02-29"
            data["clock"][:] = [0, 1, 2]
        edges = Results.read(self.source).maximum_velocity().to_geodataframe("1d")
        self.assertEqual(edges.time_of_max[0], "2023-02-30T00:00:00")

    def test_rejects_conflicting_crs_and_corrupt_geometry(self):
        _make_map(self.source)
        peaks = Results.read(self.source, crs="EPSG:4326").maximum_velocity()
        with self.assertRaisesRegex(ValueError, "conflicts with source CRS"):
            peaks.to_geodataframe("1d")
        with Dataset(self.source, "a") as data:
            data["x"].units = "degrees_east"
        peaks = Results.read(self.source).maximum_velocity()
        with self.assertRaisesRegex(ValueError, "semantics conflict"):
            peaks.to_geodataframe("2d")
        with Dataset(self.source, "a") as data:
            data["x"].units = "m"
            data["vertices"][1, 2] = 100
        peaks = Results.read(self.source).maximum_velocity()
        output = self.root / "corrupt.gpkg"
        with self.assertRaisesRegex(ValueError, "out-of-range reference at source index 1"):
            peaks.to_geopackage(output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".dhydro-*")), [])

    def test_source_replacement_and_concurrent_destination(self):
        _make_map(self.source, two_d=False)
        result = Results.read(self.source).maximum_velocity()
        output = self.root / "velocity.gpkg"

        def publish_other(*args, **kwargs):
            output.write_bytes(b"other writer")
            return original(*args, **kwargs)

        from dhydro_tools.results import write_dataframe as original

        with (
            patch("dhydro_tools.results.write_dataframe", side_effect=publish_other),
            self.assertRaises(FileExistsError),
        ):
            result.to_geopackage(output)
        self.assertEqual(output.read_bytes(), b"other writer")
        self.assertEqual(list(self.root.glob(".dhydro-*")), [])
        replacement = self.root / "replacement.nc"
        _make_map(replacement, two_d=False)
        os.replace(replacement, self.source)
        with self.assertRaisesRegex(ValueError, "source changed"):
            result.to_geodataframe("1d")

    def test_unrounded_class_boundaries_and_custom_legend(self):
        values = [np.nan, 0, 5, np.nextafter(5., 6.), 10, np.nextafter(10., 11.),
                  20, np.nextafter(20., 21.)]
        ids, _ = Classification()._classes(values)
        self.assertEqual(ids.tolist(), [0, 1, 1, 2, 2, 3, 3, 4])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            Classification(upper_bounds=(4, 4))
        with self.assertRaisesRegex(ValueError, "hex RGB"):
            Classification(nodata_color="grey")
