import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from netCDF4 import Dataset
from pyogrio import read_dataframe
from test_results import _make_fourier, _variable

from dhydro_tools import Classification, Results, export_fm_results


def _add_stations(data, *, scalar=False):
    data.createDimension("stations", 3)
    _variable(data, "station_id", str, ("stations",), np.array(["A", "B", "C"], dtype=object))
    _variable(data, "station_name", str, ("stations",), np.array(["Upstream", "Dry", "Still"], dtype=object))
    _variable(data, "station_x_coordinate", "f8", ("stations",), [11, 12, 13],
              standard_name="projection_x_coordinate", units="m")
    _variable(data, "station_y_coordinate", "f8", ("stations",), [21, 22, 23],
              standard_name="projection_y_coordinate", units="m")
    coords = "station_y_coordinate station_x_coordinate station_name"
    if scalar:
        _variable(data, "speed_at_station", "f8", ("time", "stations"), [[5, -99, 0]],
                  standard_name="sea_water_speed", units="m/s", fill=-99, coordinates=coords)
        return
    _variable(data, "x_velocity", "f8", ("time", "stations"),
              [[3, -99, 0], [0, 100, -99], [-6, -99, 0]], units="m/s", fill=-99, coordinates=coords)
    _variable(data, "y_velocity", "f8", ("stations", "time"),
              [[400, 600, 0], [10000, -99, -99], [0, 0, 0]], units="cm/s", fill=-99, coordinates=coords)


def _make_station_history(path, *, seconds=0, calendar="standard"):
    with Dataset(path, "w") as data:
        data.epsg = 28992
        data.createDimension("time", 1)
        _variable(data, "time", "i4", ("time",), [seconds],
                  units="seconds since 2021-07-10", calendar=calendar)
        _add_stations(data, scalar=True)


def _make_history(path):
    with Dataset(path, "w") as data:
        data.epsg = 28992
        sizes = {"time": 3, "weirs": 3, "vertices": 6, "bridges": 1, "compounds": 1, "pumps": 1}
        for name, size in sizes.items():
            data.createDimension(name, size)
        _variable(data, "time", "i4", ("time",), [0, 1800, 3600], units="seconds since 2021-07-10")
        for prefix, dimension, ids in (
            ("weirgen", "weirs", ["W-runs", "W-dry", "W-zero"]),
            ("bridge", "bridges", ["B"]),
            ("cmpstru", "compounds", ["C"]),
            ("pump", "pumps", ["P"]),
        ):
            _variable(data, f"{prefix}_id", str, (dimension,), np.asarray(ids, dtype=object),
                      cf_role="timeseries_id")
        _variable(data, "weirgen_velocity", "f8", ("time", "weirs"),
                  [[-999, -999, 0], [-1300, -999, 0], [1300, -999, -999]],
                  geometry="weirgen_geom", units="cm s-1")
        _variable(data, "weirgen_geom", "i4", geometry_type="line", node_count="counts",
                  node_coordinates="line_y line_x")
        _variable(data, "counts", "i4", ("weirs",), [2, 2, 2])
        _variable(data, "line_x", "f8", ("vertices",), [0, 1, 0, 1, 0, 1], axis="X")
        _variable(data, "line_y", "f8", ("vertices",), [0, 0, 1, 1, 2, 2], axis="Y")
        _variable(data, "bridge_velocity", "f8", ("bridges", "time"), [[4, 3, 5]],
                  geometry="bridge_geom", units="m/s")
        _variable(data, "bridge_geom", "i4", geometry_type="point", node_coordinates="bridge_x bridge_y")
        _variable(data, "bridge_x", "f8", ("bridges",), [20], axis="X")
        _variable(data, "bridge_y", "f8", ("bridges",), [10], axis="Y")
        _variable(data, "cmpstru_velocity", "f8", ("time", "compounds"), [[-1], [3], [0]], units="m/s")
        _variable(data, "pump_structure_discharge", "f8", ("time", "pumps"), [[1], [2], [3]], units="m3/s")


class StructureResultTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.fourier = self.root / "example_fou.nc"
        self.history = self.root / "example_his.nc"
        _make_fourier(self.fourier)

    def test_fourier_and_history_share_speed_classes_and_preserve_sources(self):
        _make_history(self.history)
        files_before = {path.name: path.read_bytes() for path in (self.fourier, self.history)}
        legend = Classification(upper_bounds=(4, 13), labels=("Low", "Check", "High"),
                                colors=("#123456", "#987654", "#DEADBE"))
        path = export_fm_results(self.fourier, self.root / "combined.gpkg", source="fou",
                                 his_path=self.history, classification=legend)
        lines = read_dataframe(path, layer="his_maximum_velocity_structures").set_index("structure_id")
        points = read_dataframe(path, layer="his_maximum_velocity_structure_points").set_index("structure_id")
        nodes = read_dataframe(path, layer="fou_maximum_velocity_1d_nodes").set_index("source_index")
        self.assertEqual(lines.loc["W-runs", "max_velocity_m_s"], 13.0)
        self.assertEqual(lines.loc["W-runs", "time_of_max"], "2021-07-10T00:30:00Z")
        self.assertEqual(lines.loc["W-runs", "valid_count"], 2)
        self.assertEqual(lines.loc["W-runs", "class_id"], nodes.loc[0, "class_id"])
        self.assertEqual(lines.loc["W-runs", "class_label"], "Check")
        self.assertTrue(np.isnan(lines.loc["W-dry", "max_velocity_m_s"]))
        self.assertEqual(lines.loc["W-dry", "class_id"], 0)
        self.assertEqual(lines.loc["W-dry", "valid_count"], 0)
        self.assertEqual(lines.loc["W-zero", "max_velocity_m_s"], 0)
        self.assertEqual(lines.loc["W-runs", "geometry"].wkt, "LINESTRING (0 0, 1 0)")
        self.assertEqual(points.loc["B", "geometry"].wkt, "POINT (20 10)")
        self.assertIsNone(lines.loc["C", "geometry"])
        self.assertEqual(lines.loc["C", "max_velocity_m_s"], 3)
        self.assertNotIn("P", lines.index)
        self.assertTrue(nodes.time_of_max.isna().all())

        with closing(sqlite3.connect(path)) as db:
            summaries = db.execute("SELECT source_type, source_file, time_steps, legend FROM result_summary WHERE status = 'available'").fetchall()
            self.assertEqual(len({row[3] for row in summaries}), 1)
            self.assertEqual(
                {(row[0], row[1], row[2]) for row in summaries},
                {("fou", self.fourier.name, None), ("his", self.history.name, 3)},
            )
            styles = db.execute("SELECT styleQML FROM layer_styles WHERE useAsDefault = 1").fetchall()
            self.assertEqual(len(styles), 4)
            for qml, in styles:
                renderer = ET.fromstring(qml).find("renderer-v2")
                self.assertEqual([cat.get("label") for cat in renderer.findall("categories/category")],
                                 ["Low", "Check", "High", "No data"])
                self.assertIn("18,52,86,255", qml)
        self.assertEqual(files_before, {path.name: path.read_bytes() for path in (self.fourier, self.history)})

    def test_his_cli_adds_structures_to_a_single_selected_mesh_domain(self):
        _make_history(self.history)
        output = self.root / "combined_cli.gpkg"
        result = subprocess.run(
            [sys.executable, "-m", "dhydro_tools._results_cli", str(self.fourier), str(output),
             "--source", "fou", "--his", str(self.history), "--domain", "1d"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(Path(result.stdout.strip()), output)
        self.assertEqual(len(read_dataframe(output, layer="his_maximum_velocity_structures")), 4)
        self.assertEqual(len(read_dataframe(output, layer="fou_maximum_velocity_1d_nodes")), 4)

    def test_structure_names_marked_as_timeseries_ids_work_for_results_and_plots(self):
        _make_history(self.history)
        with Dataset(self.history, "a") as data:
            data.renameVariable("weirgen_id", "weirgen_name")
            data.renameVariable("cmpstru_id", "cmpstru_name")
            data["cmpstru_name"].delncattr("cf_role")
            _variable(data, "bridge_name", str, ("bridges",), np.array(["Bridge display name"], dtype=object),
                      cf_role="timeseries_id")

        source = Results.read(self.history, source="his")
        peaks = source.maximum_velocity()
        layer = "his_maximum_velocity_structures"
        lines = peaks.to_geodataframe(layer).set_index("structure_id")
        self.assertEqual(set(lines.index), {"W-runs", "W-dry", "W-zero"})
        self.assertEqual(lines.loc["W-runs", "max_velocity_m_s"], 13)
        points = peaks.to_geodataframe("his_maximum_velocity_structure_points")
        self.assertEqual(points.structure_id.tolist(), ["B"])
        frame = source.time_series(layer=layer, source_index=0, structure_type="weir")
        self.assertEqual(frame.attrs["location"]["id"], "W-runs")
        self.assertEqual(frame.iloc[1].velocity_m_s, 13)

    def test_unwritten_structure_lines_export_values_but_partial_geometry_is_rejected(self):
        _make_history(self.history)
        with Dataset(self.history, "a") as data:
            for name in ("counts", "line_x", "line_y"):
                data[name][:] = np.ma.masked
        source = Results.read(self.history, source="his")
        layer = "his_maximum_velocity_structures"
        with self.assertWarnsRegex(UserWarning, "weirgen_velocity line geometry is unwritten"):
            peaks = source.maximum_velocity()
        frame = peaks.to_geodataframe(layer).set_index("structure_id")
        self.assertIsNone(frame.loc["W-runs", "geometry"])
        self.assertEqual(frame.loc["W-runs", "max_velocity_m_s"], 13)
        series = source.time_series(layer=layer, source_index=0, structure_type="weir")
        self.assertEqual(series.iloc[1].velocity_m_s, 13)

        with Dataset(self.history, "a") as data:
            data["line_x"][0] = 0
        with self.assertRaisesRegex(ValueError, "invalid node counts"):
            Results.read(self.history, source="his").maximum_velocity()

    def test_station_vectors_share_time_and_keep_original_positions(self):
        _make_history(self.history)
        with Dataset(self.history, "a") as data:
            _add_stations(data)
        layer = "his_maximum_velocity_observation_points"
        result = Results.read(self.history, source="his").maximum_velocity()
        self.assertIn(layer, result.layers)
        stations = result.to_geodataframe(layer).set_index("station_id")
        self.assertEqual(stations.geometry.to_wkt().tolist(), ["POINT (11 21)", "POINT (12 22)", "POINT (13 23)"])
        self.assertEqual(stations.station_name["A"], "Upstream")
        self.assertEqual(stations.max_velocity_m_s["A"], 6)
        self.assertEqual(stations.time_of_max["A"], "2021-07-10T00:30:00Z")
        self.assertEqual(stations.valid_count.tolist(), [3, 0, 2])
        self.assertEqual(stations.class_id.tolist(), [2, 0, 1])
        self.assertTrue(np.isnan(stations.max_velocity_m_s["B"]))
        self.assertEqual(stations.max_velocity_m_s["C"], 0)
        output = result.to_geopackage(self.root / "stations.gpkg")
        exported = read_dataframe(output, layer=layer).set_index("station_id")
        self.assertEqual(exported.time_of_max["A"], stations.time_of_max["A"])
        self.assertEqual(exported.geometry.to_wkt().tolist(), stations.geometry.to_wkt().tolist())

    def test_station_only_history_exports_from_cli(self):
        _make_station_history(self.history)
        output = self.root / "history_cli.gpkg"
        result = subprocess.run(
            [sys.executable, "-m", "dhydro_tools._results_cli", str(self.history), str(output), "--source", "his"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(Path(result.stdout.strip()), output)
        stations = read_dataframe(output, layer="his_maximum_velocity_observation_points")
        self.assertEqual(stations.class_id.tolist(), [1, 0, 1])
        self.assertEqual(stations.valid_count.tolist(), [1, 0, 1])

    def test_history_without_speed_fields_reports_the_problem(self):
        with Dataset(self.history, "w"):
            pass
        output = self.root / "missing.gpkg"
        with self.assertRaisesRegex(ValueError, "example_his.nc: no structure velocity series"):
            export_fm_results(self.fourier, output, source="fou", his_path=self.history)
        self.assertFalse(output.exists())
