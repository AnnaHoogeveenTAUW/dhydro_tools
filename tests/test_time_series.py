import contextlib
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from pyogrio import read_dataframe
from test_history_results import _add_stations, _make_history, _make_station_history
from test_results import _make_fourier, _make_map, _map_node_velocities, _variable

from dhydro_tools import Results, export_fm_plot, read_fm_timeseries
from dhydro_tools._map import mesh_description
from dhydro_tools._plot import plot_time_series
from dhydro_tools._plot_cli import main
from dhydro_tools.gis import _waterlevel_node_ids

_EDGE_LAYER = "map_maximum_velocity_1d_edges"
_STRUCTURE_LAYER = "his_maximum_velocity_structures"


def _hydraulic_map(path, *, two_d=True):
    _make_map(path, two_d=two_d)
    with Dataset(path, "a") as data:
        _map_node_velocities(data)
        data["clock"][:] = [0, 1, 4]
        data["ends"][:, 1] = [3, 2]
        _variable(data, "ReachMesh_s1", "f8", ("knots", "outputs"),
                  [[3, 3, 3], [10, 10, 10], [12, 12, 12], [15, 15, 15]],
                  mesh="ReachMesh", location="node", standard_name="sea_surface_height", units="m")
        _variable(data, "ReachMesh_s0", "f8", ("outputs", "knots"), np.full((3, 4), 20),
                  mesh="ReachMesh", location="node", standard_name="sea_surface_height", units="m")
        _variable(data, "ReachMesh_flowelem_bl", "i2", ("knots",), [-100, 800, 900, 1100], units="cm")
        _variable(data, "ReachMesh_q1", "f8", ("links", "outputs"), [[2, 1, 0], [300, -500, 0], [1, 2, 3]],
                  mesh="ReachMesh", location="edge", units="l/s")
        if two_d:
            _variable(data, "Floodplain_face_id", str, ("cells",), np.array(["01", "02", "03"], dtype=object))
            _variable(data, "Floodplain_s1", "f8", ("outputs", "cells"),
                      [[3, 3, 4], [4, 5, 6], [0, -999, 7]], fill=-999, units="m",
                      mesh="Floodplain", location="face", standard_name="sea_surface_height")
            _variable(data, "Floodplain_flowelem_bl", "f8", ("cells",), [1., 2., 3.], units="m")


def _hydraulic_history(path):
    _make_history(path)
    with Dataset(path, "a") as data:
        _add_stations(data)
        data["station_id"][0] = "OBS_001"
        _variable(data, "bedlevel", "f8", ("stations",), [-999, 2, 3], fill=-999, units="m")
        _variable(data, "waterlevel", "f8", ("time", "stations"), [[2, 2, 4], [3, 3, 4], [4, 4, 4]], units="m")
        _variable(data, "waterdepth", "f8", ("time", "stations"), [[1, 0, 1], [2, 1, 1], [3, 2, 1]], units="m")
        _variable(data, "discharge_magnitude", "f8", ("time", "stations"), [[0, 1, 0], [4, 3, 1], [0, 4, 2]],
                  units="m3 s-1")
        _variable(data, "weirgen_crest_level", "f8", ("weirs",), [1, 2, 3], units="m")
        for prefix, dimension, shape in (("weirgen", "weirs", 3), ("bridge", "bridges", 1)):
            _variable(data, f"{prefix}_s1up", "f8", ("time", dimension), np.full((3, shape), 6), units="m")
            _variable(data, f"{prefix}_s1dn", "f8", ("time", dimension), np.full((3, shape), 5), units="m")
        _variable(data, "bridge_blup", "f8", ("bridges",), [2], units="m")
        _variable(data, "bridge_bldn", "f8", ("bridges",), [3], units="m")


class TimeSeriesTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.map = self.root / "custom_map.nc"
        self.his = self.root / "custom_his.nc"
        self.mdu = self.root / "DFM.mdu"
        self.mdu.write_text("[Output]\nOutputDir = .\nMapFile = custom_map.nc\nHisFile = custom_his.nc\n",
                            encoding="utf-8")

    def test_native_face_selection_never_substitutes_a_global_id(self):
        _hydraulic_map(self.map)
        with Dataset(self.map, "a") as data:
            _variable(data, "Floodplain_face_global_id", "i4", ("cells",), [50, 60, 70])
        self.assertFalse(read_fm_timeseries(self.map, face_id=50).empty)
        with self.assertRaisesRegex(ValueError, "No MAP face"):
            read_fm_timeseries(self.map, face_id=50, native_id_only=True)
        self.assertFalse(read_fm_timeseries(self.map, face_id="01", native_id_only=True).empty)

    def test_his_station_uses_only_configured_his_and_stored_heights(self):
        _hydraulic_history(self.his)
        data = read_fm_timeseries(self.mdu, station="OBS_001")
        same = Results.read(self.his, source="his").time_series(
            layer="his_maximum_velocity_observation_points", source_index=0,
        )
        pd.testing.assert_frame_equal(data, same)
        self.assertEqual(data.index[1].isoformat(), "2021-07-10T00:30:00+00:00")
        self.assertEqual(data.attrs["location"]["xy"], (11., 21.))
        self.assertEqual(data.velocity_m_s.tolist(), [5., 6., 6.])
        self.assertTrue(data.bed_level_m.isna().all())
        self.assertEqual(data.attrs["series"]["bed_level_m"]["status"], "masked")
        fig = plot_time_series(data)
        self.assertEqual(len(fig.axes[0].lines), 1)
        self.assertFalse(fig.axes[0].collections)
        signed = read_fm_timeseries(self.mdu, station="OBS_001", signed_velocity=True)
        self.assertTrue(signed.velocity_m_s.isna().all())
        self.assertIn("oriented", " ".join(signed.attrs["messages"]))
        flow = read_fm_timeseries(self.his, station="OBS_001", right_axis="discharge")
        self.assertEqual(flow.discharge_m3_s.tolist(), [0., 4., 0.])
        self.assertEqual(flow.attrs["series"]["discharge_m3_s"]["label"], "Discharge magnitude")

    def test_two_structure_sides_and_group_local_indices(self):
        _hydraulic_history(self.his)
        with self.assertRaisesRegex(ValueError, "Candidate groups.*weir.*compound"):
            read_fm_timeseries(self.mdu, layer=_STRUCTURE_LAYER, source_index=0)
        frame = read_fm_timeseries(self.mdu, layer=_STRUCTURE_LAYER, source_index=0,
                                   structure_type="weir", signed_velocity=True)
        self.assertEqual(frame.attrs["location"]["id"], "W-runs")
        self.assertEqual(frame.iloc[1].velocity_m_s, -13)
        self.assertTrue(np.isnan(frame.iloc[0].velocity_m_s))
        self.assertEqual(frame.water_level_upstream_m.tolist(), [6] * 3)
        self.assertEqual(frame.water_level_downstream_m.tolist(), [5] * 3)
        self.assertTrue(frame.bed_level_upstream_m.isna().all())
        self.assertFalse(plot_time_series(frame).axes[0].collections)
        bridge = read_fm_timeseries(self.his, structure="B")
        self.assertEqual(len(plot_time_series(bridge).axes[0].collections), 2)
        self.assertEqual(read_fm_timeseries(self.his, structure="C").iloc[1].velocity_m_s, 3)
        self.assertEqual(read_fm_timeseries(self.his, structure="P", right_axis="discharge").iloc[0].discharge_m3_s, 1)
        with Dataset(self.his, "a") as data:
            data["cmpstru_id"][0] = "W-runs"
        with self.assertRaisesRegex(ValueError, "Ambiguous HIS structure"):
            read_fm_timeseries(self.his, structure="W-runs")

    def test_mdu_node_matches_blank_map_id_by_branch_and_offset_not_row(self):
        network = self.root / "network.nc"
        _hydraulic_map(network, two_d=False)
        _hydraulic_map(self.map, two_d=False)
        original = self.mdu.read_text(encoding="utf-8")
        self.mdu.write_text("[Geometry]\nNetFile = network.nc\n" + original, encoding="utf-8")
        for path, offsets, start_index in ((network, [0, 1, 2, 3], 1), (self.map, [0, 3, 2, 1], 0)):
            with Dataset(path, "a") as data:
                _variable(data, "ReachMesh_node_branch", "i4", ("knots",), [start_index] * 4,
                          start_index=start_index)
                _variable(data, "ReachMesh_node_offset", "f8", ("knots",), offsets, units="m")
                if path == self.map:
                    data["knot_names"][:] = np.array(["", "", "", ""], dtype=object)
        frame = read_fm_timeseries(self.mdu, node_id="B", native_id_only=True)
        self.assertEqual(frame.attrs["location"]["source_index"], 3)
        self.assertEqual(frame.attrs["location"]["id"], "B")
        self.assertEqual(frame.water_level_m.tolist(), [15, 15, 15])
        model_nodes = pd.DataFrame({"node_id": list("ABCD"), "branch_id": ["B1"] * 4,
                                    "offset": [0, 1, 2, 3], "offset_units": ["m"] * 4})
        with Dataset(self.map) as data:
            mesh = mesh_description(data, data["ReachMesh"], "node")
            self.assertEqual(_waterlevel_node_ids(data, mesh, model_nodes).tolist(), list("ADCB"))
        with Dataset(self.map, "a") as data:
            data["ReachMesh_node_offset"][2] = 1
        with self.assertRaisesRegex(ValueError, "multiple MAP nodes match"):
            read_fm_timeseries(self.mdu, node_id="B", native_id_only=True)

    def test_maximum_water_level_preserves_signed_values_and_uses_current_samples(self):
        _hydraulic_map(self.map, two_d=False)
        with Dataset(self.map, "a") as data:
            data["ReachMesh_s1"][1, :] = [-10, -4, -7]
        peaks = Results.read(self.map).maximum_velocity()
        layer = "map_maximum_waterlevel_1d_nodes"
        gpkg = peaks.to_geopackage(self.root / "levels.gpkg")
        frame = read_dataframe(gpkg, layer=layer).set_index("node_id")
        self.assertEqual(frame.index.tolist(), list("ABCD"))
        self.assertEqual(frame.max_water_level_m.tolist(), [3, -4, 12, 15])
        self.assertEqual(frame.loc["B", "time_index"], 1)

    def test_map_uses_endpoints_in_native_order_and_signed_flux(self):
        _hydraulic_map(self.map, two_d=False)
        frame = read_fm_timeseries(self.mdu, edge_id="94")
        self.assertEqual(frame.attrs["location"]["profiles"]["start"]["id"], "C")
        self.assertEqual(frame.attrs["location"]["profiles"]["end"]["id"], "B")
        self.assertEqual(frame.iloc[0].tolist(), [9., 12., 8., 10., 3.])
        self.assertEqual(frame.velocity_m_s.tolist(), [3., 7., 7.])
        self.assertEqual(frame.index[2].isoformat(), "2023-11-10T12:00:00+00:00")
        signed = read_fm_timeseries(self.map, layer=_EDGE_LAYER, source_index=1, signed_velocity=True)
        self.assertEqual(signed.velocity_m_s.tolist(), [3., -7., 7.])
        flow = read_fm_timeseries(self.map, edge_id=94, right_axis="discharge")
        self.assertEqual(flow.discharge_m3_s.tolist(), [.3, -.5, 0.])
        node = read_fm_timeseries(self.map, node_id="A")
        self.assertEqual(node.iloc[0].tolist(), [-1., 3., 5.])
        native = read_fm_timeseries(self.map, node_id="B", right_axis="discharge")
        self.assertEqual([edge["id"] for edge in native.attrs["location"]["incident_edges"]], [91, 94])
        self.assertTrue(native.discharge_m3_s.isna().all())
        with self.assertRaisesRegex(ValueError, "No 2D face contains"):
            read_fm_timeseries(self.map, xy=(0.2, 0.2))

    def test_xy_containment_and_face_specific_fields(self):
        _hydraulic_map(self.map)
        frame = read_fm_timeseries(self.mdu, xy=(0.2, 0.2))
        self.assertEqual(frame.attrs["location"]["id"], "01")
        self.assertEqual(frame.attrs["location"]["requested_xy"], (0.2, 0.2))
        self.assertEqual(frame.velocity_m_s.tolist(), [5., 6., 0.])
        self.assertEqual(len(plot_time_series(frame).axes[0].collections[0].get_paths()), 1)
        other = read_fm_timeseries(self.map, face_id="02")
        self.assertTrue(other.velocity_m_s.isna().all())
        with self.assertRaisesRegex(ValueError, "Candidates: .*source_index=0.*source_index=2"):
            read_fm_timeseries(self.map, xy=(0.5, 0.5))
        for options in ({"xy": (2.1, 1.)}, {"face_id": "1"}):
            with self.assertRaisesRegex(ValueError, "No .*face"):
                read_fm_timeseries(self.map, **options)

    def test_native_2d_edge_uses_normal_velocity_and_one_boundary_face(self):
        _hydraulic_map(self.map)
        with Dataset(self.map, "a") as data:
            data["Floodplain"].edge_dimension = "bank_edges"
            data["Floodplain"].edge_face_connectivity = "bank_faces"
            data.createDimension("bank_edges", 1)
            data.renameVariable("Floodplain_u1", "unused")
            _variable(data, "bank_faces", "i4", ("pair", "bank_edges"),
                      [[-99], [2]], start_index=1, fill=-99)
            _variable(data, "Floodplain_edge_id", "i4", ("bank_edges",), [94])
            _variable(data, "Floodplain_u1", "f8", ("outputs", "bank_edges"), [[-1.], [2.], [0.]],
                      units="m/s", mesh="Floodplain", location="edge")
        with self.assertRaisesRegex(ValueError, "Ambiguous edge"):
            read_fm_timeseries(self.map, edge_id=94)
        frame = read_fm_timeseries(self.map, edge_id=94, domain="2d", signed_velocity=True)
        self.assertEqual(frame.columns.tolist(), ["bed_level_end_m", "water_level_end_m", "velocity_m_s"])
        self.assertEqual(frame.attrs["location"]["profiles"]["end"]["id"], "02")
        self.assertEqual(frame.attrs["series"]["velocity_m_s"]["direction"], "normal to 2D edge")
        self.assertEqual(frame.velocity_m_s.tolist(), [-1., 2., 0.])

    def test_extract_only_selected_rows_from_large_netcdf_dimensions(self):
        with Dataset(self.map, "w") as data:
            for name, length in (("knots", 1_000_000), ("samples", 3)):
                data.createDimension(name, length)
            _variable(data, "time", "i4", ("samples",), [0, 7, 91], units="seconds since 2023-01-01")
            _variable(data, "River", "i4", topology_dimension=1, cf_role="mesh_topology",
                      node_dimension="knots", node_coordinates="x y")
            _variable(data, "x", "f8", ("knots",), axis="X")[42] = 3
            _variable(data, "y", "f8", ("knots",), axis="Y")[42] = 4
            _variable(data, "River_s1", "f8", ("samples", "knots"), units="m")[:, 42] = [1, 2, 3]
        import dhydro_tools._timeseries as module

        calls = []
        class DatasetProbe:
            def __init__(self, dataset):
                self.dataset = dataset
                self.variables = {key: VariableProbe(var) for key, var in dataset.variables.items()}
                self.dimensions = dataset.dimensions

            def __getattr__(self, name):
                return getattr(self.dataset, name)

            def __getitem__(self, name):
                return self.variables[name]

        class VariableProbe:
            def __init__(self, var):
                self.var = var

            @property
            def __dict__(self):
                return self.var.__dict__

            def __getattr__(self, name):
                return getattr(self.var, name)

            def __getitem__(self, index):
                calls.append((self.var.name, index))
                return self.var[index]

        @contextlib.contextmanager
        def watch(path, mode):
            with Dataset(path, mode) as ds:
                yield DatasetProbe(ds)

        with patch.object(module, "Dataset", watch), patch.object(module, "_TIME_BLOCK", 2):
            gathered = read_fm_timeseries(self.map, layer="map_maximum_velocity_1d_nodes", source_index=42)
        self.assertEqual(gathered.water_level_m.tolist(), [1., 2., 3.])
        self.assertEqual([key for name, key in calls if name == "River_s1"], [(slice(0, 2), 42), (slice(2, 3), 42)])
        self.assertEqual([key for name, key in calls if name in ("x", "y")], [slice(42, 43)] * 2)

    def test_location_subset_and_cf_calendars(self):
        _hydraulic_map(self.map)
        with Dataset(self.map, "a") as data:
            data["clock"].calendar = "360_day"
            for name in ("u", "v"):
                data.renameVariable(name, f"unused_{name}")
                data[f"unused_{name}"].delncattr("standard_name")
            data.createDimension("subset", 2)
            _variable(data, "selected", "i4", ("subset",), [3, 1], start_index=1, mesh="Floodplain", location="face")
            _variable(data, "subset_speed", "i2", ("outputs", "subset"),
                      [[10, 200], [50, 300], [0, 400]], location_index_set="selected",
                      units="cm/s", standard_name="sea_water_speed")
        data = read_fm_timeseries(self.map, face_id="01")
        self.assertEqual(data.attrs["time"]["calendar"], "360_day")
        self.assertEqual(data.index[1].calendar, "360_day")
        self.assertEqual(data.velocity_m_s.tolist(), [2., 3., 4.])
        self.assertTrue(read_fm_timeseries(self.map, face_id="02").velocity_m_s.isna().all())
        image = export_fm_plot(self.map, self.root / "calendar.svg", face_id="01")
        self.assertIn("360_day calendar", image.read_text("utf-8"))

    def test_multiple_native_clocks_and_missing_samples(self):
        _hydraulic_history(self.his)
        with Dataset(self.his, "a") as data:
            data.createDimension("stamps", 3)
            data.renameVariable("waterlevel", "old_waterlevel")
            _variable(data, "water_time", "i4", ("stamps",), [900, 1800, 2700],
                      units="seconds since 2021-07-10")
            _variable(data, "waterlevel", "f8", ("stamps", "stations"), [[3, 3, 3], [-99, 2, 5], [4, 4, 4]],
                      units="m", fill=-99, coordinates="water_time")
        frame = read_fm_timeseries(self.his, station="OBS_001")
        self.assertEqual(len(frame), 5)
        self.assertEqual(frame.attrs["series"]["water_level_m"]["sample_positions"], [1, 2, 3])
        fig = plot_time_series(frame)
        water, = fig.axes[0].lines
        np.testing.assert_equal(water.get_ydata(), [3., np.nan, 4.])
        self.assertEqual(water.get_markevery(), [0, 2])

    def test_cli_png_svg_and_partial_plot_messages(self):
        _hydraulic_history(self.his)
        _hydraulic_map(self.map)
        for filename, selectors in (
            ("station.png", ["--station", "OBS_001"]),
            ("face.svg", ["--xy", "0.2", "0.2"]),
            ("discharge.svg", ["--station", "OBS_001", "--right-axis", "discharge"]),
        ):
            out = self.root / filename
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                main([str(self.mdu), str(out), *selectors])
            self.assertEqual(Path(stdout.getvalue().strip()), out)
            if out.suffix == ".png":
                self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertGreater(out.stat().st_size, 5000)
                self.assertIn("Bed level: all stored values are missing", stderr.getvalue())
            else:
                self.assertTrue(ElementTree.parse(out).getroot().tag.endswith("svg"))
                if filename == "discharge.svg":
                    self.assertIn("Discharge magnitude", out.read_text("utf-8"))

    def test_single_sample_and_unavailable_matplotlib(self):
        _make_station_history(self.his)
        data = read_fm_timeseries(self.his, station="A")
        fig = plot_time_series(data)
        self.assertEqual(fig.axes[1].lines[0].get_markevery(), [0])
        self.assertEqual(len(fig.axes[0].get_xticks()), 1)
        with patch.dict(sys.modules, {"matplotlib": None, "matplotlib.backends.backend_agg": None}):
            with self.assertRaisesRegex(RuntimeError, r"dhydro-tools\[plot\]"):
                plot_time_series(data)
            self.assertEqual(read_fm_timeseries(self.his, station="A").iloc[0].velocity_m_s, 5)

    def test_four_missing_clock_and_publication_errors(self):
        four = self.root / "DFM_fou.nc"
        _make_fourier(four)
        out = self.root / "plot.svg"
        for source in (four, self.mdu):
            with self.assertRaisesRegex(ValueError if source == four else FileNotFoundError, "FOUR stores maxima"):
                export_fm_plot(source, out, node_id="B")
        with self.assertRaisesRegex(ValueError, "Select a MAP or HIS layer"):
            read_fm_timeseries(self.mdu, layer="fou_maximum_velocity_1d_nodes", source_index=0)
        with self.assertRaisesRegex(ValueError, "partitions merged"):
            self.map.touch()
            partition = self.root / "DFM_0000_map.nc"
            _hydraulic_map(partition)
            read_fm_timeseries(partition, node_id="A")
        _hydraulic_map(self.map)
        with Dataset(self.map, "a") as data:
            data["clock"][0] = np.ma.masked
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            export_fm_plot(self.mdu, out, node_id="A")
        self.assertFalse(out.exists())
        _hydraulic_map(self.map)
        with (
            patch("matplotlib.figure.Figure.savefig", side_effect=OSError("save failed")),
            self.assertRaisesRegex(OSError, "save failed"),
        ):
            export_fm_plot(self.mdu, out, node_id="A")
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob(".dhydro-*")))
        out.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            export_fm_plot(self.mdu, out, node_id="A")
        self.assertEqual(out.read_bytes(), b"existing")
