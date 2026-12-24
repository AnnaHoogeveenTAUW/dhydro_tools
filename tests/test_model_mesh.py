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
from pyogrio import list_layers, read_dataframe
from shapely.geometry import Point
from test_export import write_mesh2d, write_network

from dhydro_tools import Model, export_fm_model
from dhydro_tools._styles import _bed_level_qml, bundled_qml


class ModelMeshTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.mdu = self.root / "model.mdu"
        self.mdu.write_text("[Geometry]\nnetFile = network.nc\n", encoding="utf-8")
        self.network = self.root / "network.nc"
        self.output = self.root / "inspection.gpkg"

    def test_pure_2d_exports_cells_and_stored_bed_elevations(self):
        write_mesh2d(self.network, declared_bed=True)
        model = Model.read(self.mdu)
        self.assertTrue(model.branches.empty)
        self.assertTrue(model.computational_nodes.empty)
        self.assertTrue(model.links_1d2d.empty)
        self.assertEqual(str(model.links_1d2d.contact_type.dtype), "Int64")
        self.assertEqual(model.mesh2d_faces.bed_level_units.tolist(), ["m"] * 3)
        model.to_geopackage(self.output)
        self.assertEqual(dict(list_layers(self.output)), {"mesh2d_faces": "Polygon", "layer_styles": None})

        faces = read_dataframe(self.output, layer="mesh2d_faces").sort_values("source_index")
        self.assertEqual(faces.crs.to_epsg(), 28992)
        self.assertEqual(faces.source_index.tolist(), [0, 1, 2])
        self.assertEqual(faces.element_id.tolist(), ["a", "b", "c"])
        self.assertEqual(faces.global_id.tolist(), [40, 20, 10])
        self.assertEqual(faces.area.tolist(), [8, 16, 3])
        self.assertEqual([len(p.exterior.coords) for p in faces.geometry], [4, 5, 4])
        np.testing.assert_equal(faces.bed_level.to_numpy(), [-1.25, 0, np.nan])

    def test_reads_crs_declared_on_the_cell_elevations(self):
        write_mesh2d(self.network)
        with Dataset(self.network, mode="r+") as data:
            data["mesh2d_node_x"].delncattr("grid_mapping")
            data["mesh2d_face_z"].grid_mapping = "mesh2d_crs"
        self.assertEqual(Model.read(self.mdu).crs.to_epsg(), 28992)

    def test_missing_cell_elevations_stay_empty_despite_nodal_values(self):
        for bed in (None, [-999, -999, -999]):
            with self.subTest(bed=bed):
                write_mesh2d(self.network, centers=False, bed=bed, epsg=None)
                try:
                    model = Model.read(self.mdu, crs="EPSG:28992")
                    self.assertTrue(model.mesh2d_faces.bed_level.isna().all())
                    self.assertEqual(str(model.mesh2d_faces.bed_level.dtype), "float64")
                    if bed is None:
                        self.assertTrue(model.mesh2d_faces.bed_level_units.isna().all())
                    else:
                        self.assertEqual(model.mesh2d_faces.bed_level_units.tolist(), ["m"] * 3)
                finally:
                    self.network.unlink()

    def test_mixed_cli_exports_links_and_embeds_default_styles(self):
        write_network(self.network, explicit_xy=True, source_crs="unknown")
        write_mesh2d(self.network, contacts=[(0, 0), (1, 1), (0, 1), (2, 2)])
        before = self.network.read_bytes()
        command = [sys.executable, "-m", "dhydro_tools", self.mdu.name, self.output.name]
        run = subprocess.run(command, cwd=self.root, check=True, capture_output=True, text=True)
        self.assertEqual(Path(run.stdout.strip()), self.output)
        self.assertEqual(self.network.read_bytes(), before)
        self.assertEqual(dict(list_layers(self.output)), {
            "branches": "LineString", "computational_nodes": "Point", "mesh2d_faces": "Polygon",
            "links_1d2d": "LineString", "layer_styles": None,
        })

        links = read_dataframe(self.output, layer="links_1d2d").sort_values("source_index")
        self.assertEqual(links.crs.to_epsg(), 28992)
        self.assertEqual(links.source_index.tolist(), [0, 1, 2, 3])
        self.assertEqual(links.link_id.tolist(), ["link-0", "link-1", "link-2", "link-3"])
        self.assertEqual(links.long_name.tolist(), [f"Contact {i}" for i in range(4)])
        self.assertEqual(links.contact_type.tolist(), [3] * 4)
        self.assertEqual(links.node_id.tolist(), ["mesh_middle", "mesh_join", "mesh_middle", "mesh_end"])
        self.assertEqual(links.face_source_index.tolist(), [0, 1, 1, 2])
        self.assertEqual(links.face_id.tolist(), ["a", "b", "b", "c"])
        self.assertEqual(list(links.geometry.iloc[0].coords), [(9, 41), (13, 41)])
        self.assertEqual(list(links.geometry.iloc[1].coords), [(60, 40), (60, 44)])
        self.assertIsNone(links.geometry.iloc[3])
        self.assert_styles()

        saved = self.output.read_bytes()
        run = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("Output already exists", run.stderr)
        self.assertEqual(self.output.read_bytes(), saved)

    def test_transposed_zero_origin_contacts_use_a_point_inside_the_cell(self):
        write_network(self.network, explicit_xy=True)
        write_mesh2d(self.network, contacts=[(0, 1), (1, 0)], start_index=0, transposed=True, centers=False)
        model = Model.read(self.mdu)
        self.network.unlink()
        links, faces = model.links_1d2d, model.mesh2d_faces
        self.assertEqual(links.node_id.tolist(), ["mesh_middle", "mesh_join"])
        self.assertEqual(links.face_source_index.tolist(), [1, 0])
        for link in links.itertuples():
            end = Point(link.geometry.coords[-1])
            self.assertTrue(faces.geometry.iloc[link.face_source_index].contains(end))

        faces.loc[0, "bed_level"] = 20
        faces.loc[0, "geometry"] = None
        links.loc[0, "node_id"] = "changed"
        model.to_geopackage(self.output)
        self.assertEqual(model.mesh2d_faces.bed_level.iloc[0], -1.25)
        self.assertIsNotNone(model.mesh2d_faces.geometry.iloc[0])
        self.assertEqual(model.links_1d2d.node_id.iloc[0], "mesh_middle")

    def test_empty_contact_table_has_no_layer(self):
        write_network(self.network)
        write_mesh2d(self.network, contacts=[])
        model = Model.read(self.mdu)
        self.assertTrue(model.links_1d2d.empty)
        model.to_geopackage(self.output)
        self.assertNotIn("links_1d2d", dict(list_layers(self.output)))

    def test_contact_roles_with_spaces_around_colons(self):
        write_network(self.network)
        write_mesh2d(self.network, contacts=[(0, 0)])
        with Dataset(self.network, "r+") as data:
            data["link1d2d"].contact = "calculation: node mesh2d : face"
        self.assertEqual(len(Model.read(self.mdu).links_1d2d), 1)

    def test_reports_invalid_contact_and_publishes_no_output(self):
        write_network(self.network)
        write_mesh2d(self.network, contacts=[(0, 0), (1, 3)])
        with self.assertRaisesRegex(ValueError, "link1d2d: invalid 2D face.*index 1.*link-1"):
            export_fm_model(self.mdu, self.output)
        self.assertFalse(self.output.exists())

        with Dataset(self.network, mode="r+") as data:
            data["link1d2d"][1, :] = [-999, 1]
        with self.assertRaisesRegex(ValueError, "link1d2d: invalid 1D node.*index 1.*link-1"):
            export_fm_model(self.mdu, self.output)
        self.assertFalse(self.output.exists())

    def test_reports_conflicting_crs_or_invalid_polygon_without_output(self):
        write_network(self.network)
        write_mesh2d(self.network, epsg=4326)
        with self.assertRaisesRegex(ValueError, "source CRS declarations conflict"):
            export_fm_model(self.mdu, self.output)
        self.assertFalse(self.output.exists())

        with Dataset(self.network, mode="r+") as data:
            data["mesh2d_crs"].epsg = 28992
            data["mesh2d_face_nodes"][0, :] = [1, -999, 2, 3]
        with self.assertRaisesRegex(ValueError, "Invalid polygon corners at source index 0"):
            export_fm_model(self.mdu, self.output)
        self.assertFalse(self.output.exists())

    def assert_styles(self):
        with closing(sqlite3.connect(self.output)) as db:
            saved = dict(db.execute("SELECT f_table_name, styleQML FROM layer_styles WHERE useAsDefault = 1"))
        cells = ET.fromstring(saved["mesh2d_faces"]).find("renderer-v2")
        rules = cells.findall("./rules/rule")
        self.assertEqual(len(rules), 11)
        self.assertEqual(rules[0].get("filter"), '"bed_level" >= -1.25 AND "bed_level" <= -1.125')
        self.assertTrue(rules[-2].get("filter").endswith('"bed_level" <= 0.0'))
        self.assertEqual(rules[-1].get("filter"), "@map_scale <= 1000")
        cell = cells.find("./symbols/symbol[@name='outline']/layer")
        self.assertEqual(cell.get("class"), "SimpleFill")
        self.assertEqual(cell.find("./Option/Option[@name='style']").get("value"), "no")
        self.assertEqual(cell.find("./Option/Option[@name='outline_width']").get("value"), "0")
        colors = []
        for rule in rules[:-1]:
            fill = cells.find(f"./symbols/symbol[@name='{rule.get('symbol')}']/layer/Option")
            self.assertEqual(fill.find("Option[@name='style']").get("value"), "solid")
            self.assertEqual(fill.find("Option[@name='outline_style']").get("value"), "no")
            colors.append(fill.find("Option[@name='color']").get("value"))
        self.assertEqual(len(set(colors)), 10)
        self.assertEqual((colors[0], colors[-1]), ("43,131,186,255", "215,25,28,255"))
        renderer = ET.fromstring(saved["links_1d2d"]).find("renderer-v2")
        link_rule, = renderer.findall("./rules/rule")
        self.assertEqual(link_rule.get("filter"), "@map_scale <= 5000")
        symbol = renderer.find(f"./symbols/symbol[@name='{link_rule.get('symbol')}']")
        self.assertEqual(symbol.get("alpha"), "0.65")
        line, first, last = symbol.findall("layer")
        self.assertEqual(line.get("class"), "SimpleLine")
        self.assertEqual(line.find("./Option/Option[@name='line_style']").get("value"), "dash")
        self.assertEqual(line.find("./Option/Option[@name='line_color']").get("value").split(",")[:4],
                         ["0", "0", "0", "255"])
        for layer, placement, angle in ((first, "FirstVertex", "180"), (last, "LastVertex", "0")):
            self.assertEqual(layer.get("class"), "MarkerLine")
            self.assertEqual(layer.find("./Option/Option[@name='placements']").get("value"), placement)
            self.assertEqual(layer.find("./Option/Option[@name='rotate']").get("value"), "1")
            marker = layer.find("./symbol/layer")
            self.assertEqual(marker.find("./Option/Option[@name='angle']").get("value"), angle)
            self.assertEqual(marker.find("./Option/Option[@name='name']").get("value"), "arrowhead")

    def test_bed_level_classes_follow_quantiles_and_handle_missing_and_tied_values(self):
        template = bundled_qml("mesh2d_faces.qml")
        for values, expected_labels in [
            ([np.nan, np.inf, -np.inf], []),
            ([3, 3, np.nan], ["3"]),
            ([0] * 100 + [5], ["0", "0 – 5"]),
            ([-2] + [4] * 100, ["-2", "-2 – 4"]),
            ([x ** 2 for x in range(11)] + [np.nan],
             [f"{i ** 2} – {(i + 1) ** 2}" for i in range(10)]),
        ]:
            with self.subTest(expected_labels=expected_labels):
                qml = ET.fromstring(_bed_level_qml(template, values))
                rules = qml.findall("./renderer-v2/rules/rule")
                self.assertEqual([rule.get("label") for rule in rules[:-1]], expected_labels)
                self.assertEqual(rules[-1].get("filter"), "@map_scale <= 1000")
