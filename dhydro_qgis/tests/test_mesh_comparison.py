import unittest
from unittest.mock import Mock, call, patch

from qgis.PyQt.QtCore import Qt
from qgis.core import QgsApplication, QgsFeature, QgsGeometry, QgsProject, QgsVectorLayer

from dhydro_qgis import project as layers
from dhydro_qgis.dialogs import CompareModelsDialog
from dhydro_qgis.plugin import DHydroPlugin


_RESULT = "fou_maximum_waterdepth_2d_faces"
_CELL = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
_REVERSED_CELL = "POLYGON ((1 1, 1 0, 0 0, 0 1, 1 1))"
_PARTIAL_CELL = "POLYGON ((0.5 0, 1.5 0, 1.5 1, 0.5 1, 0.5 0))"
_ADJACENT_CELL = "POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0))"


class MeshComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QgsApplication.instance() or QgsApplication([], False)
        cls.app.initQgis()

    def setUp(self):
        self.project = QgsProject.instance()
        self.addCleanup(self.project.clear)
        root = self.project.layerTreeRoot()
        self.plugin = DHydroPlugin.__new__(DHydroPlugin)
        self.plugin.project = self.project
        dialog = self.plugin.compare_models_dialog = Mock()
        dialog.selected_groups.return_value = root.addGroup("Old"), root.addGroup("New")
        dialog.selected_layers.return_value = [_RESULT]
        self.plugin.message = Mock()

    def _face_layer(self, rows, crs="EPSG:28992", value_field="max_waterdepth_m"):
        layer = QgsVectorLayer(f"Polygon?crs={crs}&field=source_index:integer&field={value_field}:double",
                               _RESULT, "memory")
        features = []
        for key, value, wkt in rows:
            feature = QgsFeature(layer.fields())
            feature.setAttributes([key, value])
            feature.setGeometry(QgsGeometry.fromWkt(wkt))
            features.append(feature)
        self.assertTrue(layer.dataProvider().addFeatures(features)[0])
        return layer

    def _compare(self, left, right):
        self.plugin._comparison_layer = Mock(side_effect=[left, right])
        self.plugin._compare_models()
        return self.project.layerTreeRoot().findGroup("comparison_Old_New").findLayers()

    def test_partial_match_pairs_renumbered_faces_and_warns(self):
        left = self._face_layer([(0, 10, _CELL), (1, 100, _ADJACENT_CELL)])
        right = self._face_layer([(0, 99, _PARTIAL_CELL), (2, 4, _REVERSED_CELL)])
        node, = self._compare(left, right)
        feature, = node.layer().getFeatures()
        self.assertEqual((feature["source_index"], feature["difference"]), (0, 6))
        self.assertTrue(feature.geometry().equals(QgsGeometry.fromWkt(_CELL)))
        self.assertEqual((left.featureCount(), right.featureCount()), (2, 2))
        self.plugin.message.assert_any_call(
            f"{_RESULT}: comparison cropped to matching cells (1 shared). Cells excluded: Old (1), New (1).",
            warning=True,
        )

    def test_complete_match_does_not_warn(self):
        left = self._face_layer([(0, 10, _CELL)])
        right = self._face_layer([(0, 4, _CELL)])
        node, = self._compare(left, right)
        feature, = node.layer().getFeatures()
        self.assertEqual(feature["difference"], 6)
        self.plugin.message.assert_called_once_with("Created 1 comparison layer(s) in comparison_Old_New.")

    def test_water_level_comparison_uses_shared_node_ids_not_row_order(self):
        def node_layer(rows):
            layer = QgsVectorLayer(
                "Point?crs=EPSG:28992&field=node_id:string&field=max_water_level_m:double", "levels", "memory",
            )
            features = []
            for node_id, value in rows:
                feature = QgsFeature(layer.fields())
                feature.setAttributes([node_id, value])
                feature.setGeometry(QgsGeometry.fromWkt("POINT (0 0)"))
                features.append(feature)
            self.assertTrue(layer.dataProvider().addFeatures(features)[0])
            return layer

        self.plugin.compare_models_dialog.selected_layers.return_value = ["map_maximum_waterlevel_1d_nodes"]
        left = node_layer([("A", -1), ("B", 9)])
        right = node_layer([("C", 99), ("A", -2)])
        node, = self._compare(left, right)
        feature, = node.layer().getFeatures()
        self.assertEqual((feature["node_id"], feature["difference"]), ("A", 1))

    def test_bed_level_option_compares_loaded_model_faces_without_results(self):
        first, second = self.plugin.compare_models_dialog.selected_groups()
        left = self._face_layer([(0, -2.5, _CELL), (1, 100, _ADJACENT_CELL)], value_field="bed_level")
        right = self._face_layer([(2, -1, _REVERSED_CELL)], value_field="bed_level")
        record = {"name": "mesh2d_faces", "product": "model/fm.gpkg", "id": "model/fm.gpkg/mesh2d_faces"}
        for group, layer in [(first, left), (second, right)]:
            group.setCustomProperty(layers.EXPORT, f"{group.name()}/manifest.json")
            layer.setName("faces")
            self.project.addMapLayer(layer, False)
            node = group.addGroup("2d mesh").addLayer(layer)
            node.setCustomProperty(layers.LAYER, record["id"])

        dialog = self.plugin.compare_models_dialog = CompareModelsDialog(None)
        self.addCleanup(dialog.close)
        dialog.set_models([(first.name(), first), (second.name(), second)], first=first)
        item, = dialog.result_layers.findItems("2D mesh faces (bed levels)", Qt.MatchExactly)
        dialog.result_layers.setCurrentItem(item)
        with patch("dhydro_qgis.plugin.read_catalog", return_value={"layers": [record]}):
            self.plugin._compare_models()

        node, = self.project.layerTreeRoot().findGroup("comparison_Old_New").findLayers()
        self.assertEqual(node.name(), "2D mesh bed levels")
        feature, = node.layer().getFeatures()
        self.assertEqual((feature["source_index"], feature["difference"]), (0, -1.5))
        self.plugin.message.assert_any_call(
            "mesh2d_faces: comparison cropped to matching cells (1 shared). Cells excluded: Old (1), New (0).",
            warning=True,
        )

    def test_mesh_failures_report_reason_codes(self):
        left = self._face_layer([(0, 10, _CELL)])
        cases = [
            ("MESH_NO_SHARED_FACES", [(0, 4, _PARTIAL_CELL)], "EPSG:28992"),
            ("MESH_AMBIGUOUS_FACE", [(0, 4, _CELL), (1, 5, _REVERSED_CELL)], "EPSG:28992"),
            ("MESH_CRS_MISMATCH", [(0, 4, _CELL)], "EPSG:3857"),
            ("MESH_EMPTY_FACE", [(0, 4, "POLYGON EMPTY")], "EPSG:28992"),
            ("MESH_NO_COMPARABLE_VALUES", [(0, None, _CELL)], "EPSG:28992"),
        ]
        for code, rows, crs in cases:
            with self.subTest(code=code):
                self.plugin.message.reset_mock()
                self.assertEqual(self._compare(left, self._face_layer(rows, crs)), [])
                warning, summary = self.plugin.message.call_args_list
                self.assertIn(f"[{code}]", warning.args[0])
                self.assertTrue(warning.kwargs["warning"])
                self.assertEqual(summary, call("No comparison layers were created.", warning=True))
