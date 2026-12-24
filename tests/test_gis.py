import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path, PureWindowsPath
from unittest.mock import patch

import numpy as np
from netCDF4 import Dataset
from pyogrio import read_dataframe
from test_export import write_mesh2d, write_network
from test_time_series import _hydraulic_history, _hydraulic_map

from dhydro_tools import _gis_manifest as catalog, gis
from dhydro_tools._gis_cli import main
from dhydro_tools._gis_publish import locked, recover
from dhydro_tools._revision import build_revision


class GISExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mdu = self.root / "fm/River.mdu"
        self.mdu.parent.mkdir()
        self.mdu.write_text("[Geometry]\nnetFile=network.nc\n[Output]\nOutputDir=out\n", encoding="utf-8")
        write_network(self.mdu.with_name("network.nc"))
        self.out = self.root / "maps"
        self.his = self.mdu.parent / "out/River_his.nc"
        self.his.parent.mkdir()
        self.revision = {"version": "0.1.0", "commit": "a" * 40, "dirty": False}
        mock = patch("dhydro_tools.gis.generator", return_value=self.revision.copy())
        self.generator = mock.start()
        self.addCleanup(mock.stop)

    def test_unrun_model_and_new_result(self):
        doc = gis.export(self.mdu, self.out, results=True)
        self.assertEqual(doc["products"][0]["path"], "model/fm-river.gpkg")
        self.assertEqual(doc["schema_version"], 1)
        self.assertIn("no_results", [i["code"] for i in doc["diagnostics"]])
        self.assertEqual(gis.validate(self.out)["status"], "current")
        with self.assertRaises(FileExistsError):
            gis.export(self.mdu, self.out)
        _hydraulic_history(self.his)
        self.assertIn("added", [i["code"] for i in gis.validate(self.out)["diagnostics"]])
        doc = gis.rebuild(self.out)
        self.assertIn("his_maximum_velocity_structures", [layer["name"] for layer in doc["layers"]])
        with closing(sqlite3.connect(self.out / "results/fm-river.gpkg")) as db:
            self.assertGreater(db.execute("SELECT COUNT(*) FROM layer_styles").fetchone()[0], 0)
        self.assertEqual(gis.validate(self.out)["status"], "current")

    def test_structure_velocity_gis_keeps_his_lines_and_fills_missing_lines_from_model(self):
        self.mdu.write_text(
            "[Geometry]\nnetFile=network.nc\nstructureFile=structures.ini\n[Output]\nOutputDir=out\n",
            encoding="utf-8",
        )
        self.mdu.with_name("structures.ini").write_text(
            "[Structure]\nid=W-runs\ntype=weir\nbranchId=bend\nchainage=80\ncrestLevel=1\ncrestWidth=2\n"
            "[Structure]\nid=C\ntype=compound\nnumStructures=1\nstructureIds=W-runs\n",
            encoding="utf-8",
        )
        _hydraulic_history(self.his)
        layer = "his_maximum_velocity_structures"
        result = self.out / "results/fm-river.gpkg"
        gis.export(self.mdu, self.out, results=True)
        native = read_dataframe(result, layer=layer).set_index("structure_id")
        self.assertEqual(native.loc["W-runs", "geometry"].wkt, "LINESTRING (0 0, 1 0)")

        with Dataset(self.his, "a") as data:
            data.renameVariable("weirgen_id", "weirgen_name")
            for name in ("counts", "line_x", "line_y"):
                data[name][:] = np.ma.masked
        doc = gis.rebuild(self.out)
        fallback = read_dataframe(result, layer=layer).set_index("structure_id")
        self.assertEqual(fallback.loc["W-runs", "geometry"].wkt, "LINESTRING (0 37.5, 0 40, 2.5 40)")
        self.assertTrue(fallback.loc["C", "geometry"].equals(fallback.loc["W-runs", "geometry"]))
        self.assertEqual(fallback.loc["W-runs", "max_velocity_m_s"], native.loc["W-runs", "max_velocity_m_s"])
        self.assertIsNone(fallback.loc["W-dry", "geometry"])
        self.assertIn("structure_line_fallback", [item["code"] for item in doc["diagnostics"]])

    def dimr(self, config, *inputs):
        declarations = "".join(
            f'<component name="FM{i}"><library>dflowfm</library><workingDir>{work}</workingDir>'
            f'<inputFile>{filename}</inputFile></component>' for i, (work, filename) in enumerate(inputs)
        )
        config.write_text(f'<dimrConfig xmlns="http://schemas.deltares.nl/dimr">{declarations}</dimrConfig>')
        return config

    def test_dimr_export_reads_mdu_with_newer_fm_keywords(self):
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name))
        with self.mdu.open("a", encoding="utf-8") as mdu:
            mdu.write("[Numerics]\nmaxitverticalforester = 2\n"
                      "[Physics]\nsalinityDependentFreezingPoint = 1\n"
                      "[Wind]\nrhoWaterInWindStress = 1\n")
        original = self.mdu.read_bytes()

        with redirect_stdout(io.StringIO()) as output:
            exit_code = main(["export", str(config), str(self.out), "--json"])
        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 0, report["diagnostics"])
        self.assertTrue((self.out / "model/fm-fm0.gpkg").is_file())
        self.assertEqual(gis.validate(self.out)["status"], "current")
        self.assertEqual(self.mdu.read_bytes(), original)

    def test_export_still_rejects_unknown_mdu_keywords(self):
        with self.mdu.open("a", encoding="utf-8") as mdu:
            mdu.write("[Numerics]\nmaxitverticalforester = 2\nmisspelledKeyword = 1\n")

        with self.assertRaisesRegex(ValueError, r"Unknown keywords.*misspelledkeyword") as error:
            gis.export(self.mdu, self.out)
        self.assertNotIn("maxitverticalforester", str(error.exception))
        self.assertFalse(self.out.exists())

    def test_export_warns_when_defaulting_to_rd_new(self):
        write_network(self.mdu.with_name("network.nc"), source_crs="unknown")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            exit_code = main(["export", str(self.mdu), str(self.out)])
        self.assertEqual(exit_code, 0, stderr.getvalue())
        self.assertIn("warning", stderr.getvalue())
        self.assertIn("EPSG:28992", stderr.getvalue())
        manifest = catalog.read(self.out)
        self.assertEqual(manifest["diagnostics"][0]["code"], "default_crs")
        self.assertEqual(next(layer["crs"] for layer in manifest["layers"]
                              if layer["name"] == "branches"), "EPSG:28992")

    def test_export_uses_declared_or_explicit_crs_without_default_warning(self):
        network = self.mdu.with_name("network.nc")
        write_network(network, geographic=True, conventional_names=True)
        with self.assertRaisesRegex(ValueError, "conflicts with source CRS"):
            gis.export(self.mdu, self.root / "conflict", crs="EPSG:28992")
        declared = gis.export(self.mdu, self.out)
        write_network(network, source_crs="unknown")
        explicit = gis.export(self.mdu, self.root / "explicit", crs="EPSG:32631")
        for manifest, crs in ((declared, "EPSG:4326"), (explicit, "EPSG:32631")):
            self.assertNotIn("default_crs", [issue["code"] for issue in manifest["diagnostics"]])
            self.assertEqual(next(layer["crs"] for layer in manifest["layers"]
                                  if layer["name"] == "branches"), crs)

    def test_prepare_reports_reused_crs_default_and_accepts_explicit_correction(self):
        write_network(self.mdu.with_name("network.nc"), source_crs="unknown")
        self.assertEqual(gis.prepare(self.mdu)["status"], "created")
        reuse = gis.prepare(self.mdu)
        self.assertEqual(reuse["status"], "current")
        self.assertIn("default_crs", [issue["code"] for issue in reuse["diagnostics"]])

        corrected = gis.prepare(self.mdu, crs="EPSG:32631")
        self.assertEqual(corrected["status"], "rebuilt")
        self.assertNotIn("default_crs", [issue["code"] for issue in corrected["diagnostics"]])
        manifest = catalog.read(Path(corrected["directory"]))
        self.assertEqual(manifest["options"]["crs"], "EPSG:32631")
        self.assertEqual(next(layer["crs"] for layer in manifest["layers"]
                              if layer["name"] == "branches"), "EPSG:32631")
        self.assertEqual(gis.prepare(self.mdu, crs="EPSG:32631")["status"], "current")

    def test_export_falls_back_to_published_promotion_when_directory_rename_is_denied(self):
        real_rename = Path.rename

        def guarded_rename(path, target):
            target = Path(target)
            if (path.name == "gis" and target == self.out and
                    path.parent.name.startswith(".dhydro-gis-")):
                raise PermissionError(5, "Access is denied", str(path))
            return real_rename(path, target)

        with patch.object(Path, "rename", autospec=True, side_effect=guarded_rename):
            manifest = gis.export(self.mdu, self.out)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertTrue((self.out / "manifest.json").is_file())
        self.assertEqual(gis.validate(self.out)["status"], "current")

    def test_manifest_geopackage_queries_keep_unc_server_in_the_uri_path(self):
        path = PureWindowsPath(r"\\server.example\gis share\folder\map #%é.gpkg")
        layer = {"product": path.name, "name": "branches"}
        with patch.object(catalog.sqlite3, "connect") as connect:
            connect.return_value.execute.return_value = [("branches",)]
            self.assertEqual(catalog.tables(path), ["branches"])
            self.assertEqual(list(catalog._key_rows(path.parent, layer, ["name"])), [("branches",)])
        self.assertEqual(len(connect.call_args_list), 2)
        uri = "file:////server.example/gis%20share/folder/map%20%23%25%C3%A9.gpkg?mode=ro"
        for call in connect.call_args_list:
            self.assertEqual(call.args, (uri,))
            self.assertEqual(call.kwargs, {"uri": True})

    def test_manifest_geopackage_connection_is_read_only(self):
        path = self.root / "map #%.gpkg"
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE gpkg_contents (table_name TEXT)")
        with closing(catalog._connect_readonly(path)) as db:
            self.assertEqual(db.execute("SELECT table_name FROM gpkg_contents").fetchall(), [])
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                db.execute("INSERT INTO gpkg_contents VALUES ('branches')")

    def test_locate_checks_exact_entrypoint_without_hashing(self):
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name))
        gis.export(self.mdu)
        with patch("dhydro_tools._gis_sources.digest", side_effect=AssertionError("Hashed a source")):
            found = gis.locate(self.mdu)
            self.assertEqual(found["status"], "existing")
            self.assertEqual(Path(found["manifest"]), self.root / "gis/manifest.json")
            self.assertEqual(gis.locate(config)["status"], "occupied")
            second = self.mdu.with_name("Other.mdu")
            second.touch()
            self.assertEqual(gis.locate(second, self.root / "gis")["status"], "occupied")
            self.assertEqual(gis.locate(config, self.out)["status"], "available")

    def test_results_promotion_keeps_the_old_export_when_no_maps_are_produced(self):
        gis.export(self.mdu, self.out)
        manifest_path = self.out / "manifest.json"
        original = manifest_path.read_bytes()
        plot = self.out / "plots" / "keep.png"
        plot.parent.mkdir()
        plot.write_bytes(b"old figure")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["rebuild", str(self.out), "--results", "--json"]), 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "no_result_maps")
        self.assertEqual(manifest_path.read_bytes(), original)
        self.assertTrue(plot.is_file())
        _hydraulic_history(self.his)
        rebuilt = gis.rebuild(self.out, results=True)
        self.assertTrue(rebuilt["options"]["results"])
        self.assertFalse(plot.exists())

    def test_schematisation_only_inventories_results_without_reading_them(self):
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name))
        outputs = [self.his.with_name(f"River_{kind}.nc") for kind in ("map", "fou", "his")]
        for path in outputs[:2]:
            path.write_bytes(b"unfinished output")
        real_digest = gis.digest

        def guarded_digest(path, progress=None):
            self.assertNotIn(path, outputs, f"Unexpected result hash: {path}")
            return real_digest(path, progress)

        with patch("dhydro_tools._gis_sources.digest", side_effect=guarded_digest), \
                patch.object(gis.Results, "read", side_effect=AssertionError("Opened a simulation result")), \
                patch.object(gis, "Dataset", side_effect=AssertionError("Opened a result header")):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["export", str(config), str(self.out), "--json"]), 0)
            doc = json.loads(output.getvalue())
            self.assertIs(doc["options"]["results"], False)
            self.assertEqual({p["path"] for p in doc["products"]}, {"model/dimr.gpkg", "model/fm-fm0.gpkg"})
            self.assertFalse((self.out / "results").exists())
            sources = doc["components"][0]["results"]
            for kind, state in (("his", "missing"), ("map", "available"), ("fou", "available")):
                record = doc["sources"][sources[kind]]
                self.assertEqual((record["state"], record["sha256"], record["inventory_only"]), (state, None, True))
            outputs[0].write_bytes(b"new result contents")
            outputs[1].unlink()
            self.his.touch()
            self.assertEqual(gis.validate(self.out), {"status": "current", "diagnostics": []})
            rebuilt = gis.rebuild(self.out)
            self.assertIs(rebuilt["options"]["results"], False)
            self.assertEqual(rebuilt["sources"][sources["his"]]["state"], "available")
            self.assertEqual(rebuilt["sources"][sources["fou"]]["state"], "missing")
            self.assertFalse((self.out / "results").exists())
            self.mdu.write_text(self.mdu.read_text() + "\n# model change\n")
            self.assertEqual(gis.validate(self.out)["status"], "stale")

    def test_optional_result_also_used_as_model_input_is_a_dependency(self):
        other = self.root / "other"
        other.mkdir()
        network = other / "network.nc"
        write_network(network)
        (other / "B.mdu").write_text("[Geometry]\nnetFile=network.nc\n")
        self.mdu.write_text(self.mdu.read_text() + "MapFile=../../other/network.nc\n")
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name), ("other", "B.mdu"))
        doc = gis.export(config, self.out)
        key = doc["components"][0]["results"]["map"]
        self.assertEqual(key, "other/network.nc")
        self.assertEqual(doc["sources"][key]["sha256"], hashlib.sha256(network.read_bytes()).hexdigest())
        with Dataset(network, "a") as net:
            net.comment = "changed"
        self.assertEqual(gis.validate(self.out)["status"], "stale")

    def test_plot_validates_only_selected_live_result_and_records_revision(self):
        gis.export(self.mdu, self.out)
        _hydraulic_history(self.his)
        by_id = {"component": "River", "station": "OBS_001"}
        by_index = {"component": "River", "layer": "his_maximum_velocity_observation_points", "source_index": 0}
        checksum = hashlib.sha256(self.his.read_bytes()).hexdigest()
        source_hashes = []
        real_digest = gis.digest

        def observe(path):
            source_hashes.append(path)
            return real_digest(path)

        with patch.object(gis, "digest", side_effect=observe):
            report = gis.plot(self.out, [by_id, {**by_index, "source_sha256": checksum}])
        self.assertEqual(report["status"], "complete")
        self.assertEqual({p["source_sha256"] for p in report["products"]}, {checksum})
        self.assertEqual([p for p in source_hashes if p.suffix == ".nc"], [self.his, self.his])
        with Dataset(self.his, "a") as dataset:
            dataset["waterlevel"][0, 0] = 17
        with patch("dhydro_tools.gis.export_fm_plot") as renderer:
            refused = gis.plot(self.out, [by_index, {**by_index, "source_sha256": checksum},
                                          {**by_id, "source_sha256": checksum}])
            renderer.assert_not_called()
        self.assertEqual(len(refused["diagnostics"]), 3)
        new = gis.plot(self.out, [by_id])
        self.assertEqual(new["status"], "complete")
        self.assertIn("plot_source_changed", [d["code"] for d in new["diagnostics"]])
        self.assertEqual(new["products"][0]["source_sha256"], hashlib.sha256(self.his.read_bytes()).hexdigest())
        with patch("dhydro_tools._gis_sources.digest", wraps=real_digest) as hashed:
            self.assertEqual(gis.validate(self.out)["status"], "current")
            self.assertNotIn(self.his, [call.args[0] for call in hashed.call_args_list])
        self.his.unlink()
        self.assertEqual(gis.plot(self.out, [by_id])["status"], "partial")
        self.assertEqual(gis.validate(self.out)["status"], "current")

    def test_model_root_uses_declared_fm_path_not_directory_or_xml_filename(self):
        self.dimr(self.root / "wrong.xml", ("other", self.mdu.name))
        (self.root / "rtc.xml").write_text("<config><component/></config>")
        (self.root / "broken.xml").write_text("<")
        below = self.mdu.parent / "variants"
        below.mkdir()
        self.dimr(below / "nested.xml", ("..", self.mdu.name))
        standalone = gis.export(self.mdu)
        self.assertEqual((standalone["model_root"], standalone["entrypoint"]), ("..", "../River.mdu"))
        self.assertTrue((self.mdu.parent / "gis/manifest.json").is_file())

        config = self.dimr(self.root / "coupled.XML", (".", r"fm\River.mdu"), ("fm", self.mdu.name))
        self.dimr(self.root / "run-b.xml", ("fm", self.mdu.name))
        central = self.root / "gis"
        with patch("dhydro_tools.gis._dimr_tables") as dimr_tables:
            doc = gis.export(self.mdu)
            dimr_tables.assert_not_called()
        self.assertEqual((doc["model_root"], doc["entrypoint"], doc["export_scope"]), ("..", "../fm/River.mdu", "fm"))
        self.assertEqual([c["id"] for c in doc["components"]], ["River"])
        self.assertNotIn(config.name, doc["sources"])
        config.unlink()
        self.assertEqual(gis.validate(central)["status"], "current")
        explicit = gis.export(self.mdu, self.out)
        self.assertEqual((self.out / explicit["model_root"]).resolve(), self.root)

    def test_ambiguous_model_roots_allow_explicit_destination(self):
        upper = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name))
        lower = self.dimr(self.mdu.parent / "variant.xml", (".", self.mdu.name))
        with self.assertRaisesRegex(ValueError, "Specify an output directory") as error:
            gis.export(self.mdu)
        for path in (upper, lower):
            self.assertIn(str(path), str(error.exception))
            self.assertFalse((path.parent / "gis").exists())
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["export", str(self.mdu), str(self.out), "--json"]), 0)
        doc = json.loads(output.getvalue())
        self.assertIsNone(doc["model_root"])
        self.assertEqual(doc["export_scope"], "fm")
        self.assertEqual(gis.validate(self.out)["status"], "current")
        self.assertIsNone(gis.rebuild(self.out)["model_root"])
        dimr = gis.export(upper)
        self.assertEqual((dimr["export_scope"], dimr["model_root"]), ("dimr", ".."))

    def test_prepare_creates_validates_and_rebuilds_at_the_same_destination(self):
        destination = self.mdu.parent / "gis"
        destination.mkdir()
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["prepare", str(self.mdu), "--json"]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual((report["status"], Path(report["directory"])), ("created", destination))
        manifest = destination / "manifest.json"
        with patch.object(gis, "_build") as build:
            self.assertEqual(gis.prepare(self.mdu)["status"], "current")
            build.assert_not_called()
        before = manifest.read_bytes()
        self.mdu.write_text(self.mdu.read_text() + "\n# model change\n")
        self.assertEqual(gis.prepare(self.mdu, defer_rebuild=True)["status"], "rebuild_required")
        self.assertEqual(manifest.read_bytes(), before)
        with patch.object(gis.Model, "to_geopackage", side_effect=ValueError("test rebuild failure")):
            with self.assertRaisesRegex(ValueError, "test rebuild failure"):
                gis.prepare(self.mdu)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertEqual(gis.prepare(self.mdu)["status"], "rebuilt")
        for key, value in (("commit", "b" * 40), ("version", "0.2.0")):
            self.generator.return_value = dict(self.generator.return_value, **{key: value})
            self.assertEqual(gis.prepare(self.mdu)["status"], "rebuilt")
            self.assertEqual(json.loads(manifest.read_text())["generator"][key], value)
        package = destination / "model/fm-river.gpkg"
        package.write_bytes(b"damaged GeoPackage")
        self.assertEqual(gis.prepare(self.mdu)["status"], "rebuilt")
        self.assertEqual(gis.prepare(self.mdu)["status"], "current")

    def test_prepare_accepts_related_dimr_and_preserves_another_export(self):
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name))
        config.write_text(config.read_text().replace('name="FM0"', 'name="River"'))
        other = self.dimr(self.root / "other.xml", ("elsewhere", self.mdu.name))
        self.assertEqual(gis.prepare(self.mdu)["status"], "created")
        _hydraulic_history(self.his)
        destination = self.root / "gis"
        selection = [{"component": "River", "station": "OBS_001"}]
        plot, = gis.plot(destination, selection)["products"]
        self.assertEqual(gis.prepare(config)["status"], "rebuilt")
        manifest = destination / "manifest.json"
        result = json.loads(manifest.read_text())
        self.assertEqual(result["export_scope"], "dimr")
        retained, = [p for p in result["products"] if p["kind"] == "plot"]
        self.assertEqual(retained, dict(plot, source="fm/" + plot["source"]))
        with patch.object(gis, "export_fm_plot") as renderer:
            self.assertEqual(gis.plot(destination, selection)["products"], [retained])
            renderer.assert_not_called()
        before = manifest.read_bytes()
        self.assertEqual(gis.prepare(self.mdu)["status"], "current")
        self.assertEqual(gis.prepare(other)["status"], "occupied")
        self.assertEqual(manifest.read_bytes(), before)
        self.mdu.write_text(self.mdu.read_text() + "\n# model change\n")
        self.assertEqual(gis.prepare(self.mdu)["status"], "rebuilt")
        self.assertEqual(json.loads(manifest.read_text())["entrypoint"], "../dimr_config.xml")

    def test_prepare_protects_unknown_directories_and_reports_ambiguous_mdu(self):
        directory = self.mdu.parent / "gis"
        directory.mkdir()
        unrelated = directory / "user.qgz"
        unrelated.write_bytes(b"user file")
        self.assertEqual(gis.prepare(self.mdu)["status"], "occupied")
        self.assertEqual(list(directory.iterdir()), [unrelated])
        self.dimr(self.root / "coupled.xml", ("fm", self.mdu.name))
        self.dimr(self.mdu.parent / "nested.xml", (".", self.mdu.name))
        report = gis.prepare(self.mdu)
        self.assertEqual(report["status"], "ambiguous")
        self.assertIn("Open the intended DIMR file", report["diagnostics"][0]["message"])

    def test_existing_destination_reports_and_preserves_its_scope(self):
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name))
        central = self.root / "gis"
        for first, second, scope in ((config, self.mdu, "DIMR"), (self.mdu, config, "FM")):
            with self.subTest(scope=scope):
                gis.export(first)
                (central / "plots").mkdir()
                (central / "plots/keep.png").write_bytes(b"existing figure")
                def snapshot():
                    return {p.relative_to(central): p.read_bytes() for p in central.rglob("*") if p.is_file()}
                before = snapshot()
                with self.assertRaisesRegex(FileExistsError, f"{scope} export from .*{first.name}"):
                    gis.export(second)
                with self.assertRaisesRegex(ValueError, f"recorded {scope} entrypoint"):
                    gis.rebuild(central, entrypoint=second)
                with self.assertRaisesRegex(ValueError, f"recorded {scope} entrypoint"):
                    gis.plot(central, [], entrypoint=second)
                self.assertEqual(gis.validate(central, entrypoint=second)["status"], "invalid")
                self.assertEqual(before, snapshot())
                central.rename(self.root / f"archived-{scope}")

    def test_relocation_keeps_component_path_and_upgrades_old_manifest_in_place(self):
        config = self.dimr(self.root / "dimr_config.xml", ("fm", self.mdu.name), ("other", self.mdu.name))
        gis.export(self.mdu, self.out)
        other = self.root / "other" / self.mdu.name
        other.parent.mkdir()
        shutil.copyfile(self.mdu, other)
        with self.assertRaisesRegex(ValueError, "recorded FM entrypoint"):
            gis.rebuild(self.out, entrypoint=other)
        moved = self.root / "moved"
        shutil.copytree(self.mdu.parent, moved / "fm")
        shutil.copyfile(config, moved / config.name)
        relocated = moved / "fm" / self.mdu.name
        self.assertEqual(gis.validate(self.out, entrypoint=relocated)["status"], "current")
        doc = gis.rebuild(self.out, entrypoint=relocated)
        self.assertEqual((self.out / doc["model_root"]).resolve(), moved)

        legacy = self.mdu.parent / "gis"
        old = gis.export(self.mdu, legacy, results=True)
        del old["options"]["results"]
        for key in ("export_scope", "model_root"):
            del old[key]
        (legacy / "manifest.json").write_text(json.dumps(old))
        self.assertEqual(gis.validate(legacy)["status"], "current")
        with self.assertRaisesRegex(ValueError, "recorded FM entrypoint"):
            gis.rebuild(legacy, entrypoint=config)
        updated = gis.rebuild(legacy)
        self.assertEqual((legacy / updated["model_root"]).resolve(), self.root)
        self.assertEqual(updated["export_scope"], "fm")
        self.assertIs(updated["options"]["results"], True)
        self.assertFalse((self.root / "gis").exists())

    def test_dimr_roles_references_and_sha(self):
        rr = self.root / "rr"
        rr.mkdir()
        (rr / "rain.fnm").write_text("'rain.bui' * 13. Rainfall I\n'run.out' * 22. Output O\n")
        (rr / "rain.bui").write_bytes(b"rain data")
        rtc = self.root / "rtc"
        rtc.mkdir()
        (rtc / "rtcDataConfig.xml").write_text("<config><importSeries><timeSeriesFile>in.csv</timeSeriesFile>"
                                              "</importSeries><exportSeries><timeSeriesFile>out.csv</timeSeriesFile>"
                                              "</exportSeries></config>")
        (rtc / "in.csv").touch()
        ext = self.mdu.with_name("bnd.ext")
        ext.write_text("[boundary]\nforcingFile=shared.bc\n[boundary]\nforcingFile=shared.bc\n")
        bc = self.mdu.with_name("shared.bc")
        bc.write_bytes(b"abc")
        self.mdu.write_text(self.mdu.read_text() + "[External Forcing]\nextForceFileNew=bnd.ext\n")
        dimr = self.root / "dimr_config.xml"
        dimr.write_text('<dimrConfig xmlns="http://schemas.deltares.nl/dimr"><control><parallel>'
                        '<startGroup><start name="r"/></startGroup><startGroup><start name="c"/></startGroup>'
                        '<start name="f"/></parallel></control>'
                        '<component name="f"><library>dflowfm</library><workingDir>fm</workingDir>'
                        '<inputFile>River.mdu</inputFile></component>'
                        '<component name="r"><library>rr_dll</library><workingDir>rr</workingDir>'
                        '<inputFile>rain.fnm</inputFile></component>'
                        '<component name="c"><library>FBCTools_BMI</library><workingDir>rtc</workingDir>'
                        '<inputFile>.</inputFile></component>'
                        '<coupler name="rc"><sourceComponent>r</sourceComponent><targetComponent>c</targetComponent>'
                        '<item><sourceName>q</sourceName><targetName>Q</targetName></item></coupler></dimrConfig>')
        doc = gis.export(dimr, self.out)
        self.assertEqual([c["type"] for c in doc["components"]], ["fm", "rr", "rtc"])
        self.assertTrue(all(c["active"] for c in doc["components"]))
        with closing(sqlite3.connect(self.out / "model/dimr.gpkg")) as db:
            self.assertEqual(db.execute("SELECT source, target FROM exchanges").fetchall(), [("q", "Q")])
        self.assertTrue({"rr/rain.bui", "fm/shared.bc", "rtc/in.csv"} <= set(doc["sources"]))
        self.assertFalse({"rr/run.out", "rtc/out.csv"} & set(doc["sources"]))
        self.assertEqual(gis.validate(self.out)["status"], "current")
        before = bc.stat()
        bc.write_bytes(b"xyz")
        os.utime(bc, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertIn("changed", [d["code"] for d in gis.validate(self.out)["diagnostics"]])
        ext.write_text("[boundary]\nforcingFile=other.bc\n")
        (ext.parent / "other.bc").write_bytes(b"abc")
        changes = gis.validate(self.out)["diagnostics"]
        self.assertIn(("removed", "fm/shared.bc"), [(i["code"], i.get("source")) for i in changes])
        self.assertIn("reference_added", [i["code"] for i in changes])

    def test_pure_2d_model_and_his_with_only_water_levels(self):
        network = self.mdu.with_name("network.nc")
        network.unlink()
        write_mesh2d(network, epsg=None)
        with Dataset(self.his, "w") as data:
            data.createDimension("stations", 1)
            data.createDimension("time", 2)
            clock = data.createVariable("time", "d", ("time",))
            clock.units = "hours since 2020-01-01"
            clock[:] = [0, 1]
            data.createVariable("station_id", str, ("stations",))[0] = "A"
            for name, value in [("station_x_coordinate", 1), ("station_y_coordinate", 2)]:
                data.createVariable(name, "d", ("stations",))[:] = [value]
            water = data.createVariable("waterlevel", "d", ("time", "stations"))
            water.units = "m"
            water[:] = [[1], [2]]
        doc = gis.export(self.mdu, self.out, results=True)
        self.assertIn("default_crs", [issue["code"] for issue in doc["diagnostics"]])
        self.assertIn("mesh2d_faces", [layer["name"] for layer in doc["layers"]])
        self.assertEqual(len(doc["products"]), 1)
        self.assertIn("waterlevel", doc["components"][0]["time_series"]["his"]["variables"])
        plot = gis.plot(self.out, [{"component": "River", "station": "A"}])
        self.assertEqual(plot["status"], "complete")
        self.assertEqual(plot["products"][0]["crs"], "EPSG:28992")
        self.his.unlink()
        self.assertEqual(gis.validate(self.out)["status"], "stale")

    def test_components_have_independent_names_and_relocated_sources(self):
        declarations = "".join(
            f'<component name="{name}"><library>dflowfm</library><workingDir>fm</workingDir>'
            '<inputFile>River.mdu</inputFile></component>' for name in ("RIVER", "River"))
        entry = self.root / "dimr_config.xml"
        entry.write_text("<dimrConfig>" + declarations + "</dimrConfig>")
        doc = gis.export(entry, self.out)
        products = [p for p in doc["products"] if p["component"]]
        self.assertEqual({p["component"] for p in products}, {"RIVER", "River"})
        self.assertEqual(len({p["path"].casefold() for p in products}), 2)
        copy = self.root / "shared/offline"
        copy.parent.mkdir()
        self.out.rename(copy)
        self.assertEqual(gis.validate(copy)["status"], "unverified")
        self.assertEqual(gis.validate(copy, entrypoint=entry)["status"], "current")

    def test_unknown_reference_and_source_change_during_export(self):
        ext = self.mdu.with_name("bnd.ext")
        ext.write_text("[boundary]\nfutureSetting=new.nc\n")
        self.mdu.write_text(self.mdu.read_text() + "[External Forcing]\nextForceFileNew=bnd.ext\n")
        doc = gis.export(self.mdu, self.out, results=True)
        self.assertIn("unknown_reference", [d["code"] for d in doc["diagnostics"]])
        self.assertEqual(gis.validate(self.out)["status"], "unverified")
        original = gis.Model.to_geopackage
        def mutate(model, output_path):
            output = original(model, output_path)
            _hydraulic_history(self.his)
            return output
        manifest = (self.out / "manifest.json").read_bytes()
        with patch.object(gis.Model, "to_geopackage", mutate), self.assertRaisesRegex(ValueError, "changed"):
            gis.rebuild(self.out)
        self.assertEqual(manifest, (self.out / "manifest.json").read_bytes())

    def test_face_relation_uses_native_id_after_reordering(self):
        write_mesh2d(self.mdu.with_name("network.nc"))
        path = self.his.with_name("River_map.nc")
        _hydraulic_map(path)
        with Dataset(path, "a") as data:
            data["Floodplain_face_id"][0] = "c"
            data["Floodplain_face_id"][1] = "a"
            data["Floodplain_face_id"][2] = "b"
        doc = gis.export(self.mdu, self.out, results=True)
        layer = next(item for item in doc["layers"] if item["name"] == "map_maximum_velocity_2d_faces")
        self.assertEqual(layer["relations"][0]["from_fields"], ["element_id"])
        self.assertEqual(layer["relations"][0]["to_fields"], ["element_id"])
        self.assertTrue(layer["relations"][0]["layer"].endswith("/mesh2d_faces"))
        with Dataset(path, "a") as data:
            data["Floodplain_face_id"][0] = "unknown"
        report = gis.plot(self.out, [{"component": "River", "face_id": "a"}])
        self.assertEqual(report["products"], [])
        self.assertIn("changed", report["diagnostics"][0]["message"])

    def test_changed_source_during_rendering_is_not_published(self):
        _hydraulic_history(self.his)
        gis.export(self.mdu, self.out)
        original = gis.export_fm_plot
        def mutate(*args, **kwargs):
            output = original(*args, **kwargs)
            with Dataset(self.his, "a") as data:
                data["waterlevel"][0, 0] = 77
            return output
        before = (self.out / "manifest.json").read_bytes()
        with patch.object(gis, "export_fm_plot", mutate), self.assertRaisesRegex(ValueError, "changed"):
            gis.plot(self.out, [{"component": "River", "station": "OBS_001"}])
        self.assertEqual(before, (self.out / "manifest.json").read_bytes())
        self.assertFalse((self.out / "plots").exists())

    def test_plot_reuses_only_verified_svg_products(self):
        _hydraulic_history(self.his)
        gis.export(self.mdu, self.out)
        first = {"component": "River", "station": "OBS_001"}
        second = {"component": "River", "station": "B"}
        record, = gis.plot(self.out, [first])["products"]
        output = self.out / record["path"]
        self.assertEqual(output.suffix, ".svg")
        self.assertIn(b"<svg ", output.read_bytes())
        manifest_path = self.out / "manifest.json"
        with patch.object(gis, "export_fm_plot") as renderer, patch.object(gis, "publish") as publisher:
            self.assertEqual(gis.plot(self.out, [first, first])["products"], [record])
            renderer.assert_not_called()
            publisher.assert_not_called()

        with patch.object(gis, "export_fm_plot", wraps=gis.export_fm_plot) as renderer:
            report = gis.plot(self.out, [first, second])
            renderer.assert_called_once()
            self.assertEqual([p["object"] for p in report["products"]], [first, second])

        output.write_bytes(b"damaged SVG")
        with patch.object(gis, "export_fm_plot", wraps=gis.export_fm_plot) as renderer:
            gis.plot(self.out, [first])
            renderer.assert_called_once()
        self.assertIn(b"<svg ", output.read_bytes())

        self.generator.return_value = {**self.revision, "commit": "b" * 40}
        with patch.object(gis, "export_fm_plot", wraps=gis.export_fm_plot) as renderer:
            gis.plot(self.out, [first])
            renderer.assert_called_once()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        legacy = self.out / "plots/legacy.png"
        legacy.write_bytes(b"old figure")
        manifest["products"].append({k: v for k, v in record.items()
                                     if k in {"kind", "component", "source", "source_sha256", "object"}}
                                    | {"path": "plots/legacy.png"})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(gis.validate(self.out)["status"], "stale")
        self.assertTrue(legacy.is_file())
        rebuilt = gis.rebuild(self.out)
        self.assertFalse(legacy.exists())
        self.assertEqual(list((self.out / "plots").iterdir()), [output])
        self.assertEqual([p["path"] for p in rebuilt["products"] if p["kind"] == "plot"], [record["path"]])

    def test_png_cache_retains_verified_plots_and_regenerates_misses(self):
        _hydraulic_history(self.his)
        gis.export(self.mdu, self.out)
        first = {"component": "River", "station": "OBS_001"}
        discharge = dict(first, right_axis="discharge")
        objects = self.root / "selection.json"
        objects.write_text(json.dumps([first]), encoding="utf-8")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["plot", str(self.out), "--objects", str(objects), "--format", "png", "--json"]), 0)
        record, = json.loads(output.getvalue())["products"]
        png = self.out / record["path"]
        self.assertEqual(png.suffix, ".png")
        self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        with patch.object(gis, "export_fm_plot", wraps=gis.export_fm_plot) as render:
            report = gis.plot(self.out, [first, discharge], format="png")
            render.assert_called_once()
        self.assertEqual(report["products"][0], record)
        alternate = self.out / report["products"][1]["path"]
        self.assertNotEqual(alternate, png)
        alternate.write_bytes(b"damaged plot")
        timestamp = png.stat().st_mtime_ns
        with patch.object(gis, "export_fm_plot") as render:
            rebuilt = gis.rebuild(self.out)
            self.assertEqual([p for p in rebuilt["products"] if p["kind"] == "plot"], [record])
            self.assertEqual(gis.plot(self.out, [first], format="png")["products"], [record])
            render.assert_not_called()
        self.assertEqual(png.stat().st_mtime_ns, timestamp)
        self.assertFalse(alternate.exists())
        with patch.object(gis, "export_fm_plot", wraps=gis.export_fm_plot) as render:
            gis.plot(self.out, [discharge], format="png")
            render.assert_called_once()
        self.assertTrue(alternate.is_file())
        with Dataset(self.his, "a") as data:
            data["waterlevel"][0, 0] = 77
        rebuilt = gis.rebuild(self.out)
        self.assertFalse(any(p["kind"] == "plot" for p in rebuilt["products"]))
        updated, = gis.plot(self.out, [first], format="png")["products"]
        self.assertNotEqual(updated["source_sha256"], record["source_sha256"])

    def test_plot_checks_hash_for_ids_and_indices_and_rebuild_drops_stale_plots(self):
        _hydraulic_history(self.his)
        doc = gis.export(self.mdu, self.out, results=True)
        source = doc["components"][0]["results"]["his"]
        by_id = {"component": "River", "station": "OBS_001"}
        by_index = {"component": "River", "layer": "his_maximum_velocity_observation_points",
                    "source_index": 0, "source_sha256": doc["sources"][source]["sha256"]}
        items = [by_id, by_index, {"component": "River", "station": "missing"}]
        report = gis.plot(self.out, items)
        self.assertEqual(len(report["products"]), 2, report)
        self.assertEqual(len(report["diagnostics"]), 1)
        with patch.object(gis, "export_fm_plot") as renderer:
            rebuilt = gis.rebuild(self.out)
            self.assertEqual([p for p in rebuilt["products"] if p["kind"] == "plot"], report["products"])
            renderer.assert_not_called()
        with Dataset(self.his, "a") as data:
            data["waterlevel"][0, 0] = 42
        with patch("dhydro_tools.gis.export_fm_plot") as renderer:
            report = gis.plot(self.out, items[:2])
            renderer.assert_not_called()
        self.assertEqual(len(report["diagnostics"]), 2)
        (self.out / "plots/unlisted.png").touch()
        (self.out / "inspection.qgz").write_bytes(b"user")
        if os.name == "nt":
            with (self.out / "model/fm-river.gpkg").open("rb"), self.assertRaisesRegex(PermissionError, "Close"):
                gis.rebuild(self.out)
            self.assertTrue((self.out / "plots/unlisted.png").exists())
        with patch("dhydro_tools.gis.export_fm_plot") as renderer:
            new = gis.rebuild(self.out)
            renderer.assert_not_called()
        self.assertFalse(list((self.out / "plots").glob("*")))
        self.assertFalse(any(p["kind"] == "plot" for p in new["products"]))
        self.assertEqual((self.out / "inspection.qgz").read_bytes(), b"user")
        self.assertEqual(gis.plot(self.out, [by_index])["products"], [])

    def test_publish_failure_preserves_previous_files_and_manifest(self):
        gis.export(self.mdu, self.out)
        plots = self.out / "plots"
        plots.mkdir()
        (plots / "old.png").touch()
        manifest = self.out / "manifest.json"
        old = manifest.read_bytes()
        original_rename = Path.rename
        def fail_manifest(path, dest):
            if dest == manifest and path.parent.name.startswith(".dhydro-gis-"):
                raise PermissionError("test publication failure")
            return original_rename(path, dest)
        with patch.object(Path, "rename", fail_manifest), self.assertRaisesRegex(PermissionError, "publication failure"):
            gis.rebuild(self.out)
        self.assertEqual(manifest.read_bytes(), old)
        self.assertTrue((plots / "old.png").exists())
        self.assertEqual(gis.validate(self.out)["status"], "current")
        with locked(self.out), self.assertRaisesRegex(OSError, "in use"):
            gis.rebuild(self.out)

    def test_cli_status_provenance_and_invalid_product(self):
        gis.export(self.mdu, self.out)
        for key in ("version", "commit"):
            self.generator.return_value = {**self.revision, key: "different"}
            self.assertEqual(gis.validate(self.out)["status"], "stale")
        self.generator.return_value = {**self.revision, "dirty": True}
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["validate", str(self.out), "--json"]), 3)
        self.assertEqual(json.loads(output.getvalue())["status"], "unverified")
        (self.out / "model/fm-river.gpkg").unlink()
        self.assertEqual(gis.validate(self.out)["status"], "invalid")

    def test_interrupted_publication_recovers_before_and_after_manifest(self):
        gis.export(self.mdu, self.out)
        (self.out / "plots").mkdir()
        plot = self.out / "plots/saved.png"
        plot.write_bytes(b"old")
        manifest = (self.out / "manifest.json").read_bytes()
        script = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from dhydro_tools import gis
root, stop = Path(sys.argv[1]), sys.argv[2]
rename = Path.rename
def interrupt(path, target):
    result = rename(path, target)
    if path.parent.name.startswith('.dhydro-gis-') and target == root / 'manifest.json' and stop == 'after':
        os._exit(13)
    if path == root / 'plots' and stop == 'before':
        os._exit(13)
    return result
with patch.object(Path, 'rename', interrupt):
    gis.rebuild(root)
"""
        for where in ("before", "after"):
            with self.subTest(where=where):
                run = subprocess.run([sys.executable, "-c", script, str(self.out), where],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 13, run.stderr)
                self.assertEqual(gis.validate(self.out)["status"], "invalid")
                with locked(self.out):
                    recover(self.out)
                self.assertEqual(plot.read_bytes(), b"old")
                self.assertEqual((self.out / "manifest.json").read_bytes(), manifest)
                self.assertEqual(gis.validate(self.out)["status"], "current")

    def test_release_revision_requires_known_source(self):
        with patch.dict(os.environ, {"DHYDRO_TOOLS_BUILD_COMMIT": ""}):
            with self.assertRaisesRegex(ValueError, "revision"):
                build_revision(self.root)
        with patch.dict(os.environ, {"DHYDRO_TOOLS_BUILD_COMMIT": "c" * 40}):
            self.assertEqual(build_revision(self.root), {"commit": "c"*40, "dirty": False})
