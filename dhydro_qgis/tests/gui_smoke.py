"""Exercise the plugin inside the QGIS application using disposable test fixtures."""

import os
import shutil
import subprocess
import traceback
from pathlib import Path
from unittest.mock import patch

from qgis import utils
from qgis.PyQt.QtCore import QEventLoop, Qt, QTimer
from qgis.PyQt.QtGui import QColor, QTextDocument
from qgis.PyQt.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressBar
from qgis.core import QgsApplication, QgsProject, QgsSettings, QgsVectorLayer

root = Path(os.environ["DHYDRO_QGIS_SMOKE"]).resolve()
log = root / "gui.log"


def mark(message):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def wait_until(predicate):
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if predicate() else None)
    timer.start(30)
    QTimer.singleShot(30000, loop.quit)
    if not predicate():
        loop.exec()
    assert predicate(), "Timed out waiting for the QGIS operation"


def exercise():
    assert Path(QgsApplication.qgisSettingsDirPath()).resolve().is_relative_to(root.parent)
    QgsSettings().remove("dhydro_tools/runtime")
    QgsSettings().remove("dhydro_tools/layer_tree")
    plugin_id = "dhydro_qgis"
    if os.environ.get("DHYDRO_QGIS_EXPECT_STARTUP") == "1":
        assert plugin_id in utils.plugins, "QGIS did not restore the enabled plugin at startup"
    elif plugin_id not in utils.plugins:
        assert utils.loadPlugin(plugin_id)
        assert utils.startPlugin(plugin_id)
    from dhydro_qgis import dialogs, project as layers, runtime
    from dhydro_qgis.layer_tree import DEFAULT_TREE

    plugin = utils.plugins[plugin_id]
    project = QgsProject.instance()
    notices, reports = [], []
    assert "Compare models" in plugin.actions
    plugin._confirm = lambda text: True
    plugin._report = lambda title, report, error=None: reports.append((title, report, error))
    plugin.message = lambda text, **kwargs: notices.append(text)

    def select(node):
        plugin.view.setCurrentNode(node)
        assert plugin.view.currentNode() == node

    def run(action):
        plugin.actions[action].trigger()
        wait_until(lambda: not plugin.running)
        assert plugin.operation_status.isHidden()

    wait_until(lambda: plugin.ready or plugin.runtime_text != "Checking runtime…")
    assert plugin.ready, plugin.runtime_text
    assert plugin.runtime_info["protocol"] == 1
    mark("Runtime, toolbar and editable plugin loaded")

    with patch.object(QMessageBox, "about") as dialog:
        plugin.actions["About D-HYDRO Tools"].trigger()
    dialog.assert_called_once()
    html = dialog.call_args.args[2]
    text = QTextDocument()
    text.setHtml(html)
    about = utils.pluginMetadata(plugin_id, "about")
    assert about != "__error__" and text.toPlainText().splitlines()[0] == about
    assert f'href="{utils.pluginMetadata(plugin_id, "repository")}"' in html
    assert f'href="{utils.pluginMetadata(plugin_id, "tracker")}"' in html
    mark("About dialog uses the plugin metadata and links")

    pending, completed = {}, []

    def defer(arguments, done, *, progress):
        pending[arguments[0]] = done, progress

    status = plugin.operation_status
    with patch.object(runtime, "start", side_effect=defer):
        plugin._run(["validate"], root / "first", lambda *args: completed.append(args))
        assert status.isVisible() and "Validate export" in plugin.operation_label.text()
        busy = status.findChild(QProgressBar)
        assert busy.isVisible() and busy.minimum() == busy.maximum() == 0
        plugin._run(["plot"], root / "second", lambda *args: completed.append(args))
        assert "Plot time series" in plugin.operation_label.text() and "(+1)" in plugin.operation_label.text()
        pending["validate"][1]("Reading results")
        assert "Reading results" in status.toolTip()
        QTimer.singleShot(0, lambda: pending["plot"][0](None, 2, "Plot failed"))
        wait_until(lambda: len(completed) == 1)
        assert status.isVisible() and "Validate export" in plugin.operation_label.text()
        pending["validate"][0]({"status": "current"}, 0, None)
    assert status.isHidden() and completed[0][2] == "Plot failed"
    with patch.object(runtime, "start", side_effect=OSError("Cannot start")):
        plugin._run(["prepare"], root / "third", lambda *args: completed.append(args))
    assert status.isHidden() and completed[-1][2] == "Cannot start"
    assert plugin.ready and plugin.button.toolTip() == "Runtime ready"
    mark("Concurrent progress, event loop and error cleanup")

    assert "Open GIS export" not in plugin.actions
    assert not plugin.drop_handler.handleFileDrop(str(root / "unrelated.xml"))
    assert not plugin.drop_handler.handleFileDrop(str(root / "manifest.json"))
    river = root / "River Model"

    def open_model(path):
        with patch.object(plugin, "_confirm", side_effect=AssertionError("Model opening should be automatic")):
            assert plugin.drop_handler.handleFileDrop(str(path))
            wait_until(lambda: not plugin.running)
        assert plugin.operation_status.isHidden()

    open_model(river / "fm/DFM.mdu")
    first = layers.find_model(project, river / "fm/gis")
    assert first is not None, (reports, notices)
    fm, = first.children()
    assert fm.name() == "fm-dfm"
    assert [n.name() for n in fm.children()] == ["observation points", "1d mesh", "branches", "2d mesh"]
    mesh = fm.findGroup("2d mesh")
    assert not mesh.itemVisibilityChecked() and mesh.isExpanded()
    assert [n.name() for n in mesh.children()] == ["1d2d links", "faces"]
    assert all(n.itemVisibilityChecked() for n in mesh.children())
    assert mesh.children()[1].layer().renderer().type() == "RuleRenderer"
    mark("MDU import and configured layer tree with embedded QML")
    open_model(root / "Other Model/dimr_config.xml")
    other = layers.find_model(project, root / "Other Model/gis")
    assert other is not None, (reports, notices)
    assert len({n.name().casefold() for n in other.children()}) == 3
    assert other.children()[-1].name() == "components and exchanges"
    open_model(root / "Other Model/fm/DFM.mdu")
    assert plugin.target()[0] == other
    unrelated = project.addMapLayer(QgsVectorLayer("Point?crs=EPSG:28992", "background", "memory"), False)
    select(project.layerTreeRoot().addLayer(unrelated))
    assert not plugin.actions["Validate GIS export"].isEnabled()
    select(first)
    run("Compare models")
    compare = plugin.compare_models_dialog
    assert compare is not None and compare.isVisible()
    assert [compare.result_layers.item(i).text() for i in range(compare.result_layers.count())] == [
        "FOU maximum velocity 1d nodes",
        "FOU maximum velocity 2d faces",
        "FOU maximum waterdepth 2d faces",
        "2D mesh faces (bed levels)",
        "HIS maximum velocity observation points",
        "HIS maximum velocity structures",
        "MAP maximum water level at calculation nodes",
    ]
    compare.result_layers.setCurrentRow(3)
    assert compare.selected_layer() == "mesh2d_faces"
    compare.close()
    run("Validate GIS export")
    assert reports[-1][1]["status"] in ("current", "unverified"), reports
    saved = river / "fm/gis"
    plot_dir = saved / "plots"
    plot_dir.mkdir()
    (plot_dir / "sentinel.png").write_bytes(b"keep")
    run("Import results")
    assert reports[-1][1]["status"] == "no_result_maps", (reports, notices)
    assert (plot_dir / "sentinel.png").is_file()
    assert not layers.results_loaded(first)
    mark("DIMR multi-component import, model selection, validation and no-result rollback")
    shutil.copyfile(root / "completed_his.nc", river / "fm/out/DFM_his.nc")
    observations, = [n for n in fm.findLayers() if n.name() == "observation points"]
    select(observations)
    observations.layer().selectAll()
    with patch.object(runtime, "start", wraps=runtime.start) as invoke:
        run("Plot selected objects")
        panel = plugin.time_series_panel
        window = plugin.iface.mainWindow()
        assert panel.windowTitle() == "D-HYDRO Tools — Time series"
        assert panel.isVisible() and window.dockWidgetArea(panel) == Qt.RightDockWidgetArea
        assert {panel.tabs.tabText(i) for i in range(panel.tabs.count())} == {"OBS_001", "B"}
        assert "missing" in panel.details.text()
        assert panel.folder.isEnabled()
        svg_files = {path: path.stat().st_mtime_ns for path in plot_dir.glob("*.svg")}
        assert len(svg_files) == 2, (reports, notices)
        canvas = panel.tabs.currentWidget()
        assert canvas.renderer().isValid() and canvas.renderer().aspectRatioMode() == Qt.KeepAspectRatio
        panel.setFloating(True)
        assert panel.isFloating()
        panel.resize(420, 400)
        QApplication.processEvents()
        before = canvas.grab().toImage()
        panel.resize(730, 490)
        QApplication.processEvents()
        after = canvas.grab().toImage()
        assert before.size() != after.size()
        assert any(after.pixelColor(x, y).value() < 150
                   for x in range(0, after.width(), 3) for y in range(0, after.height(), 3))
        window.addDockWidget(Qt.LeftDockWidgetArea, panel)
        panel.setFloating(False)
        assert window.dockWidgetArea(panel) == Qt.LeftDockWidgetArea
        panel.close()
        assert not panel.isVisible()
        run("Time series panel")
        assert panel.isVisible() and plugin.time_series_panel is panel
        invoke.assert_called_once()
        run("Plot selected objects")
        assert plugin.time_series_panel is panel and invoke.call_count == 2
        assert {path: path.stat().st_mtime_ns for path in plot_dir.glob("*.svg")} == svg_files
        panel.close()
    # Ensure custom order and local visibility survive provider replacement.
    branch, = [n for n in fm.findLayers() if n.name() == "branches"]
    layer = branch.layer()
    layer.renderer().symbol().setColor(QColor("#795101"))
    copy = branch.clone()
    parent = branch.parent()
    parent.removeChildNode(branch)
    parent.insertChildNode(0, copy)
    mesh.children()[1].setItemVisibilityChecked(False)
    mesh.setExpanded(False)
    select(first)
    run("Import results")
    assert layers.results_loaded(first), (reports, notices)
    assert {path: path.stat().st_mtime_ns for path in plot_dir.iterdir()} == svg_files
    assert panel.tabs.count() == 2
    assert fm.children()[0].name() == "results"
    assert fm.children()[1].name() == "branches", [n.name() for n in fm.children()]
    assert fm.children()[1].layer().renderer().symbol().color().name() == "#795101", notices
    assert not mesh.isExpanded() and not mesh.children()[1].itemVisibilityChecked()
    assert other == layers.find_model(project, root / "Other Model/gis")
    manifest_path = saved / "manifest.json"
    previous_manifest = manifest_path.read_bytes()
    mdu = river / "fm/DFM.mdu"
    mdu.write_text(mdu.read_text() + "\n# model change\n")
    open_model(mdu)
    assert manifest_path.read_bytes() != previous_manifest
    assert fm.children()[1].layer().renderer().symbol().color().name() == "#795101"
    assert layers.results_loaded(first) and panel.tabs.count() == 2
    assert {path: path.stat().st_mtime_ns for path in plot_dir.iterdir()} == svg_files
    previous_manifest = manifest_path.read_bytes()
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(mdu), "")):
        run("Open D-HYDRO model")
    assert manifest_path.read_bytes() == previous_manifest
    mark("SVG dock, cached plots and project settings preserved through automatic rebuild and menu reopening")
    external = project.addMapLayer(QgsVectorLayer(fm.children()[1].layer().source(), "external copy", "ogr"))
    select(first)
    run("Rebuild GIS export")
    assert "external copy" in notices[-1], notices
    project.removeMapLayer(external.id())
    package = saved / "model/fm-dfm.gpkg"
    script = ("$file = [IO.File]::Open($env:DHYDRO_TEST_PACKAGE, 'Open', 'Read', 'ReadWrite'); "
              "try { [Console]::WriteLine('ready'); [void][Console]::ReadLine() } finally { $file.Dispose() }")
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    with subprocess.Popen([str(shell), "-NoProfile", "-Command", script],
                          env=dict(os.environ, DHYDRO_TEST_PACKAGE=str(package)),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          creationflags=subprocess.CREATE_NO_WINDOW) as lock:
        try:
            assert lock.stdout.readline().strip() == "ready"
            select(first)
            run("Rebuild GIS export")
            assert "Close the open GeoPackage" in str(reports[-1]), reports
            assert layers.managed_layers(first) and layers.results_loaded(first)
        finally:
            lock.stdin.close()
            lock.wait(timeout=10)
    # Persist custom state and exercise opening from the model with profile settings.
    project.setFileName(str(root / "inspection.qgz"))
    assert project.write()
    assert project.read(str(root / "inspection.qgz"))
    first = layers.find_model(project, saved)
    assert first is not None and layers.results_loaded(first)
    relocated = root / "Saved elsewhere" / "inspection.qgz"
    relocated.parent.mkdir()
    project.setFileName(str(relocated))
    assert project.write()
    assert project.read(str(relocated))
    group = layers.find_model(project, saved)
    assert group is not None
    dialog = dialogs.SettingsDialog(plugin)
    with patch.object(dialogs.QProcess, "startDetached", return_value=True) as start:
        dialog.edit_layout()
        profile_copy = dialogs.layout_file()
        assert profile_copy != DEFAULT_TREE and profile_copy.read_bytes() == DEFAULT_TREE.read_bytes()
        start.assert_called_once_with("notepad.exe", [str(profile_copy)])
        profile_copy.write_text(DEFAULT_TREE.read_text(encoding="utf-8").replace(
            '"branches",', '{ layer = "branches", name = "custom branches" },'), encoding="utf-8")
        open_model(mdu)
        assert plugin.target()[0] == group
        assert all(n.name() != "custom branches" for n in group.findLayers())
        ids = [n.layerId() for n in group.findLayers()]
        project.removeMapLayers(ids)
        group.parent().removeChildNode(group)
        open_model(mdu)
        changed = layers.find_model(project, saved)
        assert any(n.name() == "custom branches" for n in changed.findLayers())
        dialog.default_layout()
        assert dialogs.layout_file() == DEFAULT_TREE and profile_copy.is_file()
    dialog.close()
    QgsSettings().setValue(runtime.SETTING, str(root / "missing.exe"))
    plugin.check_runtime()
    wait_until(lambda: plugin.runtime_text != "Checking runtime…")
    assert not plugin.ready and not plugin.actions["Open D-HYDRO model"].isEnabled()
    assert not layers.results_loaded(changed)
    run("Import results")
    assert layers.results_loaded(changed)
    assert utils.unloadPlugin(plugin_id)
    assert utils.loadPlugin(plugin_id) and utils.startPlugin(plugin_id)
    mark("External duplicate rejected, projects reopened, offline results loaded, configuration edited and plugin reloaded")


def main():
    try:
        def qgis_error(kind, value, tb, message, **kwargs):
            mark(message + "\n" + "".join(traceback.format_exception(kind, value, tb)))

        with patch.object(utils, "showException", qgis_error):
            exercise()
        mark("PASS")
    except Exception:
        mark(traceback.format_exc())
    finally:
        QgsProject.instance().clear()
        QgsProject.instance().setDirty(False)
        QApplication.instance().exit(0)


mark("QGIS startup script loaded")
QTimer.singleShot(0, main)
