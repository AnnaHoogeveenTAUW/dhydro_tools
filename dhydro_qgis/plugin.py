"""Connect the D-HYDRO GIS workflow to the QGIS toolbar."""

import json
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from qgis.PyQt import sip
from qgis.PyQt.QtCore import QRect, Qt
from qgis.PyQt.QtGui import QColor, QIcon, QPainter
from qgis.PyQt.QtWidgets import (
    QAction, QFileDialog, QHBoxLayout, QLabel, QMenu, QMessageBox, QProgressBar, QToolButton, QWidget,
)
from qgis.core import QgsCoordinateTransform, QgsCsException, QgsProject, QgsRectangle, QgsVariantUtils
from qgis.gui import QgsCustomDropHandler, QgsProjectionSelectionDialog
from qgis.utils import pluginMetadata

from . import project as layers
from . import runtime
from .catalog import has_result_maps, plot_selection, read_catalog
from .dialogs import SettingsDialog, diagnostic_text, layout_file
from .layer_tree import build_tree, layer_key, product_role, read_layout
from .time_series_panel import TimeSeriesPanel

TITLE = "D-HYDRO Tools"
ICON = Path(__file__).with_name("icon.svg")


class ModelDropHandler(QgsCustomDropHandler):
    def __init__(self, plugin):
        super().__init__()
        self.plugin = plugin

    def handleFileDrop(self, file):
        path = Path(file)
        if path.suffix.lower() == ".xml":
            try:
                with path.open("rb") as stream:
                    _, root = next(ElementTree.iterparse(stream, events=("start",)))
                    if root.tag not in ("dimrConfig", "{http://schemas.deltares.nl/dimr}dimrConfig"):
                        return False
            except (OSError, ElementTree.ParseError, StopIteration):
                return False
        elif path.suffix.lower() != ".mdu":
            return False
        self.plugin._guard(lambda: self.plugin.open_model(path))
        return True


class DHydroPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.project = QgsProject.instance()
        self.view = iface.layerTreeView()
        self.actions = {}
        self.running = {}
        self.dialog = None
        self.time_series_panel = None
        self.runtime_info = None
        self.runtime_text = "Checking runtime…"
        self._probe = 0
        self._project_revision = 0
        self._startup_pending = False
        self.active = False

    def initGui(self):
        self.active = True
        self.button = QToolButton()
        self.button.setObjectName("dhydroToolsButton")
        self.button.setText(TITLE)
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.button.setPopupMode(QToolButton.InstantPopup)
        self.menu = QMenu(self.button)
        self.menu.setToolTipsVisible(True)
        self.button.setMenu(self.menu)
        self.menu.aboutToShow.connect(self.update_actions)
        for label, callback in (
            ("Open D-HYDRO model", self.open_model),
            ("Validate GIS export", self.validate),
            ("Rebuild GIS export", self.rebuild),
            ("Import results", self.import_results),
            ("Plot selected objects", self.plot),
            ("Time series panel", self.show_time_series_panel),
            ("Runtime", lambda: self.settings(runtime_only=True)),
            ("Settings", self.settings),
            ("About D-HYDRO Tools", self.about),
        ):
            action = QAction(label, self.menu)
            action.triggered.connect(lambda checked=False, run=callback: self._guard(run))
            self.menu.addAction(action)
            self.actions[label] = action
        self.toolbar_action = self.iface.addToolBarWidget(self.button)
        window = self.iface.mainWindow()
        self.operation_status = QWidget(window)
        self.operation_status.setObjectName("dhydroOperationStatus")
        status_layout = QHBoxLayout(self.operation_status)
        status_layout.setContentsMargins(2, 0, 4, 0)
        self.operation_label = QLabel()
        status_layout.addWidget(self.operation_label)
        busy = QProgressBar()
        busy.setRange(0, 0)
        busy.setTextVisible(False)
        busy.setFixedWidth(72)
        busy.setAccessibleName("D-HYDRO Tools operation progress")
        status_layout.addWidget(busy)
        window.statusBar().addPermanentWidget(self.operation_status)
        self.operation_status.hide()
        self.drop_handler = ModelDropHandler(self)
        self.iface.registerCustomDropHandler(self.drop_handler)
        self.selection = self.view.selectionModel()
        self.selection.currentChanged.connect(self.update_actions)
        self.project.cleared.connect(self._project_changed)
        self.project.fileNameChanged.connect(self._save_manifest_paths)
        if self.iface.mainWindow().isVisible():
            self.check_runtime()
        else:
            # QGIS processes Qt events while it restores plugins. A completed
            # runtime process must not call into QGIS during that startup phase.
            self._startup_pending = True
            self._runtime_status(None, self.runtime_text, None)
            self.iface.initializationCompleted.connect(self._start_runtime)

    def _start_runtime(self):
        self.iface.initializationCompleted.disconnect(self._start_runtime)
        self._startup_pending = False
        self.check_runtime()

    def unload(self):
        self.active = False
        if self._startup_pending:
            self.iface.initializationCompleted.disconnect(self._start_runtime)
            self._startup_pending = False
        self.selection.currentChanged.disconnect(self.update_actions)
        self.project.cleared.disconnect(self._project_changed)
        self.project.fileNameChanged.disconnect(self._save_manifest_paths)
        self.iface.unregisterCustomDropHandler(self.drop_handler)
        self.iface.removeToolBarIcon(self.toolbar_action)
        self.toolbar_action.deleteLater()
        self.iface.mainWindow().statusBar().removeWidget(self.operation_status)
        self.operation_status.deleteLater()
        if self.dialog is not None:
            self.dialog.close()
        if self.time_series_panel is not None:
            self.iface.removeDockWidget(self.time_series_panel)
            self.time_series_panel.deleteLater()
            self.time_series_panel = None

    def _project_changed(self):
        self._project_revision += 1
        if self.time_series_panel is not None:
            self.time_series_panel.set_plots(None, details="Select objects in a model layer to plot their time series.")
        self.update_actions()

    def _save_manifest_paths(self):
        layers.save_manifest_paths(self.project)

    def _guard(self, operation):
        try:
            operation()
        except (OSError, ValueError, KeyError) as error:
            self.message(str(error), warning=True)

    def message(self, message, *, warning=False):
        if self.active:
            bar = self.iface.messageBar()
            show = bar.pushWarning if warning else bar.pushSuccess
            show(TITLE, message)

    @property
    def ready(self):
        return self.runtime_info is not None

    def check_runtime(self):
        self._probe += 1
        request = self._probe
        self._runtime_status(None, "Checking runtime…", None)

        def finish(report, code, error):
            if request != self._probe or not self.active:
                return
            if error is None and code == 0 and report.get("status") == "ready" and report.get("protocol") == 1:
                capabilities = report.get("capabilities")
                if (isinstance(capabilities, list) and all(isinstance(item, str) for item in capabilities)
                        and runtime.CAPABILITIES <= set(capabilities)
                        and isinstance(report.get("version"), str)
                        and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", str(report.get("commit")))):
                    self._runtime_status(report, "Runtime ready", True)
                    return
            message = error or diagnostic_text(report or {}) or "Incompatible D-HYDRO Tools runtime."
            self._runtime_status(None, message, False)

        try:
            runtime.start(["runtime"], finish, timeout=15000)
        except (OSError, ValueError, RuntimeError) as error:
            finish(None, -1, str(error))

    def _runtime_status(self, info, message, state):
        self.runtime_info = info
        self.runtime_text = message
        pixmap = QIcon(str(ICON)).pixmap(24, 24)
        glyph = "✓" if state is True else "!" if state is False else "…"
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        color = "#267447" if state is True else "#a94c08" if state is False else "#606060"
        painter.setBrush(QColor(color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(11, 11, 13, 13)
        painter.setPen(QColor("white"))
        font = painter.font()
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRect(11, 11, 13, 13), Qt.AlignCenter, glyph)
        painter.end()
        icon = QIcon(pixmap)
        self.button.setIcon(icon)
        self.button.setToolTip(message)
        self.actions["Runtime"].setIcon(icon)
        self.actions["Runtime"].setText("Runtime")
        self.actions["Runtime"].setStatusTip(message)
        self.actions["Runtime"].setToolTip(message)
        if self.dialog is not None:
            self.dialog.refresh()
        self.update_actions()

    def target(self):
        node = self.view.currentNode()
        if hasattr(node, "layer") and not node.customProperty(layers.LAYER):
            return None, None
        group = layers.model_group(node)
        return (group, layers.export_directory(self.project, group)) if group is not None else (None, None)

    def update_actions(self, *args):
        if not self.active:
            return
        group, directory = self.target()
        available = group is not None and directory not in self.running
        self.actions["Open D-HYDRO model"].setEnabled(self.ready)
        for name in ("Validate GIS export", "Rebuild GIS export", "Plot selected objects"):
            self.actions[name].setEnabled(self.ready and available)
        self.actions["Plot selected objects"].setEnabled(self.ready and available and self._active_node() is not None)
        self.actions["Import results"].setEnabled(available)

    def _active_node(self):
        node = self.view.currentNode()
        if node is not None and node.customProperty(layers.LAYER) and hasattr(node, "layer"):
            return node
        return None

    def settings(self, *, runtime_only=False):
        self.dialog = SettingsDialog(self, runtime_only=runtime_only)
        self.dialog.exec()
        self.dialog.deleteLater()
        self.dialog = None

    def about(self):
        about = escape(pluginMetadata(__package__, "about"))
        repository = escape(pluginMetadata(__package__, "repository"))
        tracker = escape(pluginMetadata(__package__, "tracker"))
        QMessageBox.about(
            self.iface.mainWindow(), TITLE,
            f"<p>{about}</p>"
            f'<p><a href="{repository}">Repository</a> · <a href="{tracker}">Issue tracker</a></p>',
        )

    def _update_progress(self):
        self.operation_status.setVisible(bool(self.running))
        if self.running:
            title, _ = next(reversed(self.running.values()))
            more = f" (+{len(self.running) - 1})" if len(self.running) > 1 else ""
            self.operation_label.setText(f"{TITLE} · {title}…{more}")
            self.operation_status.setToolTip("\n".join(
                f"{name} · {directory}" + (f"\n{detail}" if detail else "")
                for directory, (name, detail) in self.running.items()
            ))

    def _run(self, arguments, directory, callback, *, cleanup=None, restore_on_unload=False):
        if directory in self.running:
            raise ValueError(f"An operation is already running for {directory}.")
        revision = self._project_revision
        title = {
            "prepare": "Prepare GIS export", "validate": "Validate export",
            "rebuild": "Rebuild export", "plot": "Plot time series",
        }[arguments[0]]
        if arguments[0] == "rebuild" and "--results" in arguments:
            title = "Build result maps"
        self.running[directory] = title, ""
        self._update_progress()
        self.update_actions()
        finished = False

        def progress(message):
            if self.active and not finished:
                self.running[directory] = title, message
                self._update_progress()

        def finish(report, code, error):
            nonlocal finished
            if finished:
                return
            finished = True
            self.running.pop(directory, None)
            if self.active:
                self._update_progress()
                self.update_actions()
            if cleanup:
                cleanup()
            if (self.active or restore_on_unload) and revision == self._project_revision:
                self._guard(lambda: callback(report or {}, code, error))

        try:
            runtime.start(arguments, finish, progress=progress)
        except (OSError, ValueError, RuntimeError) as error:
            finish(None, -1, str(error))

    def _report(self, title, report, error=None):
        status = report.get("status", "complete").replace("_", " ").capitalize()
        box = QMessageBox(self.iface.mainWindow())
        box.setWindowTitle(f"{TITLE} — {title}")
        box.setTextFormat(Qt.PlainText)
        warnings = [item["message"] for item in report.get("diagnostics", [])
                    if item.get("category") == "warning"]
        warning = warnings or error or status in {"Invalid", "Occupied", "Unavailable", "Ambiguous"}
        box.setIcon(QMessageBox.Warning if warning else QMessageBox.Information)
        box.setText(error or (warnings[0] if warnings else status))
        details = diagnostic_text(report)
        if details:
            box.setDetailedText(details)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()

    def _confirm(self, text):
        return QMessageBox.question(self.iface.mainWindow(), TITLE, text) == QMessageBox.Yes

    def _config(self):
        return read_layout(layout_file())

    def open_model(self, path=None):
        if not self.ready:
            self.message("A working runtime is required to open a D-HYDRO model.", warning=True)
            return
        if path is None:
            name, _ = QFileDialog.getOpenFileName(self.iface.mainWindow(), "Open D-HYDRO model",
                                                  "", "D-HYDRO models (*.mdu *.xml)")
            if not name:
                return
            path = Path(name)
        path = Path(path).resolve()
        self._config()
        self._prepare_model(path)

    def _prepare_model(self, path, crs=None):
        arguments = ["prepare", path] + (["--crs", crs] if crs else [])

        def finish(report, error):
            if not error and report.get("status") in {"current", "unverified", "created", "rebuilt"}:
                self._open_published(Path(report["directory"]))
                diagnostics = [d for d in report["diagnostics"] if d["code"] != "dirty_checkout"]
                if diagnostics:
                    self._report("Open model", dict(report, diagnostics=diagnostics))
            elif not crs and "source CRS is unknown" in diagnostic_text(report):
                dialog = QgsProjectionSelectionDialog(self.iface.mainWindow())
                dialog.setMessage("Select the coordinate reference system used by the source model.")
                if dialog.exec() and dialog.crs().isValid():
                    self._prepare_model(path, dialog.crs().authid() or dialog.crs().toWkt())
            else:
                self._report("Open model", report, error)

        def prepared(report, code, error):
            if not error and report.get("status") == "rebuild_required":
                directory = Path(report["directory"])
                group = layers.find_model(self.project, directory)
                self._replace_layers(group, directory, report["previous"], arguments, finish)
            else:
                finish(report, error)

        self._run([*arguments, "--defer-rebuild"], path, prepared)

    def _open_published(self, directory):
        config = self._config()
        group = layers.find_model(self.project, directory)
        if group is None:
            manifest = read_catalog(directory)
            tree = build_tree(config, manifest, directory)
            if not tree.children:
                raise ValueError(f"No available layers match {layout_file()}.")
            first = not self.project.mapLayers()
            group = layers.add_layers(self.project, directory, tree)
            layers.add_relations(self.project, directory, group, manifest)
            if first:
                self._zoom(group)
        self.view.setCurrentNode(group)
        return group

    def _zoom(self, group):
        canvas = self.iface.mapCanvas()
        extent = QgsRectangle()
        for node in group.findLayers():
            layer = node.layer()
            if layer.isSpatial() and layer.crs().isValid():
                transform = QgsCoordinateTransform(layer.crs(), canvas.mapSettings().destinationCrs(), self.project)
                try:
                    extent.combineExtentWith(transform.transformBoundingBox(layer.extent()))
                except QgsCsException:
                    continue
        if not extent.isEmpty():
            extent.scale(1.05)
            canvas.setExtent(extent)
            canvas.refresh()

    def validate(self):
        _, directory = self.target()
        self._run(["validate", directory], directory,
                  lambda report, code, error: self._report("Validation", report, error))

    def import_results(self):
        group, directory = self.target()
        config, manifest = self._config(), read_catalog(directory)
        if not has_result_maps(manifest):
            if not self.ready:
                self.message("A working runtime is required to build result maps.", warning=True)
                return
            self.rebuild(results=True)
            return
        tree = build_tree(config, manifest, directory, results=True)
        layers.add_layers(self.project, directory, tree, group, include=lambda item: product_role(item) == "results")
        layers.add_relations(self.project, directory, group, manifest)
        if not layers.results_loaded(group):
            self.message(f"No result layers match {layout_file()}.", warning=True)
        elif manifest.get("diagnostics"):
            self._report("Result maps", {"status": "results loaded", "diagnostics": manifest["diagnostics"]})
        else:
            self.message("Result maps loaded.")

    def rebuild(self, *, results=False):
        group, directory = self.target()
        previous = read_catalog(directory, require_files=False)
        action = "Rebuild with result maps" if results else "Rebuild GIS export"

        def finish(report, error):
            if error or report.get("diagnostics"):
                self._report(action, report, error)
            else:
                self.message("GIS export rebuilt.")

        arguments = ["rebuild", directory] + (["--results"] if results else [])
        self._replace_layers(group, directory, previous, arguments, finish, confirm=action, results=results)

    def _replace_layers(self, group, directory, previous, arguments, finish, *, confirm=None, results=False):
        if directory in self.running:
            raise ValueError(f"An operation is already running for {directory}.")
        config = self._config()
        blocker = layers.rebuild_blocker(self.project, group, directory, previous)
        if blocker:
            raise ValueError(blocker)
        if confirm and not self._confirm(f"{confirm} in {directory}?\n\n"
                                         "The managed layers will close temporarily. Only verified plots are kept."):
            return
        show_results = results or group is not None and layers.results_loaded(group)
        states = layers.detach_layers(self.project, group) if group is not None else []
        old_keys = {layer_key(layer) for layer in previous["layers"]} if states else set()

        def rebuilt(report, code, error):
            success = not error and (code == 0 or report.get("status") == "unverified")
            if group is not None and (sip.isdeleted(group) or group.parent() is None):
                return
            if (directory / ".dhydro-previous").exists():
                self.message("Publication was interrupted. Open the model again to recover.", warning=True)
                return
            manifest = read_catalog(directory) if success else previous
            panel = self.time_series_panel
            if success and panel is not None and panel.directory == directory:
                saved_plots = {(p["path"], p.get("plot_sha256")): p for p in manifest["products"] if p["kind"] == "plot"}
                retained = [saved_plots[key] for p in panel.products
                            if (key := (p["path"], p.get("plot_sha256"))) in saved_plots]
                if len(retained) < len(panel.products):
                    panel.set_plots(directory, retained, "Select objects to regenerate time series removed by the rebuild.")
                else:
                    panel.products = retained
            if group is not None:
                for notice in layers.restore_layers(self.project, group, directory, manifest, states):
                    self.message(notice, warning=True)
                if success:
                    tree = build_tree(config, manifest, directory, results=show_results)

                    def include(record):
                        return layer_key(record) not in old_keys or results and product_role(record) == "results"

                    layers.add_layers(self.project, directory, tree, group, include=include)
                    layers.remove_empty_groups(group)
                layers.add_relations(self.project, directory, group, manifest)
            if self.active:
                finish(report, error)

        self._run(arguments, directory, rebuilt, restore_on_unload=True)

    def show_time_series_panel(self):
        if self.time_series_panel is None:
            self.time_series_panel = TimeSeriesPanel(self.iface.mainWindow())
            self.iface.addDockWidget(Qt.RightDockWidgetArea, self.time_series_panel)
        self.time_series_panel.show()
        self.time_series_panel.raise_()
        return self.time_series_panel

    def plot(self):
        _, directory = self.target()
        node = self._active_node()
        manifest = read_catalog(directory)
        record = next((item for item in manifest["layers"] if item["id"] == node.customProperty(layers.LAYER)), {})
        selector = record.get("plot_selector")
        if not selector:
            raise ValueError("This layer has no plot selector. Rebuild older exports to add available selectors.")
        layer = node.layer()
        if not layer.selectedFeatureCount():
            raise ValueError("Select objects in the active layer first.")
        objects, issues = [], []
        fields = selector["id_fields"].values() if "id_fields" in selector else selector["row_fields"]
        for feature in layer.getSelectedFeatures():
            try:
                values = {key: None if QgsVariantUtils.isNull(feature[key]) else feature[key] for key in fields}
                objects.append(plot_selection(selector, values))
            except (ValueError, KeyError) as error:
                issues.append({"message": f"{layer.name()} · feature {feature.id()}\n{error}"})
        panel = self.show_time_series_panel()
        if not objects:
            panel.set_plots(directory, details=diagnostic_text({"diagnostics": issues}))
            return
        panel.set_plots(directory, details="Preparing time series…")
        temp = TemporaryDirectory(prefix="dhydro-selection-")
        path = Path(temp.name) / "selection.json"
        path.write_text(json.dumps(objects), encoding="utf-8")

        def plotted(report, code, error):
            if panel.directory != directory:
                return
            report["diagnostics"] = issues + report.get("diagnostics", [])
            details = "\n\n".join(item for item in (error, diagnostic_text(report)) if item)
            products = report.get("products", [])
            panel.set_plots(directory, products, details or ("" if products else "No time series available."))

        self._run(["plot", directory, "--objects", path], directory, plotted, cleanup=temp.cleanup)
