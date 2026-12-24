"""Manage profile settings and show CLI reports in native Qt dialogs."""

import shutil
from pathlib import Path

from qgis.PyQt.QtCore import QProcess, Qt
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from qgis.core import QgsApplication, QgsSettings

from . import runtime
from .layer_tree import DEFAULT_TREE, read_layout

LAYOUT_SETTING = "dhydro_tools/layer_tree"


def layout_file():
    configured = QgsSettings().value(LAYOUT_SETTING, "", type=str)
    return Path(configured) if configured else DEFAULT_TREE


def diagnostic_text(report):
    lines = []
    for item in report.get("diagnostics", []):
        context = " · ".join(str(item[key]) for key in ("component", "source", "layer") if item.get(key))
        obj = item.get("object")
        if isinstance(obj, dict):
            context = " · ".join(str(value) for key, value in obj.items() if key != "source_sha256")
        message = item.get("message", item.get("code", ""))
        lines.append(f"{context}\n{message}" if context else message)
    return "\n\n".join(lines)


def _show_file(parent, title, initial, filter_string):
    filename, _ = QFileDialog.getOpenFileName(parent, title, str(initial), filter_string)
    return Path(filename).resolve() if filename else None


class SettingsDialog(QDialog):
    def __init__(self, plugin, *, runtime_only=False):
        super().__init__(plugin.iface.mainWindow())
        self.plugin = plugin
        self.setWindowTitle("D-HYDRO Tools — " + ("Runtime" if runtime_only else "Settings"))
        form = QFormLayout(self)
        self.runtime_path = QLabel()
        self.runtime_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.runtime_status = QLabel()
        self.runtime_status.setTextFormat(Qt.PlainText)
        self.runtime_status.setWordWrap(True)
        self.runtime_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("Runtime", self.runtime_path)
        form.addRow("Status", self.runtime_status)
        self._buttons(form, ("Choose runtime…", self.choose_runtime),
                      ("Use default", self.default_runtime), ("Check again", self.plugin.check_runtime))
        self.config_path = QLabel()
        self.config_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        if not runtime_only:
            form.addRow("Layer tree", self.config_path)
            self._buttons(form, ("Choose file…", self.choose_layout), ("Edit configuration…", self.edit_layout),
                          ("Use default", self.default_layout))
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.close)
        form.addRow(close)
        self.refresh()

    @staticmethod
    def _buttons(form, *actions):
        row = QDialogButtonBox()
        for label, callback in actions:
            button = row.addButton(label, QDialogButtonBox.ActionRole)
            button.clicked.connect(callback)
        form.addRow(row)

    def refresh(self):
        self.runtime_path.setText(str(runtime.executable()))
        self.config_path.setText(str(layout_file()))
        info = self.plugin.runtime_info
        status = self.plugin.runtime_text
        if info and "version" in info:
            status += f"\nVersion {info['version']} · Git {info['commit']}"
            if info.get("dirty"):
                status += " (local changes)"
        self.runtime_status.setText(status)

    def choose_runtime(self):
        filename = _show_file(self, "Choose dhydro-gis", runtime.executable(), "Executable (*.exe)")
        if filename:
            QgsSettings().setValue(runtime.SETTING, str(filename))
            self.plugin.check_runtime()

    def default_runtime(self):
        QgsSettings().remove(runtime.SETTING)
        self.plugin.check_runtime()

    def choose_layout(self):
        filename = _show_file(self, "Choose the layer tree configuration", layout_file(), "TOML (*.toml)")
        if filename:
            # Keep the choice editable even when a file needs to be corrected.
            QgsSettings().setValue(LAYOUT_SETTING, str(filename))
            self.refresh()
            try:
                read_layout(filename)
            except ValueError as error:
                QMessageBox.warning(self, self.windowTitle(), str(error))

    def edit_layout(self):
        path = layout_file()
        try:
            if path == DEFAULT_TREE:
                path = Path(QgsApplication.qgisSettingsDirPath()) / "dhydro_tools" / "layer_tree.toml"
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with path.open("xb") as destination, DEFAULT_TREE.open("rb") as source:
                        shutil.copyfileobj(source, destination)
                except FileExistsError:
                    pass
                QgsSettings().setValue(LAYOUT_SETTING, str(path))
                self.refresh()
            if not QProcess.startDetached("notepad.exe", [str(path)]):
                raise OSError("Could not start Windows Notepad")
        except OSError as error:
            QMessageBox.warning(self, self.windowTitle(), str(error))

    def default_layout(self):
        QgsSettings().remove(LAYOUT_SETTING)
        self.refresh()


class CompareModelsDialog(QDialog):
    LAYERS = (
        ("fou_maximum_velocity_1d_nodes", "FOU maximum velocity 1d nodes"),
        ("fou_maximum_velocity_2d_faces", "FOU maximum velocity 2d faces"),
        ("fou_maximum_waterdepth_2d_faces", "FOU maximum waterdepth 2d faces"),
        ("mesh2d_faces", "2D mesh faces (bed levels)"),
        ("his_maximum_velocity_observation_points", "HIS maximum velocity observation points"),
        ("his_maximum_velocity_structures", "HIS maximum velocity structures"),
        ("map_maximum_waterlevel_1d_nodes", "MAP maximum water level at calculation nodes"),
    )

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("D-HYDRO Tools — Compare models")
        layout = QVBoxLayout(self)
        hint = QLabel("Select two model groups. Values in the second group are subtracted from the first group.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.first_model = QComboBox()
        self.second_model = QComboBox()
        layout.addWidget(QLabel("First model group"))
        layout.addWidget(self.first_model)
        layout.addWidget(QLabel("Second model group (subtracted)"))
        layout.addWidget(self.second_model)
        layout.addWidget(QLabel("Layer to compare (Ctrl-click for multiple)"))
        self.result_layers = QListWidget()
        self.result_layers.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for key, label in self.LAYERS:
            self.result_layers.addItem(label)
            self.result_layers.item(self.result_layers.count() - 1).setData(Qt.UserRole, key)
        layout.addWidget(self.result_layers)
        self.selected = QLabel("No layer selected.")
        self.selected.setTextFormat(Qt.PlainText)
        self.selected.setWordWrap(True)
        layout.addWidget(self.selected)
        self.result_layers.currentItemChanged.connect(self._set_selection)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.compare = QPushButton("Compare")
        buttons.addButton(self.compare, QDialogButtonBox.ActionRole)
        self.loading = QLabel("Loading…")
        self.loading.setVisible(False)
        layout.addWidget(self.loading)
        self.compare.setEnabled(False)
        self.first_model.currentIndexChanged.connect(self._update_compare_enabled)
        self.second_model.currentIndexChanged.connect(self._update_compare_enabled)
        self.result_layers.currentRowChanged.connect(self._update_compare_enabled)
        self.result_layers.setCurrentRow(0)
        close = buttons
        close.rejected.connect(self.close)
        layout.addWidget(close)

    def set_models(self, groups, first=None):
        first_label = self.first_model.currentText()
        second_label = self.second_model.currentText()
        self.first_model.clear()
        self.second_model.clear()
        for label, group in groups:
            self.first_model.addItem(label, group)
            self.second_model.addItem(label, group)
        if first is not None:
            selected = self.first_model.findData(first)
            if selected >= 0:
                self.first_model.setCurrentIndex(selected)
                self.second_model.setCurrentIndex(1 if selected == 0 and self.second_model.count() > 1 else 0)
        elif first_label:
            selected = self.first_model.findText(first_label)
            if selected >= 0:
                self.first_model.setCurrentIndex(selected)
        elif self.first_model.count():
            self.first_model.setCurrentIndex(0)
        if second_label:
            selected = self.second_model.findText(second_label)
            if selected >= 0:
                self.second_model.setCurrentIndex(selected)
        if self.second_model.count() > 1 and self.second_model.currentIndex() == self.first_model.currentIndex():
            self.second_model.setCurrentIndex((self.first_model.currentIndex() + 1) % self.second_model.count())
        self._update_compare_enabled()

    def selected_groups(self):
        return self.first_model.currentData(), self.second_model.currentData()

    def selected_layer(self):
        item = self.result_layers.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def selected_layers(self):
        return [item.data(Qt.UserRole) for item in self.result_layers.selectedItems()]

    def _set_selection(self, current, _previous):
        selected = self.result_layers.selectedItems()
        if not selected:
            self.selected.setText("No layer selected.")
        elif len(selected) == 1:
            self.selected.setText(f"Selected: {selected[0].text()}")
        else:
            self.selected.setText(f"Selected {len(selected)} layers.")

    def _update_compare_enabled(self):
        first, second = self.selected_groups()
        self.compare.setEnabled(
            first is not None and second is not None and first is not second and bool(self.selected_layers())
        )

    def set_busy(self, busy):
        self.loading.setVisible(busy)
        self.first_model.setEnabled(not busy)
        self.second_model.setEnabled(not busy)
        self.result_layers.setEnabled(not busy)
        if busy:
            self.compare.setEnabled(False)
        else:
            self._update_compare_enabled()
