import sqlite3
from contextlib import closing
from copy import deepcopy
from importlib.resources import files
from itertools import pairwise
from xml.etree import ElementTree as ET

import numpy as np

# QGIS Spectral sampled from low (blue) to high (red).
_SPECTRAL = (
    "43,131,186", "100,171,176", "157,211,166", "199,232,173", "236,247,185",
    "255,237,170", "254,201,128", "249,157,89", "232,91,59", "215,25,28",
)


def _bed_level_qml(qml, bed_levels, *, field="bed_level"):
    root = ET.fromstring(qml)
    template = root.find(f"./renderer-v2/symbols/symbol[@name='{field}']")
    if template is None:  # A user-supplied style is already complete.
        return qml
    symbols = root.find("./renderer-v2/symbols")
    rules = root.find("./renderer-v2/rules")
    symbols.remove(template)
    values = np.asarray(bed_levels, dtype=float)
    valid = values[np.isfinite(values)]
    if not valid.size:
        return ET.tostring(root, encoding="unicode")

    breaks = np.quantile(valid, np.arange(11) / 10)
    # Keep the first upper bound even when a quantile coincides with the minimum.
    upper_bounds = np.unique(breaks[1:])
    if len(upper_bounds) == 1 and breaks[0] < upper_bounds[0]:
        upper_bounds = np.array([breaks[0], upper_bounds[0]])
    colors = np.linspace(0, len(_SPECTRAL) - 1, len(upper_bounds)).round().astype(int)
    for i, (low, high) in enumerate(pairwise([breaks[0], *upper_bounds])):
        lower_op = ">=" if i == 0 else ">"
        expression = f'"{field}" {lower_op} {float(low)!r} AND "{field}" <= {float(high)!r}'
        label = f"{low:.6g} – {high:.6g}" if low != high else f"{low:.6g}"
        rules.insert(i, ET.Element("rule", symbol=str(i), filter=expression, label=label))
        symbol = deepcopy(template)
        symbol.set("name", str(i))
        if len(upper_bounds) > 1:
            symbol.find(".//Option[@name='color']").set("value", f"{_SPECTRAL[colors[i]]},255")
        symbols.append(symbol)
    return ET.tostring(root, encoding="unicode")


def write_styles(path, layer_styles, bed_levels=None):
    """Embed the bundled QML for each layer as its default GeoPackage style."""
    qml_by_layer = {}
    for layer, fallback in layer_styles.items():
        qml = bundled_qml(f"{layer}.qml", fallback)
        if layer == "mesh2d_faces":
            qml = _bed_level_qml(qml, bed_levels)
        qml_by_layer[layer] = qml
    write_qml_styles(path, qml_by_layer, description="D-HYDRO model inspection")


def bundled_qml(name, fallback=None):
    styles = files("dhydro_tools").joinpath("styles")
    resource = styles.joinpath(name)
    if fallback is not None and not resource.is_file():
        resource = styles.joinpath(fallback)
    return resource.read_text(encoding="utf-8")


def write_qml_styles(path, layer_styles, *, description):
    """Save resolved QML documents as the default styles for their layers."""
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""
            CREATE TABLE layer_styles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                f_table_catalog TEXT,
                f_table_schema TEXT,
                f_table_name TEXT,
                f_geometry_column TEXT,
                styleName TEXT,
                styleQML TEXT,
                styleSLD TEXT,
                useAsDefault BOOLEAN,
                description TEXT,
                owner TEXT,
                ui TEXT,
                update_time DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )
        """)
        connection.execute("""
            INSERT INTO gpkg_contents (table_name, data_type, identifier, description)
            VALUES ('layer_styles', 'attributes', 'layer_styles', 'QGIS layer styles')
        """)
        for layer, qml in layer_styles.items():
            geometry_column, = connection.execute(
                "SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?",
                (layer,),
            ).fetchone()
            connection.execute("""
                INSERT INTO layer_styles (
                    f_table_catalog, f_table_schema, f_table_name, f_geometry_column,
                    styleName, styleQML, useAsDefault, description
                )
                VALUES ('', '', ?, ?, ?, ?, 1, ?)
            """, (layer, geometry_column, layer, qml, description))
