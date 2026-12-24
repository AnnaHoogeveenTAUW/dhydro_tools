"""Describe exported products and check the versioned GIS consumer contract."""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from pyogrio import read_info

from ._gis_publish import _check_path, product_path
from ._gis_sources import diagnostic, export_scope


def write(directory, manifest):
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read(directory, *, previous=False):
    backup = directory / ".dhydro-previous"
    _check_path(backup)
    if backup.exists() and not previous:
        raise ValueError(f"Publication interrupted in {directory}. Run rebuild to recover.")
    snapshot = backup / "manifest.json"
    _check_path(snapshot)
    path = snapshot if previous and snapshot.exists() else directory / "manifest.json"
    _check_path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("Unsupported GIS manifest version")
    for key, typ in (("generator", dict), ("entrypoint", str), ("options", dict), ("components", list),
                     ("couplings", list), ("sources", dict), ("references", list), ("products", list),
                     ("layers", list), ("groups", list), ("diagnostics", list)):
        if not isinstance(document.get(key), typ):
            raise ValueError(f"Invalid manifest field: {key}")
    scope = export_scope(document["entrypoint"])
    if "export_scope" in document and document["export_scope"] != scope:
        raise ValueError("GIS export scope does not match the recorded entrypoint")
    model_directory = document.get("model_root")
    if model_directory is not None:
        if not isinstance(model_directory, str) or not model_directory:
            raise ValueError("Invalid manifest field: model_root")
        # A detached GIS directory can be opened without access to any source volume.
        base = Path(os.path.abspath(directory / model_directory))
        entry = Path(os.path.abspath(directory / document["entrypoint"]))
        if base not in entry.parents or (scope == "dimr" and base != entry.parent):
            raise ValueError("Recorded entrypoint is outside its model root")
    generator = document["generator"]
    if not (isinstance(generator.get("version"), str) and type(generator.get("dirty")) is bool
            and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", str(generator.get("commit")))):
        raise ValueError("Invalid generator identity in GIS manifest")
    # Older v1 exports always included available simulation results.
    results = document["options"].setdefault("results", True)
    if type(results) is not bool:
        raise ValueError("Invalid GIS export option: results")
    result_paths = {path for component in document["components"] for path in component.get("results", {}).values()}
    for source, record in document["sources"].items():
        if not isinstance(record, dict) or record.get("state") not in ("available", "missing", "unavailable"):
            raise ValueError(f"Invalid source record: {source}")
        if type(record.get("inventory_only", False)) is not bool:
            raise ValueError(f"Invalid inventory_only flag for source: {source}")
        if record.get("inventory_only"):
            if results or source not in result_paths or record["sha256"] is not None:
                raise ValueError(f"Invalid inventory-only result: {source}")
        elif record["state"] == "available" and not re.fullmatch("[a-f0-9]{64}", str(record.get("sha256"))):
            raise ValueError(f"Invalid SHA-256 for source: {source}")
    for reference in document["references"]:
        if reference["target"] not in document["sources"] or reference["owner"] not in document["sources"]:
            raise ValueError(f"Unknown source reference: {reference}")
        target = document["sources"][reference["target"]]
        if target.get("inventory_only") and reference["role"] not in ("map", "fou", "his"):
            raise ValueError(f"Model input is marked inventory-only: {reference['target']}")
    seen = set()
    for product in document["products"]:
        path = product_path(directory, product["path"])
        if path in seen:
            raise ValueError(f"Duplicate GIS product: {path}")
        seen.add(path)
        if product["kind"] == "geopackage":
            if path.parent not in (directory / "model", directory / "results") or path.suffix != ".gpkg":
                raise ValueError(f"Invalid managed GeoPackage path: {path}")
        elif product["kind"] == "plot":
            if (path.parent != directory / "plots" or path.suffix not in (".png", ".svg")
                    or product["source"] not in document["sources"]):
                raise ValueError(f"Invalid plot path: {path}")
            if not re.fullmatch("[a-f0-9]{64}", str(product.get("source_sha256"))):
                raise ValueError(f"Invalid result checksum for plot: {path}")
        else:
            raise ValueError(f"Invalid product kind: {product['kind']}")
    return document


def quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def _connect_readonly(path):
    uri = path.as_uri()
    # Keep the UNC server in the file path and use an empty SQLite URI authority.
    if not uri.startswith("file:///"):
        uri = "file:////" + uri.removeprefix("file://")
    return sqlite3.connect(uri + "?mode=ro", uri=True)


def tables(path):
    with closing(_connect_readonly(path)) as db:
        return [r[0] for r in db.execute(
            "SELECT table_name FROM gpkg_contents WHERE table_name != 'layer_styles' ORDER BY table_name"
        )]


def _keys(name, fields):
    if name == "observation_points":
        return ["name"]
    if name == "exchanges":
        return ["coupling", "source", "target"]
    for keys in (("structure_type", "structure_id"), ("station_id",), ("id",), ("link_id",),
                 ("node_id",), ("branch_id",), ("name",), ("element_id",), ("source_index",)):
        if all(key in fields for key in keys):
            return list(keys)
    return []


def describe(manifest, root, relative, component, group):
    path = root / relative
    manifest["products"].append(dict(kind="geopackage", path=relative, component=component))
    layer_ids = []
    for name in tables(path):
        info = read_info(path, layer=name)
        fields = list(info["fields"])
        keys = _keys(name, fields)
        layer = dict(id=f"{relative}/{name}", product=relative, name=name, component=component,
                     geometry=info["geometry_type"], crs=info["crs"], fields=fields,
                     key_fields=keys, label_field=next((k for k in ("name", "long_name", *keys) if k in fields), None),
                     units={f: f + "_units" for f in fields if f + "_units" in fields})
        if "max_velocity_m_s" in fields:
            layer["units"]["max_velocity_m_s"] = "m/s"
        if "max_waterdepth_m" in fields:
            layer["units"]["max_waterdepth_m"] = "m"
        if "max_water_level_m" in fields:
            layer["units"]["max_water_level_m"] = "m"
        if name in ("branches", "computational_nodes", "mesh2d_faces", "links_1d2d"):
            network = next((r["target"] for r in manifest["references"]
                            if r["component"] == component and r["role"] == "netfile"), None)
            if network is not None:
                layer.update(source=network, source_sha256=manifest["sources"][network]["sha256"])
            if "source_index" in fields:
                layer["index_fields"] = ["source_index"]
        kind = name.partition("_")[0]
        if group == "Model":
            selectors = {
                "observation_points": {"station": "name"},
                "computational_nodes": {"node_id": "node_id"},
                "mesh2d_faces": {"face_id": "element_id"},
            }
            selector = selectors.get(name)
            if name.startswith("structures_"):
                selector = {"structure": "id", "structure_type": "type"}
            if selector and set(selector.values()) <= set(fields):
                layer["plot_selector"] = {"component": component, "id_fields": selector}
                if "node_id" in selector or "face_id" in selector:
                    layer["plot_selector"]["native_id_only"] = True
        if kind in ("map", "fou", "his"):
            source = next(c["results"][kind] for c in manifest["components"] if c["id"] == component)
            layer.update(source=source, source_sha256=manifest["sources"][source]["sha256"])
            if kind != "fou":
                layer["index_fields"] = (["structure_type", "source_index"]
                                         if "structure_type" in fields else ["source_index"])
                layer["plot_selector"] = {"component": component, "layer": name,
                                          "source_sha256": layer["source_sha256"],
                                          "row_fields": layer["index_fields"]}
        manifest["layers"].append(layer)
        layer_ids.append(layer["id"])
    manifest["groups"].append(dict(name=group, component=component, layers=layer_ids))


def _relation_fields(layer, layers):
    name = layer["name"]
    if name == "map_maximum_waterlevel_1d_nodes":
        return ["node_id"], ["node_id"], [m for m in layers if m["name"] == "computational_nodes"]
    if name == "his_maximum_velocity_observation_points":
        return ["station_id"], ["name"], [m for m in layers if m["name"] == "observation_points"]
    if name.startswith("his_maximum_velocity_structure"):
        return ["structure_type", "structure_id"], ["type", "id"], [
            m for m in layers if m["name"].startswith("structures_")]
    if "element_id" in layer["fields"]:
        if name.endswith("_1d_nodes"):
            return ["element_id"], ["node_id"], [m for m in layers if m["name"] == "computational_nodes"]
    return None


def _key_rows(root, layer, fields):
    columns = ", ".join(quote(k) for k in fields)
    with closing(_connect_readonly(root / layer["product"])) as db:
        rows = db.execute(f"SELECT {columns} FROM {quote(layer['name'])}")
        for row in rows:
            if len(fields) == 2:
                yield str(row[0]).casefold(), row[1]
            else:
                yield tuple(row)


def _describe_faces(manifest, layer, target, report):
    layer["face_matching"] = report
    counts = report["matched_by"]
    matched = sum(counts.values())
    context = dict(component=layer["component"], layer=layer["name"], source=layer["source"])
    if target:
        context.update(model_source=target["source"], model_layer=target["name"])
    layer["relations"] = []
    if matched:
        key = next((field for field in ("element_id", "global_id") if counts[field] == report["result_faces"]), None)
        layer["relations"].append(dict(layer=target["id"], from_fields=[key or "model_face_index"],
                                       to_fields=[key or "source_index"], match="unique_within_component"))
    if counts["polygon"] or counts["global_id"]:
        methods = ", ".join(f"{n} by {k}" for k, n in counts.items() if n)
        message = f"Matched {matched} model cells ({methods})."
        absent = [key for key in ("element_id", "global_id")
                  if report["keys"][key]["model_missing"] == report["model_faces"]
                  and report["keys"][key]["result_missing"] == report["result_faces"]]
        if absent:
            message += f" Missing on both meshes: {', '.join(absent)}."
        manifest["diagnostics"].append(diagnostic("face_relation", message,
                                                  category="info", **context))
    if report["unresolved"]:
        reasons = []
        if not target:
            reasons.append("no model face layer")
        for field in ("element_id", "global_id"):
            stats = report["keys"][field]
            reasons.append(f"{field}: missing on model/result {stats['model_missing']}/{stats['result_missing']}, "
                           f"non-unique on model/result {stats['model_non_unique']}/{stats['result_non_unique']}, "
                           f"result IDs absent from model {stats['result_without_counterpart']}")
        if not report["same_crs"]:
            reasons.append("polygon comparison requires a common CRS")
        elif "polygon" in report["keys"]:
            stats = report["keys"]["polygon"]
            reasons.append(f"polygons: {stats['result_without_counterpart']} without exact counterpart, "
                           f"non-unique on model/result {stats['model_non_unique']}/{stats['result_non_unique']}")
        if report["conflicting"]:
            reasons.append(f"{report['conflicting']} conflicting assignments")
        manifest["diagnostics"].append(diagnostic(
            "unresolved_object", f"{report['unresolved']} result faces left unlinked. " + ". ".join(reasons),
            category="source_conflict" if report["conflicting"] else "source_limitation", **context,
        ))


def describe_relations(manifest, root, component, face_reports):
    """Describe proven result-to-model relationships within one component."""
    layers = [layer for layer in manifest["layers"] if layer["component"] == component]
    for layer in layers:
        if layer["name"] in face_reports:
            target = next((item for item in layers if item["name"] == "mesh2d_faces"), None)
            _describe_faces(manifest, layer, target, face_reports[layer["name"]])
            continue
        relation = _relation_fields(layer, layers)
        if relation is None:
            continue
        source_keys, target_keys, candidates = relation
        matches = {}
        for target in candidates:
            for key in _key_rows(root, target, target_keys):
                if all(value is not None for value in key):
                    matches[key] = None if key in matches else target["id"]
        targets = set()
        missing = unmatched = ambiguous = 0
        for key in _key_rows(root, layer, source_keys):
            if any(value is None or value == "" for value in key):
                missing += 1
            elif key not in matches:
                unmatched += 1
            elif matches[key] is None:
                ambiguous += 1
            else:
                targets.add(matches[key])
        layer["relations"] = [dict(layer=t, from_fields=source_keys, to_fields=target_keys,
                                   match="unique_within_component", casefold_fields=["type"] if len(target_keys) == 2 else [])
                              for t in sorted(targets)]
        if missing or unmatched or ambiguous:
            manifest["diagnostics"].append(diagnostic(
                "unresolved_object", f"{missing} missing result keys, {unmatched} without a model counterpart, "
                f"{ambiguous} matching non-unique model keys.", source=layer["source"], layer=layer["name"],
                component=component, category="source_limitation",
            ))


def product_errors(root, manifest):
    issues = []
    catalog = {}
    for item in manifest["products"]:
        path = product_path(root, item["path"])
        if not path.is_file():
            issues.append(diagnostic("missing_product", path))
        elif item["kind"] == "geopackage":
            catalog[item["path"]] = set(tables(path))
    ids = {layer["id"] for layer in manifest["layers"]}
    if len(ids) != len(manifest["layers"]):
        issues.append(diagnostic("duplicate_layer", "Duplicate layer identity"))
    for group in manifest["groups"]:
        if set(group["layers"]) - ids:
            issues.append(diagnostic("invalid_group", group["name"]))
    for layer in manifest["layers"]:
        if layer["name"] not in catalog.get(layer["product"], ()):
            issues.append(diagnostic("missing_layer", layer["id"]))
            continue
        fields = set(read_info(root / layer["product"], layer=layer["name"])["fields"])
        used = set(layer["fields"]) | set(layer["key_fields"]) | set(layer.get("index_fields", []))
        if used - fields:
            issues.append(diagnostic("missing_fields", layer["id"]))
        for relation in layer.get("relations", []):
            target = next((item for item in manifest["layers"] if item["id"] == relation["layer"]), None)
            if (not target or set(relation["to_fields"]) - set(target["fields"])
                    or set(relation["from_fields"]) - fields):
                issues.append(diagnostic("invalid_relation", layer["id"]))
    return issues
