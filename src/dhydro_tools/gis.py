"""Export, validate and rebuild a self-contained GIS view of a D-HYDRO model."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from geopandas import GeoSeries
from netCDF4 import Dataset
from pyogrio import write_dataframe

from . import _gis_manifest as catalog
from . import Model, export_fm_plot
from ._gis_faces import match_faces
from ._gis_publish import check_packages, locked, product_path, publish, recover
from ._gis_sources import (
    Inventory, MultipleModelRoots, _component_path, components, diagnostic, digest, export_scope, identity,
    locator, model_root,
)
from ._locations import HIS_LAYERS, _mesh_ids, _node_branch_positions
from ._mesh_geometry import _identifier
from ._model import result_files
from ._network import MissingSourceCRS, _metres_per_unit
from ._revision import generator
from .results import Results, _missing, _write_velocity


_DEFAULT_CRS = "EPSG:28992"


def _component_names(components):
    names = {}
    for component in components:
        if component["type"] != "fm":
            continue
        name = component["id"]
        slug = re.sub("[^a-z0-9_-]+", "-", name.casefold()).strip("-")[:64] or "component"
        names[name] = "fm-" + slug
    duplicates = {slug for slug in names.values() if list(names.values()).count(slug) > 1}
    return {name: slug + "-" + hashlib.sha256(name.encode()).hexdigest() if slug in duplicates else slug
            for name, slug in names.items()}


def _dimr_tables(path, inventory):
    def write(name, rows, fields):
        frame = pd.DataFrame([{k: row[k] for k in fields} for row in rows], columns=fields)
        write_dataframe(frame, path, layer=name, driver="GPKG")
    write("components", inventory.components, ["id", "type", "library", "working_dir", "input", "active"])
    write("couplings", inventory.couplings, ["id", "source", "target"])
    items = [dict(coupling=c["id"], **v) for c in inventory.couplings for v in c["items"]]
    write("exchanges", items, ["coupling", "source", "target"])


def _fill_structure_lines(peaks, model_lines, model_crs):
    if model_lines and model_crs != peaks._structure_crs:
        lines = GeoSeries(model_lines, crs=model_crs).to_crs(peaks._structure_crs)
        model_lines = lines.to_dict()
    filled = remaining = 0
    groups = []
    for group in peaks._structures:
        geometries = group.geometries.copy()
        for index, structure_id in enumerate(group.ids):
            if geometries[index] is None:
                geometries[index] = model_lines.get(structure_id)
                if geometries[index] is None:
                    remaining += 1
                else:
                    filled += 1
        groups.append(replace(group, geometries=geometries))
    peaks._structures = groups
    return filled, remaining


def _waterlevel_node_ids(header, mesh, model_nodes):
    topology = header[mesh.topology]
    native, _ = _mesh_ids(header, topology, "node")
    ids = _identifier(native, mesh.dimension, slice(0, mesh.size)).astype("string")
    missing = ids.isna()
    if not missing.any() or model_nodes.empty:
        return ids
    branches, offsets = _node_branch_positions(header, topology, mesh)
    by_branch = {}
    for branch, group in model_nodes.groupby("branch_id", sort=False):
        metres = group.offset.to_numpy() * group.offset_units.map(_metres_per_unit).to_numpy()
        order = np.argsort(metres)
        by_branch[branch] = (metres[order], group.node_id.to_numpy()[order])
    map_offsets = pd.DataFrame({"branch": branches, "offset": offsets})
    for branch, group in map_offsets.groupby("branch", sort=False):
        if branch not in by_branch:
            continue
        model_offsets, model_ids = by_branch[branch]
        map_positions = np.sort(group.offset.to_numpy())
        for index, offset in group.loc[group.index[missing[group.index]], "offset"].items():
            if not np.isfinite(offset):
                continue
            limits = [offset - 1e-6, offset + 1e-6]
            start, end = model_offsets.searchsorted(limits)
            map_start, map_end = map_positions.searchsorted(limits)
            if end - start == 1 and map_end - map_start == 1:
                ids[index] = model_ids[start]
    return ids


def _results(manifest, directory, entry, component, name, crs, model_faces, model_lines, model_geometry_crs, model_nodes):
    available = []
    missing = []
    component["time_series"] = {}
    for kind, source in component["results"].items():
        path = entry.parent / source
        if not manifest["sources"][source]["sha256"]:
            missing.append(_missing(path, kind, "result file unavailable"))
            continue
        try:
            run = Results.read(path, crs=crs, source=kind)
            if kind in ("map", "his"):
                with Dataset(path, mode="r") as header:
                    clocks = {v.dimensions[0] for v in header.variables.values()
                              if v.ndim == 1 and " since " in str(getattr(v, "units", ""))}
                    component["time_series"][kind] = {
                        "source": source, "variables": [v.name for v in header.variables.values()
                                                      if v.ndim >= 2 and clocks.intersection(v.dimensions)]}
            peaks = run._maximum_velocity("auto")
        except (ValueError, OSError, RuntimeError) as error:
            manifest["diagnostics"].append(diagnostic("unsupported_result", error, source=source,
                                                      component=component["id"], category="result_read_error"))
            continue
        available.append(peaks)
        if kind == "his" and peaks._structures:
            filled, remaining = _fill_structure_lines(peaks, model_lines, model_geometry_crs)
            if filled or remaining:
                manifest["diagnostics"].append(diagnostic(
                    "structure_line_fallback",
                    f"Used model lines for {filled} HIS structures; {remaining} structures still have no geometry.",
                    source=source, component=component["id"], category="warning",
                ))
        if not peaks.layers:
            for row in peaks._rows:
                reason = row["message"].removeprefix(path.name + ": ")
                manifest["diagnostics"].append(diagnostic(
                    "no_velocity_product", reason, source=source, component=component["id"],
                    layer=row["layer_name"], category="source_limitation",
                ))
    if any(p.layers for p in available):
        relative = f"results/{name}.gpkg"
        (directory / "results").mkdir(exist_ok=True)
        face_reports = {}

        def link_faces(layer, geometry):
            indices, face_reports[layer] = match_faces(model_faces, geometry)
            return indices

        def node_ids(header, mesh):
            try:
                ids = _waterlevel_node_ids(header, mesh, model_nodes)
            except ValueError as error:
                manifest["diagnostics"].append(diagnostic(
                    "waterlevel_node_matching", error, component=component["id"], category="warning",
                ))
                return None
            if (unmatched := int(ids.isna().sum())):
                manifest["diagnostics"].append(diagnostic(
                    "waterlevel_node_matching", f"{unmatched} water-level nodes have no unique node ID.",
                    component=component["id"], category="warning",
                ))
            return ids

        _write_velocity(directory / relative, available, missing, None, link_faces=link_faces, node_ids=node_ids)
        catalog.describe(manifest, directory, relative, component["id"], "Results")
        catalog.describe_relations(manifest, directory, component["id"], face_reports)
    elif not available and len(missing) == len(component["results"]):
        manifest["diagnostics"].append(diagnostic("no_results", "No result files available", component=component["id"]))


def _build(entry, directory, output, crs, model_directory, *, results):
    inventory = Inventory(entry, results=results)
    manifest = dict(schema_version=1, generator=generator(), entrypoint=locator(entry, output),
                    export_scope=export_scope(entry),
                    model_root=locator(model_directory, output) if model_directory else None,
                    options={"crs": str(crs) if crs else None, "results": results}, components=inventory.components,
                    sources=inventory.sources, references=inventory.references, products=[], layers=[],
                    groups=[], diagnostics=inventory.diagnostics,
                    couplings=[dict(id=c["id"], source=c["source"], target=c["target"],
                                    exchanges="model/dimr.gpkg/exchanges") for c in inventory.couplings])
    (directory / "model").mkdir()
    if manifest["export_scope"] == "dimr":
        relative = "model/dimr.gpkg"
        _dimr_tables(directory / relative, inventory)
        catalog.describe(manifest, directory, relative, None, "Components and exchanges")
    names = _component_names(inventory.components)
    for component in inventory.components:
        if component["type"] != "fm":
            continue
        name = names[component["id"]]
        relative = f"model/{name}.gpkg"
        source = component["source"]
        model_crs = crs
        try:
            model = Model.read(entry.parent / source, crs=model_crs)
        except MissingSourceCRS:
            model_crs = _DEFAULT_CRS
            model = Model.read(entry.parent / source, crs=model_crs)
            component["default_crs"] = model_crs
            manifest["diagnostics"].append(diagnostic(
                "default_crs", f"The network CRS is unknown. Using {model_crs} (RD New).",
                category="warning", component=component["id"], source=source,
            ))
        model.to_geopackage(directory / relative)
        faces = model.mesh2d_faces if results else None
        nodes = model.computational_nodes if results else None
        model_lines = model._structure_result_lines() if results and component["results"].get("his") else {}
        model_geometry_crs = model.crs
        del model
        catalog.describe(manifest, directory, relative, component["id"], "Model")
        if results:
            _results(manifest, directory, entry, component, name, model_crs, faces, model_lines, model_geometry_crs, nodes)
        del faces
    inventory.check_unchanged()
    catalog.write(directory, manifest)
    return manifest, inventory


def _paths(manifest):
    return [p["path"] for p in manifest["products"] if p["kind"] == "geopackage"]


def locate(entrypoint, output=None):
    """Find a matching export or its destination without reading or hashing results."""
    entry = Path(entrypoint).resolve(strict=True)
    if not entry.is_file():
        raise ValueError(f"Expected a model file: {entry}")
    scope = export_scope(entry)
    if scope == "dimr":
        components(entry)
    try:
        model_directory = model_root(entry, explicit_output=output is not None)
    except MultipleModelRoots as error:
        return dict(status="ambiguous", entrypoint=str(entry), conflicts=list(map(str, error.matches)),
                    diagnostics=[diagnostic("multiple_model_roots", error)])
    root = Path(output).absolute() if output is not None else model_directory / "gis"
    manifest_path = root / "manifest.json"
    report = dict(status="available", entrypoint=str(entry), directory=str(root),
                  manifest=str(manifest_path), diagnostics=[])
    if not os.path.lexists(root):
        return report
    try:
        old = catalog.read(root)
        recorded = (root / old["entrypoint"]).resolve()
        if recorded == entry:
            report["status"] = "existing"
            return report
        message = f"{root} already contains a {export_scope(recorded).upper()} export from {recorded}."
        report["conflicts"] = [str(recorded)]
    except (OSError, ValueError, TypeError, KeyError) as error:
        message = f"Cannot use the existing destination {root}: {error}"
    report.update(status="occupied", diagnostics=[diagnostic("occupied_destination", message)])
    return report


def export(entrypoint, output=None, *, crs=None, results=False):
    """Export the schematisation. Set results=True to include available result maps."""
    if not isinstance(results, bool):
        raise TypeError("results must be a boolean")
    entry = Path(entrypoint).resolve(strict=True)
    model_directory = model_root(entry, explicit_output=output is not None)
    root = Path(output).absolute() if output is not None else model_directory / "gis"
    with locked(root):
        if os.path.lexists(root):
            if (root / "manifest.json").is_file():
                try:
                    existing = catalog.read(root)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    raise FileExistsError(f"Output already exists: {root}. {error}") from error
                raise FileExistsError(
                    f"{root} already contains a {export_scope(existing['entrypoint']).upper()} export "
                    f"from {existing['entrypoint']}. Rebuild that export, move it or choose another output directory."
                )
            raise FileExistsError(f"Output already exists: {root}")
        return _export(entry, root, crs, model_directory, results=results)


def _export(entry, root, crs, model_directory, *, results):
    with TemporaryDirectory(dir=root.parent, prefix=".dhydro-gis-") as work:
        stage = Path(work) / "gis"
        stage.mkdir()
        manifest, _ = _build(entry, stage, root, crs, model_directory, results=results)
        if root.exists():
            publish(root, stage, [*_paths(manifest), "manifest.json"], [])
        else:
            try:
                stage.rename(root)
            except PermissionError:
                root.mkdir(exist_ok=True)
                publish(root, stage, [*_paths(manifest), "manifest.json"], [])
    return manifest


def _entry(root, manifest, override):
    recorded = (root / manifest["entrypoint"]).resolve()
    if override is None:
        return recorded
    entry = Path(override).resolve()
    if entry == recorded:
        return entry
    # Relocation preserves the entrypoint's path within its model. Older manifests
    # only recorded the source name relative to its own directory.
    relative = Path(recorded.name)
    candidate = Path(entry.name)
    if candidate == relative and manifest.get("model_root"):
        relative = recorded.relative_to((root / manifest["model_root"]).resolve())
        new_base = model_root(entry, explicit_output=True)
        if new_base is not None and new_base != entry.parent:
            candidate = entry.relative_to(new_base)
        else:
            # A relocated FM source can be supplied without its enclosing DIMR.
            candidate = Path(*entry.parts[-len(relative.parts):])
    if candidate != relative:
        raise ValueError(f"Expected the recorded {export_scope(recorded).upper()} entrypoint {relative}, got {entry}. "
                         "Choose another output directory for a different export.")
    return entry


def rebuild(directory, *, entrypoint=None, results=None):
    """Rebuild the map products and retain verified plots after closing the GeoPackages."""
    if results is not None and type(results) is not bool:
        raise TypeError("results must be a boolean")
    root = Path(directory).absolute()
    with locked(root):
        recover(root)
        old = catalog.read(root)
        entry = _entry(root, old, entrypoint)
        return _rebuild(root, old, entry, results=results)


def _rebuild(root, old, entry, *, results=None, crs=None):
    check_packages(root, old)
    with TemporaryDirectory(dir=root.parent, prefix=".dhydro-gis-") as work:
        stage = Path(work)
        new, inventory = _build(entry, stage, root, crs or old["options"]["crs"],
                                model_root(entry, explicit_output=True),
                                results=old["options"]["results"] if results is None else results)
        if results and not any(layer["product"].startswith("results/") and layer["geometry"]
                               and layer["geometry"] != "None" for layer in new["layers"]):
            return {"status": "no_result_maps", "diagnostics": [
                diagnostic("no_result_maps", "No supported spatial result maps were produced."),
                *new["diagnostics"],
            ]}
        old_paths = [*_paths(old), "manifest.json", "plots"]
        new_paths = [*_paths(new), "manifest.json"]
        # Never replace a model input with an export product.
        inputs = {(entry.parent / source).resolve() for source in new["sources"]}
        for name in set(old_paths + new_paths):
            managed = (root / name).resolve()
            if any(p == managed or managed in p.parents for p in inputs):
                raise ValueError(f"GIS product overlaps a model source: {name}")
        retained = _retain_plots(root, stage, old, new, inventory)
        if retained:
            new["products"].extend(retained)
            catalog.write(stage, new)
            new_paths.append("plots")
        check_packages(root, old)
        publish(root, stage, new_paths, old_paths)
    return new


def _compare_sources(old, new):
    old = {key: record for key, record in old.items() if not record.get("inventory_only")}
    new = {key: record for key, record in new.items() if not record.get("inventory_only")}
    changes = []
    for key in sorted(old.keys() | new.keys()):
        before, after = old.get(key), new.get(key)
        if before == after:
            continue
        if after is None:
            code = "removed"
        elif before is None or before["sha256"] is None and after["sha256"]:
            code = "added"
        elif after["sha256"] is None:
            code = "removed" if after["state"] == "missing" else "unavailable_source"
        else:
            code = "changed"
        changes.append(diagnostic(code, key, source=key))
    return changes


def _compare_references(old, new, *, results):
    def dependencies(rows):
        return {json.dumps(row, sort_keys=True) for row in rows
                if results or row["role"] not in ("map", "fou", "his")}
    previous = dependencies(old)
    actual = dependencies(new)
    changes = []
    for code, diff in (("reference_added", actual - previous), ("reference_removed", previous - actual)):
        for encoded in sorted(diff):
            row = json.loads(encoded)
            changes.append(diagnostic(code, row["reference"], reference=row))
    return changes


def validate(directory, *, entrypoint=None, progress=None):
    """Verify products, generator and source hashes and return all findings."""
    root = Path(directory).absolute()
    try:
        if not root.is_dir():
            raise ValueError(f"Missing GIS directory: {root}")
        with locked(root, read_only=True):
            manifest = catalog.read(root)
            return _validate(root, manifest, _entry(root, manifest, entrypoint), progress)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, sqlite3.Error, RuntimeError) as error:
        return {"status": "invalid", "diagnostics": [diagnostic("invalid_export", error)]}


def _validate(root, manifest, entry, progress):
    try:
        findings = catalog.product_errors(root, manifest)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, RuntimeError) as error:
        findings = [diagnostic("invalid_export", error)]
    built, current = manifest["generator"], generator()
    changes = [diagnostic("generator_changed", key) for key in ("version", "commit") if built[key] != current[key]]
    uncertain = []
    if current["dirty"] or built["dirty"]:
        uncertain.append(diagnostic("dirty_checkout", "Uncommitted generator changes"))
    try:
        results = manifest["options"]["results"]
        inventory = Inventory(entry, results=results, progress=progress)
        changes.extend(_compare_sources(manifest["sources"], inventory.sources))
        changes.extend(_compare_references(manifest["references"], inventory.references, results=results))
        uncertain.extend(inventory.diagnostics)
        inventory.check_unchanged()
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        uncertain.append(diagnostic("unverifiable_source", error))
        # Even an unparseable replacement can be proven different.
        source = Path(manifest["entrypoint"]).name
        try:
            replacement = digest(entry, progress)
        except (OSError, ValueError):
            replacement = None
        if replacement and replacement != manifest["sources"][source]["sha256"]:
            changes.append(diagnostic("changed", source, source=source))
    if findings:
        status = "invalid"
    elif any(d["code"] != "unavailable_source" for d in changes):
        status = "stale"
    elif changes or uncertain:
        status = "unverified"
    else:
        status = "current"
    return {"status": status, "diagnostics": findings + changes + uncertain}


def _related_entrypoint(requested, recorded):
    """Resolve the scope of an existing export from the current model declarations."""
    if requested == recorded:
        return recorded
    requested_scope, recorded_scope = export_scope(requested), export_scope(recorded)
    if requested_scope == recorded_scope:
        return None
    dimr, mdu = (requested, recorded) if requested_scope == "dimr" else (recorded, requested)
    try:
        instances, _ = components(dimr)
        if any(c["type"] == "fm" and _component_path(dimr.parent, c) == mdu for c in instances):
            return dimr
    except (OSError, ValueError, SyntaxError, TypeError, KeyError, StopIteration):
        pass
    return None


def prepare(entrypoint, *, crs=None, defer_rebuild=False, progress=None):
    """Find, verify and prepare the GIS directory for opening an MDU or DIMR model."""
    entry = Path(entrypoint).resolve(strict=True)
    if not entry.is_file():
        raise ValueError(f"Expected a model file: {entry}")
    if export_scope(entry) == "dimr":
        components(entry)
    try:
        model_directory = model_root(entry, explicit_output=False)
    except MultipleModelRoots as error:
        candidates = ", ".join(map(str, error.matches))
        return {"status": "ambiguous", "diagnostics": [diagnostic(
            "multiple_model_roots", f"{entry} belongs to several model roots. Open the intended DIMR file: {candidates}"
        )]}
    root = model_directory / "gis"
    report = {"directory": str(root), "manifest": str(root / "manifest.json")}
    with locked(root):
        if not root.exists() or root.is_dir() and not any(root.iterdir()):
            new = _export(entry, root, crs, model_directory, results=False)
            return dict(report, status="created", diagnostics=new["diagnostics"])

        interrupted = (root / ".dhydro-previous").exists()
        try:
            old = catalog.read(root, previous=interrupted)
            recorded = (root / old["entrypoint"]).resolve()
        except (OSError, ValueError, TypeError, KeyError) as error:
            return dict(report, status="occupied", diagnostics=[diagnostic(
                "unknown_export_owner", f"Cannot establish which model owns {root}: {error}"
            )])
        target = _related_entrypoint(entry, recorded)
        if target is None:
            return dict(report, status="occupied", diagnostics=[diagnostic(
                "different_model", f"{root} belongs to {recorded}, which does not match {entry}."
            )])

        crs_changed = crs is not None and str(crs) != old["options"]["crs"]
        if interrupted or target != recorded or crs_changed:
            validation = {"status": "stale", "diagnostics": []}
        else:
            validation = _validate(root, old, target, progress)
        if validation["status"] in ("current", "unverified"):
            if any(issue["code"] in {"unverifiable_source", "unavailable_source", "unreadable_source"}
                   for issue in validation["diagnostics"]):
                return dict(report, status="unavailable", diagnostics=validation["diagnostics"])
            diagnostics = [*validation["diagnostics"],
                           *(issue for issue in old["diagnostics"] if issue["code"] == "default_crs")]
            return dict(report, status=validation["status"], diagnostics=diagnostics)
        if defer_rebuild:
            return dict(report, status="rebuild_required", previous=old, diagnostics=validation["diagnostics"])
        if interrupted:
            check_packages(root, old)
            recover(root)
        new = _rebuild(root, old, target, crs=crs)
        return dict(report, status="rebuilt", diagnostics=new["diagnostics"])


def _verify_plot_source(path, expected, verified):
    if path in verified:
        signature, actual = verified[path]
    else:
        signature, actual = identity(path), digest(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Source changed from the expected revision: {path}")
    verified[path] = signature, actual
    return actual


def _plot_source(entry, manifest, component, obj, verified):
    """Verify the selected result against any export or selection checksum."""
    mdu = entry if entry.suffix.lower() == ".mdu" else (entry.parent / component["source"]).resolve()
    entry_source = Path(manifest["entrypoint"]).name
    _verify_plot_source(entry, manifest["sources"][entry_source]["sha256"], verified)
    _verify_plot_source(mdu, manifest["sources"][component["source"]]["sha256"], verified)
    if "node_id" in obj:
        network = next((ref["target"] for ref in manifest["references"]
                        if ref["component"] == component["id"] and ref["role"] == "netfile"), None)
        if network is not None:
            _verify_plot_source((entry.parent / network).resolve(), manifest["sources"][network]["sha256"], verified)
    is_history = "station" in obj or "structure" in obj or obj.get("layer") in HIS_LAYERS
    kind = "his" if is_history else "map"
    source = component["results"][kind]
    path = (entry.parent / source).resolve()
    record = manifest["sources"][source]
    selection_hash = obj.get("source_sha256")
    if "source_index" in obj and not selection_hash:
        raise ValueError("Index selection requires source_sha256")
    if "source_sha256" in obj and not re.fullmatch("[a-f0-9]{64}", str(selection_hash)):
        raise ValueError("Invalid source_sha256 in plot selection")
    export_hash = record["sha256"]
    if not export_hash and not record.get("inventory_only"):
        raise ValueError("Result unavailable at export time; rebuild the GIS export")
    if selection_hash and export_hash and selection_hash != export_hash:
        raise ValueError(f"Selection belongs to a different result revision: {path}")
    if result_files(mdu)[kind].resolve() != path:
        raise ValueError("Configured result path has changed; rebuild the GIS export")
    actual = _verify_plot_source(path, export_hash or selection_hash, verified)
    return path, source, actual


def _plot_revision(revision):
    if not revision["dirty"]:
        return revision
    # A dirty flag alone cannot distinguish successive edits in an editable checkout.
    package = Path(__file__).parent
    files = {path.relative_to(package).as_posix(): digest(path) for path in sorted(package.rglob("*.py"))}
    return dict(revision, code_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def _plot_product(entry, manifest, component, obj, revision, format, verified):
    path, source, checksum = _plot_source(entry, manifest, component, obj, verified)
    selection = json.dumps(obj, sort_keys=True, allow_nan=False)
    token = hashlib.sha256(selection.encode()).hexdigest()[:24]
    return path, dict(kind="plot", path=f"plots/{token}.{format}", component=component["id"],
                      source=source, source_sha256=checksum, object=json.loads(selection),
                      generator=revision, crs=manifest["options"]["crs"] or component.get("default_crs"))


def _matches_plot(cached, expected):
    checksum = cached.get("plot_sha256")
    return bool(checksum and cached == dict(expected, plot_sha256=checksum))


def _retain_plots(root, stage, old, new, inventory):
    plots = [p for p in old["products"] if p["kind"] == "plot"]
    if not plots:
        return []
    revision = _plot_revision(new["generator"])
    components = {c["id"]: c for c in new["components"] if c["type"] == "fm"}
    entry = inventory.entry
    old_base = (root / old["entrypoint"]).resolve().parent
    # Reuse the checksums already read for this build, including large result files.
    verified = {path: (signature, new["sources"][locator(path, entry.parent)]["sha256"])
                for path, signature in inventory.signatures.items() if signature is not None}
    retained = []
    for cached in plots:
        if cached.get("generator") != revision:
            continue
        previous = product_path(root, cached["path"])
        if not previous.is_file() or not cached.get("plot_sha256"):
            continue
        try:
            obj = cached["object"]
            source, expected = _plot_product(entry, new, components[obj["component"]], obj, revision,
                                             previous.suffix[1:], verified)
            if entry.parent != old_base and source == (old_base / cached["source"]).resolve():
                cached = dict(cached, source=expected["source"])
        except (KeyError, OSError, TypeError, ValueError):
            continue
        if not _matches_plot(cached, expected):
            continue
        target = stage / cached["path"]
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(previous, target)
        if digest(target) == cached["plot_sha256"]:
            retained.append(cached)
        else:
            target.unlink()
    # A source may be replaced while its verified figure is copied to staging.
    for path, (signature, _) in verified.items():
        if signature != identity(path):
            raise ValueError(f"Source changed while retaining plots: {path}")
    if not retained and (stage / "plots").exists():
        (stage / "plots").rmdir()
    return retained


def plot(directory, objects, *, entrypoint=None, format="svg"):
    """Return SVG or PNG plots for the selected objects, reusing verified files."""
    root = Path(directory).absolute()
    if not isinstance(objects, (tuple, list)):
        raise ValueError("Expected a list of GIS object selections")
    if format not in ("svg", "png"):
        raise ValueError("Plot format must be 'svg' or 'png'")
    with locked(root):
        manifest = catalog.read(root)
        entry = _entry(root, manifest, entrypoint)
        components = {c["id"]: c for c in manifest["components"] if c["type"] == "fm"}
        previous = {p["path"]: p for p in manifest["products"] if p["kind"] == "plot"}
        revision = _plot_revision(generator())
        products, created, verified = {}, {}, {}
        issues = []
        notices = []
        with TemporaryDirectory(dir=root.parent, prefix=".dhydro-plots-") as work:
            stage = Path(work)
            (stage / "plots").mkdir()
            for index, obj in enumerate(objects):
                try:
                    if not isinstance(obj, dict):
                        raise ValueError("Expected an object selection")
                    component = components[obj["component"]]
                    options = {k: v for k, v in obj.items() if k not in ("component", "source_sha256")}
                    path, product = _plot_product(entry, manifest, component, obj, revision, format, verified)
                    relative = product["path"]
                    if relative in products:
                        continue
                    cached = previous.get(relative, {})
                    output = product_path(root, relative)
                    if (_matches_plot(cached, product) and output.is_file()
                            and digest(output) == cached["plot_sha256"]):
                        products[relative] = cached
                        continue
                    plot_input = (entry.parent / component["source"]).resolve() if "node_id" in obj else path
                    export_fm_plot(plot_input, stage / relative, crs=product["crs"], **options)
                    product["plot_sha256"] = digest(stage / relative)
                    created[relative] = products[relative] = product
                except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
                    issues.append(diagnostic("plot_unavailable", error, index=index, object=obj))
            # Discard the whole batch if a result was replaced during rendering.
            for path, (signature, expected) in verified.items():
                if signature != identity(path) or digest(path) != expected:
                    raise ValueError(f"Result changed during plotting: {path}")
            if created:
                # With no exported result maps, an ID selection can use a newer run.
                # Surface changed result revisions even when replacing a plot.
                old_revisions = {(p["source"], p["source_sha256"]) for p in previous.values()}
                for source, result_hash in sorted({(p["source"], p["source_sha256"]) for p in created.values()}):
                    if any(old_source == source and old_hash != result_hash for old_source, old_hash in old_revisions):
                        notices.append(diagnostic("plot_source_changed", "Previous plots used a different result revision",
                                                  source=source, source_sha256=result_hash))
                manifest["products"] = [p for p in manifest["products"] if p["path"] not in created]
                manifest["products"].extend(created.values())
                catalog.write(stage, manifest)
                replaced = [name for name in created if name in previous]
                publish(root, stage, [*created, "manifest.json"], [*replaced, "manifest.json"])
    return {"status": "partial" if issues else "complete", "products": list(products.values()),
            "diagnostics": issues + notices}
