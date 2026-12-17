"""Discover the declared components, exchanges and inputs of one model."""

import hashlib
import os
import re
import stat
from pathlib import Path
from xml.etree import ElementTree

from hydrolib.core.dimr.parser import DIMRParser
from lxml import etree

from ._model import read_mdu, resolve_input, result_files


_KNOWN_INPUT_SUFFIXES = {".ini", ".ext", ".xml", ".fnm", ".nc", ".bc", ".tim", ".pli", ".pliz",
                         ".pol", ".xyz", ".xyn", ".obs", ".crs", ".fou", ".tif", ".tiff",
                         ".asc", ".ldb", ".csv", ".dat", ".txt"}


def locator(path, base):
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:  # Different Windows volumes.
        return path.as_posix()


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def digest(path, progress=None):
    before = identity(path)
    hashed = hashlib.sha256()
    read = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            hashed.update(block)
            read += len(block)
            if progress:
                progress(str(path), read, before[2])
    if before != identity(path):
        raise ValueError(f"Source changed while hashing: {path}")
    return hashed.hexdigest()


def diagnostic(code, message, **context):
    return {"code": code, "message": str(message), **context}


def _items(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _starts(control):
    if isinstance(control, dict):
        for key, value in control.items():
            if key == "start":
                yield from (start["name"] for start in _items(value))
            else:
                yield from _starts(value)
    elif isinstance(control, list):
        for value in control:
            yield from _starts(value)


def export_scope(entry):
    suffix = Path(entry).suffix.lower()
    if suffix == ".mdu":
        return "fm"
    if suffix == ".xml":
        return "dimr"
    raise ValueError("Expected an MDU or DIMR configuration")


def _dimr_config(entry):
    # Other model XML files can be large. Inspect only their first element.
    with entry.open("rb") as stream:
        events = ElementTree.iterparse(stream, events=("start",))
        if next(events)[1].tag not in ("dimrConfig", "{http://schemas.deltares.nl/dimr}dimrConfig"):
            return None
    try:
        return DIMRParser.parse(entry)
    except IndexError:
        # HYDROLIB 0.8.1 expects qualified tags, including for simple local configs.
        parser = etree.XMLParser(remove_comments=True, no_network=True, resolve_entities=False)
        root = etree.parse(str(entry), parser).getroot()
        if root.tag != "dimrConfig":
            raise ValueError(f"Expected a DIMR configuration in {entry}") from None
        for node in root.iter():
            if "}" not in node.tag:
                node.tag = "{http://schemas.deltares.nl/dimr}" + node.tag
        return DIMRParser._node_to_dictionary(root, True)


def _dimr_components(config):
    active = set(_starts(config.get("control")))
    instances = []
    for item in _items(config.get("component")):
        name = item["name"]
        library = item["library"].strip()
        kind = {"dflowfm": "fm", "rr_dll": "rr", "rr": "rr", "rtc": "rtc",
                "fbctools_bmi": "rtc"}.get(library.lower(), "unknown")
        instances.append(dict(id=name, type=kind, library=library, active=name in active,
                              working_dir=item.get("workingDir", "."), input=item.get("inputFile") or "."))
    return instances


def _component_path(directory, component):
    work = resolve_input(directory, component["working_dir"].strip())
    return resolve_input(work, component["input"].strip()).resolve()


class MultipleModelRoots(ValueError):
    def __init__(self, entry, matches):
        self.matches = sorted(matches)
        names = ", ".join(map(str, self.matches))
        super().__init__(f"Multiple model roots for {entry}: {names}. Specify an output directory.")


def model_root(entry, *, explicit_output):
    """Find the model directory from FM input declarations in enclosing DIMR files."""
    if export_scope(entry) == "dimr":
        return entry.parent

    matches = []
    for parent in entry.parents:
        for candidate in parent.glob("*.[xX][mM][lL]"):
            if not candidate.is_file():
                continue
            try:
                config = _dimr_config(candidate)
                if config and any(c["type"] == "fm" and _component_path(parent, c) == entry
                                  for c in _dimr_components(config)):
                    matches.append(candidate)
            except (OSError, SyntaxError, KeyError, ValueError, TypeError, AttributeError):
                # Only a readable DIMR with a matching declaration establishes membership.
                continue
    roots = {path.parent for path in matches}
    if len(roots) > 1:
        if explicit_output:
            return None
        raise MultipleModelRoots(entry, matches)
    return next(iter(roots), entry.parent)


def components(entry):
    if export_scope(entry) == "fm":
        return [dict(id=entry.stem, type="fm", working_dir=".", input=entry.name,
                     library="dflowfm", active=True)], []
    config = _dimr_config(entry)
    if config is None:
        raise ValueError(f"Expected a DIMR configuration in {entry}")
    instances = _dimr_components(config)
    names = {component["id"] for component in instances}
    if not names or len(names) != len(instances):
        raise ValueError(f"Missing or duplicate DIMR component name in {entry}")
    exchanges = []
    for item in _items(config.get("coupler")):
        source, target = item["sourceComponent"], item["targetComponent"]
        if source not in names or target not in names:
            raise ValueError(f"Unknown DIMR coupling endpoint: {source} -> {target}")
        exchanges.append(dict(id=item["name"], source=source, target=target,
                              items=[dict(source=i["sourceName"], target=i["targetName"])
                                     for i in _items(item.get("item"))]))
    return instances, exchanges


def _properties(path):
    section = ""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        content = line.partition("#")[0].strip()
        if content.startswith("["):
            section = content.strip("[] ").lower()
        elif "=" in content and not content.startswith(("*", ";")):
            key, value = content.split("=", 1)
            if value.strip():
                yield section, key.strip().lower(), value.strip()


def _references(path):
    # FNM slot roles follow the Delft3B file list (HYDROLIB-core 0.8.1).
    if path.suffix.lower() == ".fnm":
        input_slots = {*range(1, 22), 31, 33, 34, 35, 36, 38, 39, 40, 41, 43, 44,
                       *range(48, 62), 77, 78, 79, 80, 82, 92, 93, 94, 106,
                       *range(108, 116), 117, 118, 121, 122, 123, 125, 126, 127}
        rows = (s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines())
        for slot, row in enumerate((s for s in rows if s and not s.startswith("*")), 1):
            value, _, comment = row.partition("*")
            value = value.strip().strip("'\"").strip()
            if value.lower() in ("", "not used"):
                continue
            flag = re.search(r"\b([IO])\s*$", comment)
            if (flag and flag[1] == "I") or (not flag and slot in input_slots):
                yield "rr_input", value
            elif not flag and (slot > 127 or slot == 124):
                yield "unresolved", value
        return
    if path.suffix.lower() == ".xml":
        def walk(node, output=False):
            tag = node.tag.rsplit("}", 1)[-1].lower()
            output = output or "export" in tag or "output" in tag
            if not output and (tag.endswith("file") or tag.endswith("filename")) and node.text and node.text.strip():
                yield "rtc_input", node.text.strip()
            for child in node:
                yield from walk(child, output)
        yield from walk(ElementTree.parse(path).getroot())
        return
    if path.suffix.lower() not in (".ini", ".ext", ".mdu"):
        return
    for section, key, value in _properties(path):
        if key in ("fileversion", "filetype", "fileformat", "datafiletype"):
            continue
        if path.suffix.lower() == ".mdu" and section == "output" and key not in (
                "obsfile", "crsfile", "foufile", "fourierfile"):
            continue
        if key.endswith("file") or key in ("filename", "extforcefilenew"):
            if key.startswith(("use", "write")) or value in ("0", "1"):
                continue
            for ref in value.split(";"):
                if ref.strip():
                    yield key, ref.strip().strip("'\"")
        elif re.search(r"\.(?:bc|tim|pli|pol|ini|nc|xml|ext|xyz|tif|csv|rst)$", value, re.I):
            # EXT laterals and structure control values can name a forcing series.
            if (section == "lateral" and key == "discharge") or (
                    section == "structure" and Path(value).suffix.lower() in (".bc", ".tim")):
                yield key, value
            else:
                yield "unresolved", value


class Inventory:
    def __init__(self, entry, *, results, progress=None):
        self.entry = Path(entry).resolve()
        self.results = results
        self.progress = progress
        self.sources = {}
        self.references = []
        self.signatures = {}
        self.bindings = {}
        self.diagnostics = []
        self.visited = set()
        self.add(self.entry)
        self.components, self.couplings = components(self.entry)
        for component in self.components:
            self._component(component)

    def add(self, path, *, optional=False, inventory_only=False):
        declared = path
        path = path.resolve()
        key = locator(path, self.entry.parent)
        if inventory_only:
            if key not in self.sources:
                try:
                    info = path.stat()
                    state = "available" if stat.S_ISREG(info.st_mode) else "unavailable"
                    size = info.st_size
                except FileNotFoundError:
                    state, size = "missing", None
                except OSError:
                    state, size = "unavailable", None
                self.sources[key] = dict(state=state, size=size, sha256=None, inventory_only=True)
            return key
        # A NetCDF used as model input (e.g. a restart) is always a dependency,
        # even if another FM component also lists it as optional run output.
        self.bindings[declared] = path
        if key in self.sources and not self.sources[key].get("inventory_only"):
            return key
        source = self.sources[key] = {"state": "unavailable", "size": None, "sha256": None}
        try:
            before = identity(path)
            source.update(size=before[2], sha256=digest(path, self.progress), state="available")
            self.signatures[path] = before
        except FileNotFoundError:
            self.signatures[path] = None
            if path.parent.is_dir() or path.is_relative_to(self.entry.parent):
                source["state"] = "missing"
            if not optional:
                self.diagnostics.append(diagnostic("missing_input", path, source=key))
        except OSError as error:
            self.diagnostics.append(diagnostic("unreadable_source", error, source=key))
        return key

    def track(self, owner, raw, path, role, component, optional=False, *, inventory_only=False):
        target = self.add(path, optional=optional, inventory_only=inventory_only)
        self.references.append(dict(owner=locator(owner.resolve(), self.entry.parent), reference=raw,
                                    target=target, role=role, component=component))
        return target

    def follow(self, path, role, component, base):
        visit = (path.resolve(), role, component, base)
        if visit in self.visited or not path.is_file():
            return
        self.visited.add(visit)
        try:
            for field, raw in _references(path):
                target = resolve_input(base or path.parent, raw)
                self.track(path, raw, target, field, component)
                if field == "unresolved" or (target.suffix.lower() not in _KNOWN_INPUT_SUFFIXES and field != "rr_input"):
                    self.diagnostics.append(diagnostic("unknown_reference", raw, source=locator(path, self.entry.parent)))
                self.follow(target, field, component, base)
        except (OSError, UnicodeError, ElementTree.ParseError) as error:
            self.diagnostics.append(diagnostic("unreadable_references", error, source=locator(path, self.entry.parent)))

    def _component(self, component):
        name, kind = component["id"], component["type"]
        path = _component_path(self.entry.parent, component)
        component["source"] = locator(path, self.entry.parent)
        if kind == "rtc" and path.is_dir():
            configs = []
            for filename in ("rtcRuntimeConfig.xml", "rtcToolsConfig.xml", "rtcDataConfig.xml",
                             "rtcStateConfig.xml", "rtcObjectiveConfig.xml", "state_import.xml"):
                candidate = path / filename
                self.track(self.entry, filename, candidate, "rtc_config", name, optional=True)
                self.follow(candidate, "rtc_config", name, None)
                if candidate.is_file():
                    configs.append(candidate)
            if not configs:
                self.diagnostics.append(diagnostic("unknown_rtc_inputs", path, component=name))
            return
        if path != self.entry and not path.is_dir():
            self.track(self.entry, component["input"], path, kind, name)
        if kind == "unknown":
            self.diagnostics.append(diagnostic("unknown_component", component["library"], component=name))
            return
        if kind == "fm":
            model = read_mdu(path)
            base = None if model.general.pathsrelativetoparent else path.parent
            # Use HYDROLIB's actual list parsing for MDU paths with multiple entries.
            typed = set()
            for section_name in sorted(model.__fields_set__):
                section = getattr(model, section_name)
                for field in sorted(getattr(section, "__fields_set__", ())):
                    if section_name == "output" and field not in ("obsfile", "crsfile", "foufile"):
                        continue
                    for item in _items(getattr(section, field)):
                        ref = item if isinstance(item, Path) else getattr(item, "filepath", None)
                        if ref:
                            typed.add(section.__fields__[field].alias.lower())
                            target = resolve_input(path.parent, ref)
                            self.track(path, str(ref), target, field, name)
                            self.follow(target, field, name, base)
            for field, raw in _references(path):
                if field in typed:
                    continue
                target = resolve_input(path.parent, raw)
                self.track(path, raw, target, field, name)
                if field == "unresolved":
                    self.diagnostics.append(diagnostic("unknown_reference", raw, component=name))
                else:
                    self.follow(target, field, name, base)
            component["results"] = {k: self.track(path, locator(v, path.parent), v, k, name,
                                                  optional=True, inventory_only=not self.results)
                                    for k, v in result_files(path).items()}
        else:
            self.follow(path, kind, name, None)

    def check_unchanged(self):
        for declared, resolved in self.bindings.items():
            if declared.resolve() != resolved:
                raise ValueError(f"Source reference changed during export: {declared}")
        for path, before in self.signatures.items():
            try:
                now = identity(path)
            except FileNotFoundError:
                now = None
            if before != now:
                raise ValueError(f"Source changed during export: {path}")
