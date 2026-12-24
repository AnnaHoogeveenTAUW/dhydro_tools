from enum import Enum
from graphlib import CycleError, TopologicalSorter
from math import isfinite

from hydrolib.core.basemodel import FileModel, file_load_context
from hydrolib.core.dflowfm.ini.io_models import Property
from hydrolib.core.dflowfm.ini.parser import Parser
from hydrolib.core.dflowfm.polyfile.parser import read_polyfile
from hydrolib.core.dflowfm.structure.models import Structure, StructureModel
from hydrolib.core.utils import get_path_style_for_current_operating_system
from shapely.geometry import LineString, MultiLineString

from ._model import resolve_input


def read_structures(paths, branches, crs, mdu_directory, paths_relative_to_parent):
    """Read configured structures and resolve locations and ordered compound members."""
    rows = {}
    members_by_compound = {}
    files = {}
    for path in paths:
        polyline_directory = path.parent if paths_relative_to_parent else mdu_directory
        document = Parser.parse(path)
        sections = [section for section in document.sections
                    if section.header.casefold() == "structure"]
        with file_load_context() as context:
            # Treat a structure INI as the loaded root so forcing references
            # remain paths when individual typed sections are validated.
            context.initialize_load_settings(
                False, False, get_path_style_for_current_operating_system()
            )
            context.register_model(path, StructureModel())
            for section in sections:
                configured = section.flatten(duplicate_key_as_list=False, with_comments=False)
                structure_id = configured.get("id")
                structure_type = configured.get("type")
                label = f"Structure {structure_id!r} in {path}"
                try:
                    if not structure_id or not structure_type:
                        raise ValueError("ID and type are required")
                    if structure_id in rows:
                        raise ValueError(f"duplicate ID also defined in {files[structure_id]}")

                    attributes = _attributes(configured)
                    attributes["id"] = structure_id
                    attributes["type"] = structure_type
                    attributes["source_parameters"] = _source_parameters(section)
                    if structure_type.casefold() == "compound":
                        members = _compound_members(configured, attributes)
                        members_by_compound[structure_id] = members
                        attributes["structureIds"] = members
                        attributes["numStructures"] = len(members)
                        attributes["geometry"] = None
                    else:
                        attributes["geometry"] = _structure_geometry(
                            configured, attributes, branches, crs, polyline_directory
                        )
                except (OSError, ValueError) as error:
                    raise ValueError(f"{label}: {error}") from error
                rows[structure_id] = attributes
                files[structure_id] = path

    _locate_compounds(rows, members_by_compound, files)
    by_type = {}
    for row in rows.values():
        by_type.setdefault(row["type"].casefold(), []).append(row)
    return by_type


def _attributes(configured):
    try:
        model = Structure.validate(configured)
    except ValueError:
        # A newer structure or parameter can be valid in D-Flow FM before the
        # corresponding HYDROLIB schema is available.
        return {key: configured[key.lower()] for key in ("name", "branchId")
                if key.lower() in configured}

    values = {}
    for field_name, field in model.__fields__.items():
        if field_name != "comments" and field_name in model.__fields_set__:
            values[field.alias] = _attribute_value(getattr(model, field_name))
    # HYDROLIB 0.8 interprets a list of pump-stage capacities as a forcing path.
    if model.type == "pump" and isinstance(values.get("capacity"), str):
        stage_values = configured["capacity"].split()
        if len(stage_values) > 1:
            try:
                values["capacity"] = [_number(value) for value in stage_values]
            except ValueError:
                pass
    return values


def _attribute_value(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, FileModel):
        return value.filepath.as_posix() if value.filepath else None
    if isinstance(value, (list, tuple)):
        return [_attribute_value(item) for item in value]
    return value


def _source_parameters(section):
    parameters = {}
    for entry in section.content:
        if not isinstance(entry, Property):
            continue
        if entry.key in parameters:
            previous = parameters[entry.key]
            if not isinstance(previous, list):
                previous = [previous]
            parameters[entry.key] = [*previous, entry.value]
        else:
            parameters[entry.key] = entry.value
    return parameters


def _compound_members(configured, attributes):
    source_members = configured.get("structureids") or ""
    members = [member.strip() for member in source_members.split(";")]
    count = attributes.get("numStructures", configured.get("numstructures"))
    if not all(members) or count is None or int(count) != len(members):
        raise ValueError("numStructures must match the ordered list of structureIds")
    return members


def _structure_geometry(configured, attributes, branches, crs, polyline_directory):
    branch_fields = "branchid", "chainage"
    xy_fields = "numcoordinates", "xcoordinates", "ycoordinates"
    has_branch = any(configured.get(key) is not None for key in branch_fields)
    has_xy = any(configured.get(key) is not None for key in xy_fields)
    polyline = configured.get("polylinefile")
    if sum((has_branch, has_xy, bool(polyline))) != 1:
        raise ValueError("specify one location using branchId and chainage, "
                         "coordinates, or polylinefile")
    if has_branch:
        branch_id = configured.get("branchid")
        chainage = configured.get("chainage")
        if not branch_id or chainage is None:
            raise ValueError("branchId and chainage are both required")
        if branch_id not in branches:
            raise ValueError(f"unknown branch {branch_id!r}")
        chainage = _number(chainage)
        attributes.update(branchId=branch_id, chainage=chainage)
        return branches[branch_id].position(chainage, "m", crs)

    if has_xy:
        if any(configured.get(key) is None for key in xy_fields):
            raise ValueError("numCoordinates, xCoordinates and yCoordinates are required")
        count = int(configured["numcoordinates"])
        x = [_number(value) for value in configured["xcoordinates"].split()]
        y = [_number(value) for value in configured["ycoordinates"].split()]
        if count != len(x) or count != len(y):
            raise ValueError("numCoordinates does not match xCoordinates and yCoordinates")
        attributes.update(numCoordinates=count, xCoordinates=x, yCoordinates=y)
        return _line(list(zip(x, y)))

    attributes["polylinefile"] = polyline
    path = resolve_input(polyline_directory, polyline)
    lines = [_line([(point.x, point.y) for point in part.points])
             for part in read_polyfile(path)["objects"]]
    if not lines:
        raise ValueError(f"polyline file {path} is empty")
    return lines[0] if len(lines) == 1 else MultiLineString(lines)


def _number(value):
    return float(value.lower().replace("d", "e"))


def _line(coordinates):
    if len(coordinates) < 2 or not all(isfinite(x) and isfinite(y) for x, y in coordinates):
        raise ValueError("a polyline requires at least two finite XY coordinates")
    line = LineString(coordinates)
    if line.length == 0:
        raise ValueError("polyline has zero length")
    return line


def _locate_compounds(rows, members_by_compound, files):
    dependencies = TopologicalSorter()
    for group_id, members in members_by_compound.items():
        for member in members:
            if member not in rows:
                raise ValueError(f"Compound {group_id!r} in {files[group_id]}: "
                                 f"unknown member {member!r}")
        dependencies.add(group_id, *members)
    try:
        order = list(dependencies.static_order())
    except CycleError as error:
        cycle = " -> ".join(error.args[1])
        raise ValueError(f"Cyclic compound references: {cycle}") from error

    for group_id in order:
        if group_id not in members_by_compound:
            continue
        geometries = [rows[member]["geometry"] for member in members_by_compound[group_id]]
        first = geometries[0]
        if first is not None and all(
            geometry is not None and first.equals(geometry) for geometry in geometries[1:]
        ):
            rows[group_id]["geometry"] = first


def structure_result_lines(structures, branches):
    """Use configured lines or short branch segments for uniquely located structures."""
    rows = {row["id"]: row for group in structures.values() for row in group}
    lines = {}

    def find(structure_id):
        if structure_id not in lines:
            row = rows[structure_id]
            geometry = row["geometry"]
            if isinstance(geometry, LineString):
                lines[structure_id] = geometry
            elif "branchId" in row and "chainage" in row:
                segment = branches[row["branchId"]].structure_segment(row["chainage"])
                lines[structure_id] = segment if isinstance(segment, LineString) else None
            elif members := row.get("structureIds"):
                candidates = [find(member) for member in members]
                first = candidates[0]
                lines[structure_id] = first if first is not None and all(
                    line is not None and first.equals(line) for line in candidates[1:]
                ) else None
            else:
                lines[structure_id] = None
        return lines[structure_id]

    return {structure_id: line for structure_id in rows if (line := find(structure_id)) is not None}
