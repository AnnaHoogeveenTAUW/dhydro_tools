from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date
from pyogrio import write_dataframe

from ._classification import Classification
from ._geopackage import geopackage_destination, geopackage_writer
from ._history import read_station_peaks, read_structure_peaks
from ._map import (
    Mesh,
    TimeAxis,
    Velocity,
    computational_topologies,
    fourier_waterdepth_source,
    fourier_velocity_source,
    mesh_description,
    read_time,
    velocity_source,
)
from ._mesh_geometry import MeshGeometry
from ._model import result_files
from ._styles import _bed_level_qml, bundled_qml, write_qml_styles
from ._timeseries import node_waterlevel_source
from ._velocity import Peaks, read_fourier_peaks, reduce_velocity

_GEOMETRY_BATCH_SIZE = 25_000
_DOMAINS = ("1d", "2d")
_MESH_LOCATIONS = {
    "map": {"1d": ("edge", "node"), "2d": ("face",)},
    "fou": {"1d": ("node",), "2d": ("face",)},
}
_MESH_LAYERS = {
    "edge": ("1d_edges", "LineString"),
    "node": ("1d_nodes", "Point"),
    "face": ("2d_faces", "Polygon"),
}
_STRUCTURES = "his_maximum_velocity_structures"
_STRUCTURE_POINTS = "his_maximum_velocity_structure_points"
_STATIONS = "his_maximum_velocity_observation_points"
_STYLES = {
    "LineString": "maximum_velocity_1d",
    "Point": "maximum_velocity_1d_nodes",
    "Polygon": "maximum_velocity_2d",
}
_FOU_WATERDEPTH_LAYER = "fou_maximum_waterdepth_2d_faces"
_MAP_WATERLEVEL_LAYER = "map_maximum_waterlevel_1d_nodes"
_FOU_WATERDEPTH_CLASSIFICATION = Classification(
    upper_bounds=(0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0),
    labels=("0–0.05 m", "0.05–0.1 m", "0.1–0.2 m", "0.2–0.4 m",
            "0.4–0.6 m", "0.6–0.8 m", "0.8–1 m", "> 1 m"),
    colors=("#f7fbff", "#d3e5f5", "#a8d0eb", "#7db8e0", "#4f9dd2", "#2f80c2", "#1f4b99", "#081d58"),
)
_FOURIER_PERIOD = {
    "analysis_reference_date": "reference_date_in_yyyymmdd",
    "analysis_start_minutes": "starttime_min_max_analysis_in_minutes_since_reference_date",
    "analysis_stop_minutes": "stoptime_min_max_analysis_in_minutes_since_reference_date",
}


def _export_mdu_results(mdu_path, output, *, crs, domain, classification, source, his_path):
    files = result_files(mdu_path)
    if source not in (None, "map", "fou", "his"):
        raise ValueError("source must be 'map', 'fou' or 'his'")
    if his_path is not None:
        files["his"] = Path(his_path).absolute()

    requested = tuple(files)
    if source == "his":
        requested = ("his",)
    elif source is not None:
        requested = (source, "his")

    results = []
    missing = []
    for kind in requested:
        path = files[kind]
        required = kind == source or kind == "his" and his_path is not None
        if not required and not path.is_file():
            missing.append(_missing(path, kind, "result file not found"))
            continue
        run = Results.read(path, crs=crs, source=kind)
        peaks = run._maximum_velocity(domain)
        if required:
            peaks._require_layers()
        results.append(peaks)

    if not results:
        raise FileNotFoundError("No result files found: " + ", ".join(str(path) for path in files.values()))
    _require_available(results, missing)
    _warn(row["message"] for row in missing)
    for peaks in results:
        _warn(peaks.messages)
    return _write_velocity(output, results, missing, classification)


class Results:
    """Open and analyse D-Flow FM results independently of their MDU."""

    def __init__(self, path, crs, identity, source_type="map"):
        self._path = path
        self._crs = crs
        self._identity = identity
        self._source_type = source_type

    @classmethod
    def read(cls, map_path, *, crs=None, source="map"):
        """Open a complete MAP, FOUR or HIS result file."""
        if source not in ("map", "fou", "his"):
            raise ValueError("source must be 'map', 'fou' or 'his'")
        path = Path(map_path).absolute()
        identity = _file_identity(path)
        with Dataset(path, mode="r") as header:
            if (
                re.search(r"_\d{4}_(?:map|fou|his)\.nc$", path.name, re.IGNORECASE)
                or "partition_id" in header.ncattrs()
                or "partition_number" in header.ncattrs()
            ):
                raise ValueError(f"{path.name}: use a complete {source.upper()} file with partitions merged")
            if source != "his" and not computational_topologies(header):
                raise ValueError(f"{path.name}: no computational UGRID mesh found")
        result = cls(path, crs, identity, source)
        result._check_source()
        return result

    def time_series(
        self, *, station=None, structure=None, node_id=None, edge_id=None, face_id=None,
        layer=None, source_index=None, xy=None, structure_type=None, domain=None,
        right_axis="velocity", signed_velocity=False,
    ) -> pd.DataFrame:
        """Read stored time series at one native MAP or HIS location."""
        from ._locations import select_location
        from ._timeseries import read_selected

        selection = select_location(
            station, structure, node_id, edge_id, face_id, layer, source_index, xy, structure_type, domain,
        )
        return read_selected(self, selection, right_axis, signed_velocity)

    def maximum_velocity(self, domain="auto") -> MaximumVelocity:
        """Return peak speeds in m/s on native mesh elements or HIS features.

        MAP and HIS retain the earliest output time of a peak. FOUR provides
        stored maxima and analysis windows. The domain selector applies to meshes.
        """
        peaks = self._maximum_velocity(domain)
        peaks._require_layers()
        _warn(peaks.messages)
        return peaks

    def _maximum_velocity(self, domain):
        if domain != "auto" and domain not in _DOMAINS:
            raise ValueError("domain must be 'auto', '1d' or '2d'")
        self._check_source()
        with Dataset(self._path, mode="r") as header:
            created = getattr(header, "date_created", None)
            if self._source_type == "his":
                peaks = self._history_velocity(header)
            else:
                peaks = self._mesh_velocity(header, domain)
        for row in peaks._rows:
            row["date_created"] = created
        self._check_source()
        return peaks

    def _mesh_velocity(self, header, domain):
        peaks = MaximumVelocity(self)
        source_type = self._source_type
        fourier = source_type == "fou"
        find_velocity = fourier_velocity_source if fourier else velocity_source
        topologies = computational_topologies(header)
        time_axes = {}
        for selected in _DOMAINS if domain == "auto" else (domain,):
            matching = [var for var in topologies if f"{var.topology_dimension}d" == selected]
            if len(matching) > 1:
                names = ", ".join(var.name for var in matching)
                raise ValueError(f"{self._path.name}: {selected}: ambiguous computational meshes ({names})")
            if not matching and domain == "auto":
                continue

            for location in _MESH_LOCATIONS[source_type][selected]:
                layer = f"{source_type}_maximum_velocity_{_MESH_LAYERS[location][0]}"
                details = {"domain": selected, "location": location, "layer_name": layer}
                if not matching:
                    peaks._skip(f"{selected}: computational mesh is absent", **details)
                    continue
                mesh = mesh_description(header, matching[0], location)
                if not mesh.size:
                    peaks._skip(f"{selected}: computational mesh has no {location}s", **details)
                    continue
                waterdepth_added = False
                waterlevel_added = False
                if not fourier and selected == "1d" and location == "node":
                    level_source, level_reason = node_waterlevel_source(header, mesh)
                    if level_source is not None:
                        if level_source.time not in time_axes:
                            time_axes[level_source.time] = read_time(header, level_source)
                        level_time = time_axes[level_source.time]
                        values = reduce_velocity(self._path, header, mesh.size, level_source, level_time)
                        peaks._meshes[_MAP_WATERLEVEL_LAYER] = _MeshVelocity(
                            mesh, level_source, level_time, values, "waterlevel",
                        )
                        peaks._rows.append(_available(
                            self, domain=selected, location=location, layer_name=_MAP_WATERLEVEL_LAYER,
                            mesh=mesh.topology, variables=json.dumps(level_source.names),
                            input_units=json.dumps(level_source.units), operation="max(water_level)",
                            output_units="m", legend="", **_time_summary(level_time),
                        ))
                        waterlevel_added = True
                    else:
                        peaks._skip(level_reason, warn=False, domain=selected, location=location,
                                    layer_name=_MAP_WATERLEVEL_LAYER)
                if fourier and selected == "2d" and location == "face":
                    depth_source, _ = fourier_waterdepth_source(header, mesh)
                    if depth_source is not None:
                        depth_values = read_fourier_peaks(header, mesh, depth_source)
                        peaks._meshes[_FOU_WATERDEPTH_LAYER] = _MeshVelocity(
                            mesh, depth_source, None, depth_values, "waterdepth",
                        )
                        peaks._rows.append(_available(
                            self, domain=selected, location=location, layer_name=_FOU_WATERDEPTH_LAYER,
                            mesh=mesh.topology, variables=json.dumps(depth_source.names),
                            input_units=json.dumps(depth_source.units), operation="stored_maximum",
                            output_units="m", legend=_legend_json(_FOU_WATERDEPTH_CLASSIFICATION),
                            **_fourier_summary(header[depth_source.names[0]]),
                        ))
                        waterdepth_added = True
                source, reason = find_velocity(header, mesh)
                if source is None:
                    # MAP node fields are optional when edge output is already available.
                    optional = source_type == "map" and location == "node" and "1d" in peaks.domains
                    peaks._skip(reason, warn=not optional and not waterdepth_added and not waterlevel_added, **details)
                    continue
                if fourier:
                    time = None
                    values = read_fourier_peaks(header, mesh, source)
                    coverage = _fourier_summary(header[source.names[0]])
                else:
                    if source.time not in time_axes:
                        time_axes[source.time] = read_time(header, source)
                    time = time_axes[source.time]
                    values = reduce_velocity(self._path, header, mesh.size, source, time)
                    coverage = _time_summary(time)
                peaks._meshes[layer] = _MeshVelocity(mesh, source, time, values, "velocity")
                peaks._rows.append(_available(
                    self, **details, **coverage, mesh=mesh.topology, variables=json.dumps(source.names),
                    input_units=json.dumps(source.units),
                    operation="stored_maximum" if fourier else f"max({source.operation})",
                ))
        return peaks

    def _history_velocity(self, header):
        peaks = MaximumVelocity(self)
        groups, crs = read_structure_peaks(header, self._path, self._crs)
        station, reason = read_station_peaks(header, self._path, self._crs)
        peaks._structures = groups
        peaks._structure_crs = crs
        peaks._station = station
        if not groups:
            peaks._skip("no structure velocity series with corresponding structure IDs",
                        domain="structures", location="structure", layer_name=_STRUCTURES, warn=station is None)
        for group in groups:
            if group.geometry_unwritten:
                peaks._messages.append(
                    f"{self._path.name}: {group.variable} line geometry is unwritten; "
                    "exporting velocity values without geometry."
                )
            points = _point_geometries(group)
            for layer in (_STRUCTURES, _STRUCTURE_POINTS):
                selected = points if layer == _STRUCTURE_POINTS else ~points
                if selected.any():
                    peaks._rows.append(_available(
                        self, domain="structures", location="structure", layer_name=layer,
                        structure_type=group.structure_type, variables=json.dumps([group.variable]),
                        operation="max(absolute)", input_units=json.dumps([group.units]),
                        **_time_summary(group.time),
                    ))
        if station is None:
            peaks._skip(reason, domain="observation_points", location="station",
                        layer_name=_STATIONS, warn=not groups)
        else:
            peaks._rows.append(_available(
                self, domain="observation_points", location="station", layer_name=_STATIONS,
                variables=json.dumps(station.source.names), operation=f"max({station.source.operation})",
                input_units=json.dumps(station.source.units), **_time_summary(station.time),
            ))
        return peaks

    def _check_source(self):
        try:
            identity = _file_identity(self._path)
        except OSError as error:
            raise ValueError(f"Result source changed: {self._path}") from error
        if identity != self._identity:
            raise ValueError(f"Result source changed: {self._path}")


@dataclass(frozen=True)
class _MeshVelocity:
    mesh: Mesh
    source: Velocity
    time: TimeAxis | None
    peaks: Peaks
    metric: str


class MaximumVelocity:
    """Access spatial speed maxima for a single result file."""

    def __init__(self, run):
        self._run = run
        self._meshes = {}
        self._structures = ()
        self._structure_crs = None
        self._station = None
        self._rows = []
        self._messages = []

    @property
    def domains(self):
        """Return the available mesh domains."""
        return tuple(dict.fromkeys(result.mesh.domain for result in self._meshes.values()))

    @property
    def layers(self):
        """Return the available source-qualified layer names."""
        return tuple(dict.fromkeys(row["layer_name"] for row in self._rows if row["status"] == "available"))

    @property
    def messages(self):
        """Return diagnostics for requested mesh or history results."""
        return tuple(self._messages)

    def to_geodataframe(self, domain, *, classification=None) -> gpd.GeoDataFrame:
        """Build a spatial table by layer name or mesh-domain shorthand."""
        run = self._run
        old_locations = _MESH_LOCATIONS.get(run._source_type, {}).get(domain)
        layer = domain
        if old_locations:
            suffix = _MESH_LAYERS[old_locations[0]][0]
            layer = f"{run._source_type}_maximum_velocity_{suffix}"
        if layer not in self.layers:
            raise ValueError(f"No {domain!r} result; available layers are {self.layers}")
        legend = classification if classification is not None else Classification()
        run._check_source()
        if layer in self._meshes:
            result = self._meshes[layer]
            legend = _mesh_classification(result, classification if classification is not None else Classification())
            value_field = _mesh_value_field(result)
            with Dataset(run._path, mode="r") as header:
                geometry = MeshGeometry(header, result.mesh, result.source, run._crs)
                frame = _frame(result, geometry, slice(0, result.mesh.size), legend, value_field)
        else:
            frame, _ = self._history_frame(layer, classification if classification is not None else Classification())
        run._check_source()
        return frame

    def to_geopackage(self, path, *, classification=None, his_path=None) -> Path:
        """Write styled speed maxima with optional companion HIS results."""
        path = geopackage_destination(path)
        results = [self]
        if his_path is not None:
            if self._run._source_type == "his":
                raise ValueError("his_path is only available as a companion to MAP or FOUR")
            results.append(Results.read(his_path, crs=self._run._crs, source="his").maximum_velocity())
        return _write_velocity(path, results, [], classification)

    def _skip(self, reason, *, warn=True, **details):
        row = _missing(self._run._path, self._run._source_type, reason, **details)
        self._rows.append(row)
        if warn:
            self._messages.append(row["message"])

    def _require_layers(self):
        _require_available([self], [])

    def _history_frame(self, layer, classification):
        if layer == _STATIONS:
            return _station_frame(self._station, classification), "Point"
        points = layer == _STRUCTURE_POINTS
        return _structure_frame(self._structures, self._structure_crs, classification, points), (
            "Point" if points else "LineString"
        )


def _write_velocity(path, results, missing, classification, *, link_faces=None, node_ids=None):
    legend = classification if classification is not None else Classification()
    summary = _summary(results, missing, legend)
    with geopackage_writer(path) as temporary:
        styles = {}
        for peaks in results:
            run = peaks._run
            run._check_source()
            if peaks._meshes:
                with Dataset(run._path, mode="r") as header:
                    for layer, result in peaks._meshes.items():
                        _, geometry_type = _MESH_LAYERS[result.mesh.location]
                        geometry = MeshGeometry(header, result.mesh, result.source, run._crs)
                        mesh_legend = _mesh_classification(result, legend)
                        value_field = _mesh_value_field(result)
                        style = _mesh_style(result, geometry_type)
                        model_indices = (link_faces(layer, geometry)
                                         if link_faces is not None and result.mesh.location == "face" else None)
                        model_node_ids = (node_ids(header, result.mesh)
                                          if node_ids is not None and result.metric == "waterlevel" else None)
                        for start in range(0, result.mesh.size, _GEOMETRY_BATCH_SIZE):
                            section = slice(start, min(start + _GEOMETRY_BATCH_SIZE, result.mesh.size))
                            frame = _frame(result, geometry, section, mesh_legend, value_field)
                            if model_indices is not None:
                                frame["model_face_index"] = model_indices[section]
                            if model_node_ids is not None:
                                frame["node_id"] = model_node_ids[section]
                            write_dataframe(frame, temporary, layer=layer, driver="GPKG",
                                            geometry_type=geometry_type, append=start > 0)
                        styles[layer] = (
                            _bed_level_qml(bundled_qml("map_maximum_waterlevel_1d_nodes.qml"),
                                           result.peaks.speed, field=value_field)
                            if result.metric == "waterlevel" else mesh_legend._qml(style)
                        )
                        del frame, geometry
            for layer in peaks.layers:
                if layer in peaks._meshes:
                    continue
                frame, geometry_type = peaks._history_frame(layer, legend)
                write_dataframe(frame, temporary, layer=layer, driver="GPKG", geometry_type=geometry_type)
                styles[layer] = legend._qml(_STYLES[geometry_type])
        write_dataframe(summary, temporary, layer="result_summary", driver="GPKG")
        write_qml_styles(temporary, styles, description="D-HYDRO maximum results")
        for peaks in results:
            peaks._run._check_source()
    return path


def _available(run, **details):
    return {"source_type": run._source_type, "source_file": run._path.name,
            "status": "available", "message": None, **details}


def _missing(path, source_type, reason, **details):
    return {"source_type": source_type, "source_file": path.name, "status": "unavailable",
            "message": f"{path.name}: {reason}", **details}


def _require_available(results, missing):
    if not any(peaks.layers for peaks in results):
        messages = [row["message"] for peaks in results for row in peaks._rows]
        messages.extend(row["message"] for row in missing)
        raise ValueError(" / ".join(messages) or "No requested velocity results are available")


def _warn(messages):
    for message in dict.fromkeys(messages):
        warnings.warn(message, UserWarning, stacklevel=3)


def _legend_json(classification):
    return json.dumps({
        "upper_bounds_m_s": classification.upper_bounds,
        "labels": classification.labels,
        "colors": classification.colors,
        "nodata_label": classification.nodata_label,
        "nodata_color": classification.nodata_color,
    }, ensure_ascii=False)


def _mesh_classification(result, classification):
    return _FOU_WATERDEPTH_CLASSIFICATION if result.metric == "waterdepth" else classification


def _mesh_style(result, geometry_type):
    if result.metric == "waterdepth":
        return "maximum_velocity_2d"
    return _STYLES[geometry_type]


def _mesh_value_field(result):
    return {"waterdepth": "max_waterdepth_m", "waterlevel": "max_water_level_m",
            "velocity": "max_velocity_m_s"}[result.metric]


def _summary(results, missing, classification):
    rows = [dict(row) for peaks in results for row in peaks._rows] + missing
    _compare_coverage(rows)
    summary = pd.DataFrame(rows)
    summary["source_map"] = summary["source_file"].where(summary["source_type"] == "map")
    output_units = summary.get("output_units")
    legends = summary.get("legend")
    summary["output_units"] = output_units.fillna("m/s") if output_units is not None else "m/s"
    summary["legend"] = legends.fillna(_legend_json(classification)) if legends is not None else _legend_json(classification)
    return summary.astype({
        "message": "string", "source_map": "string", "time_steps": "Int64",
        "date_created": "string", "coverage_warning": "string",
    })


def _compare_coverage(rows):
    periods = {}
    for row in rows:
        row["coverage_warning"] = None
        if row["status"] == "available":
            key = tuple(row.get(field) for field in ("source_type", "source_file", "calendar", "start_time", "end_time"))
            periods.setdefault(key, []).append(row)
    for first, second in combinations(periods, 2):
        if first[0] == second[0]:
            continue
        first_calendar, second_calendar = map(_calendar, (first[2], second[2]))
        start, end, other_start, other_end = (stamp and stamp.rstrip("Z") for stamp in (*first[3:], *second[3:]))
        names = f"{first[0].upper()} {first[1]} and {second[0].upper()} {second[1]}"
        if not all((first_calendar, start, end, other_start, other_end)) or first_calendar != second_calendar:
            message = f"Model-time coverage cannot be compared for {names}"
        elif end < other_start or other_end < start:
            message = (f"No overlap in model-time coverage for {names} "
                       f"({first[3]} to {first[4]}; {second[3]} to {second[4]})")
        else:
            continue
        _warn([message])
        for row in periods[first] + periods[second]:
            previous = row["coverage_warning"]
            row["coverage_warning"] = f"{previous}\n{message}" if previous else message


def _calendar(name):
    return {"gregorian": "standard", "365_day": "noleap", "366_day": "all_leap"}.get(name, name)


def _fourier_summary(var):
    coverage = {field: getattr(var, attr, None) for field, attr in _FOURIER_PERIOD.items()}
    coverage.update(time_steps=None, start_time=None, end_time=None)
    try:
        date_value = coverage["analysis_reference_date"]
        if date_value is None or int(date_value) != float(date_value):
            return coverage
        date = datetime.strptime(str(int(date_value)), "%Y%m%d").date()
        start = float(coverage["analysis_start_minutes"])
        end = float(coverage["analysis_stop_minutes"])
        if not (np.isfinite(start) and np.isfinite(end) and start <= end):
            return coverage
        units = f"minutes since {date.isoformat()} 00:00:00 +00:00"
        calendar = str(getattr(var, "calendar", "standard")).lower()
        dates = num2date([start, end], units, calendar)
    except (TypeError, ValueError, OverflowError):
        return coverage
    suffix = "Z" if calendar in {"standard", "gregorian", "proleptic_gregorian", "julian"} else ""
    return {**coverage, "time_units": units, "calendar": calendar,
            "start_time": dates[0].isoformat() + suffix, "end_time": dates[1].isoformat() + suffix}


def _time_summary(time):
    return {
        "time_units": time.units, "calendar": time.calendar,
        "start_time": time.timestamps[0], "end_time": time.timestamps[-1],
        "time_steps": len(time.values),
    }


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _frame(result, geometry, section, classification, value_field):
    shapes, identifiers = geometry.batch(section)
    if result.metric == "waterlevel":
        classification = None
        ids = identifiers.get("element_id")
        identifiers["node_id"] = pd.array(ids if ids is not None else [None] * len(shapes), dtype="string")
    columns = _peak_columns(result.peaks, result.time, section, classification, value_field)
    return gpd.GeoDataFrame(
        {
            "source_index": np.arange(section.start, section.stop, dtype="int64"),
            **identifiers,
            **columns,
        },
        geometry=shapes, crs=geometry.crs,
    )


def _point_geometries(group):
    return np.asarray([shape is not None and shape.geom_type == "Point" for shape in group.geometries])


def _structure_frame(groups, crs, classification, points):
    frames = []
    for group in groups:
        size = len(group.ids)
        selection = _point_geometries(group)
        selected = selection if points else ~selection
        if not selected.any():
            continue
        attrs = {
            "source_index": np.arange(size, dtype="int64"),
            "structure_id": group.ids,
            "structure_type": group.structure_type,
            "source_variable": group.variable,
            **_peak_columns(group.peaks, group.time, slice(0, size), classification, "max_velocity_m_s"),
        }
        frame = gpd.GeoDataFrame(attrs, geometry=group.geometries, crs=crs)
        frames.append(frame.loc[selected])
    return pd.concat(frames, ignore_index=True)


def _station_frame(station, classification):
    size = len(station.ids)
    attrs = {
        "source_index": np.arange(size, dtype="int64"),
        "station_id": station.ids,
        "station_name": station.names,
        **_peak_columns(station.peaks, station.time, slice(0, size), classification, "max_velocity_m_s"),
    }
    return gpd.GeoDataFrame(attrs, geometry=station.geometries, crs=station.crs)


def _peak_columns(peaks, time, section, classification, value_field):
    speed = peaks.speed[section].copy()
    if time is None:
        # FOUR stores the value of the peak alone. The elapsed time and sample
        # count cannot be reconstructed from the analysis window.
        count = len(speed)
        time_columns = {
            "time_of_max": pd.array([None] * count, dtype="string"),
            "time_index": pd.array([None] * count, dtype="Int64"),
            "source_time_value": np.full(count, np.nan),
            "valid_count": pd.array([None] * count, dtype="Int64"),
        }
    else:
        time_columns = _peak_time_columns(peaks, time, section)
    columns = {
        value_field: speed,
        **time_columns,
    }
    if classification is not None:
        class_ids, labels = classification._classes(speed)
        columns.update(class_id=class_ids, class_label=pd.array(labels, dtype="string"))
    return columns


def _peak_time_columns(peaks, time, section):
    indices = peaks.time_index[section].copy()
    missing = indices < 0
    timestamps = time.timestamps[indices]
    timestamps[missing] = None
    time_values = time.values[indices]
    if time_values.dtype.kind in "iu":
        source_time = pd.arrays.IntegerArray(time_values.astype("int64"), missing)
    else:
        source_time = time_values.astype("float64")
        source_time[missing] = np.nan
    return {
        "time_of_max": pd.array(timestamps, dtype="string"),
        "time_index": pd.arrays.IntegerArray(indices, missing),
        "source_time_value": source_time,
        "valid_count": peaks.valid_count[section].copy(),
    }
