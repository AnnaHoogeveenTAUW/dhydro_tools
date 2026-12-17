# Command-line tools

## Install the commands

Install Pixi on 64-bit Windows. From the repository directory, run the
following commands in PowerShell. These steps were tested with Pixi 0.85.0.
[Pixi installation](https://pixi.prefix.dev/latest/installation/)

```powershell
pixi global install --path .
dhydro-gis runtime --json
```

The runtime check reports `ready` when GeoPackage, NetCDF and plotting support
are available. Pixi includes Python and exposes all five commands from one
`dhydro-tools` environment. Add Pixi's global bin directory to your user
`PATH` to run the commands from any directory. The default is
`%USERPROFILE%\.pixi\bin`. Relative file paths resolve from your working
directory.

The default installation reads Python code and styles from the checkout.
Keep that checkout at the path you installed it from. For a new installation
with its own copy of the code and styles, set the following PowerShell
variable before installing and updating.

```powershell
$env:BUILD_EDITABLE_PYTHON = 'false'
```

### Update or remove the commands

After updating the checkout, refresh the global environment. To reinstall it,
run the force-reinstall command from the repository directory.

```powershell
pixi global update dhydro-tools
pixi global install --path . --force-reinstall
```

Remove the environment and its commands together.

```powershell
pixi global uninstall dhydro-tools
```

## Export a GIS directory

Use `dhydro-gis prepare` to create or refresh a model's default GIS export.
It checks the source files and generator revision and reuses a current export.
This is the workflow used by QGIS.

```sh
dhydro-gis prepare dimr_config.xml
```

An MDU can reuse a DIMR export if the configuration declares that MDU. Use
the DIMR configuration to expand an existing FM export of that model.
If several model roots match an MDU, choose the intended DIMR configuration.
An occupied directory with another or unknown owner is left intact.

### Export to a new destination

Use `dhydro-gis` to create a shareable directory containing a manifest and
styled GeoPackages. Add `--results` to include available speed maxima.

```sh
dhydro-gis locate dimr_config.xml --json
dhydro-gis export dimr_config.xml
dhydro-gis export dimr_config.xml gis-with-results --results
```

| Input | Export scope | Default destination |
| --- | --- | --- |
| DIMR configuration | Declared components, exchanges and supported FM schematisations | `gis/` beside the XML |
| MDU referenced by a DIMR configuration in a parent directory | The selected FM model | `gis/` beside the DIMR configuration |
| Standalone MDU | The selected FM model | `gis/` beside the MDU |

An explicit destination takes precedence. If readable DIMR configurations in
different directories reference the same MDU, supply a destination. Each
destination holds one export scope. Run `locate` to see the existing export
or proposed destination before exporting. When a network omits its CRS,
`dhydro-gis` uses EPSG:28992 (RD New) and reports a warning. Supply `--crs`
when the network uses a different CRS.

The `model/` directory works before the first simulation. An export without
`--results` inventories MAP, FOUR and HIS files from filesystem metadata.
With `--results`, the exporter also reads and hashes the result files and
writes available maps to `results/`. A DIMR export includes component and
exchange tables in `model/dimr.gpkg`.

The `manifest.json` records the exporter version and Git commit, source hashes,
components, product paths, layer groups, fields and object references.
`export_scope` is `fm` or `dimr`.
Product paths are relative to the manifest. The entrypoint and model root are
relative to the manifest where possible. Source paths are relative to the
entrypoint directory where possible. If several model roots match an MDU
exported to an explicit destination, `model_root` is `null`.

### Validate or rebuild an export

```sh
dhydro-gis validate gis --json
dhydro-gis rebuild gis
dhydro-gis rebuild gis --results
```

Validation checks the exporter revision and hashes model inputs. It also
checks simulation outputs for exports made with results. A schematisation-only
export stays current when simulation outputs change. The exit codes are `0`
for current, `1` for stale, `2` for invalid and `3` for unverified. Local
changes to the exporter or incomplete verification can produce an unverified
result.

Rebuild uses the recorded result option by default. Older manifests without
the option include results. Use `rebuild --results` to add result maps to an
existing export. If no supported result maps can be produced, this command
reports `no_result_maps` and keeps the previous export and its charts.

Close the export's GeoPackages before rebuilding. A successful rebuild keeps
verified plots and removes the rest of the managed `gis/plots/` directory.
Keep personal copies elsewhere. Use `--entrypoint PATH` to locate a moved
source model with the same entrypoint path within the model. To export a
different scope, choose another destination.

### Plot selected objects

Create `selection.json` with component IDs from the manifest and native object
IDs from the model. For example, select station `OBS_001` from component `DFM`.

```json
[{"component": "DFM", "station": "OBS_001"}]
```

```sh
dhydro-gis plot gis --objects selection.json --json
```

Add entries to the array to plot several objects. Each available series
produces an SVG in `plots/`. Use `--format png` for PNG files. The report
lists saved plots and failed selections.
To select a result row by index, copy the component, layer name and source
digest from its `plot_selector` and fill the listed fields from the row. The
index is zero-based and requires the checksum of its source.

With a schematisation-only export, an object ID can use results from a later run.
With a result-inclusive export, the result source must match the exported maps.
The exporter reuses a saved plot when the selection, plot parameters, result
checksum, generator revision and file checksum match. Missing or stale plots
are rendered when requested. Rebuild after a new run if the export includes
result maps.

## Export a stand-alone model or result file

```sh
export_fm_model DFM.mdu inspection.gpkg --crs EPSG:28992
export_fm_results DFM.mdu maximum_velocity.gpkg --crs EPSG:28992
```

Use these commands for individual styled GeoPackages. `dhydro-export` is an
alias for `export_fm_model`. Choose a new output file for each export.
[Model layers and styles](qgis.md#read-the-map)

A result export from an MDU includes available MAP, FOUR and HIS files. Use
merged NetCDF files for a parallel run. Use `--domain 1d` to restrict the mesh
results to 1D. A standalone NetCDF defaults to MAP. Use `--source fou` or
`--source his` for the other file types.

| Layer | Result |
| --- | --- |
| `map_maximum_velocity_1d_edges` | Absolute velocity along each 1D connection |
| `map_maximum_velocity_1d_nodes` | Speed at each 1D water-level point |
| `map_maximum_velocity_2d_faces` | Depth-averaged speed in each 2D cell |
| `fou_maximum_velocity_1d_nodes`, `fou_maximum_velocity_2d_faces` | Solver maxima over the FOUR analysis window |
| `his_maximum_velocity_structures`, `his_maximum_velocity_structure_points` | Absolute speed through each structure |
| `his_maximum_velocity_observation_points` | Speed at each observation station |

MAP and HIS record the first saved time of each peak in `time_of_max`. FOUR
leaves the field empty. Check `result_summary` for source files, periods and
warnings. The default legend uses green through 5 m/s, yellow through 10 m/s,
orange through 20 m/s, red above 20 m/s and grey for missing data.

In a GIS export, `no_velocity_product` identifies the source, component and
layer that lack a supported speed field. A MAP file can contain water levels
while a FOUR file supplies speed maxima.

For 2D result cells, `source_index` is the result index and `model_face_index`
is the verified model counterpart. The exporter checks unique native and
global IDs and can also match unique cell polygons with exact XY coordinates
in the same CRS. Cell and vertex order can differ. Ambiguous or conflicting
matches leave `model_face_index` empty. The manifest's `face_matching` report
counts missing, unmatched and non-unique IDs and records the matching methods.

## Plot a single time series

```sh
export_fm_plot DFM.mdu station.png --station OBS_001
export_fm_plot DFM.mdu cell.svg --xy 195000 325000
export_fm_plot DFM.mdu discharge.png --station OBS_001 --right-axis discharge
```

Pass an MDU or a MAP or HIS NetCDF file. Station and structure plots use HIS.
Mesh plots use MAP. Select a different object with `--structure`,
`--node-id`, `--edge-id`, `--face-id` or `--layer NAME --source-index N`.
The index is zero-based and tied to the selected MAP or HIS layer. Use
`--structure-type` to disambiguate a HIS structure selection. Coordinates
passed to `--xy` identify the containing 2D cell in the grid CRS.

The left axis shows water and bed levels. The right axis shows speed or
discharge. Both endpoints of a 1D connection and both sides of a structure
are shown separately where data are available. Blue shading marks water
above a known bed. Missing data appear as gaps or a message. Use
`--signed-velocity` for stored directional velocity.
