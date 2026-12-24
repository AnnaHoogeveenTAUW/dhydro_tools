# Inspect D-HYDRO models in QGIS

The **D-HYDRO Tools** toolbar opens model schematisations, result maps and time
series. The plugin targets QGIS 3 starting at version 3.40 and requires Python
3.11 or later in QGIS. It has been tested on QGIS 3.44 LTR on Windows.
Compatibility with QGIS 3.40 to 3.43 is unverified.

Set up the CLI runtime and link the plugin to your QGIS profile before opening
your first model. [CLI installation](cli.md#install-the-commands) · [Editable QGIS installation](development.md#link-the-qgis-plugin)

## Open a model

Choose **Open D-HYDRO model** or drag an MDU or DIMR configuration into QGIS.
The plugin locates the model's `gis/` directory, creates it if needed and
checks existing exports against the model files and exporter revision. It
reuses current layers and rebuilds stale exports in place. When a network
omits its CRS, the plugin warns that it used EPSG:28992 (RD New).

An MDU opens its flow model or the existing DIMR export that includes it.
Opening the DIMR configuration includes its declared components and exchanges.
If an MDU has several possible model roots, open the intended DIMR configuration.
The plugin protects exports that belong to another model. A failed rebuild
keeps the previous export.

Select a model group or one of its layers to choose which model a toolbar
action applies to.

## Read the map

The GeoPackages include styles for the available branches, computational nodes,
2D cells, 1D–2D links, observation points and structures. Structure layers use
`structures_<type>` for points and `structures_<type>_lines` for lines.
Structures without a location still appear in the attribute table.

- **2D cells** use up to ten quantile classes between the lowest and highest
  stored bed levels, from blue to red on the Spectral ramp. `bed_level_units`
  gives the unit. Cells without a stored `bed_level`, including grids with
  only corner levels, have no fill. Light-gray hairline cell outlines appear
  at 1:1000 and closer.
- **1D–2D links** appear at 1:5000 and closer. Their dashed lines and two
  arrowheads mark the connection between a node and a cell.

## Import results and check the export

- **Import results** adds result maps already saved in the export. If the
  export has no maps, the plugin offers to rebuild it with available results.
  When the MAP file stores 1D water levels, **Results** includes
  `map_maximum_waterlevel_1d_nodes`. It uses the same low-to-high Spectral
  palette as bed levels and automatically labels the maxima in metres,
  rounded to two decimal places.
- **Validate GIS export** checks the source files and exporter revision.
  The report explains which sources changed or could not be verified.
- **Rebuild GIS export** closes and reopens the plugin's layers. Surviving
  layers keep their project settings. Close any other view of those
  GeoPackages and finish editing first.

Opening a model applies the same checks to layers already open in QGIS.
The status bar shows validation and export progress while you continue to work.
Rebuild keeps verified plots, including those already open in the Time series
panel. Select objects again to regenerate plots removed by rebuild.
[Rebuild behaviour](cli.md#validate-or-rebuild-an-export)

## Plot time series

Select one or more objects in the active layer and choose **Plot selected
objects**. The **D-HYDRO Tools — Time series** panel opens with a tab for each
available series. If an older model layer lacks a plot selector, rebuild its
export first.

Drag the panel to move it, detach it to float, or resize it to fit your
workspace. The SVG charts scale with the panel. Use **Time series panel** to
reopen it and **Open plot directory** to access the saved files. If the MAP
file leaves a calculation node's ID blank, the plugin can use a unique match
on the model branch ID and offset instead.

## Compare layers between models

Use **Compare models** to subtract one loaded model group from another.
Select two top-level model groups from the dialog. The second group is
subtracted from the first group. Use Ctrl-click in the layer list to select
multiple layers in one comparison run.

Available comparisons:

- `fou_maximum_velocity_1d_nodes` by `element_id`
- `fou_maximum_velocity_2d_faces` by matching cell footprints
- `fou_maximum_waterdepth_2d_faces` by matching cell footprints
- **2D mesh faces (bed levels)** by matching cell footprints in the model's
  **faces** layer in **2d mesh** (`mesh2d_faces`). No result import is needed.
  Use models with the same bed-level units and vertical datum.
- `his_maximum_velocity_observation_points` by `station_id`
- `his_maximum_velocity_structures` by `structure_id`
- **MAP maximum water level at calculation nodes** by `node_id`. Each node
  contributes its highest stored MAP water level, not its maximum depth.
  Compare runs with the same vertical datum and comparable output windows.

HIS structure identifiers come from `*_id` fields or, if absent, `*_name`
fields marked as time-series IDs in the NetCDF file. Existing HIS geometry is
preserved. When it is missing, the GIS export uses a matching model line or
a segment of the model branch extending up to 5 m on either side of the
structure. Unmatched records remain available in the attribute table.

For non-mesh layers, only IDs present in both layers are compared.
For 2D meshes in the same CRS, cells are paired one-to-one by identical
footprints, even if they have different cell IDs. The output keeps the first
model's `source_index`. If only some cells match, the comparison includes
only those whole cells and warns how many cells were excluded from each
model. It does not modify the source meshes, clip individual cells, or
interpolate results. If a mesh layer cannot be compared, its warning includes
a reason code, such as `MESH_NO_SHARED_FACES` or `MESH_CRS_MISMATCH`.
The plugin writes the scratch comparison layer to a top-level group named
`comparison_<model_1>_<model_2>` and keeps the compared layer name
(for example `fou maximum velocity 1d nodes`).
Polygon mesh result and difference layers use light-gray hairline outlines.
Difference layers use the PuOr color ramp. Maximum water-level, maximum water-depth, and bed-level
differences use class breaks at -0.50, -0.25, -0.10, -0.05, -0.01, 0.01,
0.05, 0.10, 0.25, and 0.50 m, with open-ended outer classes.

## Configure the runtime and layer layout

**Runtime** shows the launcher path, version, Git revision and status. Select
**Choose runtime…** to use an existing `dhydro-gis.exe` at a custom location.
**Check again** tests the selected launcher.

In **Settings**, choose a TOML file or use **Edit configuration…** to open a
profile copy of the bundled layout in Notepad. The order in each `items`
list controls the layer order. The first matching rule places a layer, so
put exact layer names before patterns such as `structures_*`. Empty groups
and layers without a matching rule are omitted. Use `visible = false` to
hide a layer or group by default and `expanded = false` to collapse a group.
Save the file and add the model again to apply the layout. Existing QGIS
projects keep their saved layer arrangement. [Bundled layer layout](../dhydro_qgis/layer_tree.toml)
