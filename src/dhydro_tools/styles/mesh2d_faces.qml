<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology">
  <renderer-v2 type="RuleRenderer" symbollevels="1">
    <rules>
      <rule symbol="outline" filter="@map_scale &lt;= 1000" label="Cell outlines" />
    </rules>
    <symbols>
      <symbol name="bed_level" type="fill" alpha="1">
        <layer class="SimpleFill" pass="0" enabled="1">
          <Option type="Map">
            <Option type="QString" name="style" value="solid" />
            <Option type="QString" name="color" value="255,255,191,255" />
            <Option type="QString" name="outline_style" value="no" />
          </Option>
        </layer>
      </symbol>
      <symbol name="outline" type="fill" alpha="1">
        <layer class="SimpleFill" pass="1" enabled="1">
          <Option type="Map">
            <Option type="QString" name="style" value="no" />
            <Option type="QString" name="outline_color" value="211,211,211,255" />
            <Option type="QString" name="outline_style" value="solid" />
            <Option type="QString" name="outline_width" value="0" />
            <Option type="QString" name="outline_width_unit" value="MM" />
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
