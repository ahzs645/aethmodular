import type { FigureVariant } from '@/components/Figure'
import type { MeetingSpec } from './types'

const ceiling = { column: 'ceiling', label: 'HIPS ceiling', default: '2.26 · central' }
const cohort = { column: 'cohort', label: 'Filters' }
const adjusted = { column: 'mode', label: 'Compare', default: 'Within season and year' }
const calendar = 'Within season and year removes the mean rank for each season of each October–September cycle. Within month and year uses each calendar month instead. Selecting a season alone shows its unadjusted ranks.'
const weather = 'Plus weather also accounts for rain, relative humidity, mixing height, temperature and wind speed on each filter’s sampling window.'
const pmf = 'Historical PMF shares are shares of organic matter and sum to one per filter. A larger share can reflect other factors shrinking. Factor labels are provisional.'
const pmfNote = { noteAlways: true, noteSummary: 'PMF shares are of organic matter and sum to one. Factor labels are provisional.', note: pmf }
const ceilingNote = 'The bounds come from the 90% interval of the IMPROVE response fit. The 2015–25 fit is a separate scenario.'
const optics = 'HIPS measures absorption. The assumed response curve cannot establish absolute EC accuracy at Addis.'
const carbon: FigureVariant = {
  key: 'carbon', label: 'Carbon', choices: [
    { value: 'ec', label: 'EC share' },
    { value: 'oc', label: 'OC share', patch: { y: 'OC %', yLabel: 'FTIR OC / PM₂.₅ (%)' } },
    { value: 'total', label: 'TC share', patch: { y: 'TC %', yLabel: 'FTIR (EC + OC) / PM₂.₅ (%)' } },
    { value: 'ratio', label: 'OC / EC', patch: { y: 'OC / EC', yLabel: 'FTIR OC / EC' } },
    { value: 'mass', label: 'EC mass', patch: { y: 'EC', yLabel: 'FTIR EC (µg/m³)' } },
    { value: 'organic', label: 'OC mass', patch: { y: 'OC', yLabel: 'FTIR OC (µg/m³)' } },
  ],
}
const split: FigureVariant = { key: 'split', label: 'View', choices: [
  { value: 'together', label: 'Together' }, { value: 'apart', label: 'By season', patch: { facet: 'Season' } },
] }
const heat = { row: 'row', column: 'outcome', value: 'rho', valueLabel: 'Rank correlation', cell: [72, 28] as [number, number] }
const scatter = { x: 'Humidity', y: 'EC %', idColumn: 'id', color: 'Season', yLabel: 'FTIR EC / PM₂.₅ (%)',
  tipColumns: ['date', 'Season', 'lot', 'PM₂.₅', 'EC', 'OC'] }

export default {
  id: 'seasonal-carbon-20261211',
  label: 'Dec 11, 2026', date: '2026-12-11', short: 'Seasonal carbon',
  title: 'Seasonal carbon in Addis Ababa and its links to weather and PMF',
  command: 'uv run aeth gallery rebuild --only seasonal-carbon',
  intro: '@intro',
  sections: [
    {
      id: 'carbon', title: '1. Carbon makes up more of the particle mass in Kiremt', text: '@carbon',
      figures: [
        {
          kind: 'bars', id: 'sc-shares', equations: 'hips-shares', table: 'change', label: 'label', value: 'change', color: 'Season',
          title: 'Carbon fractions and HIPS by season', finding: 'How the carbon fractions and HIPS absorption per unit mass change from Bega',
          choose: [cohort, ceiling], sort: 'none', format: 'pct', xLabel: 'Change from the Bega median',
          subtitle: 'Each filter supplies EC, OC and HIPS divided by its own PM₂.₅ mass. Only adjusted HIPS changes with the assumed ceiling.',
          noteAlways: true, noteSummary: '246 filters before restrictions. Changes compare median per-filter ratios.', note: '246 matched filters before restrictions. Bega covers Oct–Jan, Belg Feb–May and Kiremt Jun–Sep. These are relative changes in medians of per-filter ratios to PM₂.₅. ' + ceilingNote,
        },
        {
          kind: 'table', id: 'sc-levels', table: 'overview', title: 'Carbon and measured particle mass on the same filters',
          subtitle: 'December 2022 to March 2026, all matched filters. Medians of individual ratios can differ from ratios of medians.',
          columns: [{ key: 'Season' }, { key: 'n', label: 'Filters', format: 'int' }, { key: 'PM₂.₅' }, { key: 'EC' }, { key: 'OC' },
            { key: 'EC share', format: 'pct' }, { key: 'OC share', format: 'pct' }, { key: 'TC share', format: 'pct' }, { key: 'OC / EC' }],
          noteAlways: true, noteSummary: 'FTIR carbon in µg/m³. Shares use PM₂.₅ on each filter.', note: 'EC and OC are FTIR estimates in µg/m³. Total carbon (TC) is EC + OC. Each share divides by PM₂.₅ on that filter before taking the median. The page uses fixed samples and local controls.',
        },
        {
          kind: 'heatmap', id: 'sc-cycle', table: 'cycles', row: 'period', column: 'Season', value: 'ec',
          title: 'Do the carbon fractions rise in the same years?', valueLabel: 'Median EC share',
          ramp: 'sequential', cell: [104, 32], format: 'pct', domain: [0, 0.4],
          variants: [{ key: 'metric', label: 'Show', choices: [
            { value: 'ec', label: 'EC share' },
            { value: 'oc', label: 'OC share', patch: { value: 'oc', valueLabel: 'Median OC share' } },
            { value: 'tc', label: 'TC share', patch: { value: 'tc', valueLabel: 'Median TC share', domain: [0, 0.65] } },
            { value: 'n', label: 'Filters', patch: { value: 'n', valueLabel: 'Filters', format: 'int', domain: [0, 40] } },
            { value: 'months', label: 'Months covered', patch: { value: 'months', valueLabel: 'Months with samples', format: 'int', domain: [0, 4] } },
          ] }],
          noteAlways: true, noteSummary: 'Blank cells lack samples. Kiremt 2025 has only six filters.', note: 'The record spans December 2022 to March 2026. Blank cells have no samples. Check coverage before comparing years. Only six filters represent Kiremt 2025.',
        },
        {
          kind: 'table', id: 'sc-bases', equations: 'hips-shares', table: 'change', choose: [cohort, ceiling],
          title: 'Sample counts and medians by season', finding: 'Sample counts and medians behind the seasonal comparison',
          columns: [{ key: 'measure', label: 'Measure' }, { key: 'bega_n', format: 'int', label: 'Bega n' }, { key: 'ref', format: 'f3', label: 'Bega' },
            { key: 'Season' }, { key: 'n', format: 'int' }, { key: 'median', format: 'f3', label: 'Median' }, { key: 'change', format: 'pct', label: 'Change' }],
          noteAlways: true, noteSummary: 'Shares in g/g and absorption in m²/g. The depth limit changes the sample.', note: 'Carbon shares in g/g and HIPS absorption per unit mass in m²/g. Direct HIPS omits readings recovered from public HIPS BC. The depth restriction changes the filter mix.',
        },
      ],
    },
    {
      id: 'weather', title: '2. Weather on the days each filter sampled', text: '@weather',
      figures: [
        {
          kind: 'scatter', id: 'sc-weather-points', table: 'points', ...scatter, xLabel: 'Relative humidity (%)',
          title: 'Carbon against weather', finding: 'Do wetter or less ventilated conditions coincide with more carbon?',
          subtitle: 'Each point is one of 246 matched filters. Split the plot by season to look for a pattern inside each group.',
          variants: [{ key: 'met', label: 'Weather', choices: [
            { value: 'humidity', label: 'Humidity' },
            { value: 'height', label: 'Mixing height', patch: { x: 'Mixing height', xLabel: 'Boundary-layer height (m)' } },
            { value: 'rain', label: 'Rain', patch: { x: 'Rain', xLabel: 'Precipitation (mm/day)' } },
            { value: 'wind', label: 'Wind', patch: { x: 'Wind', xLabel: 'Wind speed (m/s)' } },
            { value: 'temp', label: 'Temperature', patch: { x: 'Temperature', xLabel: 'Temperature (°C)' } },
          ] }, carbon, split],
          noteAlways: true, noteSummary: 'ERA5 mixing height is a grid estimate over complex terrain.', note: 'Points show filter measurements and ERA5 window means from the Copernicus Climate Change Service via Open-Meteo. Mixing height is estimated from a grid over complex terrain.',
        },
        {
          ...heat, kind: 'heatmap', id: 'sc-weather', equations: 'rank-correlation', table: 'weather', choose: [adjusted],
          title: 'Which relationships persist within each season and year?',
          subtitle: 'Rank correlations with carbon fractions, carbon concentrations and total PM₂.₅. Each row includes its filter count.',
          noteAlways: true, noteSummary: 'Weather variables vary together.', note: calendar + ' TC means EC + OC. EC, OC and PM₂.₅ are concentrations. The weather variables co-vary.',
        },
        {
          kind: 'heatmap', id: 'sc-season-weather', equations: 'rank-correlation', table: 'seasonal_weather', row: 'variable', column: 'group', value: 'rho',
          title: 'Weather and carbon in each season', finding: 'How closely do weather and carbon move together in each season?',
          cell: [78, 28], valueLabel: 'Rank correlation',
          choose: [{ column: 'outcome', label: 'Carbon or PM' }, { ...adjusted, default: 'Within month and year' },
            { column: 'calendar', label: 'Calendar' }],
          subtitle: 'Each column ranks filters inside that season. Test whether including February in the dry season changes the pattern.',
          noteAlways: true, noteSummary: 'Months with one filter add no within-month variation.', note: 'Within month and year compares filters sampled in the same calendar month of the same year. A month with one filter adds no variation. The two February conventions change only this chart.',
        },
        {
          kind: 'heatmap', id: 'sc-station', table: 'station', row: 'row', column: 'outcome', value: 'rho', cell: [110, 27],
          title: 'Check ERA5 against weather from Bole airport', valueLabel: 'Rank correlation',
          subtitle: 'The same 188 filters have complete station and ERA5 measurements. Each cell compares weather with a carbon fraction within season and year.',
          noteAlways: true, noteSummary: 'The station and grid only approximate site conditions.', note: 'Bole observations via Meteostat. Neither station location nor grid cell captures every condition at the sampling site.',
        },
        {
          kind: 'table', id: 'sc-mixing', table: 'overview', title: 'Carbon and the mixing layer', finding: 'Does a shallower mixing layer explain the seasonal increase?',
          subtitle: 'Seasonal medians on the 246 matched filters. The last three columns multiply concentration by mixing height on each filter before taking the median.',
          columns: [{ key: 'Season' }, { key: 'Mixing height', label: 'Height (m)', format: 'int' }, { key: 'Rain', label: 'Rain (mm/day)' },
            { key: 'Humidity', label: 'RH (%)' }, { key: 'Wind', label: 'Wind (m/s)' }, { key: 'PM₂.₅_column', label: 'PM₂.₅ × h', format: 'int' },
            { key: 'EC_column', label: 'EC × h', format: 'int' }, { key: 'OC_column', label: 'OC × h', format: 'int' }],
          noteAlways: true, noteSummary: 'These dilution estimates (µg/m²) assume uniform mixing.', note: 'The products (µg/m²) assume uniform mixing. They are rough checks on dilution. A common mixing height cancels out of the carbon fractions.',
        },
      ],
    },
    {
      id: 'pmf', title: '3. What the historical source factors add', text: '@pmf',
      figures: [
        {
          kind: 'heatmap', id: 'sc-profile', table: 'profile', row: 'factor', column: 'group', value: 'median', domain: [0, 0.5],
          ramp: 'sequential', cell: [100, 31], format: 'pct', valueLabel: 'Median factor share',
          title: 'PMF factor shares by season', finding: 'Charcoal takes its largest share in Kiremt, wood burning in Belg',
          subtitle: 'Historical PMF, January–December 2023. The column headings count matched filters. The five medians need not sum to 100%.',
          ...pmfNote,
        },
        {
          kind: 'scatter', id: 'sc-pmf-points', table: 'source_points', ...scatter, x: 'Charcoal', xLabel: 'Charcoal share (%)',
          title: 'Each PMF share against carbon', finding: 'Compare each historical PMF share with carbon on the same 102 filters',
          variants: [{ key: 'factor', label: 'Factor', choices: ['Charcoal', 'Wood Burning', 'Polluted Marine', 'Sea Salt Mixed', 'Fossil Fuel Combustion']
            .map((x) => ({ value: x, label: x, patch: { x, xLabel: x + ' share (%)' } })) }, carbon, split],
          ...pmfNote,
        },
        {
          ...heat, kind: 'heatmap', id: 'sc-pmf', equations: 'rank-correlation', table: 'pmf', choose: [{ ...adjusted, default: 'Plus weather' }],
          title: 'PMF and carbon after accounting for weather', finding: 'Which PMF relationships remain after accounting for weather?',
          subtitle: 'Compare pooled and adjusted rank correlations, or inspect one season at a time. The row labels include filter counts.',
          noteAlways: true, noteSummary: 'PMF and carbon products share FTIR inputs.', note: calendar + ' ' + weather + ' The PMF and carbon products share FTIR information. The historical factors describe shares of the modeled organic matter.',
        },
        {
          ...heat, kind: 'heatmap', id: 'sc-pmf-weather', equations: 'rank-correlation', table: 'pmf_weather', row: 'variable', choose: [adjusted],
          title: 'PMF factors against weather', finding: 'Source mixture and weather move together',
          subtitle: 'Rank correlations on the 102 historical filters. “Mixing height” means the ERA5 boundary-layer height.',
          noteAlways: true, noteSummary: 'These associations cannot separate emissions, dilution and removal.', note: 'Weather can affect emissions, dilution and removal at the same time. These associations cannot separate those mechanisms.',
        },
        {
          kind: 'intervals', id: 'sc-stability', table: 'stability', row: 'variable', series: 'outcome', labelWidth: 175,
          title: 'Does one month drive the result?',
          choose: [{ column: 'check', label: 'Analysis', default: 'PMF · Plus weather' }],
          panels: [{ value: 'rho', lo: 'lo', hi: 'hi', label: 'Rank correlation', reference: 0 }],
          subtitle: 'Dots use all matched filters. Each line spans the results after dropping one calendar month at a time and recalculating the ranks and adjustments.',
          noteAlways: true, noteSummary: 'Ranges show sensitivity to omitted months, without confidence bounds.', note: 'Sensitivity ranges across 12 monthly omissions for PMF or 38 for ERA5. They do not measure statistical confidence.',
        },
      ],
    },
    {
      id: 'optics', title: '4. How far can the HIPS measurements take us?', text: '@volume',
      figures: [
        {
          kind: 'bars', id: 'sc-reach', table: 'reach', label: 'label', value: 'rate', format: 'pct', color: 'Season',
          title: 'Filters beyond the reference groups', finding: 'Kiremt has the most filters beyond the reference groups',
          choose: [{ column: 'source', label: 'IMPROVE reference', default: 'Any subset' }], domain: [0, 1], xLabel: 'Share beyond the darkest group median',
          subtitle: 'The darkest optical-depth group median is 0.943 for all sites and 1.179 across the subsets. Individual IMPROVE filters can exceed these medians.',
          noteAlways: true, noteSummary: '247 HIPS filters. One lacks paired PM₂.₅ and EC.', note: '247 Addis HIPS filters. One Kiremt filter lacks paired PM₂.₅ and EC and is absent from the carbon analysis.',
        },
        {
          kind: 'bars', id: 'sc-volume', equations: 'hips-volume', table: 'volume', label: 'label', color: 'Season', value: 'rate', format: 'pct', domain: [0, 1],
          title: 'Filters within the 20 % HIPS loss limit', finding: 'How many filters would meet the proposed 20 % HIPS loss limit?',
          choose: [{ column: 'volume', label: 'Volume', default: '1.8 m³' }, ceiling], xLabel: 'Share with modelled loss ≤ 20 %',
          subtitle: 'Replay the same 247 filters at a new air volume. Actual volumes have a median of 7.2 m³. Counts show qualifying filters over total filters.',
          noteAlways: true, noteSummary: 'Sampling depends on the assumed response curve.', note: 'A sampling scenario, conditional on the response curve. ' + ceilingNote,
        },
        {
          kind: 'heatmap', id: 'sc-ranks', table: 'ranks', row: 'label', column: 'scenario', value: 'rank',
          domain: [1, 30], ramp: 'sequential', cell: [110, 24], format: 'int', valueLabel: 'Site rank',
          title: 'Site rankings with and without the HIPS correction', finding: 'Site rankings before and after adjusting each filter for HIPS loading',
          variants: [{ key: 'show', label: 'Show', choices: [{ value: 'rank', label: 'Rank' },
            { value: 'level', label: 'Median absorption', patch: { value: 'level', valueLabel: 'HIPS absorption (Mm⁻¹)', domain: [0, 110], format: 'f2' } }] }],
          subtitle: 'Rank 1 has the highest median absorption. Rows give site and filter count. Changing the ceiling can reverse the order of Delhi and Addis.',
          noteAlways: true, noteSummary: 'Site dates vary. Seven filters reach the lowest ceiling. HIPS alone cannot validate absolute EC.', note: 'Rank 1 is highest. Each column after Reported uses a different HIPS ceiling. The 30 sites cover different dates. The same 3,726 filters enter every scenario. Seven reach or exceed the lowest ceiling. ' + optics,
        },
      ],
    },
    {
      id: 'calibration', title: '5. How well does IMPROVE performance predict the Addis result?',
      figures: [
        {
          kind: 'scatter', id: 'sc-transfer', table: 'calibration', x: 'heldout_rmse_below150', y: 'addis_median_ec', color: 'training',
          title: 'IMPROVE error against the Addis EC estimate', finding: 'Similar calibration errors can give different Addis EC estimates',
          xLabel: 'Held-out IMPROVE RMSE (µg/filter)', yLabel: 'Median Addis EC (µg/filter)',
          tipColumns: ['training', 'components', 'train_spectra', 'addis_n', 'repeat_gap', 'blank_median'],
          variants: [{ key: 'test', label: 'Test EC', choices: [{ value: '150', label: 'Below 150 µg' },
            { value: '25', label: 'Below 25 µg', patch: { x: 'heldout_rmse_below25' } }] },
            { key: 'panel', label: 'PLS components', choices: [{ value: 'all', label: 'All' },
              { value: 'split', label: 'Separate 4, 8 and 12', patch: { facet: 'components' } }] }],
          subtitle: 'Six calibration sets and three component counts from the November 16 VIBES study. Each model predicts EC on the same 233 Addis spectra.',
          noteAlways: true, noteSummary: 'Addis medians are in µg/filter.', note: 'With 12 components, training below 25 or 50 µg gives nearly identical errors on IMPROVE filters below 150 µg. The Addis medians are 12.98 and 16.41 µg/filter.',
        },
        {
          kind: 'heatmap', id: 'sc-site-stability', table: 'sites', row: 'site', column: 'training', value: 'shift',
          title: 'Which site medians depend most on the calibration set?',
          domain: [-0.5, 0.5], cell: [80, 24], format: 'pct', valueLabel: 'Change from all QC-passed',
          variants: [{ key: 'measure', label: 'Show', choices: [{ value: 'shift', label: 'Median change' },
            { value: 'spread', label: 'Resampling spread', patch: { value: 'spread', valueLabel: 'Relative spread', ramp: 'sequential', domain: [0, 0.5] } }] }],
          subtitle: 'Four components, 28 SPARTAN sites. Change compares each training set to all QC-passed training spectra. Spread is the relative standard deviation of site medians over 30 refits that resample IMPROVE sites.',
          noteAlways: true, noteSummary: 'Shading saturates at 50%.', note: 'Shading saturates at 50%. Cells retain their values. These changes describe sensitivity of predicted EC mass per filter to calibration choices.',
        },
      ],
    },
  ],
} satisfies MeetingSpec
