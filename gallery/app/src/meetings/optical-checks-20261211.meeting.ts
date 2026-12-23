import type { FigureVariant } from '@/components/Figure'
import type { MeetingSpec } from './types'

const model = { column: 'model', label: 'Response', default: '2.26' }
const city = { column: 'city', label: 'Site', default: 'Addis' }
const ceiling = { column: 'ceiling', label: 'Ceiling', default: '2.26' }
const measure = { column: 'measure', label: 'Chemistry', default: 'Sulfate' }
const mode = { column: 'mode', label: 'Adjustment', default: 'Month + weather' }
const weather = 'Weather includes ERA5 humidity, temperature, rain, wind speed and mixing height during sampling.'
const drops = 'The point uses all matched filters. Each line spans the estimates after omitting one calendar month at a time and refitting. These ranges measure sensitivity to individual months. They are not confidence intervals.'
const gap = 'Absolute log errors are summarized across filters and converted to a factor above one. A prediction of half or twice the measurement gives a 100% gap. Smaller gaps are better.'
const gain = 'Positive values mean the correction reduced mean absolute log error compared with uncorrected depth. Both predictions use scales estimated on the other months.'
const score = (sweep = false): FigureVariant => ({
  key: 'score', label: 'Summary', choices: [
    { value: 'typical', label: 'Median' },
    { value: 'average', label: 'Mean', patch: sweep ? { y: 'average' } : { value: 'average' } },
    { value: 'tail', label: '90th percentile', patch: sweep ? { y: 'tail' } : { value: 'tail' } },
  ],
})
const intervals = [{ value: 'rho', lo: 'low', hi: 'high', label: 'Rank correlation · omit one month', reference: 0 }]
const points = { idColumn: 'id', color: 'Season', maxSide: 410 }
const bands = { row: 'site', column: 'band', table: 'support', cell: [105, 28] as [number, number] }

export default {
  id: 'optical-checks-20261211',
  label: 'Dec 11, 2026', date: '2026-12-11', short: 'Testing HIPS',
  title: 'Testing HIPS against aethalometer loading, chemistry and source tracers',
  command: 'uv run aeth gallery rebuild --only optical-checks',
  intro: '@intro',
  sections: [
    {
      id: 'oc-prediction', title: '1. Predict a month the model has not seen', text: '@optics',
      figures: [
        { kind: 'heatmap', id: 'oc-scores', title: 'Prediction gap by site and response curve',
          table: 'scores', row: 'site', column: 'model', value: 'typical', format: 'pct1', valueLabel: 'Factor gap',
          ramp: 'sequential', cell: [90, 30], variants: [score()], equations: 'held-loading',
          noteAlways: true, noteSummary: 'At the fixed 2.26 ceiling the median gap fell in Addis and rose in Pasadena. Smaller gaps are better.', note: gap + ' Each row gives the site and number of filters. Numeric columns are assumed ceilings. White uses a two-zone response with α = 10.' },
        { kind: 'sweep', id: 'oc-sweep', title: 'How much does the ceiling matter?',
          table: 'sweep', x: 'ceiling', y: 'typical', series: 'site', xLabel: 'Assumed ceiling τ∞', yLabel: 'Factor gap (%)',
          height: 290, xMarkers: [{ at: 2.2596, label: 'IMPROVE' }], variants: [score(true)], equations: 'held-loading',
          noteAlways: true, noteSummary: 'The minimum is exploratory.', note: 'The grid reuses the same held months. Its minimum is exploratory. The 2.26 reference comes from IMPROVE. The 1.90 scenario is close to the forward fit in Addis.' },
        { kind: 'bars', id: 'oc-months', title: 'Which months favour the correction?',
          table: 'months', choose: [city, model], label: 'label', value: 'gain', sort: 'none', format: 'f3',
          reference: 0, xLabel: 'Reduction in absolute log error', equations: 'held-loading',
          noteAlways: true, noteSummary: 'Positive values mean less error. Delhi has only three months.', note: gain + ' Labels give the sampling start month and filter count. Delhi has only three months.' },
        { kind: 'scatter', id: 'oc-errors', title: 'Where does the corrected prediction overshoot?',
          table: 'errors', choose: [city, model], x: 'tau', y: 'error', refY: [0], idColumn: 'id', maxSide: 415,
          tipColumns: ['date', 'observed', 'predicted', 'gain'], xLabel: 'Measured HIPS depth τ', yLabel: 'Signed prediction error (%)',
          equations: 'held-loading', noteAlways: true, noteSummary: 'The optical reference also has timing uncertainty.',
          note: 'Above zero means a prediction higher than aethalometer BC × filter volume. Hover for observed and predicted loadings in µg and the change in absolute log error. This comparator also has optical and timing uncertainties.' },
      ],
    },
    {
      id: 'oc-bands', title: '2. Where can we actually test a cutoff?', text: '@support',
      figures: [
        { kind: 'heatmap', ...bands, id: 'oc-counts', title: 'Paired filters in each measured depth band',
          where: { model: '2.26' }, value: 'n', format: 'int', valueLabel: 'Filters', ramp: 'sequential',
          noteAlways: true, noteSummary: 'Delhi and Beijing use different sampling windows.', note: 'All curves use the same filters. Addis and Pasadena use matched infrared records. Delhi and Beijing use legacy daily summaries with different sampling windows.' },
        { kind: 'heatmap', ...bands, id: 'oc-gains', title: 'Does correction help inside each band?',
          choose: [model], value: 'gain', format: 'f3', valueLabel: 'Reduction in absolute log error',
          domain: [-0.23, 0.23], equations: 'held-loading', noteAlways: true, noteSummary: 'Positive values mean less error. Bands show coverage only.',
          note: gain + ' Blank cells have no pairs. Bands describe coverage. They do not establish a universal threshold.' },
      ],
    },
    {
      id: 'oc-chemistry', title: '3. Can chemistry predict how much a site bends?', text: '@network',
      figures: [
        { kind: 'scatter', id: 'oc-sites', title: 'Site composition and the gap in HIPS response',
          table: 'site_points', choose: [measure, { column: 'group', label: '95% interval width', default: '< 0.60' }],
          x: 'share', y: 'gap', refY: [0], idColumn: 'code', tipColumns: ['site', 'filters', 'observed', 'expected', 'depth'],
          xLabel: 'Median chemical share of PM₂.₅ (%)', yLabel: 'Observed b − predicted b', maxSide: 425,
          equations: 'site-gap', noteAlways: true, noteSummary: 'Precision uses the 95% interval width.',
          note: 'Each point is a site. The exponent b relates HIPS absorption to FTIR-derived EC. The precision screen uses the width of its 95% interval. Hover for the contributing chemistry count, exponents and median depth.' },
        { kind: 'heatmap', id: 'oc-widths', title: 'How sensitive is the association to the site screen?',
          table: 'site_checks', row: 'measure', column: 'sample', value: 'rho', format: 'f2', valueLabel: 'Site rank correlation',
          cell: [83, 28], equations: 'site-gap', noteAlways: true, noteSummary: 'XRF sulfur and sulfate ion are separate measurements.',
          variants: [{ key: 'depth', label: 'Comparison', choices: [{value:'raw', label:'Site ranks'},
            {value:'adjusted',label:'Adjust for median depth',patch:{value:'adjusted', valueLabel:'Partial rank correlation'}}] }],
          note: 'Columns give the interval-width cutoff and the number of sites retained. All sites have equal weight. XRF sulfur and sulfate ion are separate measurements.' },
        { kind: 'bars', id: 'oc-omit', title: 'Where does chemistry beat the other sites’ mean?',
          table: 'predicted', choose: [measure], label: 'site', value: 'gain', sort: 'desc', format: 'f3',
          reference: 0, xLabel: 'Reduction in absolute exponent error', equations: 'site-gap',
          noteAlways: true, noteSummary: 'Exploratory comparison of 12 sites.', note: 'Only the 12 sites below 0.60. A positive bar means the line fitted to the other sites predicted this site more closely than their mean. The same network suggested the hypothesis.' },
        { kind: 'table', id: 'oc-precision', title: 'Compare chemistry predictors on the same sites',
          table: 'site_checks', choose: [{ column: 'group', label: '95% interval width', default: '< 0.60' }],
          columns: [{key:'measure',label:'Share'}, {key:'n',label:'Sites',format:'int'}, {key:'rho',label:'ρ',format:'f2'},
            {key:'low',label:'Min ρ',format:'f2'}, {key:'high',label:'Max ρ',format:'f2'}, {key:'baseline',label:'Mean only',format:'f3'},
            {key:'mae',label:'With share',format:'f3'}, {key:'wins',label:'Wins',format:'int'}],
          equations: 'site-gap', noteAlways: true, noteSummary: 'Errors are mean absolute differences in exponent units.', note: 'Min and max omit one site at a time. Errors are mean absolute differences in exponent units. Wins count sites with smaller error using that share.' },
      ],
    },
    {
      id: 'oc-addis', title: '4. Check individual filters within Addis', text: '@local',
      figures: [
        { kind: 'intervals', id: 'oc-within', title: 'Chemistry versus measured HIPS depth at comparable loading',
          table: 'within', choose: [{ column: 'mode', label: 'Adjustment', default: 'Add weather' }],
          row: 'metric', panels: intervals, labelWidth: 120, equations: 'rank-correlation', noteAlways: true, noteSummary: 'Ranges show sensitivity to omitting a month, without confidence bounds.',
          note: 'Every comparison adjusts for month and aethalometer loading. Shares divide concentrations by PM₂.₅. Other rows use concentrations. ' + weather + ' ' + drops },
      ],
    },
    {
      id: 'oc-combustion', title: '5. Does the charcoal interpretation survive other measurements?', text: '@tracers',
      figures: [
        { kind: 'scatter', id: 'oc-raw', title: 'Historical charcoal share and measured tracers',
          table: 'pmf_points', ...points, x: 'Charcoal', y: 'Aeth BC', xLabel: 'Charcoal share (%)', yLabel: 'Aethalometer BC (µg/m³)',
          tipColumns: ['date', 'Season', 'Wood Burning', 'EC', 'PM₂.₅'],
          variants: [{key:'tracer',label:'Tracer',choices:[{value:'bc',label:'Aeth BC'},
            {value:'k',label:'Ionic K',patch:{ y:'Ionic K', yLabel:'Ionic K (µg/m³)' }},
            {value:'iron',label:'Iron',patch:{ y:'Iron', yLabel:'Iron (µg/m³)' }}]}],
          noteAlways: true, noteSummary: 'PMF shares are of organic matter and sum to 100%. Concentrations are in µg/m³.', note: 'PMF shares are shares of organic matter and sum to 100%. A share can rise when other factors shrink. Wood Burning is also a share in percent. FTIR EC and PM₂.₅ concentrations are in µg/m³.' },
        { kind: 'scatter', id: 'oc-adjusted', title: 'Which filters still move together after adjustment?',
          table: 'adjusted', ...points, choose: [mode], x: 'charcoal', y: 'bc', xLabel: 'Charcoal share · residual rank',
          yLabel: 'Aeth BC · residual rank', refX: [0], refY: [0], tipColumns: ['date', 'Season'], equations: 'rank-correlation',
          variants: [{key:'tracer',label:'Tracer',choices:[{value:'bc',label:'Aeth BC'},
            {value:'k',label:'Ionic K',patch:{ y:'k', yLabel:'Ionic K · residual rank' }},
            {value:'iron',label:'Iron',patch:{ y:'iron', yLabel:'Iron · residual rank' }}]}],
          noteAlways: true, noteSummary: 'Positive residuals mean higher ranks than expected.', note: 'Positive residuals indicate higher ranks than expected from the controls. Add PM₂.₅ retains month and weather. ' + weather },
        { kind: 'heatmap', id: 'oc-tracers', title: 'Source shares and the wood–charcoal mix', finding: 'How do the five source shares and the wood–charcoal mix compare?',
          table: 'tracers', row: 'metric', column: 'factor', choose: [mode], value: 'rho', format: 'f2',
          cell: [94, 27], valueLabel: 'Rank correlation', equations: 'rank-correlation', noteAlways: true, noteSummary: 'Charcoal mix is unstable at low levels. PMF and FTIR share inputs and factor labels are provisional.',
          note: 'Charcoal mix divides charcoal by wood plus charcoal. This ratio can be unstable when both are small. EC and OC are FTIR estimates and share inputs with historical PMF. EC and OC shares use PM₂.₅ as the denominator. Aeth BC is optical black carbon. HIPS Fabs is reported absorption. Factor labels remain provisional.' },
        { kind: 'intervals', id: 'oc-drop', title: 'Does one month drive the correlation?',
          table: 'tracers', row: 'metric', panels: intervals, labelWidth: 110, choose: [{ column:'factor', label:'Factor', default:'Charcoal' }, mode],
          equations: 'rank-correlation', noteAlways: true, noteSummary: 'Exploratory comparisons. Ranges show sensitivity to omitting a month.', note: drops + ' Charcoal mix is the charcoal fraction of wood plus charcoal. These are exploratory comparisons across many related tracers.' },
      ],
    },
    {
      id: 'oc-sampling', title: '6. What could a lower sampling volume change?', text: '@volume',
      figures: [
        { kind: 'sweep', id: 'oc-volume', title: 'Simulated sampling volume', finding: 'Fraction meeting the 20 % loss limit by season',
          table: 'replay', choose: [ceiling], x: 'volume', y: 'rate', series: 'Season', height: 290,
          xLabel: 'Simulated sampling volume (m³)', yLabel: 'Filters meeting limit (%)', reference: 80,
          xMarkers: [{ at: 1.8, label:'1.8 m³' },{ at: 3.6, label:'3.6 m³' }], equations: 'volume-limit',
          noteAlways: true, noteSummary: 'The response curve and loss tolerance are assumptions.', note: 'Replay the same air on the same filter area at each volume. The horizontal line marks 80% coverage. The loss tolerance and response curve are assumptions.' },
        { kind: 'table', id: 'oc-limits', title: 'Largest volume that reaches the selected coverage',
          table: 'limits', choose: [ceiling, { column:'target', label:'Coverage', default:'80%' }], equations: 'volume-limit',
          columns: [{key:'Season'}, {key:'n',label:'Filters',format:'int'}, {key:'cap',label:'Volume (m³)',format:'f2'},
            {key:'pass18',label:'Pass at 1.8 m³',format:'int'}, {key:'pass36',label:'Pass at 3.6 m³',format:'int'}],
          noteAlways: true, noteSummary: 'Fixed-volume counts stay the same across coverage settings.', note: 'Volumes are rounded down to 0.01 m³. The last two columns count filters meeting the same loss limit at fixed volumes, so changing coverage leaves them unchanged.' },
      ],
    },
  ],
} satisfies MeetingSpec
