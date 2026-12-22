import { loadingColumns, seasonalCalibration } from './calibrationFigures'
import type { MeetingSpec } from './types'

// The status page for the supervisor's end-of-December check-in: where the existing-data investigation stands
// after the 7 Nov closeout. Not a recorded meeting; every table is read from an existing export by
// gallery/data/export_meeting_20261109.py. Titles carry the message, since section text shows only with Explain on.
const HIPS = 'HIPS optical BC (Fabs / MAC 10)'

export default {
  id: 'status-20261109',
  label: 'Nov 9, 2026',
  date: '2026-11-09',
  short: 'Investigation status',
  title: 'Investigation status: what the existing data showed, and the path to the December check-in',
  command: 'uv run python gallery/data/export_meeting_20261109.py',
  intro: '@intro',
  sections: [
    {
      id: 'domain',
      title: '1. Addis has much higher optical loading than the IMPROVE library',
      text: '@domain',
      columns: 2,
      figures: [
        {
          kind: 'bars', id: 's1109-ec-share', table: 'ec_share', label: 'population', value: 'ec_share', color: 'network', format: 'f2',
          xLabel: 'Optical BC or TOR EC share of PM2.5 (%)',
          title: 'Addis optical BC share beside IMPROVE TOR EC share', finding: 'Addis optical BC share is higher than IMPROVE TOR EC share; the measurement bases differ',
          subtitle: '28 Oct table. Addis: HIPS Fabs / MAC 10, February counted in Dry. IMPROVE: TOR EC. This is not independent Addis EC validation.',
          noteAlways: true,
          note: 'Addis values are HIPS optical BC (Fabs / MAC 10), not FTIR or thermal EC; IMPROVE EC is thermal (TOR).',
        },
        {
          kind: 'table', id: 's1109-loading', sameTableAs: 'a1009-mass-table', table: 'loading',
          title: 'Where the Addis median sits in the IMPROVE distribution',
          subtitle: 'HIPS Fabs / MAC 10, as concentration and as mass on the filter (9 Oct meeting).',
          columns: loadingColumns.filter(c => c.key !== 'IMPROVE p95' && c.key !== 'Addis median, IMPROVE percentile'),
        },
      ],
    },
    {
      id: 'preprocess',
      title: '2. Preprocessing on the Addis cross-plots',
      text: '@preprocess',
      columns: 2,
      figures: [
        {
          kind: 'bars', id: 's1109-addis-intercept', table: 'addis', label: 'candidate', value: 'intercept', color: 'candidate', reference: 0, format: 'f2',
          choose: [{ column: 'comparator', label: 'Against', default: HIPS }],
          xLabel: 'Addis intercept (µg/m³)',
          title: 'HIPS intercepts by preprocessing pipeline', finding: 'Saved published and spline pipelines have HIPS intercepts near −6 and −1.4 on different populations; the VIBES variants sit between −3.4 and −6.4',
          subtitle: 'Deming FTIR EC against the chosen optical comparator, k 18 (saved fits). HIPS: 189 published-product filters, 233 recalibrated filters. Aethalometer: 172 pairs for both.',
          noteAlways: true,
          note: 'Optical comparators, not thermal EC: an intercept near zero is agreement between methods, not validated Addis EC.',
        },
        {
          kind: 'bars', id: 's1109-addis-slope', table: 'addis', label: 'candidate', value: 'slope', color: 'candidate', reference: 1, format: 'f2',
          choose: [{ column: 'comparator', label: 'Against', default: HIPS }],
          xLabel: 'Addis slope',
          title: 'Slopes against HIPS by pipeline', finding: 'No candidate gives a 1:1 slope against HIPS',
          subtitle: 'Same fits. The slope scales with the assumed MAC; the intercept does not.',
          noteAlways: true, noteSummary: 'HIPS at MAC 10 reads low at Addis loadings.',
          note: 'HIPS is Fabs / MAC 10, an optical equivalent. The 10 Nov page shows from IMPROVE thermal EC that HIPS is compressed at Addis loadings, which steepens every slope against it.',
        },
      ],
    },
    {
      id: 'seasons',
      title: '3. Seasons and the choice of calibration filters',
      text: '@seasons',
      figures: [
        {
          kind: 'intervals', id: 's1109-seasons', sameTableAs: 'm1028-cals', table: 'cals', ...seasonalCalibration,
          title: 'Calibration filters by season', finding: 'Spectral analogs bring Kiremt’s optical slope near one',
          subtitle: 'Dry Oct–Feb; Belg Mar–May; Kiremt Jun–Sep. Deming FTIR EC vs HIPS Fabs / MAC 10, 189 poster filters (28 Oct). With February counted in Belg instead, the recorded Belg analog slope changes from 0.32 to 0.67; the plotted values keep February in Dry.',
          noteAlways: true, noteSummary: 'Optical agreement depends on the calendar and cannot validate absolute EC.',
          note: 'Calendar-dependent optical agreement against HIPS Fabs / MAC 10, not thermal EC. A near-one slope does not validate absolute EC or establish a chemical cause. The 10 Nov page re-reads these against linearised HIPS.',
        },
      ],
    },
    {
      id: 'scores',
      title: '4. The source scoreboard: six preprocessing pipelines on the same IMPROVE filters',
      text: '@scores',
      columns: 2,
      figures: [
        {
          kind: 'bars', id: 's1109-scores', table: 'scores_long', label: 'candidate', value: 'value', color: 'candidate', format: 'f2',
          choose: [{ column: 'metric', label: 'Metric', default: 'Mean absolute error' }],
          xLabel: 'µg per filter, vs IMPROVE TOR EC',
          title: 'The best pipeline by error metric', finding: 'No universal winner: each error metric names a different best pipeline',
          subtitle: 'Pooled out-of-fold errors on 12,386 common IMPROVE filters (157 sites), 18 PLS components, five site-grouped folds, every eligible filter predicted (7 Nov run).',
        },
        {
          kind: 'bars', id: 's1109-heavy', table: 'heavy', label: 'candidate', value: 'ratio', color: 'candidate', reference: 1, format: 'f2', domain: [0, 1.1],
          xLabel: 'median FTIR / TOR',
          title: 'Errors on heavy, low-OC/EC filters', finding: 'EPO brings the heavy, low-OC/EC filters nearest 1:1',
          subtitle: 'The 163 IMPROVE filters with 15 ≤ TOR EC < 150 µg and TOR OC/EC < 2.5: the IMPROVE filters most like Addis.',
        },
        {
          kind: 'table', id: 's1109-scores-table', table: 'scores', title: 'The scoreboard as a table',
          columns: [
            { key: 'candidate', label: 'Pipeline' }, { key: 'MedAE', format: 'f3' }, { key: 'MAE', format: 'f3' }, { key: 'RMSE', format: 'f3' },
            { key: 'mean bias', format: 'f3' }, { key: 'P95 abs error', format: 'f3' }, { key: 'heavy median FTIR / TOR', format: 'f3' }, { key: 'n_common', label: 'filters', format: 'int' },
          ],
          note: 'All errors in µg per filter. Descriptive differences on one population; no significance test. Fixed settings include earlier exploratory choices, so this is a retrospective comparison rather than independent model selection.',
        },
      ],
    },
    {
      id: 'time',
      title: '5. Where the time went',
      text: '@time',
      figures: [
        {
          kind: 'bars', id: 's1109-commits', table: 'commits', label: 'week', value: 'commits', format: 'int',
          xLabel: 'commits to aethmodular (week starting)',
          title: 'Repository activity by week', finding: 'Repository activity peaked in late October; external writing progress is unknown',
          subtitle: 'Commits per week since 31 Aug 2026, from the repository history. A proxy for where effort went, not a measure of progress.',
        },
      ],
    },
    {
      id: 'schedule',
      title: '6. Schedule to the December check-in and the January decision',
      text: '@next',
      figures: [
        {
          kind: 'table', id: 's1109-milestones', table: 'milestones', title: 'Milestones',
          subtitle: 'Commitments from the 1 Sep committee meeting and the 7 Oct supervisory check-in; proposed writing dates.',
          columns: [{ key: 'milestone', label: 'Milestone' }, { key: 'due', label: 'Due' }, { key: 'status', label: 'Status' }],
        },
        {
          kind: 'table', id: 's1109-claims', table: 'claims', title: 'Claims the paper should not make',
          columns: [{ key: 'do not claim', label: 'Do not claim' }, { key: 'why', label: 'Why' }],
        },
      ],
    },
  ],
} satisfies MeetingSpec
