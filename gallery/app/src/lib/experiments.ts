import { closeoutFigures } from './closeoutReview.ts'
import type { ChartTarget } from './headerNav'

export type ExperimentStep = ChartTarget & {
  id: string; label: string; query?: Record<string, string>
}
// Dates refer to reports and discussions. They do not establish when a model ran.
export interface ExperimentUpdate {
  date: string
  title: string
  detail: string
  meeting?: string
  linkLabel?: string
}
export interface Experiment {
  key: string
  topic: 'Calibration' | 'Sampling' | 'Optics' | 'Spectra' | 'Sources'
  question: string
  test: string
  finding: string
  limit: string
  updates?: ExperimentUpdate[]
  steps: ExperimentStep[]
}

export const at = (tab: string, page?: string) =>
  (id: string, label: string, query?: Record<string, string>): ExperimentStep =>
    ({ tab, ...(tab === 'meeting' ? { meeting: page } : { page }), id, label, query })

const follow = at('meeting', 'followup')
const fit = at('calibration')
const baseline = at('vibes', 'continuum')
const optical = at('meeting', 'optical-checks-20261211')
const bend = at('meeting', 'hips-checks')
const process = at('meeting', 'process-20261110')
const transfer = follow('season-transfer', 'Compare seasons')
const modelStability = fit('model-stability', 'Reselection rates')
const gap = fit('slope-trap', 'Source vs target', { trapx: 'IMPROVE cross-validation R²', trapy: 'Target RMS gap (µg/m³)' })
const pair = baseline('xc-addis', 'Before and after', { 'xc-addis.view': 'pair' })

export const EXPERIMENTS: Experiment[] = [
  { key: 'spectra', topic: 'Spectra', question: 'Do similar spectra predict well?',
    test: 'Choose a season. Read the Addis predictions alongside the spectra of the IMPROVE filters used for selection.',
    finding: 'The closest matches still span a wider loading range. Similar shape alone did not resolve the offset.',
    limit: 'The optical estimate is a comparison for Addis. Establishing EC accuracy still requires an independent reference.',
    updates: [
      { date: '2026-09-11', title: 'Spectra beside predictions',
        detail: 'The weekly slide paired the training and target spectra with the predictions for each season.' },
      { date: '2026-09-17', title: 'Spectral analogs and prediction bias', meeting: 'followup',
        detail: 'The follow-up put the spectra and prediction crossplots together for each season.' },
    ],
    steps: [transfer, follow('three-crossplots-per-season', 'Reference crossplots')] },
  { key: 'transfer', topic: 'Calibration', question: 'Does a calibration travel across seasons?',
    test: 'Read down a column to hold the test season fixed. Switch between the gap and squared correlation.',
    finding: 'The closest levels and the strongest correlation can come from different fits.',
    limit: 'These fits reuse the same Addis observations. A seasonal match does not guarantee future performance.',
    updates: [
      { date: '2026-09-10', title: 'Training season versus test season',
        detail: 'The weekly report compared disagreement and correlation on the same test filters.' },
      { date: '2026-09-17', title: 'Seasonal calibration follow-up', meeting: 'followup',
        detail: 'The follow-up contains the seasonal fits used by the interactive comparison.' },
    ],
    steps: [{ ...transfer, label: 'Training × test season', query: { 'transfer.metric': 'RMS gap' } }, follow('analog-stability', 'Check stability')] },
  { key: 'retention', topic: 'Calibration', question: 'Which analogs survive resampling?',
    test: 'Reselect the 500 closest spectra after resampling whole months 200 times.',
    finding: '227 of the original 500 pooled analogs returned in at least 80% of draws. For Kiremt, 344 returned.',
    limit: 'September’s resamples tested membership. They did not refit the prediction models.',
    updates: [
      { date: '2026-09-10', title: 'Repeated analog selection',
        detail: 'The September report repeated the selection of 500 analogs across 200 month resamples.' },
      { date: '2026-09-17', title: 'Component choices across site splits', meeting: 'followup',
        detail: 'This follow-up examined tuning across site splits. The earlier report tracked analog membership across month resamples.' },
    ],
    steps: [follow('analog-stability', 'Retention and stable core'), follow('component-frequency', 'Choices across site splits'), modelStability] },
  { key: 'baseline', topic: 'Spectra', question: 'What changes after baseline correction?',
    test: 'Compare two backgrounds on a common scale, then reveal all methods.',
    finding: 'Changing the background moves the Addis fit even on the same filters.',
    limit: 'Agreement with optical measurements alone cannot identify the most accurate background.',
    updates: [
      { date: '2026-08-25', title: 'Comparing backgrounds',
        detail: 'The baseline discussion called for one matched pair before the full set of methods.' },
      { date: '2026-08-27', title: 'Before and after correction',
        detail: 'The FTIR group reviewed the same comparison before and after baseline correction.' },
    ],
    steps: [pair, baseline('xc-fits', 'All fitted methods'), at('baseline')('baseline-spectrum', 'Inspect a filter', { bview: 'Spline fit' })] },
  { key: 'winner', topic: 'Calibration', question: 'Does the winning model work at other sites?',
    test: 'Compare each configuration across sites and check the August finalists under two resampling schemes.',
    finding: 'The leading low OC/EC model won 62.5% of target draws. Other draws favored an analog model.',
    limit: 'The August finalists were frozen. Their win rates do not follow a new selection in the explorer.',
    updates: [
      { date: '2026-08-27', title: 'Cross-site transfer and reselection',
        detail: 'The FTIR group compared site transfer and how often the same model won after resampling.' },
    ],
    steps: [fit('cross-site', 'Site matrix'), modelStability, gap] },
  { key: 'pilot', topic: 'Sampling', question: 'What was paired at Adama?',
    test: 'Inspect the two flagged dates and switch between quartz references.',
    finding: 'Two of five date pairs have timing or air-volume concerns.',
    limit: 'The quartz and PTFE samplers collected different filters. Sampler equivalence remains unconfirmed.',
    updates: [
      { date: '2026-09-10', title: 'Five Adama dates',
        detail: 'The Adama summary flags two pairing concerns and distinguishes quartz from PTFE filters.' },
    ],
    steps: [at('protocol', 'tor')('xd-pilot', 'Inspect pairs'), at('protocol', 'tor')('xd-precision', 'How many pairs?')] },
  { key: 'source', topic: 'Calibration', question: 'Does source skill predict target agreement?',
    test: 'Compare IMPROVE cross-validation against TOR with the gap to the target optical estimate. Select a point to inspect its configuration.',
    finding: 'A strong source score can coexist with a large gap in Addis.',
    limit: 'TOR and the optical proxy use different references. The two scores answer different questions.',
    updates: [
      { date: '2026-09-17', title: 'Source scores versus Addis agreement',
        detail: 'The September discussion compared how source scores and target agreement ranked the same models.' },
    ],
    steps: [gap, fit('cross-site', 'Compare sites'), baseline('xc-source', 'Reference scores')] },
  { key: 'correction', topic: 'Optics', question: 'Does the HIPS correction help every site?',
    test: 'Hold out one month at a time and compare the reported reading with a fixed ceiling of 2.26.',
    finding: 'Typical error fell in Addis and rose in Pasadena. The correction behaves differently on light filters.',
    limit: 'The volume comparison is a simulation. Sampling at several volumes would test its assumptions.',
    updates: [
      { date: '2026-12-11', title: 'Comparing the correction across sites', meeting: 'optical-checks-20261211',
        detail: 'At the same fixed ceiling, the median gap fell in Addis and rose in Pasadena.' },
    ],
    steps: [optical('oc-scores', 'By site'), optical('oc-months', 'By month'), optical('oc-volume', 'Simulated volume')] },
  { key: 'bend', topic: 'Optics', question: 'Where does the HIPS response bend?',
    test: 'Compare the linear reference with the grouped measurements, then vary the assumed ceiling.',
    finding: 'The optical response already departs from linearity below an optical depth of 0.45.',
    limit: 'The cutoff is a decision rule. The data do not establish a universal threshold.',
    updates: [
      { date: '2026-11-19', title: 'Locating Addis on the response curve', meeting: 'hips-story',
        detail: 'The discussion examined where the optical response departs from linearity.' },
      { date: '2026-11-24', title: 'Testing the assumed ceiling', meeting: 'hips-checks',
        detail: 'The bend checks compared the response with different ceiling assumptions.' },
      { date: '2026-12-04', title: 'Reviewing the bend',
        detail: 'The weekly update brought together the linear reference, the fitted curve and grouped medians.' },
      { date: '2026-12-11', title: 'Checking held-out months', meeting: 'optical-checks-20261211',
        detail: 'The follow-up tested how the proposed correction behaved on held-out months.' },
    ],
    steps: [bend('hl-bend', 'Response curve'), bend('hc-sweep', 'Ceiling sensitivity'), optical('oc-scores', 'Held-out check')] },
  { key: 'closeout', topic: 'Calibration', question: 'How far does the evidence go?',
    test: 'Follow the November closeout from independent filters to source performance and the Addis comparison.',
    finding: 'IMPROVE has a thermal reference. Addis has optical comparisons.',
    limit: 'A second scan of a filter supplies no additional independent sample.',
    updates: [
      { date: '2026-11-07', title: 'Six-figure closeout',
        detail: 'The review starts with physical filters and moves from source performance to tradeoffs in Addis.' },
      { date: '2026-11-09', title: 'Calibration status report', meeting: 'status-20261109', linkLabel: 'Open status report',
        detail: 'The report revisited baseline changes and seasonal comparisons ahead of the December check-in.' },
    ],
    steps: closeoutFigures(false).map(([id, title, , query]) => baseline(id, title.replace(/^\d+\. /, ''), query)) },
  { key: 'trace', topic: 'Spectra', question: 'What was removed from one spectrum?',
    test: 'Compare raw absorbance, fitted spline and signed corrected signal on the same filter and channel grid.',
    finding: 'The single-filter view separates broad background structure from the features retained after subtraction.',
    limit: 'The archived spline stops near 1425 cm⁻¹. It supplies no evidence about lower wavenumbers.',
    steps: [at('baseline')('baseline-spectrum', 'Inspect the fit', { bview: 'Spline fit' }), pair] },
  { key: 'poster', topic: 'Calibration', question: 'How did the poster build the comparison?',
    test: 'Start with the reference population, follow component selection and then inspect the predictions in Addis.',
    finding: 'Strong correlation can coexist with a nonzero intercept and a slope far from one.',
    limit: 'Interpreting the target comparison requires the calibration population and the assumed optical conversion.',
    updates: [
      { date: '2026-10-19', title: 'Poster layout review',
        detail: 'The poster discussion focused on showing the reference comparison first and shortening captions.' },
      { date: '2026-11-10', title: 'Calibration step by step', meeting: 'process-20261110',
        detail: 'This walkthrough covers the reference population, component choice and predictions.' },
    ],
    steps: [process('p1110-population', 'Reference population'), process('p1110-cv', 'Select components'), process('p1110-addis', 'Addis predictions'), transfer] },
]
