import { at, type Experiment } from '@/lib/experiments'

const quality = at('aethalometer', 'quality')
const day = at('aethalometer', 'diurnal')
const filters = at('aethalometer', 'filters')
const coverage = { 'aq.topic': 'coverage' }
const audit = (view: string) => quality('sampling-audit', view, { ...coverage, 'audit.matching': view })

export const experiments: Experiment[] = [
  { key: 'hours', topic: 'Sampling', question: 'How long did each sampler actually run?',
    test: 'Compare reported sampling hours with elapsed time between collection timestamps.',
    finding: 'Five Addis filters reported 24 hours within windows of 192–216 hours. Fifteen JPL filters reported 48 hours within 237–238 hours.',
    limit: 'The timestamps give bounds. We do not know which hours were active within each window.',
    updates: [
      { date: '2026-09-10', title: 'Sampling hours and elapsed windows',
        detail: 'The timing audit found filters with 24 hours of sampling inside much longer collection windows.' },
    ],
    steps: [audit('Hours'), quality('aq-min-windows', 'Window sensitivity', coverage)] },
  { key: 'dates', topic: 'Sampling', question: 'Which date matches have timing evidence?',
    test: 'Check the filters in view for IR dates within one day. Compare those counts with September’s portal audit.',
    finding: 'The September audit found 546 HIPS and FTIR pairs and 347 potential IR matches. Portal records covered only two sites.',
    limit: 'Verified overlap remains unknown. A candidate date cannot establish simultaneous sampling.',
    updates: [
      { date: '2026-09-10', title: 'IR candidates and timing evidence',
        detail: 'The audit separated nearby readings from confirmed overlap. Its counts use an earlier set of filters.' },
    ],
    steps: [audit('Candidates'), quality('aq-window-effect', 'Compare dates', coverage), quality('aq-coverage', 'Daily coverage', coverage)] },
  { key: 'wavelength', topic: 'Optics', question: 'Do the wavelengths peak at the same time?',
    test: 'Compare wavelength curves by local hour, then inspect the UV/IR and Blue/IR absorption exponents.',
    finding: 'The channel comparison captures the daily cycle. Ratios to infrared reveal changes in spectral shape.',
    limit: 'The hourly summaries depend on which days have observations. The column instrument observes only part of the day.',
    steps: [day('diurnal-channels', 'By wavelength'), day('diurnal-aae', 'Absorption exponents'), day('diurnal-coverage', 'Hourly coverage')] },
  { key: 'pooled', topic: 'Sampling', question: 'What does a pooled comparison hide?',
    test: 'Compare the same measurement pair across all selected filters and within each season.',
    finding: 'The pooled range combines seasonal changes with variation within seasons.',
    limit: 'A strong overall fit can conceal sparse seasonal coverage. Check the counts and the site calendar.',
    steps: [filters('aeth-filters-agreement', 'Season panels', { 'af.compare': 'Seasons', 'af.pair': 'filters' }), filters('aeth-filters-mac', 'Implied MAC')] },
]
