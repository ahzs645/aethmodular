// The map traces tests presented in the meeting gallery. Figure IDs resolve against the meeting
// registry, so shared tests have one destination even when they inform several questions.
export const RESEARCH_QUESTION = 'How much of the gap between FTIR elemental carbon and HIPS optical black carbon in Addis Ababa can we explain, and what still needs a local thermal measurement?'

export const QUESTIONS = [
  { id: 'calibration', label: 'Calibration set', status: 'Compared on IMPROVE and Addis',
    question: 'Does choosing calibration filters that resemble Addis improve transfer?',
    finding: 'On the 189 Addis poster filters, seasonal analogs improved the Kiremt slope against HIPS. Dry and Belg slopes stayed low across the five calibration choices.',
    limit: 'At Addis the comparison measures agreement with optical BC. IMPROVE provides the thermal EC check. For the six-site urban calibration, model selection used interleaved cross-validation.' },
  { id: 'baseline', label: 'Spectral baseline', status: 'Tested on IMPROVE',
    question: 'How much does removing the spectral baseline change predicted EC?',
    finding: 'Across 12,386 common IMPROVE filters, PTFE-anchored VIBES had the lowest mean absolute error, raw spectra the lowest RMSE, and the spline baseline the lowest median absolute error.',
    limit: 'The fixed-model rank and tau sweep measures sensitivity. The separate refit asks how much of that change survives recalibration.' },
  { id: 'optics', label: 'HIPS loading', status: 'Tested against thermal EC',
    question: 'Does HIPS lose sensitivity as the filter gets darker?',
    finding: 'HIPS absorption per unit of thermal EC fell on dark IMPROVE filters. Applying that response curve to Addis moved the published FTIR–HIPS intercept close to zero at the fitted ceiling.',
    limit: 'The near-zero intercept tests one feature of the fit. In the later network check, the Addis response exponent after correction was 0.84 (95% interval 0.77–0.91). A proportional response would have an exponent of 1.' },
  { id: 'mac', label: 'Optical conversion', status: 'Sensitivity tested',
    question: 'How much does the assumed mass absorption cross-section (MAC) change the inferred Addis EC level?',
    finding: 'The same linearised HIPS measurements imply different EC levels under the conventional MAC of 10 m²/g and the values measured at urban IMPROVE sites or Adama.',
    limit: 'Addis still needs a local MAC measurement or an independent thermal EC reference to pin down its absolute level.' },
  { id: 'reference', label: 'Thermal reference', status: 'Open at Addis',
    question: 'How accurately does the calibration predict independently measured EC on Addis filters?',
    finding: 'The five Adama quartz filters provide a thermal comparison at another Ethiopian site. Calibration estimates there differ by more than a factor of two. Two pairs carry sampling flags.',
    limit: 'The decisive test needs identity-confirmed, paired thermal and FTIR measurements representative of the Addis SPARTAN filters.' },
  { id: 'season', label: 'Seasonality', status: 'Tested at Addis',
    question: 'How much seasonal disagreement remains after accounting for loading?',
    finding: 'Within filter lot 251, correcting the HIPS response brought the median FTIR/HIPS ratios closer together. Bega moved from 0.84 to 0.51 and Kiremt from 1.29 to 0.60. The seasonal contrast depends on the optical comparator.',
    limit: 'Loading and season covary. The remaining difference alone cannot identify an aerosol source or establish an EC bias.' },
] as const
export type QuestionId = typeof QUESTIONS[number]['id']

interface ResearchCheck { figure: string; label: string; questions: QuestionId[] }
export const RESEARCH_CHECKS: ResearchCheck[] = [
  { figure: 'a1009-mass-table', label: 'Place Addis filter loading in the IMPROVE distribution', questions: ['calibration'] },
  { figure: 'm1028-cals', label: 'Compare five calibration sets by season', questions: ['calibration', 'season'] },
  { figure: 'm1028-mac', label: 'Compare the MAC implied by each season', questions: ['season', 'mac'] },
  { figure: 's1109-scores', label: 'Score six pipelines on the same held-out sites', questions: ['calibration', 'baseline'] },
  { figure: 'p1110-composition', label: 'Compare the OC/EC distributions of the calibration and target filters', questions: ['calibration'] },
  { figure: 'p1110-selection', label: 'Check how selecting on a measured ratio changes the apparent EC bias', questions: ['calibration'] },
  { figure: 'p1110-level', label: 'Estimate the FTIR-to-thermal EC ratio on held-out IMPROVE filters', questions: ['calibration', 'reference'] },
  { figure: 'c1110-improve-ratio', label: 'Measure optical response against IMPROVE thermal EC', questions: ['optics'] },
  { figure: 'c1110-fits', label: 'Vary the ceiling in the Addis optical fit', questions: ['optics'] },
  { figure: 'c1110-season', label: 'Repeat the seasonal comparison within filter lot', questions: ['optics', 'season'] },
  { figure: 'c1110-adama-ftir', label: 'Compare fixed calibrations with Adama quartz EC', questions: ['reference', 'calibration'] },
  { figure: 'c1110-adama-filters', label: 'Inspect the five Adama filter pairs and their sampling flags', questions: ['reference'] },
  { figure: 'c1110-anchors', label: 'Compare the independent constraints on the Addis level', questions: ['mac', 'reference'] },
  { figure: 'c1110-mac-levels', label: 'Vary MAC after correcting the optical response', questions: ['optics', 'mac'] },
  { figure: 'h1111-exponents', label: 'Compare observed and predicted optical response across sites', questions: ['optics'] },
  { figure: 'hp-after', label: 'Test whether the corrected HIPS response is proportional at each site', questions: ['optics'] },
  { figure: 'hs-within', label: 'Check the optical response within each season', questions: ['optics', 'season'] },
  { figure: 'vs-grid', label: 'Vary VIBES rank and tau with the EC model held fixed', questions: ['baseline'] },
  { figure: 'vs-heldout', label: 'Refit at each tau and score against held-out thermal EC', questions: ['baseline', 'calibration'] },
]

/** One undirected line per pair of questions that actually share a figure. */
export const QUESTION_LINKS = QUESTIONS.flatMap((a, i) => QUESTIONS.slice(i + 1).flatMap(b => {
  const checks = RESEARCH_CHECKS.filter(c => c.questions.includes(a.id) && c.questions.includes(b.id))
  return checks.length ? [{ a: a.id, b: b.id, checks }] : []
}))
