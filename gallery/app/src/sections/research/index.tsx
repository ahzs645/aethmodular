/**
 * The Research diagnostics section (src/sections/sections.json: private). Notebook analyses that the
 * gallery had the data for but not the method: HIPS/meteorology diagnostics, spectral and calibration
 * diagnostics. A public build swaps this module for ../omitted.ts.
 */
import { SectionShell } from '../SectionShell'
import { at } from '@/lib/experiments'
import type { Section, SectionPageProps } from '../types'
import { RESEARCH_PAGES } from './pages'
import './baselineLabDashboard'
import history from './history.generated.json'
import type { InvestigationHistory } from '@/lib/investigationHistory'

function ResearchPage(props: SectionPageProps) {
  return <SectionShell pages={RESEARCH_PAGES} props={props} />
}

const ethiopia = at('research', 'ethiopia-june')
const pmf = at('research', 'python-pmf')
const research: Section = {
  key: 'research',
  experiments: [
    { key: 'outliers', topic: 'Calibration', question: 'What changed when filters were removed?',
      test: 'Inspect the exclusions, the residual diagnostics and the list of affected filters alongside the original count.',
      finding: 'Trimming changes the training sample as well as the fitted calibration.',
      limit: 'Better fit on the retained training filters cannot establish improvement at another site.',
      steps: [ethiopia('ethiopia-removed', 'Affected filters'), ethiopia('ethiopia-residuals', 'Residuals'), ethiopia('ethiopia-removed-list', 'Filter list')] },
    { key: 'factors', topic: 'Sources', question: 'Do PMF factors predict held-out organic mass?',
      test: 'Relate the five numbered profiles to their time contributions and inspect organic mass on held-out dates.',
      finding: 'The primary Addis check predicts lab FTIR organic mass on 158 held-out filters.',
      limit: 'The prediction and observation share a measurement method. The comparison does not validate named sources.',
      steps: [pmf('ppmf-profiles', 'Profiles'), pmf('ppmf-contributions', 'Contributions'), pmf('ppmf-om', 'Held-out mass')] },
  ],
  label: 'Research',
  history: history as InvestigationHistory,
  questionRecords: {
    calibration: ['ftir_11', 'ftir_18', 'ftir_21'],
    baseline: ['next_airspec_reproduction', 'transfer_diagnosis_20261102', 'vibes_rank_tau_ec_20261116'],
    optics: ['ftir_37', 'ftir_47', 'addis_reference_closure_20261110'],
    mac: ['ftir_19', 'ftir_27', 'addis_reference_closure_20261110'],
    reference: ['ftir_27', 'ftir_44', 'next_addis_independent_validation'],
    season: ['addis_feb_season_sensitivity_20261028', 'season_composition_20261103', 'addis_reference_closure_20261110'],
  },
  tabs: [{
    key: 'research',
    label: 'Research diagnostics',
    title: 'Notebook analyses brought into the gallery: HIPS, meteorology, spectral and calibration diagnostics',
    pages: RESEARCH_PAGES.map(({ key, label, title, samples }) => ({ key, label, title, samples })),
    Page: ResearchPage,
  }],
  useFields: () => null,
}
export default research
