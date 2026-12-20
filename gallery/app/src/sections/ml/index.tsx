/**
 * The Machine learning section (src/sections/sections.json: private). The notebooks' model-fitting results:
 * component selection and cross-validation, protocols and transfer, the June 2026 calibration variants,
 * residual learners, target definitions, model forms and feature importance. Everything here needs a model
 * fitted on spectra, so it is precomputed (gallery/data/export_ml.py) and static: the pages draw the
 * notebooks' numbers and refit nothing. A public build swaps this module for ../omitted.ts.
 */
import { SectionShell } from '../SectionShell'
import { at } from '@/lib/experiments'
import type { Section, SectionPageProps } from '../types'
import { ML_PAGES } from './pages'

function MlPage(props: SectionPageProps) {
  return <SectionShell pages={ML_PAGES} props={props} />
}

const ml: Section = {
  key: 'ml',
  experiments: [{
    key: 'splits', topic: 'Calibration', question: 'Does component choice depend on the split?',
    test: 'Repeat the June cross-validation with shuffled folds, then compare predictions on the five Adama filters.',
    finding: 'The best component count in a single run ranged from 14 to 28. The average minimum was broad.',
    limit: 'The June summaries preserve ranges. They cannot reconstruct the individual split curves.',
    steps: [at('ml', 'june')('june-k-stability', 'Component range'), at('ml', 'june')('june-approaches', 'Ensemble comparison'), at('ml', 'june')('june-adama', 'Adama transfer'), at('meeting', 'followup')('component-frequency', 'September site splits')],
  }],
  label: 'Machine learning',
  tabs: [{
    key: 'ml',
    label: 'Machine learning',
    title: 'The notebooks’ model-fitting results (PLS, component selection, cross-validation, residual learners), as they ran: static',
    pages: ML_PAGES.map(({ key, label, title }) => ({ key, label, title })),
    Page: MlPage,
  }],
  useFields: () => null,
}
export default ml
