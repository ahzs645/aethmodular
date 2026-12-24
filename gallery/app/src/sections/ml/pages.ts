/**
 * The Machine learning tab's sub-pages, in menu order. Each is its own file under ./pages and takes
 * SectionPageProps; its data is public/data/ml/<key>.json, written by gallery/data/ml_pages/<module>.py.
 */
import { lazyView } from '@/components/LazyView'
import type { ComponentType } from 'react'
import type { SectionPage, SectionPageProps } from '../types'
const Components = lazyView(() => import('./pages/Components').then(m => m.Components))
const Protocols = lazyView(() => import('./pages/Protocols').then(m => m.Protocols))
const JuneVariants = lazyView(() => import('./pages/JuneVariants').then(m => m.JuneVariants))
const Residual = lazyView(() => import('./pages/Residual').then(m => m.Residual))
const Targets = lazyView(() => import('./pages/Targets').then(m => m.Targets))
const ModelForm = lazyView(() => import('./pages/ModelForm').then(m => m.ModelForm))
const Ksweep = lazyView(() => import('./pages/Ksweep').then(m => m.Ksweep))
const Decision = lazyView(() => import('./pages/Decision').then(m => m.Decision))
const Charcoal = lazyView(() => import('./pages/Charcoal').then(m => m.Charcoal))

export const ML_PAGES: (SectionPage & { Page: ComponentType<SectionPageProps> })[] = [
  { key: 'components', label: 'Components and CV', title: 'ftir_11, ftir_20, ftir_23, ftir_32: PLS factors under site-grouped and interleaved cross-validation (the June 2026 set: June 2026 variants)', Page: Components },
  { key: 'protocols', label: 'Protocols and transfer', title: 'ftir_13, ftir_15, ftir_17, ftir_18, ftir_21, ftir_22, ftir_31: app vs site-held-out end to end, transfer roundup, bootstrap intervals', Page: Protocols },
  { key: 'june', label: 'June 2026 variants', title: 'ftir_ec_calibration_2026_06_25 05–14, spartan_ec 05/07/08: CAL-0…CAL-7, chasing the origin, calibration stability', Page: JuneVariants },
  { key: 'residual', label: 'Residual learners', title: 'ftir_43, ftir_45, ftir_46: residual learners against null controls, the paired increment and mass', Page: Residual },
  { key: 'targets', label: 'What counts as EC', title: 'ftir_41, ftir_42, ftir_44, ftir_48: target definitions and the Adama TOR filters', Page: Targets },
  { key: 'model-form', label: 'Model form and VIP', title: 'ftir_54, ftir_55, ftir_51, ftir_07, ftir_08: other model forms, every combination tried, feature importance', Page: ModelForm },
  { key: 'ksweep', label: 'k sweep vs IMPROVE', title: 'ksweep_20261014: Addis drifts with k; do smoke-like IMPROVE filters, and does IMPROVE validation see it?', Page: Ksweep },
  { key: 'decision', label: 'Decision workbook', title: 'decision_workbook_20261022 §3, §4, §6: where the reference model fails, specialist calibrations, the flag on SPARTAN', Page: Decision },
  { key: 'charcoal', label: 'Charcoal archive', title: 'char_02, char_03, char_04, char_06, char_11: archive structure (PCA, KMeans, Ward), analog matching, feedstock classifiers', Page: Charcoal },
]
