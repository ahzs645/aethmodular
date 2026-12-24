/**
 * The Aethalometer tab's sub-pages, in menu order. Each is its own file under ./pages; the first is the
 * default. Adding one: write the component (it takes SectionPageProps) and list it here.
 */
import { lazyView } from '@/components/LazyView'
import { createElement, lazy, Suspense, type ComponentType } from 'react'
import type { SectionPage, SectionPageProps } from '../types'
const Overview = lazyView(() => import('./pages/Overview').then(m => m.Overview))
const FilterComparison = lazyView(() => import('./pages/FilterComparison').then(m => m.FilterComparison))
const Sources = lazyView(() => import('./pages/Sources').then(m => m.Sources))
const Quality = lazyView(() => import('./pages/Quality').then(m => m.Quality))
const Diurnal = lazyView(() => import('./pages/Diurnal').then(m => m.Diurnal))
const AddisStudy = lazyView(() => import('./pages/AddisStudy').then(m => m.AddisStudy))

// Kyan's manual loading compensation, adjustable (was Experimental → Aethalometer loading k; its export stays in
// public/data/experimental/aeth_loading_k.json); loaded when opened
const AethLoadingStudy = lazy(() => import('@/pages/experimental/AethLoadingStudy').then((m) => ({ default: m.AethLoadingStudy })))
const LoadingK: ComponentType<SectionPageProps> = () => createElement(Suspense, { fallback: null }, createElement(AethLoadingStudy))

export const AETH_PAGES: (SectionPage & { Page: ComponentType<SectionPageProps> })[] = [
  { key: 'overview', label: 'Overview', title: 'Daily black carbon at five wavelengths, by site and season', Page: Overview },
  { key: 'addis-study', label: 'Addis study', title: 'Shlipak et al. (2026): published context, saved Jacros BC, coverage, seasons and festival traces', Page: AddisStudy },
  { key: 'filters', label: 'Against the filters', title: 'The aethalometer against HIPS and FTIR EC: MAC, iron and method agreement', Page: FilterComparison },
  { key: 'sources', label: 'Sources (AAE)', title: 'Absorption Ångström exponent and the source classes it implies', Page: Sources },
  { key: 'quality', label: 'Data quality', title: 'Flow fix, smoothing, attenuation and coverage', Page: Quality },
  { key: 'diurnal', label: 'Diurnal', title: 'The day inside a 24 h filter', Page: Diurnal },
  { key: 'loading-k', label: 'Loading compensation k', title: 'Kyan’s manual loading compensation for the MA350: how it works, what each k does to BC, and the same idea as the HIPS correction', Page: LoadingK },
]
