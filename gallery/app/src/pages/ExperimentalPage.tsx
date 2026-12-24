import { lazy, Suspense } from 'react'
import { PageToc } from '@/components/PageToc'
import { Empty } from '@/components/ChartFrame'
import { FlagStudy } from '@/pages/experimental/FlagStudy'
import { AnalogsStudy } from '@/pages/experimental/AnalogsStudy'
import { AttributionStudy } from '@/pages/experimental/AttributionStudy'
import { SelectorStudy } from '@/pages/experimental/SelectorStudy'
import { ForwardStudy } from '@/pages/experimental/ForwardStudy'
import { LotStudy } from '@/pages/experimental/LotStudy'
import { ContinuumStudy } from '@/pages/experimental/ContinuumStudy'
import { SeasonStudy } from '@/pages/experimental/SeasonStudy'
import { VibesNewtonStudy } from '@/pages/experimental/VibesNewtonStudy'
// the TOR study draws its network on a MapLibre map, so it (and MapLibre) loads when it is opened
// the VIBES tool starts a worker and loads the solver module, so it loads when it is opened
const VibesTool = lazy(() => import('@/pages/experimental/VibesTool').then((m) => ({ default: m.VibesTool })))
const VibesComparison = lazy(() => import('@/pages/experimental/VibesComparison'))
const HipsPaper = lazy(() => import('@/pages/experimental/HipsPaper'))
const SpartanCurveStudy = lazy(() => import('@/pages/experimental/SpartanCurveStudy').then((m) => ({ default: m.SpartanCurveStudy })))
const CeilingEvidenceStudy = lazy(() => import('@/pages/experimental/CeilingEvidenceStudy').then((m) => ({ default: m.CeilingEvidenceStudy })))
const AlphaTauStudy = lazy(() => import('@/pages/experimental/AlphaTauStudy').then((m) => ({ default: m.AlphaTauStudy })))
const FilterChecksStudy = lazy(() => import('@/pages/experimental/FilterChecksStudy').then((m) => ({ default: m.FilterChecksStudy })))
const TorStudy = lazy(() => import('@/pages/experimental/TorStudy').then((m) => ({ default: m.TorStudy })))

/**
 * One topic area's pages (experiments/index.ts TOPIC_TABS): the HIPS loading effect, the 22 Oct calibration
 * protocol review, or the VIBES baseline, each its own tab under Investigations. The flag study comes from the
 * decision workbook (Section 6b, gallery/data/export_experimental.py); tests 3 to 6 from experiments_20261022.ipynb
 * (gallery/data/export_experiments.py); the rest from their own exporters.
 */
export function ExperimentalPage({ experiment }: { experiment: string }) {
  return (
    <PageToc>
      {experiment === 'flag' && <FlagStudy />}
      {experiment === 'analogs' && <AnalogsStudy />}
      {experiment === 'attribution' && <AttributionStudy />}
      {experiment === 'selector' && <SelectorStudy />}
      {experiment === 'forward' && <ForwardStudy />}
      {experiment === 'lots' && <LotStudy />}
      {experiment === 'season' && <SeasonStudy />}
      {experiment === 'continuum' && <ContinuumStudy />}
      {experiment === 'vibes-newton' && <VibesNewtonStudy />}
      {experiment === 'vibes-comparison' && <Suspense fallback={<Empty>Loading the VIBES comparison…</Empty>}><VibesComparison /></Suspense>}
      {experiment === 'vibes-tool' && <Suspense fallback={<Empty>Loading the VIBES solver…</Empty>}><VibesTool /></Suspense>}
      {experiment === 'hips-paper' && <Suspense fallback={<Empty>Loading the HIPS paper…</Empty>}><HipsPaper /></Suspense>}
      {experiment === 'spartan-curve' && <Suspense fallback={<Empty>Loading the SPARTAN curve study…</Empty>}><SpartanCurveStudy /></Suspense>}
      {experiment === 'ceiling-evidence' && <Suspense fallback={<Empty>Loading the ceiling evidence…</Empty>}><CeilingEvidenceStudy /></Suspense>}
      {experiment === 'alpha-tau' && <Suspense fallback={<Empty>Loading the alpha and ceiling study…</Empty>}><AlphaTauStudy /></Suspense>}
      {experiment === 'filter-checks' && <Suspense fallback={<Empty>Loading the filter checks…</Empty>}><FilterChecksStudy /></Suspense>}
      {experiment === 'tor' && <Suspense fallback={<Empty>Loading the TOR study…</Empty>}><TorStudy /></Suspense>}
    </PageToc>
  )
}
