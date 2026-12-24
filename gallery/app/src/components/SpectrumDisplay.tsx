import { SpectrumViewport, usePlotSelection } from '@/components/SpectrumViewport'
import type { ComponentProps, ReactNode } from 'react'
import { Empty, Segmented, Select } from '@/components/ChartFrame'
import { FacetGrid } from '@/components/FacetGrid'
import { Legend, useLegend } from '@/components/Legend'
import { SpectrumPlot, type SpectrumSeries } from '@/components/SpectrumPlot'
import { useSearchParam } from '@/lib/url'

const SHARED = 'Shared (4000–1425)'
const FULL = 'Full (4000–500)'
const SINGLE = 'One method at a time'
const LAYOUTS = ['Overlay', SINGLE, 'Stacked'] as const

/** Display choices only. A change of range never refits a spectrum or changes its native grid.
 * Keep the Baselines URL keys and values so saved comparisons still open. */
export function useSpectrumDisplay(id: string, { defaultShared = false, sharedOnly = false } = {}) {
  const baseline = id === 'baseline-spectrum'
  const [requested, setRange] = useSearchParam<string>(baseline ? 'brange' : id + '.range', defaultShared ? SHARED : FULL, [SHARED, FULL])
  const [layout, setLayout] = useSearchParam<string>(baseline ? 'bspectrumlayout' : id + '.layout', 'Overlay', LAYOUTS)
  const [pick, setPick] = useSearchParam<string>(baseline ? 'bspectrummethod' : id + '.trace', baseline ? 'Spline baseline' : '')
  const [hover, setHover] = useSearchParam<'readout' | 'nearest'>(id + '.hover', 'readout', ['readout', 'nearest'])
  const lg = useLegend()
  const range = sharedOnly ? SHARED : requested
  const fullRange = range === FULL
  const xDomain: [number, number] = [4000, fullRange ? 500 : 1425]

  // Baselines needs the requested range before it can load the available series.
  function compare<T extends { label: string; color: string; dash?: string }>(series: T[]) {
    const visible = series.filter((s) => lg.show(s.label))
    // Single trace uses its own picker. Preserve the multi-trace filters when switching back.
    const single = layout === SINGLE && series.length > 1
    const active = series.find((s) => s.label === pick) ?? visible[0] ?? series[0]
    const drawn = single ? [active] : visible
    const controls = <>
      {sharedOnly ? <span className="control">Spectrum range · 4000–1425 cm⁻¹</span> :
        <Segmented label="Spectrum range" value={range} options={[SHARED, FULL]} onChange={setRange} />}
      {series.length > 1 && <Segmented label="Spectrum layout" value={layout} options={LAYOUTS}
        optionLabel={(v) => v === SINGLE ? 'Single trace' : v} onChange={setLayout} />}
      {single && <Select label="Display trace" value={active.label}
        options={series.map((s) => s.label)} onChange={setPick} />}
      {!baseline && <Segmented label="Hover" value={hover} options={['readout', 'nearest']}
        optionLabel={(v) => v === 'readout' ? 'Values' : 'Nearest trace'} onChange={setHover} />}
    </>
    const legend = <Legend items={(single ? drawn : series).map((s) => ({
      label: s.label, color: s.color, shape: s.dash ? 'dashed' : 'line',
    }))} {...(single ? {} : lg.props)} />
    return { drawn, controls, legend }
  }
  return { compare, layout, range, fullRange, xDomain, hover, dim: layout === SINGLE ? () => 1 : lg.dim }
}

function StackedViewport({ children, range }: { children: ReactNode; range: [number, number] }) {
  const { scroll } = usePlotSelection()
  return <SpectrumViewport scroll={scroll} range={range}>{children}</SpectrumViewport>
}

/** The same trace and band selection for the overlay, a single trace and stacked panels. */
export function SpectrumComparison({ display, series, bands = [], height, ...plot }: {
  display: ReturnType<typeof useSpectrumDisplay>
  series: SpectrumSeries[]
} & Pick<ComponentProps<typeof SpectrumPlot>, 'bands' | 'height' | 'background' | 'zeroLine' | 'yLabel'>) {
  if (!series.length) return <Empty>Choose a trace in the legend.</Empty>
  const draw = (lines: SpectrumSeries[], h?: number, width?: number) =>
    <SpectrumPlot {...plot} series={lines} height={h} width={width} minWidth={0}
      window={display.xDomain} hover={display.hover} dim={display.dim}
      bands={bands.filter((b) => lines.some((s) => s.id === b.id))} />
  if (display.layout !== 'Stacked') return draw(series, height)
  return <StackedViewport range={display.xDomain}><FacetGrid items={series} maxCols={1} share="y" mode="Shared" gap={12}
    itemKey={(s) => s.id} title={(s) => s.label}
    render={(s, width, _, cell) => draw([s], cell.expanded ? height : cell.height ?? 200, width)} /></StackedViewport>
}
