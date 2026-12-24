import { estimatorText, useEstimator } from '@/lib/regressionPrefs'
import { chemText, minus } from '@/lib/format'
import { fitAxisTitle } from '@/lib/axisTitle'
import { useCallback, useId, useMemo, useRef, useState, type ReactNode, type ComponentProps } from 'react'
import { XAxis as PlotX, YAxis as PlotY } from '@ahzs645/graph-kit/react/Axes'
export { OrientedPlotLayer, YGrid } from '@ahzs645/graph-kit/react/Axes'
import { AxisFieldPopover, useAxisFields, type AxisRole } from '@/components/AxisFieldPopover'
import { fieldHelp } from '@/lib/glossary'
import { useTooltip } from '@/hooks/useTooltip'
import { useSearchParam } from '@/lib/url'
import { useDashboardTV } from '@/lib/chartFit'

function useAxisLabel(label?: string) {
  const method = useEstimator()
  return label && chemText(estimatorText(label, method))
}

/** tick numbers print a true minus, as every number in the text does; the memo keeps graph-kit from re-fitting the ticks */
function useTickFormat(format?: (v: any) => string) {
  return useMemo(() => (v: any) => minus(format ? format(v) : String(v)), [format])
}

/** the axis's drawn length in px, from its scale's range */
const axisLength = (scale: { range: () => unknown[] }) => { const r = scale.range() as number[]; return Math.abs(r[1] - r[0]) }

/**
 * An axis title is one line while it fits its axis (lib/axisTitle), and two when it does not: on a phone a
 * title written for a wide plot ran off both edges of the chart. The x title moves up a little so its second
 * line stays inside the bottom margin.
 */
export function XAxis({ wrapDy = 29, ...props }: Omit<ComponentProps<typeof PlotX>, 'AxisTitle'> & {
  /** the first line of a title broken over two; more than the default only where the chart makes room for it */
  wrapDy?: number
}) {
  const label = useAxisLabel(props.label)
  const title = fitAxisTitle(label, axisLength(props.scale))
  const wrap = props.wrapLabel || title.wrap
  const format = useTickFormat(props.format)
  return <PlotX {...props} format={format} label={title.text} wrapLabel={wrap} labelDy={title.wrap && !props.rotate ? (wrapDy > 29 ? wrapDy : Math.min(props.labelDy ?? 40, wrapDy)) : props.labelDy} AxisTitle={AxisTitle} />
}

export function YAxis(props: Omit<ComponentProps<typeof PlotY>, 'AxisTitle'>) {
  const label = useAxisLabel(props.label)
  const title = fitAxisTitle(label, axisLength(props.scale))
  const format = useTickFormat(props.format)
  return <PlotY {...props} format={format} label={title.text} wrapLabel={props.wrapLabel || title.wrap} AxisTitle={AxisTitle} />
}

/** An axis title that, when the axis shows a shared field, opens the field picker on click or Enter. */
export function AxisTitle({ pick, children }: { pick?: AxisRole; children: ReactNode }) {
  const tv = useDashboardTV()
  const ctx = useAxisFields()
  const titleRef = useRef<SVGGElement>(null)
  const tipId = useId()
  const tip = useTooltip(titleRef, { id: tipId })
  const [anchor, setAnchor] = useState<Element | null>(null)
  const close = useCallback((restoreFocus = true) => {
    setAnchor(null)
    if (restoreFocus) (anchor as HTMLElement | SVGElement | null)?.focus({ preventScroll: true })
  }, [anchor])
  if (tv || !pick || !ctx) return <>{children}</>
  const field = ctx.value[pick]
  const help = [
    ...(field === 'HIPS BC'
      ? [`MAC used: ${ctx.meta.mac_value} m²/g`]
      : chemText(fieldHelp(field, ctx.labelOf?.(field) ?? field)).split('\n')),
    'Click to choose what this axis shows',
  ]
  const open = (el: Element) => { tip.hide(); setAnchor(el) }
  return (
    <>
      <g ref={titleRef} className="axis-pick" role="button" tabIndex={0} aria-haspopup="dialog" aria-expanded={!!anchor} aria-label={`Change the ${pick === 'field' ? 'measurement' : `${pick} axis`}: ${chemText(field)}`} aria-describedby={tip.active ? tipId : undefined}
        onMouseEnter={e => { if (!anchor) tip.show(e, help) }} onMouseLeave={tip.hide}
        onFocus={e => { if (!anchor && e.currentTarget.matches(':focus-visible')) tip.show(e, help) }} onBlur={tip.hide}
        onClick={(e) => open(e.currentTarget)} onKeyDown={(e) => {
          if (e.key === 'Escape') tip.hide()
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(e.currentTarget) }
        }}>
        {children}
      </g>
      {tip.node}
      {anchor && <AxisFieldPopover role={pick} anchor={anchor} onClose={close} />}
    </>
  )
}

/** A curved two-way arrow in the axes' corner; uses the field pickers' shared swap behavior. */
export function AxisSwap({ x, y, onSwap }: { x: number; y: number; onSwap?: () => void }) {
  const ctx = useAxisFields()
  const ref = useRef<SVGGElement>(null)
  const tipId = useId()
  const tip = useTooltip(ref, { id: tipId })
  if (!onSwap && (!ctx || !ctx.value.x || !ctx.value.y || ctx.value.x === ctx.value.y
    || (ctx.rolesOf && (!ctx.rolesOf(ctx.value.y).includes('x') || !ctx.rolesOf(ctx.value.x).includes('y'))))) return null
  const label = 'Swap x and y axes'
  const swap = () => { tip.hide(); if (onSwap) onSwap(); else if (ctx) ctx.set('x', ctx.value.y) }
  return <>
    <g ref={ref} className="axis-swap" data-tv="hide" transform={`translate(${x},${y})`} data-export="skip"
      role="button" tabIndex={0} aria-label={label} aria-describedby={tip.active ? tipId : undefined}
      onMouseEnter={e => tip.show(e, [label])} onMouseLeave={tip.hide}
      onFocus={e => { if (e.currentTarget.matches(':focus-visible')) tip.show(e, [label]) }} onBlur={tip.hide}
      onClick={swap} onKeyDown={e => {
        if (e.key === 'Escape') tip.hide()
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); swap() }
      }}>
      <rect x={-16} y={-16} width={32} height={32} fill="transparent" />
      <path d="M-9-10v9A10 10 0 0 0 1 9h9M-13-6l4-4 4 4M6 5l4 4-4 4" transform="scale(0.65)" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" pointerEvents="none" />
    </g>
    {tip.node}
  </>
}

/** Editable pairs use their shared fields; fixed comparisons keep their orientation per plot/tile. */
export function useAxisSwap(key: string, useFields = false) {
  const ctx = useAxisFields()
  const [setting, setSetting] = useSearchParam<string>(`axes.swap.${key}`, '0', ['0', '1'])
  const shared = useFields && ctx && ctx.value.x && ctx.value.y && ctx.value.x !== ctx.value.y
    && (!ctx.rolesOf || (ctx.rolesOf(ctx.value.y).includes('x') && ctx.rolesOf(ctx.value.x).includes('y')))
  return {
    swapped: !shared && setting === '1',
    swap: () => { if (shared) ctx.set('x', ctx.value.y); else setSetting(setting === '1' ? '0' : '1') },
  }
}
