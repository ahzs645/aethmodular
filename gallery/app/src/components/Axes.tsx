import { estimatorText, useEstimator } from '@/lib/regressionPrefs'
import { chemText } from '@/lib/format'
import { useCallback, useId, useRef, useState, type ReactNode, type ComponentProps } from 'react'
import { XAxis as PlotX, YAxis as PlotY } from '@ahzs645/graph-kit/react/Axes'
export { OrientedPlotLayer, YGrid } from '@ahzs645/graph-kit/react/Axes'
import { AxisFieldPopover, useAxisFields, type AxisRole } from '@/components/AxisFieldPopover'
import { fieldHelp } from '@/lib/glossary'
import { useTooltip } from '@/hooks/useTooltip'
import { useSearchParam } from '@/lib/url'

function useAxisLabel(label?: string) {
  const method = useEstimator()
  return label && chemText(estimatorText(label, method))
}

export function XAxis(props: Omit<ComponentProps<typeof PlotX>, 'AxisTitle'>) {
  return <PlotX {...props} label={useAxisLabel(props.label)} AxisTitle={AxisTitle} />
}

export function YAxis(props: Omit<ComponentProps<typeof PlotY>, 'AxisTitle'>) {
  return <PlotY {...props} label={useAxisLabel(props.label)} AxisTitle={AxisTitle} />
}

/** An axis title that, when the axis shows a shared field, opens the field picker on click or Enter. */
export function AxisTitle({ pick, children }: { pick?: AxisRole; children: ReactNode }) {
  const ctx = useAxisFields()
  const titleRef = useRef<SVGGElement>(null)
  const tipId = useId()
  const tip = useTooltip(titleRef, { id: tipId })
  const [anchor, setAnchor] = useState<Element | null>(null)
  const close = useCallback((restoreFocus = true) => {
    setAnchor(null)
    if (restoreFocus) (anchor as HTMLElement | SVGElement | null)?.focus({ preventScroll: true })
  }, [anchor])
  if (!pick || !ctx) return <>{children}</>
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
      <g ref={titleRef} className="axis-pick" role="button" tabIndex={0} aria-haspopup="dialog" aria-expanded={!!anchor} aria-label={`Change the ${pick === 'field' ? 'measurement' : `${pick} axis`}: ${field}`} aria-describedby={tip.active ? tipId : undefined}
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
    <g ref={ref} className="axis-swap" transform={`translate(${x},${y})`} data-export="skip"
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
