import { useState, type ReactNode } from 'react'
import { ChartPuck } from '@/components/ChartPuck'
import type { ScatterScales } from '@/components/ScatterPlot'
import { fmt } from '@/lib/format'
import { CEILING_RANGE, correction } from '@/lib/hipsLinearise'
import { ceilingThrough } from '@/lib/hipsLineariseSteps'
import { FONT, INK } from '@/lib/theme'
import type { Ceil } from '@/pages/HipsLinearisePage'
import { LINEAR } from '@/pages/hipsLineariseParts'

/** where the puck starts: on the steep part of the curve, past the Addis median (0.97), where a drag reads clearly */
const START_TAU = 1.2
/** the puck stays between these optical depths: below 0.3 the curve is so flat that a pixel moves τ∞ by a lot */
const TAU_SPAN: readonly [number, number] = [0.3, 1.55]
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v))
const round2 = (v: number) => Math.round(v * 100) / 100

/**
 * A puck on the correction-factor chart (CorrectionPlot) that sets the page's ceiling by pulling the curve: the curve
 * passes through the puck, so dragging it up steepens the curve (a lower τ∞) and down flattens it. While it moves only
 * this chart follows (`ceiling` is the live value); on release the page's ceiling is set (`ceil.applyCustom`) and
 * every chart and the equation graph follow. Left and right slide it along the curve without changing τ∞.
 */
export function useCeilingPuck(ceil: Ceil): { ceiling: number; over: (s: ScatterScales) => ReactNode } {
  const [tauAt, setTauAt] = useState(START_TAU)
  const [live, setLive] = useState<number | null>(null)
  const c = live ?? ceil.ceiling
  const commit = () => {
    if (live != null && Math.abs(live - ceil.ceiling) > 1e-9) ceil.applyCustom(live)
    setLive(null)
  }
  const over = ({ x, y, iw }: ScatterScales) => {
    if (!Number.isFinite(c)) return null
    const kTop = 0.98 * y.domain()[1]
    // a low ceiling bends the curve out of the top of the plot at the puck: it slides left to stay on the curve
    const tau = Math.min(tauAt, c * (1 - 1 / kTop))
    const k = correction(tau, c)
    const px = x(tau), py = y(k)
    // the label sits below and to the right, in the empty space under the rising curve (clear of the median's label
    // up and to the left); to the left near the right edge
    const side = px > iw - 120 ? -1 : 1
    const asymptote = c < x.domain()[1]
    return <g>
      {asymptote && <g pointerEvents="none" data-export="skip">
        <line x1={x(c)} x2={x(c)} y1={y(y.domain()[0])} y2={y(y.domain()[1])} stroke={LINEAR} strokeWidth={1.25} strokeDasharray="5 4" opacity={0.8} />
        <text x={x(c) - 5} y={y(y.domain()[1]) + 12} textAnchor="end" fontSize={10.5} fontFamily={FONT.mono} fill={LINEAR}>τ = τ∞</text>
      </g>}
      <ChartPuck x={px} y={py} color={LINEAR} label="Ceiling τ∞: the curve passes through this handle; drag it up for a lower ceiling, down for a higher one"
        value={k} min={correction(tau, CEILING_RANGE[1])} max={kTop}
        valueText={`τ∞ ${fmt(c, 2)}: factor × ${fmt(k, 2)} at τ ${fmt(tau, 2)}`}
        onDrag={(qx, qy) => {
          const t = clamp(x.invert(qx), TAU_SPAN[0], TAU_SPAN[1])
          setTauAt(t)
          setLive(round2(ceilingThrough(t, Math.min(kTop, y.invert(qy)))))
        }}
        onKey={(dx, dy, big) => {
          if (dx) setTauAt((t) => clamp(Math.min(t, tau) + dx * (big ? 0.2 : 0.05), TAU_SPAN[0], TAU_SPAN[1]))
          // up raises the curve at the puck: a lower ceiling
          if (dy) setLive(round2(clamp(c + dy * (big ? 0.1 : 0.01), CEILING_RANGE[0], CEILING_RANGE[1])))
        }}
        onEnd={commit}>
        <text x={14 * side} y={24} textAnchor={side < 0 ? 'end' : 'start'} fontSize={12} fontWeight={700} fontFamily={FONT.mono}
          fill={INK.text} stroke={INK.panel} strokeWidth={4} strokeLinejoin="round" paintOrder="stroke">τ∞ {fmt(c, 2)}</text>
        <text x={14 * side} y={39} textAnchor={side < 0 ? 'end' : 'start'} fontSize={10.5} fontFamily={FONT.family}
          fill={INK.muted} stroke={INK.panel} strokeWidth={4} strokeLinejoin="round" paintOrder="stroke">{live != null ? 'release to apply' : 'drag the curve'}</text>
      </ChartPuck>
    </g>
  }
  return { ceiling: c, over }
}
