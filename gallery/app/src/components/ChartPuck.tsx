import { useRef, useState, type ReactNode } from 'react'
import * as d3 from 'd3'
import { INK } from '@/lib/theme'

/**
 * A handle the reader drags on a chart to set a value where it shows (the idea of wigglystuff's ChartPuck): a puck at
 * (x, y) in the plot's pixels, drawn through ScatterPlot's `over` (above its pointer layer, so it gets the pointer
 * where it sits and the points keep it everywhere else). Left out of exports.
 *
 * The chart owns what the puck means. `onDrag` hears the pointer in the plot's own pixels (the puck's parent group,
 * so a transposed plot still reads in its original axes) on every move, with pointer capture, so a fast drag that
 * leaves the puck keeps it; the chart turns that into its value and draws the puck where the value puts it (on a
 * curve, inside a range). `onEnd` comes once, when the drag is let go or a key press ends: commit there.
 *
 * Keyboard: it is a focusable slider (`aria-valuenow`, `aria-valuetext`); the arrow keys call `onKey` with the
 * direction on screen (up is −1 in y, as pixels go) and whether Shift is held for a larger step.
 */
export function ChartPuck({ x, y, label, value, min, max, valueText, color, onDrag, onEnd, onKey, children }: {
  x: number
  y: number
  /** what the puck sets, for assistive tech and the hover title: "Ceiling τ∞: drag the curve" */
  label: string
  value: number
  min: number
  max: number
  valueText: string
  color: string
  onDrag: (px: number, py: number) => void
  onEnd: () => void
  onKey?: (dx: number, dy: number, big: boolean) => void
  /** a label beside the puck, drawn in the puck's own coordinates (0, 0 is its centre) */
  children?: ReactNode
}) {
  const ref = useRef<SVGGElement>(null)
  const [dragging, setDragging] = useState(false)
  // the drag in a ref too: release and lost capture both end it, before the state has re-rendered
  const held = useRef(false)
  const keyed = useRef(false)
  const at = (e: React.PointerEvent) => {
    const parent = ref.current?.parentNode as SVGGElement | null
    if (!parent) return
    const [px, py] = d3.pointer(e.nativeEvent, parent)
    onDrag(px, py)
  }
  const end = (e: React.PointerEvent<SVGGElement>) => {
    if (!held.current) return
    held.current = false
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
    setDragging(false)
    onEnd()
  }
  return <g ref={ref} className={`chart-puck${dragging ? ' is-dragging' : ''}`} transform={`translate(${x},${y})`} data-export="skip"
    role="slider" tabIndex={0} aria-label={label} aria-valuenow={+value.toFixed(4)} aria-valuemin={min} aria-valuemax={max} aria-valuetext={valueText}
    onPointerDown={(e) => {
      if (e.button !== 0) return
      e.preventDefault()
      e.stopPropagation()
      e.currentTarget.setPointerCapture(e.pointerId)
      e.currentTarget.focus({ preventScroll: true })
      held.current = true
      setDragging(true)
    }}
    onPointerMove={(e) => { if (held.current) at(e) }}
    onPointerUp={end}
    onPointerCancel={end}
    onLostPointerCapture={end}
    onClick={(e) => e.stopPropagation()}
    onKeyDown={(e) => {
      if (!onKey) return
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]
      if (!d) return
      e.preventDefault()
      keyed.current = true
      onKey(d[0], d[1], e.shiftKey)
    }}
    onKeyUp={() => { if (keyed.current) { keyed.current = false; onEnd() } }}
    onBlur={() => { if (keyed.current) { keyed.current = false; onEnd() } }}>
    <title>{`${label} (${valueText}). Drag it, or focus it and use the arrow keys.`}</title>
    {/* a generous, invisible target; the visible puck; a ring while focused or dragged */}
    <circle r={16} fill="transparent" />
    <circle className="chart-puck-ring" r={13} fill="none" stroke={color} strokeWidth={2} />
    <circle r={8.5} fill={color} stroke={INK.panel} strokeWidth={2.5} />
    <path d="M0,-4.4l2.8,2.8h-5.6zM0,4.4l2.8,-2.8h-5.6z" fill={INK.panel} pointerEvents="none" />
    {children && <g pointerEvents="none">{children}</g>}
  </g>
}
