import { useRef, type ReactNode } from 'react'
import * as d3 from 'd3'
import { BRUSH_STYLE } from '@/lib/brush'
import { insideShape, moveShape, shapePath, type PixelShape } from '@/lib/brushRegion'

export type RegionTool = 'box' | 'lasso' | 'range'

/**
 * A box, a lasso or a range drawn by dragging on a plot's pointer layer, in the gallery's brush look (lib/brush).
 * It does not own a layer of its own: the chart's pointer layer (components/HitLayer `onPointerDown`, or any
 * transparent rect) starts the drag, so hover, click and right-click on the points keep working, and a press that
 * does not move is still a click. A drag inside a drawn box or range moves it.
 *
 * While the pointer moves only one path is updated, imperatively (no render): a dense chart re-renders once, when
 * the shape is let go (`onEnd`, in the panel's pixels; null for a lasso too small to enclose anything). The chart
 * turns the shape into data units (lib/brushRegion `regionFromPixels`) and selects exactly on the values.
 * `shape` is the committed shape to draw (the chart's state, back in pixels), or null.
 */
export function useRegionBrush({ tool, width, height, shape, filled = true, onEnd }: {
  tool: RegionTool
  width: number
  height: number
  shape: PixelShape | null
  /** false draws the outline alone, where a tint would change the colours under it (a density ramp) */
  filled?: boolean
  onEnd: (shape: PixelShape | null) => void
}): { onPointerDown: (e: React.PointerEvent<SVGElement> | PointerEvent, origin?: SVGElement) => void; dragging: () => boolean; layer: ReactNode } {
  const preview = useRef<SVGPathElement>(null)
  const committed = useRef<SVGPathElement>(null)
  const active = useRef(false)
  const onPointerDown = (e: React.PointerEvent<SVGElement> | PointerEvent, origin?: SVGElement) => {
    if (!e.isPrimary || e.button !== 0 || e.ctrlKey || e.metaKey) return
    const pointer = e.pointerId
    const el = origin ?? (e.currentTarget as SVGElement)
    const at = (ev: { clientX: number; clientY: number }): [number, number] => {
      const [x, y] = d3.pointer(ev, el)
      return [Math.max(0, Math.min(width, x)), Math.max(0, Math.min(height, y))]
    }
    const start = at(e)
    const moving = shape && insideShape(shape, start[0], start[1]) ? shape : null
    const points: [number, number][] = [start]
    let current: PixelShape | null = null
    let moved = false
    // no text selection or native drag while drawing
    e.preventDefault()
    const move = (ev: PointerEvent) => {
      if (ev.pointerId !== pointer) return
      const p = at(ev)
      if (!moved && Math.hypot(p[0] - start[0], p[1] - start[1]) < 3) return
      moved = true
      active.current = true
      if (moving) current = moveShape(moving, p[0] - start[0], p[1] - start[1], width, height)
      else if (tool === 'lasso') {
        const last = points[points.length - 1]
        if (Math.hypot(p[0] - last[0], p[1] - last[1]) >= 2) points.push(p)
        current = { kind: 'lasso', points: [...points] }
      } else if (tool === 'range') current = { kind: 'range', x0: start[0], x1: p[0] }
      else current = { kind: 'box', x0: start[0], y0: start[1], x1: p[0], y1: p[1] }
      preview.current?.setAttribute('d', shapePath(current, height))
      if (committed.current) committed.current.style.display = 'none'
    }
    const up = (event: PointerEvent) => {
      if (event.pointerId !== pointer) return
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
      window.removeEventListener('pointercancel', up)
      active.current = false
      preview.current?.setAttribute('d', '')
      if (committed.current) committed.current.style.display = ''
      // When the browser takes over to scroll, discard the unfinished preview.
      if (!moved || event.type === 'pointercancel') return
      // the click that ends a drag is not a click on a point or on empty plot (which would open a record or clear)
      const swallow = (ev: MouseEvent) => { ev.stopPropagation(); ev.preventDefault() }
      window.addEventListener('click', swallow, { capture: true, once: true })
      setTimeout(() => window.removeEventListener('click', swallow, { capture: true }), 0)
      onEnd(current && (current.kind !== 'lasso' || current.points.length >= 3) ? current : null)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
    window.addEventListener('pointercancel', up)
  }
  const style = { fill: filled ? BRUSH_STYLE.fill : 'none', fillOpacity: BRUSH_STYLE.fillOpacity, stroke: BRUSH_STYLE.fill, strokeWidth: 1 }
  const layer = <g className="region-brush" pointerEvents="none" data-export="skip">
    {shape && <path ref={committed} d={shapePath(shape, height)} {...style} strokeDasharray={shape.kind === 'lasso' ? '4 3' : undefined} />}
    <path ref={preview} d="" {...style} />
  </g>
  return { onPointerDown, dragging: () => active.current, layer }
}
