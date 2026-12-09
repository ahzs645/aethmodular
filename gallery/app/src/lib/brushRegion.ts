import { polygonContains } from 'd3'

/**
 * A brushed region in data units, and which points fall inside it. The selection a brush makes is decided here,
 * exactly, on the points' values: never by testing pixels. The drawing (a box, a lasso, a range across one axis)
 * is components/RegionBrush; a chart turns its pixel shape into a Region with its own scales (`regionFromPixels`).
 *
 * A point that the chart draws clamped to the edge of its panel (an axis cut at the 1–99 % quantiles) is tested
 * where it is drawn: pass the value clamped to the axis domain (`clampTo`), so a box drawn to the edge picks it up.
 */
export type Region =
  /** a rectangle: both ranges inclusive, low to high */
  | { kind: 'box'; x: [number, number]; y: [number, number] }
  /** a closed polygon, its vertices in data units (at least three) */
  | { kind: 'lasso'; points: [number, number][] }
  /** a range of one variable (a brush across a histogram); y is not tested */
  | { kind: 'range'; x: [number, number] }

const sorted = (a: number, b: number): [number, number] => (a <= b ? [a, b] : [b, a])

/** whether the point (x, y) lies in the region, edges included; y is ignored for a range */
export function regionContains(r: Region, x: number, y: number = Number.NaN): boolean {
  if (!Number.isFinite(x)) return false
  if (r.kind === 'range') return x >= r.x[0] && x <= r.x[1]
  if (!Number.isFinite(y)) return false
  if (r.kind === 'box') return x >= r.x[0] && x <= r.x[1] && y >= r.y[0] && y <= r.y[1]
  if (r.points.length < 3) return false
  return polygonContains(r.points, [x, y]) || onEdge(r.points, x, y)
}

/**
 * A test for many points: the lasso's bounding box is checked first, so a point far from it costs four comparisons
 * rather than a walk round every vertex (a matrix cell holds a thousand filters, a lasso a few hundred vertices).
 */
export function regionTest(r: Region): (x: number, y?: number) => boolean {
  if (r.kind !== 'lasso') return (x, y) => regionContains(r, x, y)
  if (r.points.length < 3) return () => false
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
  for (const [px, py] of r.points) { if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py }
  return (x, y = Number.NaN) => x >= x0 && x <= x1 && y >= y0 && y <= y1 && regionContains(r, x, y)
}

/** the items whose value(s) lie in the region; `x`/`y` return null for an item without a value */
export function itemsInRegion<T>(items: readonly T[], r: Region, x: (t: T) => number | null, y?: (t: T) => number | null): T[] {
  const inside = regionTest(r)
  const out: T[] = []
  for (const t of items) {
    const vx = x(t)
    if (vx === null) continue
    if (r.kind === 'range') { if (inside(vx)) out.push(t); continue }
    const vy = y ? y(t) : null
    if (vy !== null && inside(vx, vy)) out.push(t)
  }
  return out
}

/** a value clamped to an axis domain (either order): where a chart draws a point past its axis */
export const clampTo = (v: number, [a, b]: readonly number[]) => (a <= b ? Math.min(b, Math.max(a, v)) : Math.min(a, Math.max(b, v)))

/**
 * A pixel shape (components/RegionBrush) as a Region in data units, through the chart's inverse scales.
 * `invertY` maps a pixel row to a value (for a panel drawn with y = height − sy(v): `(py) => sy.invert(height − py)`).
 */
export function regionFromPixels(shape: PixelShape, invertX: (px: number) => number, invertY: (py: number) => number): Region | null {
  if (shape.kind === 'range') return { kind: 'range', x: sorted(invertX(shape.x0), invertX(shape.x1)) }
  if (shape.kind === 'box') return { kind: 'box', x: sorted(invertX(shape.x0), invertX(shape.x1)), y: sorted(invertY(shape.y0), invertY(shape.y1)) }
  return shape.points.length < 3 ? null : { kind: 'lasso', points: shape.points.map(([px, py]) => [invertX(px), invertY(py)]) }
}

/** the reverse: a Region drawn back in pixels (the committed box or lasso, after a redraw) */
export function pixelsFromRegion(r: Region, x: (v: number) => number, y: (v: number) => number): PixelShape {
  if (r.kind === 'range') return { kind: 'range', x0: x(r.x[0]), x1: x(r.x[1]) }
  if (r.kind === 'box') return { kind: 'box', x0: x(r.x[0]), x1: x(r.x[1]), y0: y(r.y[0]), y1: y(r.y[1]) }
  return { kind: 'lasso', points: r.points.map(([vx, vy]) => [x(vx), y(vy)]) }
}

/** a brush's shape in a panel's pixels: what components/RegionBrush draws and hands back */
export type PixelShape =
  | { kind: 'box'; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'range'; x0: number; x1: number }
  | { kind: 'lasso'; points: [number, number][] }

/** whether a pixel point lies in a box or range shape (where a drag moves the shape rather than drawing a new one) */
export function insideShape(s: PixelShape, px: number, py: number): boolean {
  if (s.kind === 'lasso') return false
  const [x0, x1] = sorted(s.x0, s.x1)
  if (px < x0 || px > x1) return false
  if (s.kind === 'range') return true
  const [y0, y1] = sorted(s.y0, s.y1)
  return py >= y0 && py <= y1
}

/** a box or range shape moved by (dx, dy) and kept inside a width × height panel */
export function moveShape(s: PixelShape, dx: number, dy: number, width: number, height: number): PixelShape {
  if (s.kind === 'lasso') return s
  const [x0, x1] = sorted(s.x0, s.x1)
  const mx = Math.max(-x0, Math.min(width - x1, dx))
  if (s.kind === 'range') return { kind: 'range', x0: x0 + mx, x1: x1 + mx }
  const [y0, y1] = sorted(s.y0, s.y1)
  const my = Math.max(-y0, Math.min(height - y1, dy))
  return { kind: 'box', x0: x0 + mx, x1: x1 + mx, y0: y0 + my, y1: y1 + my }
}

/** the SVG path of a pixel shape; a range spans the panel's height */
export function shapePath(s: PixelShape, height: number): string {
  if (s.kind === 'lasso') return s.points.length ? `M${s.points.map(([x, y]) => `${x},${y}`).join('L')}Z` : ''
  const [x0, x1] = sorted(s.x0, s.x1)
  const [y0, y1] = s.kind === 'range' ? [0, height] : sorted(s.y0, s.y1)
  return `M${x0},${y0}H${x1}V${y1}H${x0}Z`
}

// polygonContains leaves a point exactly on an edge to the ray's parity; a point on the outline counts as inside,
// as it does for a box
function onEdge(pts: [number, number][], x: number, y: number): boolean {
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [ax, ay] = pts[j], [bx, by] = pts[i]
    const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    const scale = Math.max(Math.abs(bx - ax), Math.abs(by - ay), 1e-300)
    if (Math.abs(cross) <= 1e-12 * scale * scale && x >= Math.min(ax, bx) && x <= Math.max(ax, bx) && y >= Math.min(ay, by) && y <= Math.max(ay, by)) return true
  }
  return false
}
