/**
 * The arithmetic of a guided tour through a page's charts (components/PageTour): which step is shown, what a key
 * does, where the spotlight's hole is and where the popover goes. Free of React and the DOM so pageTour.test.mjs
 * runs it in Node. A tour is data:
 *
 *   const TOUR: TourStep[] = [{ target: '#wp-claims', title: 'What we can say', text: 'One or two sentences.' }, …]
 *
 * `target` is a ChartFrame id as `#id` (found as lib/headerNav findChart finds a chart, so an id the frame suffixes
 * with the regression method still matches) or any CSS selector.
 */

export interface TourStep {
  /** `#chart-id` or any selector */
  target: string
  title: string
  /** one or two sentences, taken from the chart's own subtitle and findings */
  text: string
}

export interface TourState { open: boolean; index: number }
export type TourAction = 'next' | 'back' | 'first' | 'last' | 'close' | { go: number }

/** the next state for an action, over `count` steps: Next on the last step closes the tour, Back on the first stays */
export function tourStep(state: TourState, action: TourAction, count: number): TourState {
  const last = Math.max(0, count - 1)
  if (!count || action === 'close') return { open: false, index: Math.min(state.index, last) }
  if (action === 'next') return state.index >= last ? { open: false, index: last } : { open: true, index: state.index + 1 }
  if (action === 'back') return { open: true, index: Math.max(0, state.index - 1) }
  if (action === 'first') return { open: true, index: 0 }
  if (action === 'last') return { open: true, index: last }
  return { open: true, index: Math.max(0, Math.min(last, Math.round(action.go))) }
}

/** what a key does while the tour is open (Escape is the dialog's own; Enter and Space press the focused button) */
export function keyAction(key: string): TourAction | null {
  switch (key) {
    case 'ArrowRight': case 'PageDown': return 'next'
    case 'ArrowLeft': case 'PageUp': return 'back'
    case 'Home': return 'first'
    case 'End': return 'last'
    case 'Escape': return 'close'
    default: return null
  }
}

/** the steps whose target is on the page (a chart that is not drawn, e.g. a private one in a public build, is skipped) */
export const presentSteps = <S extends Pick<TourStep, 'target'>>(steps: readonly S[], exists: (target: string) => boolean): S[] => steps.filter((s) => exists(s.target))

/** "#wp-claims" → "wp-claims"; null for a selector that is not a bare id */
export const idOf = (target: string): string | null => (/^#[A-Za-z][\w-]*$/.test(target) ? target.slice(1) : null)

export interface Box { left: number; top: number; width: number; height: number }
/** the window, with the band at its top that the sticky header covers */
export interface View { width: number; height: number; top: number }

/**
 * The spotlight's hole: the target grown by `pad`, cut to the part of the window under the header. Null when none of
 * it is in view (or the target has no size, e.g. hidden), so the whole page is dimmed.
 */
export function spotlight(target: Box | null, view: View, pad = 8): Box | null {
  if (!target || target.width <= 0 || target.height <= 0) return null
  const left = Math.max(0, target.left - pad), top = Math.max(view.top, target.top - pad)
  const right = Math.min(view.width, target.left + target.width + pad), bottom = Math.min(view.height, target.top + target.height + pad)
  return right - left < 1 || bottom - top < 1 ? null : { left, top, width: right - left, height: bottom - top }
}

export type Side = 'bottom' | 'top' | 'right' | 'left' | 'over' | 'center'

/**
 * Where the popover goes: under the hole if it fits there, else over it, else beside it (right, then left), else
 * inside the hole's lower right corner (a chart taller than the window), always inside the window below the header.
 * With no hole it is centred.
 */
export function placePopover(hole: Box | null, pop: { width: number; height: number }, view: View, gap = 12, margin = 12): { left: number; top: number; side: Side } {
  const minL = margin, maxL = Math.max(margin, view.width - pop.width - margin)
  const minT = view.top + margin, maxT = Math.max(minT, view.height - pop.height - margin)
  const clampL = (v: number) => Math.min(maxL, Math.max(minL, v)), clampT = (v: number) => Math.min(maxT, Math.max(minT, v))
  if (!hole) return { left: clampL((view.width - pop.width) / 2), top: clampT((view.top + view.height - pop.height) / 2), side: 'center' }
  const right = hole.left + hole.width, bottom = hole.top + hole.height
  if (bottom + gap + pop.height <= view.height - margin) return { left: clampL(hole.left), top: bottom + gap, side: 'bottom' }
  if (hole.top - gap - pop.height >= view.top + margin) return { left: clampL(hole.left), top: hole.top - gap - pop.height, side: 'top' }
  if (right + gap + pop.width <= view.width - margin) return { left: right + gap, top: clampT(hole.top), side: 'right' }
  if (hole.left - gap - pop.width >= margin) return { left: hole.left - gap - pop.width, top: clampT(hole.top), side: 'left' }
  return { left: clampL(right - pop.width - margin), top: clampT(bottom - pop.height - margin), side: 'over' }
}

/**
 * The dimmed layer's outline as an SVG path, for `clip-path: path(evenodd, …)`: the window, less the hole with
 * rounded corners. The hole lets clicks through to the chart; the rest catches them.
 */
export function holePath(view: Pick<View, 'width' | 'height'>, hole: Box | null, radius = 10): string {
  const outer = `M0 0H${view.width}V${view.height}H0Z`
  if (!hole) return outer
  const r = Math.max(0, Math.min(radius, hole.width / 2, hole.height / 2))
  const { left: x, top: y, width: w, height: h } = hole
  const n = (v: number) => Math.round(v * 10) / 10
  return `${outer}M${n(x + r)} ${n(y)}H${n(x + w - r)}A${n(r)} ${n(r)} 0 0 1 ${n(x + w)} ${n(y + r)}V${n(y + h - r)}A${n(r)} ${n(r)} 0 0 1 ${n(x + w - r)} ${n(y + h)}H${n(x + r)}A${n(r)} ${n(r)} 0 0 1 ${n(x)} ${n(y + h - r)}V${n(y + r)}A${n(r)} ${n(r)} 0 0 1 ${n(x + r)} ${n(y)}Z`
}

/**
 * Where to scroll so the target's top sits just under the header. A target already in view with room under it for
 * the popover (`below`: its height and the gap) does not move, nor one already at that place; null means stay.
 */
export function scrollTarget(target: Box, view: View, scrollY: number, offset = 16, below = 0): number | null {
  const fits = target.top >= view.top && target.top + target.height + below <= view.height
  const to = Math.max(0, Math.round(scrollY + target.top - view.top - offset))
  return fits || Math.abs(to - scrollY) < 2 ? null : to
}
