import { estimatorText, useEstimator } from '@/lib/regressionPrefs'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode, type RefObject } from 'react'
import { createPortal } from 'react-dom'
import { chemNode } from '@/lib/format'

export type TipBody = ReactNode | string[]

/**
 * One tooltip per chart. Every chart used to carry its own hover state and
 * the same getBoundingClientRect arithmetic; this keeps that in one place.
 *
 *   const tip = useTooltip(wrapRef)
 *   <rect {...tip.bind(['Addis · Dry', 'n = 31'])} />
 *   {tip.node}
 *
 * `tip.bind(body)` is how a mark that is not a filter point (a bar, a heat-map cell, a band, a
 * line) gets the tooltip: it returns the mouse enter/move/leave and focus/blur handlers, so the
 * card follows the pointer, opens on keyboard focus and closes on leave or blur. Pass a function
 * for a body that is costly to build; it runs only when the card opens. Points that stand for
 * filters do not use it: they go through components/ScatterLayer (one pointer layer for all).
 * A mark with a gallery tooltip has no native `<title>` as well (lib/tooltips.test.mjs).
 *
 * A string[] body renders one line each with the first line bold, which is
 * the convention the charts already follow.
 *
 * Where the card is and what it says live in a small store that only the card
 * (TooltipCard) reads, so a hover moving from point to point re-renders the
 * card alone, never the chart that owns it: a scatter matrix re-rendered its
 * legend and every histogram on each mouse move before. `active` re-renders
 * the owner only when the card opens or closes.
 */
export function useTooltip(wrapRef: RefObject<Element>, { large = false, id }: { large?: boolean; id?: string } = {}) {
  // Viewport coordinates: use the current dialog or fullscreen layer for the fixed tooltip,
  // so a chart inside a scrolling box (overflow-x: auto) can no longer clip it.
  const method = useEstimator()
  const [store] = useState(createTipStore)

  const show = useCallback(
    (e: React.MouseEvent | React.FocusEvent, body: TipBody) => {
      if (!wrapRef.current) return
      // Touch browsers synthesize mouseenter on a tap and may never send
      // mouseleave. Details belong in the tapped record, rather than a sticky tip.
      const source = e.nativeEvent as MouseEvent & { sourceCapabilities?: { firesTouchEvents?: boolean } }
      if ('clientX' in e && (source.sourceCapabilities?.firesTouchEvents || window.matchMedia('(hover: none)').matches)) return
      // A non-modal record drawer keeps its charts live, but background plot
      // readouts must not float over the open record.
      if (document.querySelector('.drawer') && !wrapRef.current.closest('.drawer, dialog, [role="dialog"]')) return
      const point = 'clientX' in e ? { x: e.clientX, y: e.clientY } : (() => {
        const rect = e.currentTarget.getBoundingClientRect()
        return { x: rect.left + rect.width / 2, y: rect.bottom }
      })()
      store.set({ ...point, body: Array.isArray(body) ? body.map(l => estimatorText(l, method)) : body })
    },
    [wrapRef, method, store]
  )
  const hide = useCallback(() => store.set(null), [store])
  /** open the card at a point in the window (clientX, clientY), for a mark reached by the keyboard rather than the pointer */
  const showAt = useCallback((x: number, y: number, body: TipBody) => {
    if (!wrapRef.current) return
    store.set({ x, y, body: Array.isArray(body) ? body.map(l => estimatorText(l, method)) : body })
  }, [wrapRef, method, store])
  const bind = useCallback((body: TipBody | (() => TipBody)): TipHandlers => {
    const open = (e: React.MouseEvent | React.FocusEvent) => show(e, typeof body === 'function' ? body() : body)
    // keyboard focus only: a click focuses a focusable mark too, and its card would reopen under the pointer
    const focus = (e: React.FocusEvent) => { if ((e.currentTarget as Element).matches?.(':focus-visible')) open(e) }
    return { onMouseEnter: open, onMouseMove: open, onMouseLeave: hide, onFocus: focus, onBlur: hide }
  }, [show, hide])
  const active = useSyncExternalStore(store.subscribe, () => store.get() !== null, () => false)
  // one element for the life of the chart: the owner's re-renders pass it through untouched
  const node = useMemo(() => <TooltipCard wrapRef={wrapRef} store={store} hide={hide} large={large} id={id} />, [wrapRef, store, hide, large, id])
  return useMemo(() => ({ show, showAt, hide, bind, node, active }), [show, showAt, hide, bind, node, active])
}

/** The handlers `tip.bind(body)` returns: spread them on the mark. */
export interface TipHandlers {
  onMouseEnter: (e: React.MouseEvent) => void
  onMouseMove: (e: React.MouseEvent) => void
  onMouseLeave: () => void
  onFocus: (e: React.FocusEvent) => void
  onBlur: () => void
}

type Tip = { x: number; y: number; body: TipBody } | null
type TipStore = ReturnType<typeof createTipStore>
function createTipStore() {
  let tip: Tip = null
  const listeners = new Set<() => void>()
  return {
    get: () => tip,
    set: (next: Tip) => { if (next === tip) return; tip = next; for (const l of listeners) l() },
    subscribe: (l: () => void) => { listeners.add(l); return () => { listeners.delete(l) } },
  }
}

/** the card itself: the one part that follows the pointer */
function TooltipCard({ wrapRef, store, hide, large, id }: { wrapRef: RefObject<Element>; store: TipStore; hide: () => void; large: boolean; id?: string }) {
  const tip = useSyncExternalStore(store.subscribe, store.get, store.get)
  const open = tip !== null

  // a fixed tooltip would otherwise float in place while the page scrolls under it
  useEffect(() => {
    if (!open) return
    window.addEventListener('scroll', hide, { passive: true, capture: true })
    window.addEventListener('blur', hide)
    window.addEventListener('gallery:dismiss-tooltips', hide)
    document.addEventListener('pointerdown', hide, true)
    document.addEventListener('click', hide, true)
    return () => {
      window.removeEventListener('scroll', hide, { capture: true })
      window.removeEventListener('blur', hide)
      window.removeEventListener('gallery:dismiss-tooltips', hide)
      document.removeEventListener('pointerdown', hide, true)
      document.removeEventListener('click', hide, true)
    }
  }, [open, hide])

  // open towards whichever side has room, so a point near the right or bottom edge keeps its label on screen.
  // Large readouts are wider than either side of a narrow window, so they open towards the roomier side
  // and wrap to fit it rather than running off the other edge.
  const LARGE_MAX = 560, GAP = 14, MARGIN = 8
  const roomRight = tip ? window.innerWidth - tip.x - GAP - MARGIN : 0
  const roomLeft = tip ? tip.x - GAP - MARGIN : 0
  const flipX = tip ? (large ? roomRight < LARGE_MAX && roomLeft > roomRight : tip.x > window.innerWidth - 300) : false
  const maxWidth = large ? Math.max(160, Math.min(LARGE_MAX, flipX ? roomLeft : roomRight)) : undefined
  const flipY = tip ? tip.y > window.innerHeight - 160 : false
  // after layout, the card's real size: keep it inside the window, on whichever side of the pointer has room
  const boxRef = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const el = boxRef.current
    if (!tip || !el) return
    // measure at the window's left edge, where nothing squeezes it, then place it
    Object.assign(el.style, { left: '0px', top: '0px', right: 'auto', bottom: 'auto' })
    const r = el.getBoundingClientRect(), W = window.innerWidth, H = window.innerHeight
    let left = tip.x + GAP
    if (left + r.width > W - MARGIN) left = tip.x - GAP - r.width
    left = Math.max(MARGIN, Math.min(left, W - MARGIN - r.width))
    let top = tip.y + 10
    if (top + r.height > H - MARGIN) top = tip.y - 10 - r.height
    top = Math.max(MARGIN, Math.min(top, H - MARGIN - r.height))
    Object.assign(el.style, { left: `${left}px`, top: `${top}px`, right: 'auto', bottom: 'auto' })
  }, [tip])
  return tip
    ? createPortal(
        <div
          ref={boxRef}
          id={id}
          role="tooltip"
          className={large ? 'tooltip large' : 'tooltip'}
          style={{
            position: 'fixed',
            ...(maxWidth ? { maxWidth } : {}),
            ...(flipX ? { right: window.innerWidth - tip.x + 14 } : { left: tip.x + 14 }),
            ...(flipY ? { bottom: window.innerHeight - tip.y + 10 } : { top: tip.y + 10 }),
          }}
        >
          {Array.isArray(tip.body)
            ? tip.body.map((l, i) => <div key={i}>{i === 0 ? <strong>{chemNode(l) as ReactNode}</strong> : chemNode(l) as ReactNode}</div>)
            : chemNode(tip.body) as ReactNode}
        </div>,
        wrapRef.current?.closest('dialog') ?? document.fullscreenElement ?? document.body
      )
    : null
}
