import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Dialog } from '@/components/Dialog'
import { findChart } from '@/lib/headerNav'
import { SidebarControls } from '@/lib/pageSidebar'
import { holePath, idOf, keyAction, placePopover, presentSteps, scrollTarget, spotlight, tourStep, type Box, type TourAction, type TourStep, type View } from '@/lib/pageTour'

/**
 * A guided tour through a page's charts: one chart at a time is lit (the rest of the page dimmed, the lit chart still
 * live), with a popover beside it naming what it shows in a sentence or two, and Back / Next / Close. ← → (and Page
 * Up / Down, Home, End) step, Escape closes, each chart is scrolled under the header as its step opens, the spotlight
 * follows scrolling, resizing and charts that grow as their data arrives, and focus goes back to the button that
 * started it. The steps are data (lib/pageTour TourStep): a chart's `#id` or any selector, a title and the text.
 *
 *   <PageTour steps={TOUR} />   a "Take the tour" button in the page and in the sidebar's page tab
 *
 * The popover is the gallery's Dialog (focus in, Tab kept inside, Escape, focus back), so a tour needs nothing of its
 * own for those. Styles: styles.css "Guided tour".
 */
export function PageTour({ steps, name = 'the page', inline = true }: {
  steps: readonly TourStep[]
  /** what the tour walks through, for the button's title: "the main charts" */
  name?: string
  /** a launcher in the page where PageTour is written, besides the one in the sidebar's page tab */
  inline?: boolean
}) {
  const [shown, setShown] = useState<TourStep[] | null>(null)
  const [index, setIndex] = useState(0)
  const start = () => {
    // only the charts that are drawn: a private chart in a public build, or one still loading, is left out
    const list = presentSteps(steps, (t) => !!findTarget(t))
    if (!list.length) return
    setIndex(0)
    setShown(list)
  }
  const act = useCallback((a: TourAction) => {
    if (!shown) return
    const next = tourStep({ open: true, index }, a, shown.length)
    if (!next.open) setShown(null)
    else setIndex(next.index)
  }, [shown, index])
  const label = `Take the tour: ${steps.length} stops through ${name}`
  const button = (cls: string) => <button type="button" className={cls} onClick={start} title={label} aria-label={label}>
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.5" /><path d="M6.4 5.2 11 8l-4.6 2.8Z" fill="currentColor" /></svg>
    Take the tour
  </button>
  return <>
    <SidebarControls title="Guided tour">
      <div className="page-tour-side">{button('btn')}<span className="page-tour-hint">{steps.length} stops through {name}; ← → to step, Esc to stop</span></div>
    </SidebarControls>
    {inline && <div className="page-tour-launch">{button('btn quiet page-tour-btn')}<span className="page-tour-hint">{steps.length} stops through {name}</span></div>}
    {shown && <TourLayer steps={shown} index={index} act={act} />}
  </>
}

/** the element a step points at: a chart by id (as the ⌘K search finds it), else a selector */
function findTarget(target: string): HTMLElement | null {
  const id = idOf(target)
  if (id) return findChart({ tab: '', id })
  try { return document.querySelector<HTMLElement>(target) } catch { return null }
}

/** the window below the sticky header */
function viewNow(): View {
  const header = document.querySelector<HTMLElement>('.app-header')
  const top = header ? Math.max(0, header.getBoundingClientRect().bottom) : 0
  return { width: document.documentElement.clientWidth, height: window.innerHeight, top }
}
const boxOf = (r: DOMRect): Box => ({ left: r.left, top: r.top, width: r.width, height: r.height })

function TourLayer({ steps, index, act }: { steps: TourStep[]; index: number; act: (a: TourAction) => void }) {
  const step = steps[index]
  const popRef = useRef<HTMLDivElement | null>(null)
  const [geo, setGeo] = useState<{ view: View; hole: Box | null; pop: { left: number; top: number } | null }>(() => ({ view: viewNow(), hole: null, pop: null }))
  const el = useRef<HTMLElement | null>(null)

  // measure the target and place the popover: on each step, scroll, resize, and as the chart or the popover change size
  const measure = useCallback(() => {
    const view = viewNow()
    const target = el.current?.isConnected ? boxOf(el.current.getBoundingClientRect()) : null
    const hole = spotlight(target, view)
    const box = popRef.current
    const pop = box ? placePopover(hole, { width: box.offsetWidth, height: box.offsetHeight }, view) : null
    setGeo((g) => (same(g, view, hole, pop) ? g : { view, hole, pop }))
  }, [])

  useLayoutEffect(() => {
    el.current = findTarget(step.target)
    const target = el.current
    if (target) {
      const view = viewNow()
      const to = scrollTarget(boxOf(target.getBoundingClientRect()), view, window.scrollY, 16, (popRef.current?.offsetHeight ?? 180) + 40)
      const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
      if (to != null) window.scrollTo({ top: to, behavior: calm ? 'auto' : 'smooth' })
    }
    measure()
  }, [step.target, measure])

  useEffect(() => {
    let frame = 0
    const soon = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(measure) }
    window.addEventListener('scroll', soon, { passive: true, capture: true })
    window.addEventListener('resize', soon)
    const ro = new ResizeObserver(soon)
    if (el.current) ro.observe(el.current)
    if (popRef.current) ro.observe(popRef.current)
    return () => { cancelAnimationFrame(frame); window.removeEventListener('scroll', soon, { capture: true }); window.removeEventListener('resize', soon); ro.disconnect() }
  }, [step.target, measure])

  // ← → step through, ahead of the single-chart view's own arrows; a control in the lit chart keeps its keys
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return
      const a = keyAction(e.key)
      if (!a || a === 'close') return
      const t = e.target as Element | null
      if (t?.closest?.('input, textarea, select, [contenteditable], [role="slider"], [role="listbox"], [role="application"]')) return
      e.preventDefault(); e.stopImmediatePropagation()
      act(a)
    }
    window.addEventListener('keydown', key, true)
    return () => window.removeEventListener('keydown', key, true)
  }, [act])

  const last = index === steps.length - 1
  const titleId = `page-tour-title-${index}`
  return <>
    {createPortal(<>
      <div className="page-tour-dim" style={{ clipPath: `path(evenodd, '${holePath(geo.view, geo.hole)}')` }} onMouseDown={() => act('close')} aria-hidden="true" />
      {geo.hole && <div className="page-tour-ring" aria-hidden="true" style={{ left: geo.hole.left, top: geo.hole.top, width: geo.hole.width, height: geo.hole.height }} />}
    </>, document.body)}
    <Dialog onClose={() => act('close')} labelledBy={titleId} className="page-tour-pop" backdropClassName="page-tour-backdrop" initialFocus=".page-tour-next" boxRef={popRef}
      style={geo.pop ? { left: geo.pop.left, top: geo.pop.top } : { left: 0, top: 0, opacity: 0 }}>
      <div className="page-tour-head">
        <span className="page-tour-count">{index + 1} of {steps.length}</span>
        <button type="button" className="btn quiet page-tour-close" onClick={() => act('close')} aria-label="Close the tour" title="Close the tour (Esc)">✕</button>
      </div>
      <h3 id={titleId} className="page-tour-title">{step.title}</h3>
      <p className="page-tour-text">{step.text}</p>
      <div className="page-tour-foot">
        <div className="page-tour-dots" role="group" aria-label="Steps">
          {steps.map((s, i) => <button key={s.target} type="button" className={`page-tour-dot${i === index ? ' on' : ''}`} aria-label={`Step ${i + 1}: ${s.title}`} aria-current={i === index ? 'step' : undefined} onClick={() => act({ go: i })} />)}
        </div>
        <button type="button" className="btn" onClick={() => act('back')} aria-disabled={index === 0}>Back</button>
        <button type="button" className="btn primary page-tour-next" onClick={() => act('next')}>{last ? 'Done' : 'Next'}</button>
      </div>
    </Dialog>
  </>
}

const near = (a: number, b: number) => Math.abs(a - b) < 0.5
function same(g: { view: View; hole: Box | null; pop: { left: number; top: number } | null }, view: View, hole: Box | null, pop: { left: number; top: number } | null) {
  const boxSame = (a: Box | null, b: Box | null) => (a === null || b === null ? a === b : near(a.left, b.left) && near(a.top, b.top) && near(a.width, b.width) && near(a.height, b.height))
  return near(g.view.width, view.width) && near(g.view.height, view.height) && near(g.view.top, view.top) && boxSame(g.hole, hole)
    && (g.pop === null || pop === null ? g.pop === pop : near(g.pop.left, pop.left) && near(g.pop.top, pop.top))
}
