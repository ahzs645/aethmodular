import { PageTabSlot } from '@/lib/pageSidebar'
import { ExperimentPanel, useExperimentGuide } from './ExperimentGuide'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useHeaderHeight, useSidePanelOpen, useSidePanelView, type SidePanelView } from '@/hooks/useSidePanel'
import { useNarrowScreen } from '@/hooks/useMediaQuery'
import { XIcon } from './Icons'

interface DockTab {
  label: string
  hint: string
  note?: ReactNode
  badge?: ReactNode
  summary?: ReactNode
  actions?: ReactNode
}

type DockView = SidePanelView | 'guide'
const order: DockView[] = ['filters', 'plot', 'page', 'guide']

/** One dock for gallery filters and pages with their own exports. Only offer the groups the page supplies.
 * A saved choice can be unavailable here. Fall back locally without overwriting the preference. */
export function SideDock({ tabs: controls, children }: {
  tabs: Partial<Record<SidePanelView, DockTab | false>>
  children: (view: SidePanelView, open: boolean) => ReactNode
}) {
  const [controlsOpen, setOpen] = useSidePanelOpen()
  // The guide is temporary. A visit to it must never replace a saved controls tab.
  const guide = useExperimentGuide()?.guide
  const [guideOpen, setGuideOpen] = useState(false)
  const guideButton = useRef<HTMLButtonElement>(null)
  const tabs: Partial<Record<DockView, DockTab | false>> = {
    ...controls, guide: guide && { label: 'Guide', hint: 'Show the experiment guide' },
  }
  useEffect(() => { setGuideOpen(false) }, [guide?.id])
  const open = controlsOpen || (guideOpen && !!guide)
  const [choice, setView] = useSidePanelView()
  const top = useHeaderHeight()
  const narrow = useNarrowScreen()
  const body = useRef<HTMLDivElement>(null)
  const available = order.filter(key => tabs[key])
  const view = guideOpen && guide && !controlsOpen ? 'guide' : tabs[choice] ? choice : available[0]
  const current = tabs[view]
  const shown = !!current && open
  useEffect(() => {
    document.documentElement.dataset.dock = shown ? 'open' : 'closed'
    return () => { delete document.documentElement.dataset.dock }
  }, [shown])
  useEffect(() => { body.current?.toggleAttribute('inert', !shown) }, [shown, !!current])
  useEffect(() => { body.current?.querySelector('aside')?.scrollTo(0, 0) }, [view])
  const close = () => {
    if (view === 'guide') guideButton.current?.focus({ preventScroll: true })
    setGuideOpen(false)
    if (controlsOpen) setOpen(false)
  }
  useEffect(() => {
    if (view !== 'guide' || !shown) return
    body.current?.querySelector<HTMLButtonElement>('.experiment-panel button')?.focus({ preventScroll: true })
    const escape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      event.preventDefault()
      setGuideOpen(false)
      guideButton.current?.focus({ preventScroll: true })
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [view, shown])
  // Keep the body mounted while closed so page controls retain their state.
  if (!current) return null
  const title = current.label === 'Page' || current.label === 'Plot' || current.label === 'Calibration'
    ? current.label + ' options' : current.label
  const show = (key: DockView) => {
    setGuideOpen(key === 'guide')
    if (key === 'guide') {
      if (controlsOpen) setOpen(false)
    } else {
      setView(key)
      setOpen(true)
    }
  }
  return <>
    {open && <div className="sheet-scrim dock-scrim" onClick={close} aria-hidden />}
    <div data-tv="hide" className={`side-dock ${open ? 'open' : ''}`}>
      <div ref={body} className="side-dock-body" aria-hidden={!open}>
        <aside className="panel subset subset-panel" aria-label={title}>
          <header className="subset-head">
            <strong>{title}</strong>
            {current.summary}
            <span style={{ marginLeft: 'auto', display: 'inline-flex', gap: 4 }}>
              {current.actions}
              <button type="button" className="btn quiet x-btn" onClick={close} aria-label={`Close ${title.toLowerCase()}`} title="Close"><XIcon /></button>
            </span>
          </header>
          {view === 'guide' ? open && <ExperimentPanel close={close} /> : children(view, open)}
          <PageTabSlot hidden={view !== 'page'} />
        </aside>
      </div>
      <div className="side-dock-tab" style={{ top: top + 24 }}>
        <div className="side-dock-tabs" role="tablist" aria-label="Side panel" aria-orientation={narrow ? 'horizontal' : 'vertical'}>
          {available.map(key => {
            const tab = tabs[key]
            if (!tab) return null
            const active = open && key === view
            return <button key={key} ref={key === 'guide' ? guideButton : undefined} type="button" role="tab" className={`subset-tab${active ? ' active' : ''}`}
              aria-selected={key === view} aria-expanded={active} title={active ? 'Hide ' + tab.label : tab.hint}
              onClick={() => active ? close() : show(key)}>
              <span className="subset-tab-label">{tab.label}</span>
              {tab.note && <span className="subset-tab-count">{tab.note}</span>}
              {tab.badge}
            </button>
          })}
        </div>
      </div>
    </div>
  </>
}
