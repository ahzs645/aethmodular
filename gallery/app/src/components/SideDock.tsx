import { PageTabSlot } from '@/lib/pageSidebar'
import { useEffect, useRef, type ReactNode } from 'react'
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

const order: SidePanelView[] = ['filters', 'plot', 'page']

/** One dock for gallery filters and pages with their own exports. Only offer the groups the page supplies.
 * A saved choice can be unavailable here. Fall back locally without overwriting the preference. */
export function SideDock({ tabs, children }: {
  tabs: Partial<Record<SidePanelView, DockTab | false>>
  children: (view: SidePanelView, open: boolean) => ReactNode
}) {
  const [open, setOpen] = useSidePanelOpen()
  const [choice, setView] = useSidePanelView()
  const top = useHeaderHeight()
  const narrow = useNarrowScreen()
  const body = useRef<HTMLDivElement>(null)
  const available = order.filter(key => tabs[key])
  const view = tabs[choice] ? choice : available[0]
  const current = tabs[view]
  const shown = !!current && open
  useEffect(() => {
    document.documentElement.dataset.dock = shown ? 'open' : 'closed'
    return () => { delete document.documentElement.dataset.dock }
  }, [shown])
  useEffect(() => { body.current?.toggleAttribute('inert', !shown) }, [shown, !!current])
  useEffect(() => { body.current?.querySelector('aside')?.scrollTo(0, 0) }, [view])
  // Keep the body mounted while closed so page controls retain their state.
  if (!current) return null
  const title = current.label === 'Page' || current.label === 'Plot' || current.label === 'Calibration'
    ? current.label + ' options' : current.label
  const close = () => setOpen(false)
  return <>
    {open && <div className="sheet-scrim dock-scrim" onClick={close} aria-hidden />}
    <div className={`side-dock ${open ? 'open' : ''}`}>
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
          {children(view, open)}
          <PageTabSlot hidden={view !== 'page'} />
        </aside>
      </div>
      <div className="side-dock-tab" style={{ top: top + 24 }}>
        <div className="side-dock-tabs" role="tablist" aria-label="Side panel" aria-orientation={narrow ? 'horizontal' : 'vertical'}>
          {available.map(key => {
            const tab = tabs[key]
            if (!tab) return null
            const active = open && key === view
            return <button key={key} type="button" role="tab" className={`subset-tab${active ? ' active' : ''}`}
              aria-selected={key === view} aria-expanded={active} title={active ? 'Hide ' + tab.label : tab.hint}
              onClick={() => { if (active) close(); else { setView(key); setOpen(true) } }}>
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
