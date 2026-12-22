import { Combobox } from '@/components/Combobox'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useSearchParam } from '@/lib/url'
import { useHeaderHeight } from '@/hooks/useSidePanel'
import { useHeaderNav } from '@/lib/headerNav'

/** a chart of the page, or (`section`) one of its section titles */
interface Entry { id: string; label: string; section?: boolean }
/** a page with this many entries shows its list without being asked */
const LONG_PAGE = 8

/**
 * A sticky table of contents for the long research tabs. It reads the chart
 * titles (`section.panel h2`) out of its own content after render, so a new
 * ChartFrame appears here without being registered anywhere. Wide screens get
 * a side column that marks the section in view; narrow ones a sticky jump menu.
 * A page's section titles (.meeting-section-title) head the charts under them. A long page (LONG_PAGE) shows its
 * list unless the reader hides it, a short one only when asked; the button is in the header beside Views (lib/headerNav).
 */
export function PageToc({ children }: { children: ReactNode }) {
  const mainRef = useRef<HTMLDivElement>(null)
  const jumpRef = useRef<HTMLDivElement>(null)
  // the header owns the shown / hidden state (lib/headerNav); a PageToc outside the app keeps its own
  const header = useHeaderNav()
  const [own, setOwn] = useSearchParam<'shown' | 'hidden'>(header ? 'toc-local' : 'toc', 'hidden', ['shown', 'hidden'])
  const [entries, setEntries] = useState<Entry[]>([])
  const long = entries.length >= LONG_PAGE
  const showNavigation = header ? header.tocChoice === 'shown' || (header.tocChoice === 'auto' && long) : own === 'shown'
  const sectioned = entries.some((e) => e.section)
  const [active, setActive] = useState<string | null>(null)
  // sit just below the sticky app header, whatever height its tab row wraps to
  const top = useHeaderHeight()

  // collect headings; charts load their data asynchronously, so re-scan on DOM changes
  useEffect(() => {
    const root = mainRef.current
    if (!root) return
    const scan = () => {
      const next: Entry[] = []
      let sectioned = false
      root.querySelectorAll<HTMLElement>('section.panel, .meeting-section-title').forEach((sec, i) => {
        const section = sec.matches('.meeting-section-title')
        const h = section ? sec : sec.querySelector('h2')
        const label = h?.firstChild?.textContent?.trim() || h?.textContent?.trim()
        if (!label) return
        if (!sec.id) sec.id = `sec-${i}-${label.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40)}`
        // under a section title a chart's name is one heading level down, for screen readers as well as by eye (styles.css)
        if (section) { sec.toggleAttribute('data-first', !next.length); sectioned = true }
        else if (sectioned) h!.setAttribute('aria-level', '3')
        next.push(section ? { id: sec.id, label, section } : { id: sec.id, label })
      })
      setEntries((prev) => (prev.length === next.length && prev.every((e, i) => e.id === next[i].id && e.label === next[i].label) ? prev : next))
    }
    scan()
    const mo = new MutationObserver(scan)
    mo.observe(root, { childList: true, subtree: true })
    return () => mo.disconnect()
  }, [])

  // tell the header there is a contents list to show or hide
  const present = entries.length > 1
  useEffect(() => {
    if (!header) return
    header.setToc({ present, long })
    return () => header.setToc({ present: false, long: false })
  }, [present, long]) // eslint-disable-line react-hooks/exhaustive-deps

  // the active entry is the last section whose top has passed under the header
  useEffect(() => {
    const onScroll = () => {
      let current: string | null = entries[0]?.id ?? null
      for (const e of entries) {
        const el = document.getElementById(e.id)
        if (el && el.getBoundingClientRect().top - top - jumpH() - 24 <= 0) current = e.id
      }
      setActive(current)
    }
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [entries, top, showNavigation])

  // on narrow screens the sticky jump menu also covers the top of the page
  const jumpH = () => (jumpRef.current && jumpRef.current.offsetParent ? jumpRef.current.offsetHeight : 0)
  const go = (id: string) => {
    const el = document.getElementById(id)
    if (el) window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - top - jumpH() - 12, behavior: 'smooth' })
  }

  return (
    <div className={`toc-layout${entries.length > 1 && showNavigation ? ' has-toc' : ''}${sectioned ? ' has-sections' : ''}`}>
      <div ref={mainRef} style={{ minWidth: 0 }}>
        {entries.length > 1 && (showNavigation || !header) && (
          <div ref={jumpRef} className="toc-controls" style={{ top }}>
            {showNavigation && <span className="toc-select">
              <Combobox label="Jump to" value={active ?? entries[0].id} options={entries.map((e) => ({ key: e.id, label: e.section || !sectioned ? e.label : `· ${e.label}` }))} onChange={go} />
            </span>}
            {!header && <button type="button" className="btn quiet" aria-expanded={showNavigation}
              title={showNavigation ? 'Hide section navigation and give charts the full width' : 'Show section navigation'}
              onClick={() => setOwn(showNavigation ? 'hidden' : 'shown')}>
              {showNavigation ? 'Hide sidebar' : 'Show sidebar'}
            </button>}
          </div>
        )}
        {children}
      </div>
      {entries.length > 1 && showNavigation && (
        <nav className="toc" style={{ top: top + 8 }} aria-label="Sections on this tab">
          <p className="toc-title">On this tab</p>
          <ol>
            {entries.map((e) => (
              <li key={e.id} className={e.section ? 'toc-section' : undefined}>
                {/* a button, not an #anchor: the URL hash already holds the app state */}
                <button type="button" className={`toc-link ${active === e.id ? 'active' : ''}`} onClick={() => go(e.id)}>{e.label}</button>
              </li>
            ))}
          </ol>
        </nav>
      )}
    </div>
  )
}
