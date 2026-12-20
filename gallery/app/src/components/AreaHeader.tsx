import { useState } from 'react'
import { Dialog } from '@/components/Dialog'
import { SearchIcon, SidebarIcon, XIcon } from '@/components/Icons'
import { PageStep } from '@/components/StepButton'

export const HUB_TAB = 'investigations'

export interface AreaPage {
  key: string
  /** Full name for search results, links and controls outside the group. */
  label: string
  title?: string
  /** Meetings keep the date separate from the topic when listed together. */
  group?: string
  topic?: string
}

export interface InvestigationArea {
  tab: string
  label: string
  about: string
  pages: readonly AreaPage[]
}

export function PageSearch({ value, onChange, label }: { value: string; onChange: (v: string) => void; label: string }) {
  return <label className="area-search">
    <SearchIcon />
    <input type="search" aria-label={label} placeholder={label} value={value} onChange={e => onChange(e.target.value)} />
  </label>
}

export function matchingPages(area: InvestigationArea, query: string) {
  const words = query.toLocaleLowerCase().split(/[\s,]+/).filter(Boolean)
  if (!words.length) return area.pages
  return area.pages.filter(p => {
    const text = [area.label, p.label, p.title].join(' ').toLocaleLowerCase()
    return words.every(word => text.includes(word))
  })
}

/** Both the directory and the page drawer use the registry order, including ties on a meeting date. */
export function AreaPages({ pages, value, onPage }: {
  pages: readonly AreaPage[]; value?: string; onPage: (key: string) => void
}) {
  const groups = new Map<string, AreaPage[]>()
  for (const page of pages) {
    const group = page.group ?? ''
    if (!groups.has(group)) groups.set(group, [])
    groups.get(group)!.push(page)
  }
  return <div className="area-page-list">
    {[...groups].map(([group, items]) => <div key={group} className={group ? 'area-date-group' : undefined}>
      {group && <h3>{group}</h3>}
      <ul className="area-card-pages" aria-label={group || undefined}>
        {items.map(p => <li key={p.key}>
          <button type="button" className="area-card-link" title={p.title} aria-current={p.key === value ? 'page' : undefined}
            onClick={() => onPage(p.key)}>{p.topic ?? p.label}</button>
        </li>)}
      </ul>
    </div>)}
  </div>
}

function PageDrawer({ area, value, onPage, close }: {
  area: InvestigationArea; value: string; onPage: (key: string) => void; close: () => void
}) {
  const [query, setQuery] = useState('')
  const pages = matchingPages(area, query)
  return <Dialog label={'Browse ' + area.label} onClose={close} initialFocus="[aria-current=page]"
    backdropClassName="export-backdrop area-backdrop" className="area-drawer">
    <div className="area-drawer-head">
      <h2>{area.label}</h2>
      <button type="button" className="btn x-btn" onClick={close} aria-label="Close pages"><XIcon /></button>
    </div>
    <PageSearch value={query} onChange={setQuery} label="Find a page" />
    {pages.length ? <AreaPages pages={pages} value={value} onPage={key => { close(); onPage(key) }} />
      : <p role="status">No matching pages. Try a different search.</p>}
  </Dialog>
}

/** The global menu changes areas. This row always identifies the page, even in single-chart mode. */
export function AreaHeader({ area, current, onPage }: {
  area: InvestigationArea; current: AreaPage; onPage: (key: string) => void
}) {
  const [open, setOpen] = useState(false)
  const at = area.pages.indexOf(current)
  const multiple = area.pages.length > 1
  const pick = (page: AreaPage) => onPage(page.key)
  return <nav className="area-nav" aria-label="Investigation pages">
    {multiple && <button type="button" className="btn area-browse" aria-haspopup="dialog" aria-expanded={open}
      aria-label="Browse pages" onClick={() => setOpen(true)}><SidebarIcon /><span>Browse pages</span></button>}
    <div className="area-breadcrumb" aria-live="polite">
      <span className="area-name">{area.label}</span>
      {current.group && <span className="area-date">{current.group}</span>}
      <strong className="area-current" title={current.title}>{current.topic ?? current.label}</strong>
    </div>
    {multiple && <div className="area-steps" role="group" aria-label={area.label + ' page navigation'}>
      <PageStep dir="prev" to={area.pages[at - 1]} onPick={pick} />
      <span>{at + 1} of {area.pages.length}</span>
      <PageStep dir="next" to={area.pages[at + 1]} onPick={pick} />
    </div>}
    {open && <PageDrawer area={area} value={current.key} onPage={onPage} close={() => setOpen(false)} />}
  </nav>
}
