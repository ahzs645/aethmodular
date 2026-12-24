import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import { chemText } from '@/lib/format'
import type { ComboOption } from '@/components/Combobox'
import { useFloatingMenu } from '@/hooks/useFloatingMenu'

/**
 * Combobox's several-at-once twin: the same trigger, and a list of ticks floating on the page
 * (portal, so a dialog or panel never clips it). Arrows move through the list, Space or Enter
 * ticks, Esc closes; lists longer than SEARCH_FROM get Combobox's search box. The trigger names
 * what is ticked ("N chosen" past two).
 */
const SEARCH_FROM = 10
const PAGE = 60
const fold = (s: string) => s.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '')

export function MultiCombobox<T extends string>({ label, value, options, onChange, title, placeholder = 'Choose…',
  summary, searchPlaceholder = 'Search…', searchNote, menuClassName, min = 0 }: {
  label: string
  value: readonly T[]
  options: readonly ComboOption<T>[]
  onChange: (value: T[]) => void
  title?: string
  placeholder?: string
  /** A short trigger when the caller already displays the selections as chips. */
  summary?: string
  searchPlaceholder?: string
  /** Keep the definition of an option metric visible when the reader scrolls. */
  searchNote?: string
  menuClassName?: string
  min?: number
}) {
  const id = useId()
  const root = useRef<HTMLDivElement>(null)
  const menu = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  const searchInput = useRef<HTMLInputElement>(null)
  const autoFocusSearch = useRef(false)
  const [open, setOpen] = useState(false)
  const place = useFloatingMenu(open, trigger, menu)
  const [active, setActive] = useState(0)
  const [query, setQuery] = useState('')
  const searchable = options.length > SEARCH_FROM
  const [limit, setLimit] = useState(PAGE)
  const keyboard = useRef(false)
  // Search the entire library, mounting its rows progressively as the list scrolls.
  const index = useMemo(() => options.map(o =>
    fold([o.label, o.group, o.detail, o.hint, o.title].filter(Boolean).join(' '))), [options])
  const visible = useMemo(() => {
    const words = fold(query).trim().split(/\s+/)
    return index.flatMap((text, i) => words.every(w => text.includes(w)) ? [i] : [])
  }, [index, query])
  const current = visible.includes(active) ? active : visible[0]

  useEffect(() => {
    if (!open) { setQuery(''); setLimit(PAGE); return }
    const dismiss = (e: PointerEvent) => { const t = e.target as Node; if (!root.current?.contains(t) && !menu.current?.contains(t)) setOpen(false) }
    document.addEventListener('pointerdown', dismiss)
    return () => document.removeEventListener('pointerdown', dismiss)
  }, [open])
  // the focus follows the active row (or the search box, while typing)
  useEffect(() => {
    if (!open || !place) return
    if (searchable && document.activeElement === menu.current?.querySelector('input[type=search]')) return
    if (searchable && autoFocusSearch.current) { searchInput.current?.focus({ preventScroll: true }); return }
    menu.current?.querySelector<HTMLElement>(`#${CSS.escape(`${id}-option-${active}`)}`)?.focus({ preventScroll: true })
  }, [open, place, active, id, searchable])

  useEffect(() => {
    if (keyboard.current && open) {
      menu.current?.querySelector(`#${CSS.escape(`${id}-option-${current}`)}`)?.scrollIntoView({ block: 'nearest' })
      keyboard.current = false
    }
  }, [current, id, open])
  const locked = (o: ComboOption<T>) => o.disabled || (value.length <= min && value.includes(o.key))
  const toggle = (o: ComboOption<T>) => {
    if (!locked(o)) onChange(value.includes(o.key) ? value.filter(k => k !== o.key) : [...value, o.key])
  }
  const close = () => { setOpen(false); trigger.current?.focus({ preventScroll: true }) }
  const move = (by: number) => {
    if (!visible.length) return
    const at = visible.indexOf(current)
    const next = (at + by + visible.length) % visible.length
    keyboard.current = true
    setLimit(l => Math.max(l, next + 1))
    setActive(visible[next])
  }
  const onListKey = (e: KeyboardEvent) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); move(e.key === 'ArrowDown' ? 1 : -1) }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close() }
    else if (e.key === 'Tab') setOpen(false)
    else if (e.key === 'Enter' || (e.key === ' ' && (e.target as HTMLElement).getAttribute('role') === 'option')) {
      e.preventDefault()
      if (current !== undefined) toggle(options[current])
    }
  }
  const names = summary ? [] : options.filter((o) => value.includes(o.key)).map((o) => o.label)

  return <div className="combobox-control" data-tv="hide" ref={root} title={title}>
    {label && <span className="combobox-label" id={`${id}-label`}>{label}</span>}
    <div className="combobox">
      <button ref={trigger} type="button" className={`combobox-trigger${open ? ' open' : ''}`} aria-haspopup="listbox" aria-expanded={open} aria-controls={`${id}-list`}
        aria-labelledby={label ? `${id}-label` + (summary ? ` ${id}-summary` : '') : undefined} aria-label={label ? undefined : title}
        onPointerDown={e => { autoFocusSearch.current = e.pointerType === 'mouse' }}
        onClick={e => { if (e.detail === 0) autoFocusSearch.current = true; setActive(options.length > PAGE ? 0 : Math.max(0, options.findIndex((o) => value.includes(o.key)))); setOpen(!open) }}
        onKeyDown={(e) => { autoFocusSearch.current = true; if (!open && (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); setActive(0); setOpen(true) } }}>
        <span className="combobox-value" id={summary ? `${id}-summary` : undefined}>{chemText(summary ?? (names.length === 0 ? placeholder : names.length <= 2 ? names.join(', ') : `${names.length} chosen`))}</span>
        <svg width="12" height="12" viewBox="0 0 16 16" aria-hidden="true"><path d="m4 6 4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
      </button>
      {open && createPortal(<div className={`combobox-menu floating${menuClassName ? ' ' + menuClassName : ''}`} role="listbox" aria-multiselectable="true" id={`${id}-list`} ref={menu}
        style={place ?? { position: 'fixed', visibility: 'hidden' }} onKeyDown={onListKey}
        onScroll={e => {
          const el = e.currentTarget
          if (limit < visible.length && el.scrollTop + el.clientHeight >= el.scrollHeight - 150) setLimit(l => l + PAGE)
        }}
        aria-labelledby={label ? `${id}-label` : undefined} aria-label={label ? undefined : title}>
        {searchable && <div className="combobox-search" role="presentation">
          <input ref={searchInput} type="search" value={query} placeholder={searchPlaceholder} aria-label={`Search ${label || title || 'the options'}`}
            aria-controls={`${id}-list`} aria-activedescendant={current === undefined ? undefined : `${id}-option-${current}`}
            onChange={(e) => { setQuery(e.target.value); setActive(-1); setLimit(PAGE); menu.current?.scrollTo(0, 0) }} />
          {searchNote && <div className="combobox-detail">{searchNote}</div>}
        </div>}
        {searchable && !visible.length && <div className="combobox-empty" role="presentation">No matches</div>}
        {visible.slice(0, limit).map((index, at) => { const o = options[index]; return <div key={o.key} role="presentation">
          {o.group && o.group !== options[visible[at - 1]]?.group && <div className="combobox-group" role="presentation">{o.group}</div>}
          <div role="option" tabIndex={-1} id={`${id}-option-${index}`} aria-selected={value.includes(o.key)} title={o.title}
            aria-disabled={locked(o)} aria-setsize={visible.length} aria-posinset={at + 1}
            style={locked(o) ? { opacity: 0.65, cursor: 'default' } : undefined}
            className={`combobox-option multi${index === current ? ' active' : ''}`}
            onMouseEnter={() => setActive(index)} onMouseDown={(e) => e.preventDefault()} onClick={() => { setActive(index); toggle(o) }}>
            <span className={`multi-tick${value.includes(o.key) ? ' on' : ''}`} aria-hidden="true">{value.includes(o.key) ? '✓' : ''}</span>
            <span className={`combobox-text${o.detail ? ' two-line' : ''}`}>{chemText(o.label)}
              {o.detail && <span className="combobox-detail">{chemText(o.detail)}</span>}</span>
            {o.hint && <span className="combobox-hint">{o.hint}</span>}
          </div>
        </div> })}
      </div>, document.body)}
    </div>
  </div>
}
