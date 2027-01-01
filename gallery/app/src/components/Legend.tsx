import { estimatorText, useEstimator } from '@/lib/regressionPrefs'
import { chemText } from '@/lib/format'
import { useEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react'
import { usePrefs } from '@/lib/prefs'
import { useChartLabel, useFitHeight, useTileLegend } from '@/lib/chartFit'
import { useExportRender } from '@/lib/exportRender'
import { orderBy } from '@/lib/legendOrder'
import { useLegendOrder } from '@/lib/legendOrderPrefs'
import { soloIn } from '@/lib/legendSolo'

/**
 * The event that holds a legend's hovered view (detail: an item's label, or null to let go), dispatched on the chart's
 * panel (a chart or an enlarged facet). The export dialog's Focus sends it so the file is drawn with one series picked out, as a hover
 * shows it; shift-click on an item does the same on the page.
 */
export const LEGEND_FOCUS = 'legend-focus'

/** in a Dashboard tile, a legend longer than this shows its first items and "+N more" */
const TILE_LIMIT = 8

/**
 * A swatch's mark. `hollow`, `dash` and `faded` are the names `Key` used (aliases of ring, dashed and band);
 * `bar` is a wide flat bar and `hollow-diamond` a diamond outlined in the colour on the panel.
 */
export type LegendShape = 'dot' | 'ring' | 'square' | 'band' | 'line' | 'dashed' | 'diamond' | 'hollow-diamond' | 'bar'
  | 'hollow' | 'dash' | 'faded'
const SHAPE_ALIAS: Partial<Record<LegendShape, LegendShape>> = { hollow: 'ring', dash: 'dashed', faded: 'band' }
/** the swatch's class (its shape with the aliases resolved) */
export const legendShape = (shape: LegendShape | undefined): LegendShape => (shape && SHAPE_ALIAS[shape]) ?? shape ?? 'dot'
/** shapes drawn in the text colour (an outline or a border), not a background */
const OUTLINED = new Set<LegendShape>(['ring', 'dashed', 'hollow-diamond'])

export interface LegendItem {
  label: string
  parent?: string
  color: string
  shape?: LegendShape
  /** shown after the label in muted mono, e.g. "n = 190" */
  detail?: string
  /** what the item means, shown on hover (the item's tooltip) */
  hint?: string
}

/**
 * A legend that is also a filter. When `onToggle` is given, clicking an item
 * hides that series (react-graph-gallery's "interactive inline legend"
 * pattern); the chart reads `hidden` and drops those marks. When `onHover` is
 * given, pointing at (or tabbing to) an item reports its label so the chart
 * can dim the other series; `highlighted` echoes it back to dim the other
 * legend items too. Without either it is a plain key (what `Key` draws).
 * With `onSolo`, a double-click shows only that item (lib/legendSolo); it gets the labels the item competes with.
 */
export function Legend({
  items,
  hidden,
  onToggle,
  onSolo,
  onHover,
  highlighted,
  note,
  noteAlways = false,
  children,
  relabelFits = true,
  group = true,
}: {
  items: LegendItem[]
  hidden?: Set<string>
  onToggle?: (label: string) => void
  onSolo?: (label: string, peers: string[]) => void
  onHover?: (label: string | null) => void
  highlighted?: string | null
  note?: string
  /** A measurement/interval definition needed to read the chart, even with Explain off. */
  noteAlways?: boolean
  /** more legend content after the items, e.g. a ColorLegend ramp or a SizeLegend */
  children?: ReactNode
  /** labels say "Deming" for a fit the browser refits: name the active estimator instead. Off for a key
   *  whose labels name fixed estimators side by side. */
  relabelFits?: boolean
  /** "Site · Season" labels grouped one line per site; off keeps every label whole */
  group?: boolean
}) {
  const label = useChartLabel()
  const [root, setRoot] = useState<HTMLDivElement | null>(null)
  // the order set in the export dialog (lib/legendOrder): for the file while the dialog is open, on the page if asked.
  // A sorted copy, so nothing the chart draws from changes
  const panel = root?.closest<HTMLElement>('section.panel, .expanded-panel') ?? null
  const saved = useLegendOrder(panel?.dataset.chartKey)
  const drawing = useExportRender()
  const order = saved && (saved.page || drawing?.panel === panel) ? saved.order : undefined
  const displayItems = orderBy(items.filter(it => label(it.label)), order, (it) => it.label)
  const method = useEstimator()
  const { explain } = usePrefs()
  const live = !!(onToggle || onHover)
  // in a fitted tile a long legend would take the chart's height: the first few, then "+N more"
  const inTile = useFitHeight() !== null
  const tile = useTileLegend()
  const [all, setAll] = useState(false)
  // a held hover (LEGEND_FOCUS, or shift-click): leaving an item goes back to it rather than to none
  const [pinned, setPinned] = useState<string | null>(null)
  const live$ = useRef({ onHover, items, pinned })
  live$.current = { onHover, items, pinned }
  const pin = (l: string | null) => { setPinned(l); live$.current.onHover?.(l) }
  useEffect(() => {
    if (!panel) return
    const on = (e: Event) => {
      const { onHover: hover, items: its } = live$.current
      if (!hover) return
      const l = (e as CustomEvent<string | null>).detail
      const mine = l && its.some((it) => it.label === l) ? l : null
      setPinned(mine); hover(mine)
    }
    panel.addEventListener(LEGEND_FOCUS, on)
    return () => panel.removeEventListener(LEGEND_FOCUS, on)
  }, [panel])
  const leave = onHover ? () => onHover(live$.current.pinned) : undefined
  // a tile's legend setting: off draws nothing; bottom and right draw every item
  const long = inTile && (tile?.mode ?? 'auto') === 'auto' && displayItems.length > TILE_LIMIT + 1
  const shown = long && !all ? displayItems.slice(0, TILE_LIMIT) : displayItems
  if (tile?.mode === 'off' || (!displayItems.length && !(note && (explain || noteAlways)) && children == null)) return null
  const relabel = (text: string) => relabelFits ? estimatorText(text, method) : chemText(text)
  // "Site · Season" labels: grouped one line per site, the site named once; with a single site
  // its name is dropped altogether (the chart says which site). Other labels stay as they are.
  const PREFIX = ' · '
  const parts = shown.map((it) => {
    const text = label(it.label)
    const k = group ? text.indexOf(PREFIX) : -1
    return { it, group: it.parent ?? (k > 0 ? text.slice(0, k) : null), text: k > 0 ? text.slice(k + PREFIX.length) : text }
  })
  const groups = [...new Set(parts.map((p) => p.group).filter((g): g is string => !!g))]
  const grouped = groups.length > 0
  // every other item, those a tile keeps behind "+N more" included; not the item's own group or its members, which a
  // chart may hide through each other
  const groupOf = (it: LegendItem) => { const k = group ? label(it.label).indexOf(PREFIX) : -1; return it.parent ?? (k > 0 ? label(it.label).slice(0, k) : null) }
  const peersOf = (l: string) => {
    const own = displayItems.find((it) => it.label === l)
    const mine = own && groupOf(own)
    return displayItems.filter((it) => it.label === l || (it.label !== mine && groupOf(it) !== l)).map((it) => it.label)
  }
  const item = ({ it, group, text }: (typeof parts)[number]) => {
    const off = !!(hidden?.has(it.label) || (group && hidden?.has(group)))
    const dim = !!highlighted && highlighted !== it.label && !off
    const held = pinned === it.label
    const shape = legendShape(it.shape)
    const cls = ['legend-item', onToggle ? 'clickable' : '', onHover ? 'hoverable' : '', off ? 'off' : '', dim ? 'dim' : '', held ? 'pinned' : ''].filter(Boolean).join(' ')
    // shift-click holds this item's hovered view (again lets go); a plain click toggles it as before
    // a double-click shows this item alone. The first click toggles it, which can empty the chart and move the legend
    // from under the pointer, so the second is caught wherever it lands
    const solo = onToggle && onSolo && peersOf(it.label).length > 1 ? onSolo : undefined
    const click = onToggle || onHover ? (e: MouseEvent) => {
      if (e.shiftKey && onHover) { e.preventDefault(); pin(held ? null : it.label) }
      else {
        onToggle?.(it.label)
        if (solo && e.detail === 1) onSecondClick(() => solo(it.label, peersOf(it.label)))
      }
    } : undefined
    return (
      <span
        key={it.label}
        data-export-series={it.label} data-export-color={it.color} data-legend-text={relabel(text)}
        className={cls}
        onClick={click}
        onKeyDown={onToggle ? (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onToggle(it.label) } } : undefined}
        onMouseEnter={onHover ? () => onHover(it.label) : undefined}
        onMouseLeave={leave}
        onFocus={onHover ? () => onHover(it.label) : undefined}
        onBlur={leave}
        title={[it.hint ?? '', group ? `${group} · ${text}` : '', onToggle ? (off ? 'click to show' : 'click to hide') : '', solo ? 'double-click to show only this' : '',
          onHover ? (held ? 'shift-click to let go' : 'shift-click to hold this view') : ''].filter(Boolean).join(' — ') || undefined}
        role={onToggle ? 'button' : undefined}
        aria-pressed={onToggle ? !off : undefined}
        aria-label={group ? `${group} · ${text}` : undefined}
        tabIndex={live ? 0 : undefined}
      >
        <span
          className={`swatch ${shape}`}
          style={OUTLINED.has(shape) ? { color: it.color } : { background: it.color }}
        />
        {relabel(text)}
        {it.detail && <span style={{ fontFamily: 'var(--mono)', fontSize: 11 }}>{it.detail}</span>}
      </span>
    )
  }
  // a group's name with no item of its own toggles its whole group: hides every shown member,
  // or shows them all again once all are hidden (one onToggle per member, so each chart's own
  // toggle rule still decides what may hide)
  const groupName = (g: string) => {
    const kids = parts.filter((p) => p.group === g)
    if (!onToggle || !kids.length) return g
    const anyOn = kids.some((p) => !hidden?.has(p.it.label))
    const flip = () => kids.filter((p) => !anyOn || !hidden?.has(p.it.label)).forEach((p) => onToggle(p.it.label))
    return (
      <span className={`legend-group-toggle${anyOn ? '' : ' off'}`} role="button" tabIndex={0} aria-pressed={anyOn}
        title={`${g} — click to ${anyOn ? 'hide' : 'show'} all ${kids.length}`}
        onClick={flip} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); flip() } }}>{g}</span>
    )
  }
  return (
    <div ref={setRoot} data-tv="hide" className={`legend${grouped ? ' grouped' : ''}`}>
      {parts.filter((p) => !grouped || (!p.group && !groups.includes(p.it.label))).map(item)}
      {grouped && <div className="legend-groups">{groups.map((g) => <div key={g} className="legend-group">
        <span className="legend-group-name">{parts.some(p => p.it.label === g) ? item(parts.find(p => p.it.label === g)!) : groupName(g)}</span>
        {parts.filter((p) => p.group === g).map(item)}
      </div>)}</div>}
      {long && <button type="button" className="legend-more" onClick={() => setAll(!all)} aria-expanded={all}
        title={all ? 'Show the first few only' : 'Show every item (the chart shrinks to make room, or the tile scrolls)'}>
        {all ? 'fewer' : `+${displayItems.length - TILE_LIMIT} more`}</button>}
      {children}
      {note && (explain || noteAlways) && <span className={noteAlways ? 'legend-definition' : 'legend-note'}>{relabel(note)}</span>}
    </div>
  )
}

/** run `then` for the click that completes a double-click, instead of whatever it would have clicked */
function onSecondClick(then: () => void) {
  const second = (e: globalThis.MouseEvent) => {
    stop()
    if (e.detail !== 2) return
    e.stopPropagation()
    e.preventDefault()
    then()
  }
  const stop = () => { window.removeEventListener('click', second, { capture: true }); clearTimeout(timer) }
  const timer = setTimeout(stop, 600)
  // after this click has finished: React handles it at the root, below the window's own capture listeners
  window.addEventListener('click', second, { capture: true })
}

export interface LegendOptions {
  /**
   * Background keys: legend entries for what sits behind the data (season shading), not series. Hovering
   * one reports it as `backgroundHover` (the chart deepens its own shading) and dims no series; a click
   * hides one only with `hideBackground`.
   */
  background?: Iterable<string>
  /** background keys hide on a click as series do (the chart then drops that shading and its data) */
  hideBackground?: boolean
  /**
   * Entries whose visibility a control owns (an overlay toggle beside the chart): shown off in the legend
   * while `shown` is false, a click calls `toggle`, and a hover on one that is off dims nothing.
   */
  external?: Record<string, { shown: boolean; toggle: () => void }>
}

/**
 * The state behind a reactive legend: which series are hidden and which one
 * the pointer is on. `show(label)` is the filter, `dim(label)` the opacity
 * factor for a series (1, or `low` while another series is hovered), and
 * `props` spreads straight onto `<Legend>`. A hovered series that is hidden
 * dims nothing, so the chart never fades out entirely. Background keys and
 * control-owned entries: `LegendOptions`.
 */
export function useLegend(initialHidden?: Iterable<string>, options: LegendOptions = {}) {
  const [hidden, setHidden] = useState<Set<string>>(() => new Set(initialHidden))
  const [hover, setHover] = useState<string | null>(null)
  const { external = {}, hideBackground = false } = options
  const background = new Set(options.background)
  const offOutside = Object.keys(external).filter((l) => !external[l].shown)
  const legendHidden = offOutside.length ? new Set([...hidden, ...offOutside]) : hidden
  const live = hover !== null && !legendHidden.has(hover) ? hover : null
  const active = live !== null && !background.has(live) ? live : null
  const backgroundHover = live !== null && background.has(live) ? live : null
  const toggle = (label: string) => {
    if (external[label]) external[label].toggle()
    else if (hideBackground || !background.has(label)) setHidden((h) => toggleIn(h, label))
  }
  // background keys are soloed among themselves, and only where a click hides them; overlays keep their own control
  const solo = (label: string, peers: string[]) => {
    if (external[label] || (background.has(label) && !hideBackground)) return
    setHidden((h) => soloIn(h, label, peers.filter((p) => !external[p] && background.has(p) === background.has(label))))
  }
  return {
    hidden,
    setHidden,
    /** the hovered series (never a background key) */
    hover: active,
    /** the hovered background key, e.g. a season whose shading deepens */
    backgroundHover,
    setHover,
    show: (label: string) => !hidden.has(label),
    dim: (label: string, low = 0.15) => (active === null || active === label ? 1 : low),
    toggle,
    solo,
    props: { hidden: legendHidden, highlighted: active ?? backgroundHover, onToggle: toggle, onSolo: solo, onHover: setHover },
  }
}

/** Small helper so charts can keep a hidden-set in one line. */
export function toggleIn(set: Set<string>, label: string): Set<string> {
  const next = new Set(set)
  if (next.has(label)) next.delete(label)
  else next.add(label)
  return next
}
