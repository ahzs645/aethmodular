import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { Dialog } from '@/components/Dialog'
import { ExportColorPicker } from '@/components/ExportColorOptions'
import { useExportSeasons, useExportSites } from '@/lib/exportSites'
import { applyExportColors, DEFAULT_EXPORT_COLORS, readExportColors, type ExportColors } from '@/lib/exportColors'
import { Combobox } from '@/components/Combobox'
import { Segmented } from '@/components/ChartFrame'
import { setExportRender, settled } from '@/lib/exportRender'
import {
  composeFigure, downloadBlob, layoutFigure, rasterScale, renderFigure, slug, MAX_CANVAS_SIDE,
  PUB_FONTS, PUB_SHOW, type ExportBackground, type ExportFormat, type Figure, type LegendPlacement, type PubLayout, type PubShow,
} from '@/lib/export'
import { XIcon } from '@/components/Icons'
import { fmt } from '@/lib/format'
import { ScrubField } from '@/components/ScrubField'
import { LEGEND_FOCUS } from '@/components/Legend'
import { LegendOrderPicker } from '@/components/ExportLegendOrder'
import { useLegendOrder } from '@/lib/legendOrderPrefs'

/**
 * One export control per chart: the button names the format it will save (PNG by
 * default, or whatever this reader used last), and opens a dialog with a live
 * preview of the file, the format, the resolution, where the legend goes and the
 * background, and the size of every option before anything is downloaded.
 */
const FORMATS: { key: ExportFormat; label: string; note: string }[] = [
  { key: 'png', label: 'PNG', note: 'raster · slides, docs' },
  { key: 'jpeg', label: 'JPEG', note: 'raster · smallest, no transparency' },
  { key: 'svg', label: 'SVG', note: 'vector · Illustrator, Inkscape' },
  { key: 'pdf', label: 'PDF', note: 'vector · print, posters, LaTeX' },
]
const SCALES: { key: string; scale: number; label: string }[] = [
  { key: '1', scale: 1, label: '1× · 96 dpi' },
  { key: '2', scale: 2, label: '2× · 192 dpi' },
  { key: '3', scale: 3, label: '3× · 288 dpi' },
  { key: '300', scale: 300 / 96, label: '300 dpi · print' },
  { key: '4', scale: 4, label: '4× · 384 dpi' },
  { key: '600', scale: 600 / 96, label: '600 dpi · poster' },
]
/** where the legend goes; 'separate': the figure without it, and the legend saved as a second file of its own */
type LegendChoice = LegendPlacement | 'separate'
const LEGENDS: LegendChoice[] = ['shown', 'inside', 'right', 'left', 'bottom', 'top', 'separate', 'none']
const LEGEND_LABEL: Record<LegendChoice, string> = { shown: 'As on screen', inside: 'Inside', right: 'Right', left: 'Left', bottom: 'Bottom', top: 'Top', separate: 'Separate file', none: 'None' }
/**
 * Dots: charts draw dense dots faint so piles show and single filters can still be hovered; a file cannot be hovered,
 * and faint dots wash out on a projector or in print. Darker doubles each dot's fill opacity; Solid makes it 1.
 * Only <circle> marks change (not shaded bands, density cells or legend swatches' shapes other than dots).
 */
type Dots = 'screen' | 'darker' | 'solid'
const DOTS_LABEL: Record<Dots, string> = { screen: 'As on screen', darker: 'Darker', solid: 'Solid' }
function darkenDots(root: SVGSVGElement, dots: Dots) {
  if (dots === 'screen') return
  for (const el of root.querySelectorAll<SVGElement>('circle')) {
    for (const attr of ['fill-opacity', 'opacity']) {
      const v = el.getAttribute(attr)
      if (v == null || !(Number(v) > 0 && Number(v) < 1)) continue
      el.setAttribute(attr, String(dots === 'solid' ? 1 : Math.min(1, Number(v) * 2)))
    }
    const so = el.style.fillOpacity
    if (so && Number(so) > 0 && Number(so) < 1) el.style.fillOpacity = String(dots === 'solid' ? 1 : Math.min(1, Number(so) * 2))
  }
}
/** a separate legend file: one item per row, or rows wrapping at the chart's width */
type LegendFlow = 'column' | 'row'

/**
 * Publication style. Widths are Elsevier's artwork columns (90 / 140 / 190 mm; ACS and IEEE are within a
 * few mm), and text should print at 7 pt or more (6 pt for sub- and superscripts). For a column the chart
 * is redrawn at the width where its usual text (the tick labels) comes out at the chosen size (8 pt by default), so the axes re-flow
 * for the narrower figure instead of the whole picture being shrunk; the file is then exactly that wide.
 * Resolution for a raster at that size: 300 dpi halftone, 500–600 dpi combination art, 1000 dpi line art.
 */
type Style = 'screen' | 'slide' | 'publication'
const STYLE_LABEL: Record<Style, string> = { screen: 'Screen', slide: 'Slide', publication: 'Publication' }
/**
 * Slide: the chart redrawn the same way as for a column, but at a slide's width with text at a size read across a
 * room, so a wide page chart does not shrink to unreadable text on a 16:9 slide. Widths are the picture area of a
 * 13.33 × 7.5 in slide inside 0.45 in margins (full), and two-thirds and half of it for a chart beside text.
 * The look stays as on screen (legend, statistics, gridlines); only the width and text size change.
 * The file always fits the box: a chart too tall for it is first redrawn wider (a chart of fixed height then fills the
 * slide's width), and what is still too tall is made narrower, so its text comes out under the chosen size.
 */
const SLIDE_WIDTHS: { key: string; mm: number; label: string; note: string }[] = [
  { key: 'full', mm: 315, label: 'Full slide · 12.4 in', note: '315 mm' },
  { key: 'twothirds', mm: 210, label: 'Two-thirds · 8.3 in', note: '210 mm' },
  { key: 'half', mm: 155, label: 'Half slide · 6.1 in', note: '155 mm' },
]
const SLIDE_PTS = ['12', '14', '16', '18']
/** the picture area's height on a 16:9 slide under a one-line title: 6.2 in */
const SLIDE_H_MM = 157
const COLUMNS: { key: string; label: string; note: string }[] = [
  { key: 'screen', label: 'As on screen', note: 'the chart\'s own width' },
  { key: '90', label: 'Single column · 90 mm', note: '3.5 in' },
  { key: '140', label: '1.5 column · 140 mm', note: '5.5 in' },
  { key: '190', label: 'Double column · 190 mm', note: '7.5 in' },
]
const DPIS: { key: string; label: string }[] = [
  { key: '300', label: '300 dpi · halftone' },
  { key: '600', label: '600 dpi · combination' },
  { key: '1000', label: '1000 dpi · line art' },
]
const TEXT_PTS = ['7', '8', '9', '10']
const MIN_PT = 7
/** what a publication figure can show or leave out, in the order the dialog lists them */
const SHOW_ITEMS: { key: keyof PubShow; label: string; title: string }[] = [
  { key: 'n', label: 'n', title: 'The number of pairs in the fit' },
  { key: 'r2', label: 'R²', title: 'The coefficient of determination' },
  { key: 'equation', label: 'Equation', title: 'y = slope · x + intercept, for each fit' },
  { key: 'method', label: 'Fit name', title: 'The method before the equation (Deming, OLS, York)' },
  { key: 'slopeCI', label: 'Slope CI', title: "The slope's 95 % interval (when the gallery's fit uncertainty is on, under Plot options)" },
  { key: 'interceptCI', label: 'Intercept CI', title: "The intercept's 95 % interval (when the gallery's fit uncertainty is on)" },
  { key: 'ciNote', label: 'CI method', title: 'How the intervals were resampled; usually said in the caption instead' },
  { key: 'counts', label: 'Counts', title: 'The n=… after each legend entry and facet title' },
  { key: 'fitLine', label: 'Fit line', title: 'The fitted line(s)' },
  { key: 'band', label: 'CI band', title: "The fit's shaded 95 % band" },
  { key: 'identity', label: '1:1 line', title: 'The dashed 1:1 line on a crossplot' },
]
const STATS = ['inside', 'above', 'off'] as const
const STATS_LABEL = { inside: 'Inside', above: 'Above', off: 'Off' }

interface Settings {
  format: ExportFormat; scale: string; legend: LegendChoice; legendFlow: LegendFlow; dots: Dots; background: ExportBackground; colors: ExportColors
  style: Style; column: string; dpi: string; stats: PubLayout['stats']; grid: boolean; label: string
  font: string; textPt: string; show: PubShow
  slideWidth: string; slidePt: string
  /** a moved legend's size, in % (100: as on the page, or the figure's text size in a publication figure) */
  legendSize: number
}
const DEFAULTS: Settings = { format: 'png', scale: '2', legend: 'shown', legendFlow: 'column', dots: 'screen', background: 'white', colors: DEFAULT_EXPORT_COLORS,
  style: 'screen', column: '90', dpi: '600', stats: 'inside', grid: false, label: '', font: 'arial', textPt: '8', show: PUB_SHOW, legendSize: 100,
  slideWidth: 'full', slidePt: '14' }
const KEY = 'gallery.export'
// the reader's last choices: a per-browser convenience, so the button says what it will save
function loadSettings(): Settings {
  try {
    const s = { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') } as Settings
    return {
      format: FORMATS.some((f) => f.key === s.format) ? s.format : DEFAULTS.format,
      scale: SCALES.some((x) => x.key === s.scale) ? s.scale : DEFAULTS.scale,
      legend: LEGENDS.includes(s.legend) ? s.legend : DEFAULTS.legend,
      legendFlow: s.legendFlow === 'row' ? 'row' : 'column',
      dots: s.dots === 'darker' || s.dots === 'solid' ? s.dots : 'screen',
      background: s.background === 'transparent' ? 'transparent' : 'white',
      colors: readExportColors(s.colors),
      style: s.style === 'publication' || s.style === 'slide' ? s.style : 'screen',
      column: COLUMNS.some((c) => c.key === s.column) ? s.column : DEFAULTS.column,
      dpi: DPIS.some((d) => d.key === s.dpi) ? s.dpi : DEFAULTS.dpi,
      stats: STATS.includes(s.stats) ? s.stats : DEFAULTS.stats,
      grid: typeof s.grid === 'boolean' ? s.grid : DEFAULTS.grid,
      label: typeof s.label === 'string' ? s.label.slice(0, 12) : '',
      font: PUB_FONTS.some((f) => f.key === s.font) ? s.font : DEFAULTS.font,
      textPt: TEXT_PTS.includes(s.textPt) ? s.textPt : DEFAULTS.textPt,
      show: Object.fromEntries(Object.entries(PUB_SHOW).map(([k, v]) => [k, typeof s.show?.[k as keyof PubShow] === 'boolean' ? s.show[k as keyof PubShow] : v])) as unknown as PubShow,
      legendSize: Number.isFinite(s.legendSize) ? Math.min(160, Math.max(60, s.legendSize)) : 100,
      slideWidth: SLIDE_WIDTHS.some((w) => w.key === s.slideWidth) ? s.slideWidth : DEFAULTS.slideWidth,
      slidePt: SLIDE_PTS.includes(s.slidePt) ? s.slidePt : DEFAULTS.slidePt,
    }
  } catch { return DEFAULTS }
}
function saveSettings(s: Settings) {
  try { localStorage.setItem(KEY, JSON.stringify(s)) } catch { /* private window: nothing kept */ }
}

export const fileSize = (n: number) => (n < 1024 ? `${n} B` : n < 1024 * 1024 ? `${fmt(n / 1024, n < 10240 ? 1 : 0)} KB` : `${fmt(n / 1024 / 1024, 1)} MB`)

/** `ask`: a count another control bumps to open the dialog (the phone's ⋯ menu, components/ChartFrame FrameMoreMenu) */
export function ExportButton({ panelRef, title, ask = 0 }: { panelRef: RefObject<HTMLElement>; title: string; ask?: number }) {
  const [open, setOpen] = useState(false)
  const [format, setFormat] = useState<ExportFormat>(() => loadSettings().format)
  // while the dialog is open the chart is drawn for the file (lib/exportRender): the dialog sets how, and
  // closing it gives the page its chart back, as does the chart leaving the page with its export open
  const held = useRef(false)
  const close = (saved?: ExportFormat) => {
    setOpen(false)
    if (held.current) { held.current = false; setExportRender(null) }
    if (saved) setFormat(saved)
  }
  useEffect(() => () => { if (held.current) setExportRender(null) }, [])
  const start = () => { held.current = true; setOpen(true) }
  useEffect(() => { if (ask > 0) start() }, [ask]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <button type="button" className="btn quiet export-btn" aria-haspopup="dialog" aria-expanded={open}
        title="Export the whole figure (every facet and the legend): choose the format, resolution and legend, with a preview and file sizes"
        onClick={start}>
        {format.toUpperCase()}
        <svg width="9" height="9" viewBox="0 0 10 10" aria-hidden="true"><path d="M2 3.5 5 6.5 8 3.5" fill="none" stroke="currentColor" strokeWidth="1.5" /></svg>
      </button>
      {open && panelRef.current && <ExportDialog panel={panelRef.current} title={title} onClose={close} />}
    </>
  )
}

type Rendered = { blob: Blob | null; error: string | null }

function ExportDialog({ panel, title, onClose }: { panel: HTMLElement; title: string; onClose: (saved?: ExportFormat) => void }) {
  const sites = useExportSites()
  const seasons = useExportSeasons()
  const [s, setS] = useState<Settings>(loadSettings)
  const set = (patch: Partial<Settings>) => setS((cur) => { const next = { ...cur, ...patch }; saveSettings(next); return next })
  const pub = s.style === 'publication'
  const slide = s.style === 'slide'
  // the width the chart is redrawn for: a journal column, or a slide box's width
  const drawMm = pub && s.column !== 'screen' ? Number(s.column) : slide ? SLIDE_WIDTHS.find((w) => w.key === s.slideWidth)!.mm : undefined
  // a slide figure too tall for the box is redrawn this much wider, once (1: not yet)
  const [widen, setWiden] = useState(1)
  useEffect(() => { setWiden(1) }, [s.style, s.slideWidth, s.slidePt])
  // the size the chart's usual text (tick labels) prints at, for the redraw width
  const targetPt = Number(slide ? s.slidePt : s.textPt)

  // The chart is drawn for the file while the dialog is open (lib/exportRender): as on the page, or for a
  // publication at a column's width with its fit statistics handed over to go inside the plot. Copied once
  // per drawing (and the palette with it): hovering or re-rendering the chart afterwards changes nothing.
  // The first copy is always as on screen, which gives the chart's text size for the column widths.
  const [fig, setFig] = useState<Figure | null | undefined>(undefined)
  const base = useRef<number | null>(null)
  // the chart's width on the page: a slide redraw is never widened past it (the panel would cut the chart off)
  const pageWidth = useRef<number | null>(null)
  // a legend series held as hovered (components/Legend LEGEND_FOCUS): the file is drawn with it picked out, and the
  // page keeps it held after the dialog closes (shift-click the legend item to let go). Starts from the page's own hold
  const [focus, setFocus] = useState(() => panel.querySelector<HTMLElement>('.legend-item.pinned')?.dataset.exportSeries ?? '')
  const chooseFocus = (v: string) => { setFocus(v); panel.dispatchEvent(new CustomEvent(LEGEND_FOCUS, { detail: v || null })) }
  const drawing = `${pub ? `${s.column}|${s.stats}|${s.textPt}` : slide ? `slide|${s.slideWidth}|${s.slidePt}|${widen}` : 'screen'}|${focus}`
  // the legend's order (components/ExportLegendOrder) moves its items and nothing else, so a new order only waits for them
  const chartKey = panel.dataset.chartKey
  const legendOrder = useLegendOrder(chartKey)?.order.join('\n')
  const drawn = useRef(drawing)
  useEffect(() => {
    let live = true
    const reorder = base.current !== null && drawn.current === drawing
    drawn.current = drawing
    ;(async () => {
      if (base.current === null) {
        setExportRender({ panel, width: null, statsInside: false })
        await settled(panel)
        if (!live) return
        const first = composeFigure(panel, sites, seasons)
        base.current = first?.text.median ?? 11
        pageWidth.current = panel.querySelector('.frame-chart')?.getBoundingClientRect().width ?? null
        if (!pub && !slide) { setFig(first); return }
      }
      // the column's width in pt, at the chosen size for the chart's usual text; the dialog's pad of 8 px a side comes off
      const fit = drawMm ? (drawMm / 25.4 * 72) * base.current / targetPt - 16 : null
      const width = fit && slide && widen > 1 ? Math.max(fit, Math.min(fit * widen, pageWidth.current ?? Infinity)) : fit
      if (reorder) await settled(panel, width, 50, 0)
      else {
        setExportRender({ panel, width, statsInside: pub && s.stats !== 'above' })
        await settled(panel, width)
      }
      if (live) setFig(composeFigure(panel, sites, seasons))
    })()
    return () => { live = false }
  }, [drawing, legendOrder]) // eslint-disable-line react-hooks/exhaustive-deps

  const hasLegend = !!fig && fig.legends.length > 0
  // dots drawn see-through on the page (the Dots choice changes nothing otherwise)
  const hasDots = useMemo(() => !!fig && fig.chart.some((p) => p.els.some((el) => [el, ...el.querySelectorAll('circle')].some((c) => c.tagName === 'circle'
    && ['fill-opacity', 'opacity'].some((a) => { const v = Number(c.getAttribute(a) ?? 1); return v > 0 && v < 1 })))), [fig])
  // the legend items a hover picks out (charts whose legend reports its hover), hidden ones aside
  const focusable = useMemo(() => [...new Set([...panel.querySelectorAll<HTMLElement>('.legend .legend-item.hoverable[data-export-series]')]
    .filter((el) => !el.classList.contains('off')).map((el) => el.dataset.exportSeries!))], [panel, fig])
  // inside needs a single plot to sit in; the screen style keeps the legend where the page has it
  const legends = LEGENDS.filter((l) => l !== 'inside' || (pub && fig?.plots.length === 1))
  const legend = !hasLegend ? 'none' : legends.includes(s.legend) ? s.legend : pub && legends.includes('inside') ? 'inside' : 'shown'
  const svg = useMemo(() => {
    if (!fig) return null
    const font = PUB_FONTS.find((f) => f.key === s.font)!.css
    const clone = layoutFigure(fig, legend === 'separate' ? 'none' : legend, s.colors.consolidateSeasons, pub ? { stats: s.stats, grid: s.grid, label: s.label, font, show: s.show } : undefined, s.legendSize / 100)
    applyExportColors(clone, fig.palette, s.colors)
    // a held legend item fades the others on purpose: dots are left as drawn then
    if (!focus) darkenDots(clone, s.dots)
    return clone
  }, [fig, legend, s.colors, pub, s.stats, s.grid, s.label, s.font, s.show, s.legendSize, s.dots, focus])
  // the legend as its own file, laid out as it would sit beside or under the chart
  const legendSvg = useMemo(() => {
    if (!fig || legend !== 'separate') return null
    const font = PUB_FONTS.find((f) => f.key === s.font)!.css
    const clone = layoutFigure(fig, s.legendFlow === 'row' ? 'bottom' : 'right', s.colors.consolidateSeasons, pub ? { stats: s.stats, grid: s.grid, label: '', font, show: s.show } : undefined, s.legendSize / 100, true)
    applyExportColors(clone, fig.palette, s.colors)
    return clone
  }, [fig, legend, s.legendFlow, s.colors, pub, s.stats, s.grid, s.font, s.show, s.legendSize])
  const width = Number(svg?.getAttribute('width') ?? 0), height = Number(svg?.getAttribute('height') ?? 0)
  // the file's width on paper: the column, or for a slide the box's width unless the figure is too tall for it
  const tall = slide && drawMm && width && height ? (height / width) / (SLIDE_H_MM / drawMm) : 0
  const widthMm = tall > 1.005 ? Math.round(drawMm! / tall * 10) / 10 : drawMm
  useEffect(() => { if (slide && widen === 1 && tall > 1.02) setWiden(Math.min(3, tall)) }, [slide, widen, tall])
  const dpi = Number(s.dpi)
  const scale = rasterScale(width || 1, { scale: SCALES.find((x) => x.key === s.scale)!.scale, widthMm, dpi })
  const raster = s.format === 'png' || s.format === 'jpeg'
  // what the text prints at: the figure's px over its physical width (96 px to the inch otherwise)
  const ptPerPx = widthMm && width ? (widthMm / 25.4 * 72) / width : 0.75
  const textPt = fig ? { median: fig.text.median * ptPerPx, min: fig.text.min * ptPerPx } : null

  // every format at the current settings, so the sizes sit next to the choices and switching is instant
  const request = useMemo(() => ({ svg, scale, background: s.background, widthMm, dpi: widthMm ? dpi : undefined }), [svg, scale, s.background, widthMm, dpi])
  const [rendered, setRendered] = useState<{ request: typeof request; out: Partial<Record<ExportFormat, Rendered>> } | null>(null)
  // Never download an old color/size variant while its replacement is still rendering.
  const out = rendered?.request === request ? rendered.out : {}
  useEffect(() => {
    if (!svg) return
    let live = true
    const timer = setTimeout(async () => {
      // the chosen format first (SVG before PDF, as the PDF's preview), then the others for their sizes
      const first: ExportFormat[] = s.format === 'pdf' ? ['svg', 'pdf'] : [s.format]
      const order = [...first, ...(['png', 'jpeg', 'svg', 'pdf'] as ExportFormat[]).filter((f) => !first.includes(f))]
      for (const format of order) {
        let r: Rendered
        try { r = { blob: await renderFigure(svg, { format, scale, background: s.background, widthMm: request.widthMm, dpi: request.dpi }), error: null } } catch (e) { r = { blob: null, error: e instanceof Error ? e.message : String(e) } }
        if (!live) return
        setRendered(cur => ({ request, out: { ...(cur?.request === request ? cur.out : {}), [format]: r } }))
      }
    }, 120)
    return () => { live = false; clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request])

  // the preview is the file itself for PNG / JPEG / SVG; a PDF previews as its SVG
  const current = out[s.format]
  const previewBlob = s.format === 'pdf' ? out.svg?.blob : current?.blob
  const [preview, setPreview] = useState<{ blob: Blob; url: string } | null>(null)
  const previewUrl = preview && preview.blob === previewBlob ? preview.url : null
  useEffect(() => {
    if (!previewBlob) return
    const url = URL.createObjectURL(previewBlob)
    setPreview({ blob: previewBlob, url })
    return () => URL.revokeObjectURL(url)
  }, [previewBlob])

  const rasterSize = out[s.format]?.blob?.size
  // other resolutions scale roughly with the pixel count; marked ≈ because compression is not linear
  const scaleHint = (k: number) => {
    const px = `${Math.round(width * k).toLocaleString()} × ${Math.round(height * k).toLocaleString()} px`
    if (Math.max(width, height) * k > MAX_CANVAS_SIDE) return `${px} · too large`
    if (!raster || !rasterSize) return px
    return `${px} · ${k === scale ? '' : '≈ '}${fileSize(Math.round(rasterSize * (k / scale) ** 2))}`
  }
  const inches = (px: number) => fmt(raster ? (px * scale) / 300 : px / 96, 1)
  // the separate legend: the same format, at the figure's own scale (pixels per px, or mm per px on paper), so the
  // two files print at matching text sizes side by side
  const [legendOut, setLegendOut] = useState<{ svg: SVGSVGElement; blob: Blob | null; url: string | null; error: string | null } | null>(null)
  const legendFile = legendOut && legendOut.svg === legendSvg ? legendOut : null
  useEffect(() => {
    if (!legendSvg || !width) { setLegendOut(null); return }
    let live = true, url: string | null = null
    const lw = Number(legendSvg.getAttribute('width'))
    const timer = setTimeout(async () => {
      try {
        const blob = await renderFigure(legendSvg, { format: s.format, scale, background: s.background, widthMm: widthMm ? Math.round(widthMm * lw / width * 10) / 10 : undefined })
        if (!live) return
        url = URL.createObjectURL(s.format === 'pdf' ? await renderFigure(legendSvg, { format: 'svg', scale, background: s.background }) : blob)
        setLegendOut({ svg: legendSvg, blob, url, error: null })
      } catch (e) { if (live) setLegendOut({ svg: legendSvg, blob: null, url: null, error: e instanceof Error ? e.message : String(e) }) }
    }, 150)
    return () => { live = false; clearTimeout(timer); if (url) URL.revokeObjectURL(url) }
  }, [legendSvg, s.format, scale, s.background, widthMm, width])
  const ext = s.format === 'jpeg' ? 'jpg' : s.format
  const save = () => {
    if (!current?.blob) return
    downloadBlob(current.blob, `${slug(title)}.${ext}`)
    if (legendFile?.blob) downloadBlob(legendFile.blob, `${slug(title)}-legend.${ext}`)
    onClose(s.format)
  }

  // Escape closes the Colors popover first (components/Dialog NESTED_POPOVERS), then the dialog
  return (
    <Dialog onClose={() => onClose()} className="export-dialog" label={`Export ${title}`} initialFocus=".export-download">
        <header>
          <div>
            <strong>Export</strong>
            <span className="export-title">{title}</span>
          </div>
          <button type="button" className="btn quiet x-btn" onClick={() => onClose()} aria-label="Close" title="Close (Esc)"><XIcon /></button>
        </header>
        {fig === undefined ? <p className="frame-empty">Drawing the figure…</p> : !fig ? <p className="frame-empty">This panel has no figure to export.</p> : (
          <div className="export-body">
            <div className={`export-preview ${s.background === 'transparent' && s.format !== 'jpeg' ? 'checker' : ''}`}>
              {previewUrl ? <img src={previewUrl} alt={`Preview of the ${s.format.toUpperCase()} export`} /> : <span className="export-wait">Rendering…</span>}
              {legend === 'separate' && (legendFile?.url
                ? <img className="export-legend-preview" src={legendFile.url} alt="Preview of the legend file" />
                : <span className="export-wait">{legendFile?.error ? `Could not make the legend file: ${legendFile.error}` : 'Rendering the legend…'}</span>)}
            </div>
            <div className="export-options">
              <div className="export-settings">
                <div className="export-row">
                  <Segmented label="Style" value={s.style} options={['screen', 'slide', 'publication'] as Style[]} optionLabel={(o) => STYLE_LABEL[o]}
                    onChange={(v) => set({ style: v, ...(v === 'publication' && s.legend === 'shown' ? { legend: 'inside' as LegendPlacement } : {}) })}
                    title="Screen: the chart as it is on the page. Slide: redrawn at a slide's width with text at 12 to 18 pt, otherwise as on screen. Publication: a journal figure: a column's width with text near 8 pt, the legend and fit statistics inside the plot, Arial / Helvetica, gridlines optional, a panel letter" />
                </div>
                {slide && <>
                  <div className="export-row">
                    <Combobox label="Width" value={s.slideWidth} onChange={(v) => set({ slideWidth: v })}
                      title="How much of a 16:9 slide the chart fills. The chart is redrawn at that width so its text prints at the chosen size; a tall chart may then be scaled to the slide's height"
                      options={SLIDE_WIDTHS.map((w) => ({ key: w.key, label: w.label, hint: w.note }))} />
                  </div>
                  <div className="export-row">
                    <Segmented label="Text" value={s.slidePt} options={SLIDE_PTS} optionLabel={(o) => `${o} pt`}
                      onChange={(v) => set({ slidePt: v })} title="The size the tick labels print at on the slide; the rest of the text keeps its proportion. 14 pt reads across a meeting room" />
                  </div>
                </>}
                {pub && <>
                  <div className="export-row">
                    <Combobox label="Width" value={s.column} onChange={(v) => set({ column: v })}
                      title="A journal column (Elsevier's artwork widths; ACS and IEEE are within a few mm). The chart is redrawn so its text prints near 8 pt at that width"
                      options={COLUMNS.map((c) => ({ key: c.key, label: c.label, hint: c.note }))} />
                  </div>
                  <div className="export-row">
                    <Segmented label="Text" value={s.textPt} options={TEXT_PTS} optionLabel={(o) => `${o} pt`}
                      onChange={(v) => set({ textPt: v })} title="The size the tick labels print at; the rest of the text keeps its proportion. Journals ask for 7 pt or more" />
                  </div>
                  <div className="export-row">
                    <Combobox label="Font" value={s.font} onChange={(v) => set({ font: v })}
                      title="Every text in the figure. SVG and PNG use the font installed on this computer; the PDF embeds Inter whichever is chosen"
                      options={PUB_FONTS.map((f) => ({ key: f.key, label: f.label }))} />
                  </div>
                  <div className="export-row">
                    <Segmented label="Fit stats" value={s.stats} options={[...STATS]} optionLabel={(o) => STATS_LABEL[o]}
                      onChange={(v) => set({ stats: v })} title="Inside: n, R², each fit's equation and 95 % intervals in the plot's emptiest corner (the resampling note belongs in the caption). Above: as on screen. Off: left out" />
                  </div>
                  <div className="export-row">
                    <Segmented label="Gridlines" value={s.grid ? 'on' : 'off'} options={['on', 'off']} optionLabel={(o) => (o === 'on' ? 'On' : 'Off')}
                      onChange={(v) => set({ grid: v === 'on' })} title="Most journals print without gridlines; keep them for reading values off the plot" />
                  </div>
                  <fieldset className="export-show">
                    <legend>Show</legend>
                    {SHOW_ITEMS.map((it) => (
                      <label key={it.key} className={`export-check${s.show[it.key] ? ' on' : ''}`} title={it.title}>
                        <input type="checkbox" checked={s.show[it.key]} onChange={(e) => set({ show: { ...s.show, [it.key]: e.target.checked } })} />
                        {it.label}
                      </label>
                    ))}
                  </fieldset>
                  <div className="export-row">
                    <label className="export-label-field" title="A panel letter above the plot's top left, for a multi-panel figure">
                      <span className="combobox-label">Panel label</span>
                      <input type="text" value={s.label} maxLength={12} placeholder="(a)" onChange={(e) => set({ label: e.target.value })} />
                    </label>
                  </div>
                </>}
                <fieldset className="export-formats">
                  <legend>Format</legend>
                  {FORMATS.map((f) => {
                    const r = out[f.key]
                    return (
                      <label key={f.key} className={s.format === f.key ? 'on' : ''}>
                        <input type="radio" name="export-format" checked={s.format === f.key} onChange={() => set({ format: f.key })} />
                        <span className="export-format-name">{f.label}</span>
                        <span className="export-format-note">{f.note}</span>
                        <span className="export-format-size">{r ? (r.blob ? fileSize(r.blob.size) : '–') : '…'}</span>
                      </label>
                    )
                  })}
                </fieldset>
                <div className="export-row">
                  {widthMm
                    ? <Combobox label="Resolution" value={s.dpi} onChange={(v) => set({ dpi: v })}
                      title={raster ? 'Dots per inch at the column width: 300 for photos and heat maps, 600 for plots with text, 1000 for line art' : 'Vector formats have no resolution; this only applies to PNG and JPEG'}
                      options={DPIS.map((d) => ({ key: d.key, label: d.label, hint: scaleHint(rasterScale(width || 1, { scale: 1, widthMm, dpi: Number(d.key) })) }))} />
                    : <Combobox label="Resolution" value={s.scale} onChange={(v) => set({ scale: v })}
                      title={raster ? 'Pixel density of the image; 300 dpi is the usual print requirement' : 'Vector formats have no resolution; this only applies to PNG and JPEG'}
                      options={SCALES.map((x) => ({ key: x.key, label: x.label, hint: scaleHint(x.scale) }))} />}
                </div>
                <div className="export-row">
                  <Combobox label="Legend" value={legend} onChange={(v) => set({ legend: v as LegendChoice })}
                    options={(hasLegend ? legends : ['none'] as LegendChoice[]).map((o) => ({ key: o, label: LEGEND_LABEL[o], hint: o === 'separate' ? 'a second file' : undefined }))}
                    title={hasLegend ? 'Where the legend sits in the file; the chart on the page is not changed. Separate file: the figure without its legend, and the legend saved beside it as a second file (…-legend)' : 'This chart has no legend'} />
                </div>
                {hasDots && <div className="export-row">
                  <Segmented label="Dots" value={focus ? 'screen' : s.dots} options={['screen', 'darker', 'solid'] as Dots[]} optionLabel={(o) => DOTS_LABEL[o]}
                    onChange={(v) => set({ dots: v })}
                    title={focus ? 'A legend item is held (Focus), which fades the other series on purpose; the dots stay as drawn' : 'The page draws dense dots faint so piles show and single filters can be hovered. A file cannot be hovered: Darker doubles each dot\'s opacity, Solid makes every dot opaque'} />
                </div>}
                {legend === 'separate' && <div className="export-row">
                  <Segmented label="Legend file" value={s.legendFlow} options={['column', 'row'] as LegendFlow[]} optionLabel={(o) => (o === 'column' ? 'Column' : 'Row')}
                    onChange={(v) => set({ legendFlow: v })} title="Column: one item per row, for beside a chart. Row: items side by side, wrapping at the chart's width, for under it" />
                </div>}
                {hasLegend && <div className="export-row">
                  <div className="export-range" title={legend === 'shown' ? 'Move the legend (Inside, Right, Bottom, Top) to size it; as on screen the chart is laid out around it' : pub ? "The legend's size; 100 % is the figure's own text size" : "The legend's size; 100 % is its size on the page"}>
                    <span className="combobox-label">Legend size</span>
                    <ScrubField label="Legend size" value={s.legendSize} min={60} max={160} step={5} unit="%" width={110} disabled={legend === 'shown'}
                      onChange={(v) => set({ legendSize: v })} />
                    {s.legendSize !== 100 && legend !== 'shown' && <button type="button" className="btn quiet" onClick={() => set({ legendSize: 100 })}>Reset</button>}
                  </div>
                </div>}
                {hasLegend && legend !== 'none' && chartKey && <LegendOrderPicker panel={panel} chart={chartKey} drawn={fig} />}
                {focusable.length > 0 && <div className="export-row">
                  <Combobox label="Focus" value={focusable.includes(focus) ? focus : ''} onChange={chooseFocus}
                    title="Draw the file as hovering a legend item shows it: that series in full, the others faded. Held on the page too; shift-click a legend item there to hold or let go"
                    options={[{ key: '', label: 'None (every series)' }, ...focusable.map((l) => ({ key: l, label: l }))]} />
                </div>}
                <div className="export-row">
                  <Segmented label="Background" value={s.format === 'jpeg' ? 'white' : s.background} options={['white', 'transparent'] as ExportBackground[]}
                    onChange={(v) => set({ background: v })} title={s.format === 'jpeg' ? 'JPEG has no transparency; it is always white' : 'Transparent suits a coloured slide or poster background'} />
                </div>
                <ExportColorPicker palette={fig.palette} value={s.colors} onChange={colors => set({ colors })} />
                <p className="export-facts">
                  {widthMm
                    ? <>{slide ? `${fmt(widthMm / 25.4, 1)} × ${fmt(widthMm * height / width / 25.4, 1)} in (${widthMm} × ${Math.round(widthMm * height / width)} mm)` : `${widthMm} × ${Math.round(widthMm * height / width)} mm`}{raster ? ` · ${Math.round(width * scale).toLocaleString()} × ${Math.round(height * scale).toLocaleString()} px at ${dpi} dpi` : s.format === 'pdf' ? ` · vector, Inter font embedded${pub && s.font !== 'screen' ? ' (the PDF can only embed Inter; SVG and PNG use the chosen font)' : ''}` : ' · vector'}</>
                    : raster
                    ? <>{Math.round(width * scale).toLocaleString()} × {Math.round(height * scale).toLocaleString()} px · prints at {inches(width)} × {inches(height)} in at 300 dpi</>
                    : <>{width} × {height} px canvas · vector, sharp at any size{s.format === 'pdf' ? ` · page ${fmt(width / 96, 1)} × ${fmt(height / 96, 1)} in, Inter font embedded` : ''}</>}
                  {(pub || slide) && textPt && <><br />Text {fmt(textPt.median, 1)} pt, smallest {fmt(textPt.min, 1)} pt{widthMm ? '' : ' at 96 px to the inch'}
                    {slide && textPt.median < targetPt - 0.5 && <span className="export-warn"> · the chart is too tall for {targetPt} pt in a slide's height: try a wider box or a smaller text size</span>}
                    {pub && textPt.min < MIN_PT - 0.05 && <span className="export-warn"> · under the usual {MIN_PT} pt minimum{widthMm && s.column !== '190' ? ': try a wider column' : ''}</span>}</>}
                </p>
                {current?.error && <p className="export-error">Could not make this file: {current.error}.</p>}
              </div>
              <div className="export-actions">
                <button type="button" className="btn quiet" onClick={() => onClose()}>Cancel</button>
                <button type="button" className="btn primary export-download" disabled={!current?.blob} onClick={save}>
                  Download {s.format.toUpperCase()}{current?.blob ? ` · ${fileSize(current.blob.size)}` : ''}{legendFile?.blob ? ` + legend · ${fileSize(legendFile.blob.size)}` : ''}
                </button>
              </div>
            </div>
          </div>
        )}
    </Dialog>
  )
}
