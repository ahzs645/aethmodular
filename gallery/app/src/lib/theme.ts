import { chemText } from './format.ts'
import { INK, INK_LIGHT, OCT1_HATCH, paintPair, themed, setInkTheme, type ThemeName } from '@ahzs645/graph-kit/theme'
export * from '@ahzs645/graph-kit/theme'

/**
 * Visual constants. Site colours are NOT invented here — they are exported
 * from research/ftir_hips_chem/scripts/config.py (SITES[site]['color']) and
 * arrive in meta.json, so the web gallery and the matplotlib figures agree.
 * Season colours likewise come from config.ETHIOPIA_SEASONS.
 */

/** Stable processing-method colours on every smoothing comparison. */
export const PROCESSING_COLOR: Record<string, string> = { Raw: '#7b8794', ONA: '#2171b5', CMA: '#e67e22', DEMA: '#0f766e' }

/** the stored choice (components/ThemeToggle): 'light' (the default), 'dark' or 'auto' (follow the system) */
export type ThemePref = 'light' | 'dark' | 'auto'
export const THEME_KEY = 'aeth-gallery:theme'
export function readThemePref(): ThemePref {
  try { const v = localStorage.getItem(THEME_KEY); return v === 'dark' || v === 'auto' ? v : 'light' } catch { return 'light' }
}
export function resolveTheme(pref: ThemePref): ThemeName {
  if (pref !== 'auto') return pref
  try { return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light' } catch { return 'light' }
}
/** read before any chart module copies a colour, so the first render is already in the stored theme */
function initialTheme(): ThemeName {
  const theme = resolveTheme(readThemePref())
  if (typeof document !== 'undefined') document.documentElement.dataset.theme = theme
  return theme
}
/**
 * One colour per baseline correction on every tab (docs/gallery-chart-standards.md §5):
 * spline (AIRSpec) blue, archived VIBES purple, completed full-range VIBES orange.
 * Keys match the method codes in the exports and lib/labels.ts PREPROCESSING.
 */
export const BASELINE_COLOR: Record<string, string> = {
  AIRSpec: '#2C6E9E',
  airspec: '#2C6E9E',
  /** archived truncated-grid VIBES (fit 4000–1425) */
  VIBES: '#7A4FA3',
  vibes: '#7A4FA3',
  /** archived full-range VIBES, preliminary rank cap 30 */
  'VIBES-full': '#9467bd',
  'vibes-full': '#9467bd',
  'VIBES-full-cut': '#b39ddb',
  'vibes-full-cut': '#b39ddb',
  /** completed full-range VIBES, rank 70: the current VIBES everywhere */
  'VIBES-full-r70': '#d95f0e',
  'vibes-full-r70': '#d95f0e',
  /** sensitivity: rank-70 VIBES used only over 4000–1425 */
  'VIBES-full-cut-r70': '#f2a65a',
  'vibes-full-cut-r70': '#f2a65a',
}
/** the baselines whose light colour sits too dark on the dark panel, re-stepped lighter in the same hue */
const BASELINE_DARK: Record<string, string> = { AIRSpec: '#4f95cc', airspec: '#4f95cc', VIBES: '#a07ad0', vibes: '#a07ad0' }

/**
 * Colour for a baseline as an export names it. Older exports call every VIBES run
 * "VIBES"; pass the run's background rank so a completed rank-70 run is drawn in
 * the current VIBES colour rather than the archived one.
 */
export function baselineColor(method: string, backgroundRank?: number | null): string {
  if ((method === 'VIBES' || method === 'vibes') && backgroundRank === 70) return BASELINE_COLOR['VIBES-full-r70']
  return BASELINE_COLOR[method] ?? INK.axis
}

/** IMPROVE filters drawn as context (analogs, held-out pool, reference traces). */
export const IMPROVE_GREY = '#8a8f98'
/** Addis pooled over every season (each season keeps its own colour). */
export const ADDIS_ALL = '#e0a800'

/** VIBES blank banks (Blanks tab and the Satoshi 2 Oct follow-up). */
export const BANK_COLOR: Record<string, string> = {
  AIRSpec: BASELINE_COLOR.AIRSpec,
  'VIBES-full-r70': BASELINE_COLOR['VIBES-full-r70'],
  'VIBES-lot251': '#a6761d',
  'VIBES-allblanks': '#7A4FA3',
  'VIBES-lot251-x1': '#1b9e77',
  'VIBES-allblanks-x1': '#e7298a',
}

/**
 * Spectral regions shaded behind every spectrum. `selection` marks what analog
 * selection ignores (PLS still sees it); the 1 Oct region is the agreed similarity
 * window (600–3600 cm⁻¹ without CO₂ and PTFE).
 */
export const SPECTRAL_REGION = {
  co2: { lo: 1800, hi: 2500, fill: INK_LIGHT.shade, label: 'CO₂ 1800–2500 cm⁻¹', short: 'CO₂' },
  aboveCH: { lo: 3600, hi: 4000, fill: INK_LIGHT.shade, label: '>3600 cm⁻¹', short: '>3600' },
  ptfe: { lo: 1050, hi: 1250, fill: INK_LIGHT.shadeWarm, label: 'PTFE C–F 1050–1250 cm⁻¹', short: 'PTFE C–F' },
  belowOct1: { lo: 500, hi: 600, fill: INK_LIGHT.shadeWarm, label: '<600 cm⁻¹', short: '<600' },
}
setInkTheme(initialTheme())
Object.entries(BASELINE_DARK).forEach(([k, dark]) => paintPair(BASELINE_COLOR[k], dark))
paintPair(OCT1_HATCH.fill, '#2a2720')
paintPair(OCT1_HATCH.stroke, '#6b5d3d')

/**
 * One colour per preprocessing on the pages that compare them (Decision, Experimental, the calibration
 * grid's SPECTRA_COLOR). Shared names agree with BASELINE_COLOR: the spline baseline is AIRSpec blue
 * under every spelling (spline, airspec, AIRSpec). `vibes` here is the decision workbook's (and the
 * experiments') VIBES, the completed rank-70 full-range run, so it takes that run's orange; the
 * Baselines exports' `vibes` method code is the archived run and stays purple in BASELINE_COLOR.
 * Raw spectra are dark grey (lifted on the dark page), the second derivative magenta.
 */
export const PREPROCESSING_COLOR: Record<string, string> = {
  raw: themed('#525252', '#9aa3ad'),
  spline: BASELINE_COLOR.AIRSpec,
  airspec: BASELINE_COLOR.AIRSpec,
  AIRSpec: BASELINE_COLOR.AIRSpec,
  vibes: BASELINE_COLOR['VIBES-full-r70'],
  /** SG second derivative (the Deming magenta's hue, by history) */
  deriv2: '#c026d3',
  /** neutral baseline (pspline-arPLS) */
  neutral: INK_LIGHT.good,
}
/** a preprocessing's colour, falling back to the baseline map, then the axis grey */
export const preprocessingColor = (key: string) => PREPROCESSING_COLOR[key] ?? BASELINE_COLOR[key] ?? INK.axis

/**
 * Filter lots (PTFE batches), one colour each wherever a lot is drawn: 248 and 251 as char_12 draws
 * them, 253 blue, the SPARTAN lots 241 / 241a orange and purple. Keys are the lot as written ('241a').
 */
export const LOT_COLOR: Record<string, string> = {
  '241': '#d94801',
  '241a': '#6a51a3',
  '248': '#eda100',
  '250': '#8c564b',
  '251': '#1baf7a',
  '253': '#2a78d6',
}
/** a lot whose number is not known */
export const LOT_UNKNOWN = '#999999'
export const lotColor = (lot: string | number, fallback: string = LOT_UNKNOWN) => LOT_COLOR[String(lot)] ?? fallback

/**
 * The aethalometer's five channels, as the notebooks draw them (scripts/plotting wavelength_colors):
 * violet to near-infrared slate, IR lifted on the dark page.
 */
export const AETH_CHANNEL_COLOR: Record<'UV' | 'Blue' | 'Green' | 'Red' | 'IR', string> = {
  UV: '#9B59B6',
  Blue: '#3498DB',
  Green: '#2ECC71',
  Red: '#E74C3C',
  IR: themed('#34495E', '#a9bdd2'),
}
/** the aethalometer's two sampling spots (dual-spot loading compensation, spot flows) */
export const AETH_SPOT_COLOR = { one: '#2c7fb8', two: '#d95f0e' }

/**
 * Measured variables drawn as their own series (weather and AERONET timelines, monthly climate, the
 * humidity split): rain blue, temperature red, relative humidity and AOD steel blue, fine-mode
 * fraction green. `station` is the weather-station record against the reanalysis (StationCheck).
 */
export const VARIABLE_COLOR = {
  rain: '#4292c6',
  temperature: '#c0392b',
  humidity: '#2c7fb8',
  aod: '#2c7fb8',
  angstrom: '#d95f02',
  fineModeFraction: '#41ab5d',
  fineAod: '#7570b3',
  station: '#2c7fb8',
}

/** The SPARTAN network as one population, beside IMPROVE_GREY. */
export const SPARTAN_COLOR = '#c0392b'

/**
 * HIPS blank-line conventions (HipsYork, BlankLines): the deployed line, a per-line fit, and the
 * lot-pooled fit, linear or quadratic. The lot-pooled quadratic is red, not the Deming / second-derivative magenta.
 */
export const BLANK_LINE_COLOR = {
  deployed: INK_LIGHT.text,
  line_lin: '#2c7fb8',
  line_quad: '#2c7fb8',
  lot_lin: '#2b6cb0',
  lot_quad: INK_LIGHT.negative,
}

/** "EC (FTIR)" + "ug/m3" -> "EC (FTIR) (µg/m³)". Units come from meta.json. */
/** A field's display label with its unit; chemistry subscripted (PM₂.₅, SO₄²⁻) wherever it is drawn. */
export function withUnit(field: string, units: Record<string, string> | undefined): string {
  const u = units?.[field]
  if (!u) return chemText(field)
  return chemText(`${field} (${prettyUnit(u)})`)
}

/** the mark the gallery's view puts on the unit of a HIPS field it has linearised (lib/viewFields), and of a ratio that uses one;
 *  a view that linearises only some sites adds which: ", linearised where expected", or only some filters: ", linearised past τ 0.45" */
export const LINEARISED_MARK = ', linearised'
export const HIPS_LINEARISED_MARK = ', HIPS linearised'
// the model's mark (" (α 10)", White's screen; lib/hipsLinearise curveMark), then the sites' mark, kept together as the tail
const LINEARISED_RE = /, (?:HIPS )?linearised((?: \(α [0-9.]+\))?(?: where (?:expected|seen)| past τ [0-9.]+)?)$/
/** a unit without that mark: what two fields are compared by (lib/axes sameUnits), and what decides µg/filter */
export const baseUnit = (u: string | null | undefined) => (u ?? '').replace(LINEARISED_RE, '')
/** the model and sites part of a unit's mark (" where seen", " (α 10) past τ 0.45"), '' for our curve at every site or an unmarked unit */
export const linearisedScope = (u: string | null | undefined) => LINEARISED_RE.exec(u ?? '')?.[1] ?? ''

/** A unit as the exports write it, for display: "ug/m3" -> "µg/m³", "ng/m3" -> "ng/m³", "Mm-1" -> "Mm⁻¹" (missing -> ""). */
export const prettyUnit = (u: string | null | undefined) =>
  (u ?? '').replace(/\bug\//gi, 'µg/').replace(/\/m3\b/g, '/m³').replace(/\bMm-1\b/g, 'Mm⁻¹')
