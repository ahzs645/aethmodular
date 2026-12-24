import * as kit from '@ahzs645/graph-kit/format'
import type { FitParts, FitSummaryOptions } from '@ahzs645/graph-kit/format'
// graph-kit's number formats, except the ones below, which print a true minus sign here
export * from '@ahzs645/graph-kit/format'

/** the leading hyphen of a printed number as a true minus: "-0.48" -> "−0.48" (docs/gallery-chart-standards.md §5) */
export const minus = (text: string): string => text.replace(/^-(?=[\d.])/, '−')

export const fmt = (v: unknown, digits = 3): string => minus(kit.fmt(v, digits))
export const fixed = (v: unknown, digits = 2): string => fmt(v, digits)
/** Scientific notation, one decimal by default. */
export const sci = (v: unknown, digits = 1): string => { const n = v == null || v === '' ? NaN : Number(v); return Number.isFinite(n) ? n.toExponential(digits) : '—' }
export const f2 = (v: unknown): string => fmt(v, 2)
export const f3 = (v: unknown): string => fmt(v, 3)
export const coef = (v: unknown): string => fmt(v, 3)
export const pct = (v: unknown, digits = 0): string => minus(kit.pct(v, digits))
export const percent = (v: unknown, digits = 0): string => minus(kit.percent(v, digits))
export const trim = (v: unknown, digits = 2): string => minus(kit.trim(v, digits))
export const adaptive = (v: unknown): string => minus(kit.adaptive(v))
export const tickLabels = (ticks: number[]): ((v: unknown) => string) => { const f = kit.tickLabels(ticks); return (v) => minus(f(v)) }
export const fitLine = (slope: unknown, intercept: unknown, digits = 2): string => minus(kit.fitLine(slope, intercept, digits))
export const fitSummary = (f: FitParts | null | undefined, options?: FitSummaryOptions): string =>
  kit.fitSummary(f, options).replace(/ -(?=\d)/g, ' −')

/** "EC (FTIR)" reads FTIR EC, "OC (ChemSpec FTIR)" ChemSpec FTIR OC, "EC (TOR)" TOR EC: the method before the species, as in the text */
const METHOD_AFTER = /\b(EC|OC|OM) \(((?:ChemSpec )?FTIR|TOR)(?:, ([^)]+))?\)/g
/** a hyphen in front of a number, at the start or after a space, bracket or sign; never inside a word, range or id */
const HYPHEN_MINUS = /(^|[\s([=±<>≤≥×÷])-(?=\d)/g

/**
 * A label, title, tooltip or table cell as it is read: chemical subscripts ("PM2.5 mass" -> PM₂.₅ mass), one name
 * per measurement ("EC (FTIR)" -> FTIR EC), one word for the matched IMPROVE filters (analogs), and one way to print a number: "−0.5", "20 %" (never broken over two lines), "n = 31". Field names stay
 * plain in data, URLs and lookups; only drawn text goes through this, mostly via estimatorText (every chart title,
 * axis and legend) and the shared tables, matrices, pickers and tooltips.
 */
export const chemText = (text: string): string => kit.chemText(text)
  .replace(METHOD_AFTER, (_, species: string, method: string, rest?: string) => `${method} ${species}${rest ? ` (${rest})` : ''}`)
  .replace(/look-alike/g, 'analog').replace(/Look-alike/g, 'Analog')
  .replace(HYPHEN_MINUS, '$1−')
  .replace(/(\d) ?%/g, '$1\u00a0%')
  .replace(/\bn=(?=[\d<≥])/g, 'n = ')

/** chemText where a slot also takes elements: strings are read through it, anything else is left alone */
export const chemNode = <T,>(node: T): T | string => (typeof node === 'string' ? chemText(node) : node)
