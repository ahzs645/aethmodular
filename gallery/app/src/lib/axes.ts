import { baseUnit, prettyUnit } from './theme.ts'
import type { AxesOpts as PlotAxes } from '@ahzs645/graph-kit/axes'
export * from '@ahzs645/graph-kit/axes'

export interface AxesOpts extends PlotAxes {
  /** Which facets should share one range. */
  panels?: PanelAxes
}

/** a unit as written in the exports or on screen, so 'ug/m3' and 'µg/m³' compare equal */
// a linearised HIPS field (lib/viewFields) is still in its own unit, so HIPS BC keeps its 1:1 line against EC
const unitKey = (u: string) => prettyUnit(baseUnit(u).replace(/\s+/g, '')).toLowerCase()
/** a pair measured in the same unit (both unitless counts as the same); one with a unit and one without differ */
export const sameUnits = (a?: string | null, b?: string | null) => (!a && !b) || (!!a && !!b && unitKey(a) === unitKey(b))

const CARBON_UNIT = /^(?:µg|ng)\/m³$|^µg\/filter$|^mm⁻¹$/
/**
 * Whether two axes can share an errors-in-both-variables fit (Deming, York): two measurements of the same kind, or
 * an absorption against a mass (HIPS Fabs against EC, whose slope is the MAC). Deming weighs the two axes' errors
 * against each other, which means nothing for a mass against a temperature: that pair's default is OLS.
 */
export const comparableUnits = (a?: string | null, b?: string | null) =>
  sameUnits(a, b) || (!!a && !!b && CARBON_UNIT.test(unitKey(a)) && CARBON_UNIT.test(unitKey(b)))

/**
 * The axes policy for one pair of fields: a 1:1 line and one shared span only mean something when x and y are in the
 * same unit. Otherwise (Fabs in Mm⁻¹ against EC in µg/m³, a temperature against a mass) the identity line goes and
 * each axis floats to its own range; Show intercept still keeps 0 on the canvas.
 */
export function axesForUnits(axes: AxesOpts, xUnit?: string | null, yUnit?: string | null): AxesOpts {
  return sameUnits(xUnit, yUnit) ? axes : { ...axes, identity: false, float: true }
}

/**
 * Which panels share one axis range: all of them (slopes and levels compare by eye), the panels of one site (a row
 * of the scatterplot's per-season grid), or none (each fitted to its own data). Per site exists only where panels
 * split by site and season together. There is no "per season" grouping: every site has its own calendar, so seasons
 * do not line up across sites.
 */
export const PANEL_AXES = ['Shared', 'Per site', 'Own'] as const
export type PanelAxes = (typeof PANEL_AXES)[number]
export const BASIC_PANEL_AXES = ['Shared', 'Own'] as const
export type PanelDim = 'site' | 'season'

/** A panel's range group: panels with the same key share one range. A dimension the panels lack is shared across. */
export function panelAxesKey(mode: PanelAxes, panel: { key: string; site?: string }): string {
  if (mode === 'Shared') return ''
  if (mode === 'Own') return panel.key
  return panel.site ?? ''
}

/** What a mode amounts to on a chart whose panels vary in one dimension (or none): Shared or Own. */
export function collapsePanelAxes(mode: PanelAxes, dim: PanelDim | null): (typeof BASIC_PANEL_AXES)[number] {
  if (mode === 'Shared' || mode === 'Own') return mode
  return dim === 'site' ? 'Own' : 'Shared'
}

/** the URL value (`pax`) of a mode, and back; Shared is the default and is not written */
export const PAX_PARAM: Record<PanelAxes, string | null> = { Shared: null, 'Per site': 'site', Own: 'own' }
export const paxFromParam = (v: string | null): PanelAxes => (PANEL_AXES.find((m) => PAX_PARAM[m] === v) ?? 'Shared')

export const DEFAULT_AXES: AxesOpts = { identity: true, mode: 'From 0,0', log: false, panels: 'Shared' }
