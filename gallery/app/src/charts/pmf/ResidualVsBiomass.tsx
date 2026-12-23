import { useMemo } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { useChartOptions } from '@/lib/chartOptions'
import { Crossplot, type CrossPoint } from '@/components/Crossplot'
import { FacetGrid } from '@/components/FacetGrid'
import { RefLine } from '@/components/RefLines'
import { useGalleryData } from '@/hooks/useGalleryData'
import { coef, f2, fmt, percent } from '@/lib/format'
import { useMac } from '@/lib/mac'
import { biomassPct, BIOMASS_SOURCES } from '@/lib/pmfCoverage'
import { fitsFor, FIT_STYLE, useRegressions } from '@/lib/regressionPrefs'
import { regression } from '@/lib/stats'
import { INK } from '@/lib/theme'
import type { MetaFile, PmfFile, PmfRow } from '@/lib/types'
import instruments from '@/sections/instruments'
import { ExcludedNote, useCountedFilter, useExclusionSplit } from '@/lib/markedRows'
import { namedColor } from '@/lib/siteColours'
import { paletteColours } from '@/lib/palettes'

const AETH = 'IR BCc (aethalometer)'
/** the method pairs, minuend first: the notebook's residual is FTIR EC − aethalometer BC */
const PAIRS = {
  'FTIR EC − IR BCc': { a: 'EC (FTIR)', b: AETH },
  'FTIR EC − HIPS BC': { a: 'EC (FTIR)', b: 'HIPS BC' },
  'IR BCc − HIPS BC': { a: AETH, b: 'HIPS BC' },
} as const
type Pair = keyof typeof PAIRS
const PAIR_KEYS = Object.keys(PAIRS) as Pair[]
const FORMS = ['Absolute', 'Percent'] as const
const LAYOUTS = ['One plot', 'Per season'] as const
/** colours for a season meta does not list */
const TABLEAU_10 = paletteColours('categorical', 'Tableau 10')

interface Day { p: PmfRow; bm: number; res: number; season: string }

/**
 * ETAD_Factor_Analysis c37–38: does biomass burning move the methods apart? Each PMF day's difference between two
 * BC/EC measurements (FTIR EC − aethalometer IR BCc in the notebook) against the biomass share of its PMF solution
 * (Wood Burning + Charcoal, % of the five sources' organic matter; the notebook took it from the GF amplitudes), with a fit per season (c38's "by Ethiopian season") or a
 * panel per season. The seasons are the Seasons choice in the sidebar (the notebook used the Belg-owns-February
 * calendar); HIPS BC is Fabs ÷ the reader's MAC. Filters → excluded acts on the days by filter id (lib/markedRows
 * useExclusionSplit): an excluded filter is out of the points, the fits and the table, and drawn as × under Mark.
 */
export function ResidualVsBiomass({ pmf, rows, meta }: { pmf: PmfFile; rows: PmfRow[]; meta: MetaFile }) {
  const { data } = useGalleryData()
  const mac = useMac()
  const { methods } = useRegressions()
  const aeth = instruments.useFields([pmf.site])
  const hasAeth = !!aeth?.fields.includes(AETH)
  // the options (lib/chartOptions; URL keys pmfbm.pair / .form / .layout as before): the aethalometer pairs only
  // where the build has its per-filter export; the layout (below) only with two or more seasons in view
  const o = useChartOptions('pmfbm', [
    { key: 'pair', label: 'Pair', default: PAIR_KEYS[0], title: 'The two measurements whose difference is plotted (first minus second)',
      choices: PAIR_KEYS.map((k) => ({ value: k, when: Object.values(PAIRS[k]).includes(AETH) ? () => hasAeth : undefined })) },
    { key: 'form', label: 'Difference', choices: FORMS.map((f) => ({ value: f, label: f === 'Percent' ? (c: Record<string, unknown>) => `% of ${PAIRS[c.pair as Pair].a.replace(' (aethalometer)', '')}` : 'µg/m³' })),
      default: 'Absolute', title: "The difference in µg/m³, or as a % of the first measurement (c37's right panel)" },
  ])
  const pair = o.values.pair as Pair
  const form = o.values.form as (typeof FORMS)[number]
  const { a, b } = PAIRS[pair]
  const pct = form === 'Percent'

  const candidates = useMemo<Day[]>(() => {
    const byId = new Map((data?.filters.rows ?? []).filter((r) => r.code === pmf.site).map((r) => [r.id, r]))
    const aIdx = aeth ? aeth.fields.indexOf(AETH) : -1
    const value = (id: string, f: string): number | null => {
      if (f === AETH) { const v = aIdx >= 0 ? aeth?.rows[id]?.[aIdx] : null; return typeof v === 'number' ? v : null }
      const r = byId.get(id)
      if (!r) return null
      // HIPS BC at the reader's MAC, from the absorption (filters.json carries it at the export's)
      if (f === 'HIPS BC') return mac.fromFabs(typeof r['HIPS Fabs'] === 'number' ? r['HIPS Fabs'] : null)
      return typeof r[f] === 'number' ? (r[f] as number) : null
    }
    const labels = pmf.sources.map((s) => s.label)
    return rows.flatMap((p) => {
      const va = value(p.id, a), vb = value(p.id, b), bm = biomassPct(p.fraction, labels)
      if (va === null || vb === null || bm === null || (pct && va === 0)) return []
      const d = va - vb
      return [{ p, bm, res: pct ? (100 * d) / va : d, season: p.season }]
    })
  }, [data, aeth, rows, pmf, a, b, pct, mac])
  // the counted days by the one rule (lib/markedRows useCountedFilter, which also knows keep=); the split gives the ×
  const split = useExclusionSplit(candidates, (d) => d.p.id)
  const isCounted = useCountedFilter()
  const days = useMemo(() => candidates.filter((d) => isCounted(d.p.id)), [candidates, isCounted])
  const nOut = candidates.length - days.length

  const seasons = useMemo(() => [...new Set(days.map((d) => d.season))].sort((x, y) => {
    const ix = meta.seasons.findIndex((s) => s.name === x), iy = meta.seasons.findIndex((s) => s.name === y)
    return (ix < 0 ? 99 : ix) - (iy < 0 ? 99 : iy) || x.localeCompare(y)
  }), [days, meta.seasons])
  const colorOf = useMemo(() => new Map(seasons.map((s, i) => [s, namedColor(meta.seasons, s, TABLEAU_10[i % TABLEAU_10.length])])), [seasons, meta.seasons])
  const lay = useChartOptions('pmfbm', [{ key: 'layout', label: 'Layout', choices: LAYOUTS, default: 'One plot', hidden: 'One plot', when: (c) => (c.seasons as number) > 1,
    title: 'One plot with a fit per season, or a panel per season' }], { seasons: seasons.length })
  const layout = lay.values.layout as (typeof LAYOUTS)[number]
  const yLabel = pct ? `(${a} − ${b}) / ${a} (%)` : `${a} − ${b} (µg/m³)`
  const { all, markedAll } = useMemo(() => {
    const point = (d: Day): CrossPoint => ({
      x: d.bm, y: d.res, color: colorOf.get(d.season) ?? INK.neutral, id: d.p.id, site: pmf.site_name, season: d.season, seasonColor: colorOf.get(d.season),
      tip: [d.p.id, `${pmf.site_name} · ${d.p.date}`, `biomass: ${percent(d.bm, 1)} of organic matter`, `${pct ? 'difference' : `${a} − ${b}`}: ${f2(d.res)}${pct ? ' %' : ' µg/m³'}`, d.season],
      rec: { id: d.p.id, source: 'PMF sources · residual against biomass', site: pmf.site_name, date: d.p.date, fields: [['biomass (% of organic matter)', +d.bm.toFixed(2)], [yLabel, +d.res.toFixed(3)], ['season', d.season]] },
    })
    return { all: days.map(point), markedAll: split.marked.map(point) }
  }, [days, split.marked, colorOf, pmf.site_name, pct, a, b, yLabel])
  const panels = useMemo(() => seasons.map((s) => ({ season: s, points: all.filter((p) => p.season === s), marked: markedAll.filter((p) => p.season === s) })), [seasons, all, markedAll])
  // Fits and the table use the same counted days and constant-error assumptions as Crossplot (Plot → Regression fits).
  const table = useMemo(() => [...panels.map((p) => ({ name: p.season, points: p.points })), { name: 'All seasons', points: all }].map(({ name, points }) => ({
    name, n: points.length,
    st: regression(points.map((p) => p.x), points.map((p) => p.y), { errorsInVariables: true }),
    bm: d3.mean(points, (p) => p.x) ?? NaN,
  })), [panels, all])
  const zero = (x: d3.ScaleLinear<number, number>, y: d3.ScaleLinear<number, number>) => <RefLine orient="h" at={y(0)} from={0} to={x.range()[1]} />

  return (
    <ChartFrame id="pmf-residual-biomass"
      title={`Method difference against the biomass share, by season — ${pair}${pct ? ` as % of ${a}` : ''}, per ${pmf.site_name} PMF day`}
      subtitle={`Biomass is ${BIOMASS_SOURCES.join(' + ')} as a % of the day's organic matter from the five sources (K_F; the notebook used the GF amplitudes); each point is one PMF day in view with both measurements (${days.length} of ${rows.length}${nOut ? `; ${nOut} excluded under Filters → excluded` : ''}). ${layout === 'One plot' ? 'One plot with a fit per season' : 'One panel per season, on shared axes'}; lines and table follow Plot → Regression fits.${methods.some((m) => m !== 'ols') ? ' Biomass-share uncertainties are not supplied; Deming and York use constant errors with λ = 1.' : ''} Seasons follow the sidebar's Seasons choice (the notebook used the Belg-owns-February calendar). ${hasAeth ? 'IR BCc is the aethalometer averaged over each filter\'s sampling window.' : 'The aethalometer pairs need the Instruments section\'s per-filter export, which this build does not have.'} HIPS BC = HIPS Fabs ÷ MAC ${mac.mac}.`}
      provenance={`research/ftir_hips_chem/ETAD_Factor_Analysis.ipynb c37 (absolute and % residual vs biomass %), c38 (by Ethiopian season) · from pmf.json + filters.json${hasAeth ? ' + aethalometer/filters' : ''}`}
      controls={<>{o.controls()}{lay.controls()}</>}>
      {days.length < 3 ? <Empty>{data ? `Too few PMF days in view with ${a} and ${b} (${days.length}).` : 'Loading the filters…'}</Empty> : <>
        {layout === 'One plot' || seasons.length < 2
          ? <Crossplot points={all} marked={markedAll} title={`${pair} against biomass %`} xLabel="Biomass (% of organic matter)" yLabel={yLabel} sameScale={false}
              grouping={seasons.length > 1 ? 'season' : 'pooled'} maxSide={520} background={zero} />
          : <FacetGrid items={panels} minCell={260} maxCols={4} maxCell={380} itemKey={(p) => p.season} share render={(p, w) => (
              <Crossplot points={p.points} marked={p.marked} title={`${p.season} · n = ${p.points.length}`} xLabel="Biomass (% of organic matter)" yLabel={yLabel} sameScale={false}
                grouping="pooled" maxSide={w - 70} background={zero} />)} />}
        <div style={{ overflowX: 'auto', marginTop: 8 }}>
          <table className="census-table">
            <thead><tr><th>Season</th><th>n</th><th>R²</th>{methods.flatMap((m) => [<th key={`${m}-slope`}>{FIT_STYLE[m].label} slope (per % biomass)</th>, <th key={`${m}-intercept`}>{FIT_STYLE[m].label} intercept</th>])}<th>mean biomass %</th></tr></thead>
            <tbody>{table.map((t) => {
              const fits = fitsFor(t.st, methods)
              return (
                <tr key={t.name}><td><span className="swatch" style={{ background: colorOf.get(t.name) ?? 'transparent' }} /> {t.name}</td><td>{t.n}</td>
                  <td>{t.st ? coef(t.st.r2) : '—'}</td>{methods.flatMap((m) => {
                    const fit = fits.find((f) => f.method === m)
                    return [<td key={`${m}-slope`}>{fit ? fmt(fit.slope, 4) : '—'}</td>, <td key={`${m}-intercept`}>{fit ? coef(fit.intercept) : '—'}</td>]
                  })}<td>{fmt(t.bm, 1)}</td></tr>
              )
            })}</tbody>
          </table>
        </div>
        <ExcludedNote count={split.marked.length} drawn />
      </>}
    </ChartFrame>
  )
}
