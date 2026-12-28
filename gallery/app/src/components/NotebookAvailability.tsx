import { SiteDot } from '@/components/SiteDot'
import { useMemo, useRef } from 'react'
import { SiteMonthMatrix } from '@/components/SiteMonthMatrix'
import type { MatrixItem } from '@/components/HeatMatrix'
import * as d3 from 'd3'
import { ChartFrame, Empty, ExplainOnly, Note, ReadingNote, Select } from '@/components/ChartFrame'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useColourScheme } from '@/lib/colourSchemes'
import { dataUrl, useExport } from '@/lib/data'
import type { SpartanIndex } from '@/lib/spartan'
import { useSearchParam } from '@/lib/url'
import { FONT, INK, themed } from '@/lib/theme'
import { calendarMonths, daysInMonth, studyOverlap, type AeronetAvailability as AeronetData, type AeronetAvailabilitySite, type AvailabilitySite, type CompletenessRule, type NotebookAvailability } from '@/lib/notebookAvailability'

/** the Data availability views' colours, defined once: each data stream, and a site's sampling status */
export const AVAIL_COLOR = {
  ftir: '#7755a2', hips: '#d28032', aeth: '#277bb5',
  recent: '#7b9ebc', stale: '#aa6b78', all: themed('#d6e0e9', '#3b4653'),
} as const

const fmt = (n: number | null | undefined) => n == null ? '—' : n.toLocaleString(undefined, { maximumFractionDigits: 1 })
const siteLabel = (s: AvailabilitySite) => s.name === s.code ? s.code : `${s.code} · ${s.name}`

export function NetworkAvailability({ data }: { data: NotebookAvailability }) {
  const { network } = data
  const [productKey, setProduct] = useSearchParam<string>('availability.product', 'ChemSpecPM25', network.products.map(p => p.key))
  const [query, setQuery] = useSearchParam<string>('availability.productSearch', '')
  const [presence, setPresence] = useSearchParam<string>('availability.presence', 'All sites', ['All sites', 'Public + HIPS', 'Public only', 'HIPS only', 'Lookup only'])
  const [year, setYear] = useSearchParam<string>('availability.productYear', 'All years')
  const sites = useMemo(() => network.sites.filter(site => {
    const hasPublic = Object.entries(site.products).some(([key, p]) => key !== 'HIPS' && (p.n_samples ?? 0) > 0)
    const hasHips = (site.products.HIPS?.n_samples ?? 0) > 0
    const kind = hasPublic ? hasHips ? 'Public + HIPS' : 'Public only' : hasHips ? 'HIPS only' : 'Lookup only'
    return (presence === 'All sites' || kind === presence) && `${site.code} ${site.name}`.toLowerCase().includes(query.toLowerCase())
  }), [network, query, presence])
  const product = network.products.find(p => p.key === productKey) ?? network.products[0]
  const monthly = useMemo(() => network.monthly.filter(r => r.product === product.key), [network, product.key])
  const years = [...new Set(monthly.map(r => r.month.slice(0, 4)))].sort()
  const currentYear = years.includes(year) ? year : 'All years'
  const newer = network.sites.reduce((sum, s) => sum + Object.values(s.products).filter(p => p.newer_date_max).length, 0)
  // the native AQRC archive behind the drawers (spartan_network/index.json): raw FTIR analyses and raw HIPS readings,
  // counted apart from the public products and the delivered Fabs, which they never replace
  const archive = useExport<SpartanIndex>('spartan_network/index.json').data
  const native = useMemo(() => new Map((archive?.sites ?? []).map(s => [s.code, s])), [archive])
  const nativeTip = (code: string) => {
    const n = native.get(code)
    return n ? `${code} · native AQRC archive: ${fmt(n.n_ftir_analyses)} FTIR analyses and ${fmt(n.n_hips_readings)} HIPS instrument readings, all filter types, repeats included. Raw spectra and T/R readings, not public products or delivered Fabs. Latest PM2.5 filter in the gallery inventory: ${n.date_max || 'none'}.` : `${code} is not in the native archive export`
  }
  return <>
    <ChartFrame id="availability-products" title="Network product coverage" subtitle="The saved SPARTAN coverage analysis plus the all-site HIPS notebook. Each product has its own unit and sampling population. Filter counts are unique IDs within a product; timestamp counts are not filter counts. Products overlap, so column totals must not be added." about={<>
      <p>Saved analysis snapshot. The public inventory refreshed on {network.public_release} has later dates in {newer} site/product series. The cadence counts below retain the saved analysis; the Filter explorer view uses the gallery’s filter exports.</p>
      <p>HIPS monthly coverage uses the saved filter bridge. Its separate inventory reports {fmt(network.hips_inventory_total)} sample filters and {fmt(network.sites.reduce((sum, s) => sum + s.blanks, 0))} blanks. These snapshots differ. Availability also includes the {network.hips_nonpositive} finite zero/negative Fabs values omitted by the notebook’s positive-only heatmap.</p>
      <p>Counts use filters for chemistry/HIPS and distinct timestamps for daily/hourly products. A dash means no dated records in this analysis.</p>
      <p>The native columns come from the AQRC archive export behind the filter drawers (spartan_network/index.json), not from this saved analysis: raw FTIR analyses and raw HIPS readings over every filter type, repeats included. A filter sampled after the public release can appear there before it has any public chemistry or delivered Fabs.</p>
    </>} controls={<>
      <label className="control">Search sites <input className="select" aria-label="Search product coverage sites" type="search" value={query} onChange={e => setQuery(e.target.value)} /></label>
      <Select label="Presence" value={presence} options={['All sites', 'Public + HIPS', 'Public only', 'HIPS only', 'Lookup only']} onChange={setPresence} />
    </>}>
      <div className="availability-summary">
        <span><strong>{network.sites.length}</strong> sites in the combined inventory</span>
        <span><strong>{network.sites.filter(s => Object.entries(s.products).some(([k, p]) => k !== 'HIPS' && (p.n_samples ?? 0) > 0)).length}</strong> with dated public products</span>
        <span><strong>{network.sites.filter(s => (s.products.HIPS?.n_samples ?? 0) > 0).length}</strong> with HIPS sample filters</span>
        <span><strong>{fmt(network.sites.reduce((sum, s) => sum + (s.products.HIPS?.n_samples ?? 0), 0))}</strong> finite HIPS bridge filters · blanks kept separate</span>
        {archive && <span title="Raw FTIR analyses and HIPS instrument readings in the native AQRC archive the filter drawers read; counted apart from the public products and delivered Fabs"><strong>{fmt(archive.sites.reduce((sum, s) => sum + s.n_ftir_analyses, 0))}</strong> native FTIR analyses · <strong>{fmt(archive.sites.reduce((sum, s) => sum + s.n_hips_readings, 0))}</strong> native HIPS readings</span>}
      </div>
      <p className="chart-note">Select a product heading to see its monthly sampling and gaps below.</p>
      <div className="chart-scroll availability-matrix" tabIndex={0} role="region" aria-label="Site by product coverage, scroll for all products">
        <table className="census-table availability-product-table"><thead><tr><th>Site</th>{network.products.map(p => <th key={p.key} className={p.key === product.key ? 'active' : ''}><button className="pill-link" onClick={() => setProduct(p.key)} aria-pressed={p.key === product.key}>{p.label}</button><small>{p.unit}</small></th>)}<th>HIPS blanks<small>separate inventory</small></th>{archive && <><th className="native-col" title="Raw FTIR analyses in the native AQRC archive (all filter types, repeats included); not a public product">Native FTIR<small>analyses</small></th><th className="native-col" title="Raw HIPS transmittance/reflectance readings in the native AQRC archive; not delivered Fabs">Native HIPS<small>readings</small></th><th className="native-col" title="The latest PM₂.₅ filter date in the gallery inventory, native-only filters included">Latest filter<small>gallery inventory</small></th></>}</tr></thead><tbody>
          {sites.map(s => <tr key={s.code}><th scope="row"><SiteDot site={s.code} /><strong>{s.code}</strong>{s.name !== s.code && <small>{s.name}</small>}</th>{network.products.map(p => <td key={p.key} className={(s.products[p.key]?.n_samples ?? 0) > 0 ? 'available' : ''} title={`${s.code} · ${p.label}: ${fmt(s.products[p.key]?.n_samples)} ${p.unit}; ${s.products[p.key]?.date_min ?? 'undated'} to ${s.products[p.key]?.date_max ?? 'undated'}`}>{fmt(s.products[p.key]?.n_samples)}</td>)}<td>{fmt(s.blanks)}</td>{archive && <><td className="native-col" title={nativeTip(s.code)}>{fmt(native.get(s.code)?.n_ftir_analyses || null)}</td><td className="native-col" title={nativeTip(s.code)}>{fmt(native.get(s.code)?.n_hips_readings || null)}</td><td className="native-col" title={nativeTip(s.code)}>{native.get(s.code)?.date_max || '—'}</td></>}</tr>)}
        </tbody></table>
      </div>
      {!sites.length && <Empty>No sites match this search and presence filter.</Empty>}
      <Note>Public BC and HIPS absorption can be related through an assumed MAC; their presence does not establish independent validation. This matrix includes PM₁₀ separately from PM₂.₅. {network.future_inventory_endpoints.length} advertised inventory endpoints occur after the release date and are omitted from the newer-date comparison.</Note>
    </ChartFrame>
    <ChartFrame id="availability-product-months" title="Monthly product coverage" subtitle="Months with no observations stay visible. Pale cells mark zero samples inside the reported span; white cells lie outside that span. Sample dates are not analysis dates. Blank HIPS filters are excluded." controls={<>
      <Select label="Product" value={product.key} options={network.products.map(p => p.key)} optionLabel={key => network.products.find(p => p.key === key)?.label ?? key} onChange={setProduct} />
      <Select label="Year" value={currentYear} options={['All years', ...years]} onChange={setYear} />
    </>}>
      <p className="facet-title">{product.label} · {product.unit} per month · {sites.length} sites shown</p>
      <MonthMatrix sites={sites} product={product.key} unit={product.unit} rows={monthly} year={currentYear} />
      <ReadingNote>Hover a cell for its count. This is sampling coverage, not a concentration heatmap.</ReadingNote>
    </ChartFrame>
    <ChartFrame id="availability-cadence" title="Sampling cadence and gaps" subtitle="Saved cadence statistics for the selected product. The nominal ratio compares observed samples with a 9-day filter, daily or hourly schedule across the first–last span. It is not instrument uptime and can exceed 100 % when sampling was more frequent." >
      <p className="facet-title">{product.label} · {product.unit}</p>
      <div className="chart-scroll" tabIndex={0} role="region" aria-label="Sampling cadence table"><table className="census-table availability-table site-counts"><thead><tr><th>Site</th><th>Observations</th><th>First sample</th><th>Last sample</th><th>Median interval · days</th><th>95th percentile · days</th><th>Longest gap · days</th><th>Nominal ratio</th><th>Separate HIPS inventory · filters</th><th>Inventory ends</th></tr></thead><tbody>{sites.map(s => {
        const p = s.products[product.key]
        return <tr key={s.code}><th scope="row"><SiteDot site={s.code} />{s.code}</th><td>{fmt(p?.n_samples)}</td><td>{p?.date_min ?? '—'}</td><td>{p?.date_max ?? '—'}</td><td>{fmt(p?.median_interval_h == null ? null : p.median_interval_h / 24)}</td><td>{fmt(p?.p95_interval_h == null ? null : p.p95_interval_h / 24)}</td><td>{fmt(p?.max_gap_days)}</td><td>{p?.completeness_pct == null ? '—' : `${fmt(p.completeness_pct)} %`}</td><td>{fmt(p?.inventory_n_samples)}</td><td>{p?.inventory_date_max ?? p?.newer_date_max ?? '—'}</td></tr>
      })}</tbody></table></div>
      <Note>{product.key === 'HIPS' ? 'HIPS cadence statistics were not exported by the source notebook. Missing statistics are left as dashes.' : 'All intervals include gaps. The underlying counts and ratios are preserved, including values above 100%.'}</Note>
    </ChartFrame>
  </>
}

function MonthMatrix({ sites, product, unit, rows, year }: { sites: AvailabilitySite[]; product: string; unit: string; rows: NotebookAvailability['network']['monthly']; year: string }) {
  const months = useMemo(() => {
    const ordered = rows.map(r => r.month).sort()
    return ordered.length ? calendarMonths(ordered[0], ordered[ordered.length - 1]).filter(m => year === 'All years' || m.startsWith(year)) : []
  }, [rows, year])
  const counts = useMemo(() => new Map(rows.map(r => [`${r.code}|${r.month}`, r.count])), [rows])
  const colours = useColourScheme('availability-product-months', 'sequential')
  // square-root ramp from 0: one filter a month still shows, and the legend's ticks read as counts
  const color = d3.scaleSequentialSqrt(d3.interpolateRgbBasis(colours.name === 'Gallery' && !colours.reverse ? colours.stops.slice(2) : colours.stops))
    .domain([0, Math.max(1, ...rows.map(r => r.count))])
  const items = useMemo<MatrixItem[]>(() => sites.map(s => ({ key: s.code, label: siteLabel(s), tip: [siteLabel(s)] })), [sites])
  if (!months.length) return <Empty>No monthly records for this product and year.</Empty>
  return <SiteMonthMatrix rows={items} months={months} monthLabels="months" colLabelPosition="top" cellWidth={[14, 42]} cellHeight={24} gap={[1, 4]}
    maxLabelWidth={160} color={color} cellLabels="never" ariaLabel={`${sites.length} sites, ${months.length} months, ${product} sampling counts`}
    cell={(i, month) => {
      const s = sites[i], n = counts.get(`${s.code}|${month}`) ?? 0, p = s.products[product]
      const inside = !!(p?.date_min && p.date_max && month >= p.date_min.slice(0, 7) && month <= p.date_max.slice(0, 7))
      return { value: n || null, fill: n ? color(n) : inside ? INK.empty : INK.panel, stroke: n || inside ? undefined : INK.grid,
        tip: [`${s.code} · ${month}`, `${n.toLocaleString()} ${unit}`, ...(!inside && !n ? ['outside the reported span'] : [])] }
    }}
    legendItems={[{ label: 'none that month, inside the reported span', color: INK.empty, kind: 'square' }]}
    legend={{ scale: color, scheme: colours.scheme, label: `${unit} per month`, format: (v) => d3.format('~s')(v), ticks: 4 }} />
}

export function StudyAvailability({ data }: { data: NotebookAvailability }) {
  const [rule, setRule] = useSearchParam<CompletenessRule>('availability.completeness', 'Any finite IR', ['Any finite IR', 'At least 50%', 'At least 80%'])
  const [selection, setSelection] = useSearchParam<string>('availability.studySite', 'All four sites', ['All four sites', ...data.study.map(s => s.code)])
  const sites = data.study.filter(s => selection === 'All four sites' || s.code === selection)
  const summaries = sites.map(s => ({ site: s, ...studyOverlap(s, rule) }))
  const ref = useRef<HTMLDivElement>(null), { width } = useDimensions(ref)
  const allDays = data.study.flatMap(s => [...s.ftir.days, ...s.hips.days, ...(s.aeth?.record_days ?? [])]).sort()
  const w = Math.max(760, width), labelW = width < 480 ? 100 : 165, h = 36 + sites.length * 118
  const x = d3.scaleUtc().domain([new Date(allDays[0]), new Date(allDays[allDays.length - 1])]).range([labelW, w - 22])
  const jpl = data.study.find(s => s.code === 'USPA')
  const jplDays = jpl ? [...jpl.ftir.days, ...jpl.hips.days].sort() : []
  const jplLast = jplDays[jplDays.length - 1]
  const wrap = useRef<HTMLDivElement>(null), tip = useTooltip(wrap)
  const streams = [{ label: 'FTIR-EC', color: AVAIL_COLOR.ftir }, { label: 'HIPS Fabs', color: AVAIL_COLOR.hips }, { label: 'Aethalometer', color: AVAIL_COLOR.aeth }]
  return <>
    <ChartFrame id="availability-study" title="Study sample-day overlap" subtitle="Recomputed from the dedicated availability notebook using the study's own filter export (Addis to September 2024) and all four canonical 9am aethalometer files. The charts elsewhere add the public SPARTAN network filters, so they show more filters per site than this table. Each mark is an observed local sample-day. Empty periods are not bridged."
      about={<p>FTIR-EC and HIPS require finite concentrations. Aethalometer coverage requires finite IR BCc on the processed local <code>day_9am</code>. Availability includes flagged filters and values below fitting thresholds.</p>} controls={<>
      <Select label="Site" value={selection} options={['All four sites', ...data.study.map(s => s.code)]} optionLabel={c => data.study.find(s => s.code === c)?.name ?? c} onChange={setSelection} />
      <Select label="Aethalometer completeness" value={rule} options={['Any finite IR', 'At least 50%', 'At least 80%']} onChange={v => setRule(v as CompletenessRule)} />
    </>}>
      <div ref={wrap}>
      <div className="chart-scroll" ref={ref} tabIndex={0} role="region" aria-label="Sample-day strips, scroll horizontally for dates"><svg width={w} height={h} fontFamily={FONT.family} role="img" aria-label="FTIR, HIPS and aethalometer sample-day availability">
        {x.ticks(d3.utcMonth.every(6)!).map(t => <g key={+t}><line x1={x(t)} x2={x(t)} y1={24} y2={h} stroke={INK.grid} /><text x={x(t)} y={14} fontSize={10} textAnchor="middle" fill={INK.muted}>{d3.utcFormat('%b %Y')(t)}</text></g>)}
        {summaries.map(({ site: s, aeth }, i) => <g key={s.code} transform={`translate(0,${32 + i * 118})`}>
          {([{ ...streams[0], days: s.ftir.days }, { ...streams[1], days: s.hips.days }, { ...streams[2], days: aeth }]).map((stream, k) => <g key={stream.label}>
            {stream.days === null ? <text x={labelW + 5} y={34 + k * 24} fontSize={11} fill={INK.muted}>Completeness unavailable in this source</text> : stream.days.map(day => <line key={day} x1={x(new Date(day))} x2={x(new Date(day))} y1={23 + k * 24} y2={37 + k * 24} stroke={stream.color} strokeWidth={1.5}
              {...tip.bind(() => [day, `${s.name} · ${stream.label}`])} />)}
          </g>)}
        </g>)}
        <g className={w > width ? 'pinned-labels' : undefined}>
          <rect width={labelW} height={h} fill={INK.panel} />
          {summaries.map(({ site: s }, i) => <g key={s.code} transform={`translate(0,${32 + i * 118})`}>
            <text x={4} y={12} fontSize={12} fill={s.color} fontWeight={600}>{width < 480 ? s.name : `${s.name} · ${s.code}`}</text>
            {streams.map((stream, k) => <text key={stream.label} x={labelW - 9} y={34 + k * 24} textAnchor="end" fontSize={11} fill={INK.muted}>{stream.label}</text>)}
          </g>)}
        </g>
      </svg></div>
      <Key items={streams.map(t => ({ ...t, kind: 'bar' as const }))} />
      {tip.node}
      </div>
      <div className="chart-scroll" tabIndex={0} role="region" aria-label="Day and physical filter overlap counts"><table className="census-table availability-table site-counts"><thead><tr><th>Site</th><th>FTIR days</th><th>HIPS days</th><th>Aeth days</th><th>FTIR + HIPS days</th><th>All three days</th><th>Same filter · FTIR + HIPS</th><th>Same filter + aeth day</th></tr></thead><tbody>{summaries.map(r => <tr key={r.site.code}><th scope="row"><SiteDot color={r.site.color} />{r.site.name}</th><td>{r.site.ftir.days.length}</td><td>{r.site.hips.days.length}</td><td>{fmt(r.aeth?.length)}</td><td>{r.both.length}</td><td>{fmt(r.triple?.length)}</td><td>{r.matched}</td><td>{fmt(r.matchedWithAeth)}</td></tr>)}</tbody></table></div>
      <Note summary="A shared date can cover different filters. A dash means unavailable, and 0 means no overlap.">Same-day intersections compare calendar dates exactly, with no ±1-day matching. “Same filter” separately matches canonical base filter IDs across FTIR and HIPS; replicates count once. A shared date alone does not prove a shared physical filter. Dashes mean unavailable, while 0 means a measured zero overlap.</Note>
    </ChartFrame>
    <ChartFrame id="availability-study-audit"
      subtitle="Compare the notebook and gallery counts for each study. Read the sampling window and inclusion rules before treating a difference as missing data." title="Coverage checks and notebook differences" exportable={false}>
      <p className="availability-context">JPL sample-date check: the last finite FTIR/HIPS sample is {jplLast ?? 'unavailable'}{jplLast ? jplLast <= '2023-12-31' ? '; none occur after December 2023 in this study input.' : '; this input now contains samples after December 2023.' : '.'} Later analysis dates do not extend sampling coverage.</p>
      <div className="chart-scroll" tabIndex={0} role="region" aria-label="Reported versus finite measurement days"><table className="census-table availability-table site-counts"><thead><tr><th>Site</th><th>FTIR reported / finite days</th><th>HIPS reported / finite days</th><th>Last FTIR analysis</th><th>Last HIPS analysis</th><th>Aeth finite / stored days</th><th>Mean minute completeness</th></tr></thead><tbody>{sites.map(s => <tr key={s.code}><th scope="row"><SiteDot color={s.color} />{s.name}</th><td>{s.ftir.reported_days} / {s.ftir.days.length}</td><td>{s.hips.reported_days} / {s.hips.days.length}</td><td>{s.ftir.analysis_last ?? '—'}</td><td>{s.hips.analysis_last ?? '—'}</td><td>{s.aeth ? `${s.aeth.days.length} / ${s.aeth.record_days.length}` : '—'}</td><td>{s.aeth?.mean_completeness == null ? 'Unavailable' : `${fmt(s.aeth.mean_completeness)} %`}</td></tr>)}</tbody></table></div>
      <ul className="availability-reading">
        <li>The original strip-chart notebook counted parameter-row presence. Finite-value coverage is lower where reported concentrations are missing.</li>
        <li>Its aethalometer paths were placeholders for three sites; its Addis file used a different processing population. This view uses the four processed files configured in the shared analysis helpers.</li>
        <li>Addis has finite IR BCc but no minute-completeness field. A 50 % or 80 % rule therefore leaves its aethalometer coverage unavailable.</li>
        <li>{data.study.reduce((sum, s) => sum + (s.aeth?.over100_days ?? 0), 0)} stored aethalometer day(s) report completeness above 100 %; source values are retained. Availability does not certify flow correction or measurement quality.</li>
      </ul>
    </ChartFrame>
  </>
}

// the three lanes per site: the filters, the photometer's daily AOD, its inversions (StudyAvailability's colours)
const AERONET_LANES = [
  { key: 'filters', label: 'Filters', color: AVAIL_COLOR.ftir, unit: 'filters started' },
  { key: 'aod_days', label: 'Daily AOD', color: AVAIL_COLOR.aeth, unit: 'days with a daily AOD' },
  { key: 'inv_days', label: 'Inversions', color: AVAIL_COLOR.hips, unit: 'days with an inversion' },
] as const

/**
 * AERONET against the filters, per SPARTAN site with a station: by month, how many filters were
 * started, and on how many days the station has a daily AOD and an almucantar inversion; below, the
 * station used, its distance and how many filters have a retrieval inside their own sampling window.
 */
export function AeronetAvailability({ data }: { data: AeronetData | undefined }) {
  const [query, setQuery] = useSearchParam<string>('availability.aeronetSearch', '')
  const [year, setYear] = useSearchParam<string>('availability.aeronetYear', 'All years')
  if (!data) return <Empty>This availability export predates the AERONET section. Run <code>uv run python gallery/data/export_availability.py</code> (after <code>export_aeronet.py</code>).</Empty>
  const sites = data.sites.filter(s => `${s.code} ${s.name} ${s.station}`.toLowerCase().includes(query.toLowerCase()))
  const years = [...new Set(data.monthly.map(m => m.month.slice(0, 4)))].sort()
  const currentYear = years.includes(year) ? year : 'All years'
  const total = (k: 'filters' | 'filters_aod' | 'filters_inv') => data.sites.reduce((sum, s) => sum + s[k], 0)
  return <>
    <ChartFrame id="availability-aeronet" title="AERONET against the filters — photometer days and filter months by site" subtitle={`Per SPARTAN site, the AERONET station within 50 km whose daily AOD covers the most filter days (Level ${data.level}). Each site has three lanes by calendar month: filters started, days with a daily direct-sun AOD, and days with an almucantar inversion (darker = more; photometer lanes as a share of the month's days). The photometer was pulled only over each site's filter span. Sun photometers retrieve in daylight and clear sky, so a cloudy or rainy month is short of AOD days even with the instrument running.`}
      provenance={`${data.source}; aeronet/stations.json, aeronet/daily/<CODE>.json and the per-filter retrieval counts from gallery/data/export_aeronet.py, packaged by export_availability.py`}
      controls={<>
        <label className="control">Search sites <input className="select" aria-label="Search AERONET sites" type="search" value={query} onChange={e => setQuery(e.target.value)} /></label>
        <Select label="Year" value={currentYear} options={['All years', ...years]} onChange={setYear} />
      </>}>
      <div className="availability-summary">
        <span><strong>{data.sites.length}</strong> SPARTAN sites with an AERONET station</span>
        <span><strong>{fmt(total('filters'))}</strong> filters at those sites</span>
        <span><strong>{fmt(total('filters_aod'))}</strong> with an AOD inside their sampling window</span>
        <span><strong>{fmt(total('filters_inv'))}</strong> with an inversion</span>
      </div>
      <AeronetLanes sites={sites} rows={data.monthly} year={currentYear} />
      <Key items={[...AERONET_LANES.map(l => ({ label: `${l.label} · ${l.unit}`, color: l.color, kind: 'square' as const })),
        { label: 'none that month, inside the site’s span', color: INK.empty, kind: 'square' }]} />
      {!sites.length && <Empty>No site matches this search.</Empty>}
    </ChartFrame>
    <ChartFrame id="availability-aeronet-stations" title="AERONET stations and coverage — the station behind each site" subtitle="The station used, its distance from the SPARTAN site, and how many of the site's filters have a retrieval inside their own sampling window (any AOD wavelength; an inversion separately), against the photometer's own days over the pulled span. Filters spread over about 8 days (older intermittent sampling) can catch an AOD on any of them." exportable={false}>
      <div className="chart-scroll" tabIndex={0} role="region" aria-label="AERONET station and coverage table"><table className="census-table availability-table"><thead><tr><th>Site</th><th>AERONET station</th><th>Distance · km</th><th>Filters</th><th>With AOD in window</th><th>With inversion</th><th>Filter span</th><th>Photometer days · AOD</th><th>Photometer days · inversion</th><th>Photometer span</th></tr></thead><tbody>
        {sites.map(s => <tr key={s.code}><th scope="row"><SiteDot site={s.code} /><strong>{s.code}</strong> <small>{s.name}</small></th><td title={s.candidates > 1 ? `${s.candidates} stations within 50 km were ranked` : undefined}>{s.station.replace(/_/g, ' ')}{s.candidates > 1 ? <small> best of {s.candidates}</small> : null}</td><td>{fmt(s.km)}</td><td>{fmt(s.filters)}</td><td>{fmt(s.filters_aod)} <small>{pctOf(s.filters_aod, s.filters)}</small></td><td>{fmt(s.filters_inv)} <small>{pctOf(s.filters_inv, s.filters)}</small></td><td title={`${s.filter_first} to ${s.filter_last}`} style={{ whiteSpace: 'nowrap' }}>{span(s.filter_first, s.filter_last)}</td><td>{fmt(s.aod_days)}</td><td>{fmt(s.inv_days)}</td><td title={`${s.daily_first} to ${s.daily_last}`} style={{ whiteSpace: 'nowrap' }}>{span(s.daily_first, s.daily_last)}</td></tr>)}
      </tbody></table></div>
      <Note summary="Coverage requires a retrieval during sampling. Bishoftu uses the Addis station 34 km away.">A filter counts as covered when at least one retrieval falls inside its local sampling window; the AERONET tab averages those retrievals. Distances are from the SPARTAN site to the station; Bishoftu (ETBI) shares the Addis Ababa station, 34 km away.</Note>
    </ChartFrame>
  </>
}
const span = (a: string | null, b: string | null) => (a && b ? `${a.slice(0, 7)} → ${b.slice(0, 7)}` : '—')
const pctOf = (n: number, of: number) => (of ? `${Math.round((100 * n) / of)} %` : '')

function AeronetLanes({ sites, rows, year }: { sites: AeronetAvailabilitySite[]; rows: AeronetData['monthly']; year: string }) {
  const byKey = useMemo(() => new Map(rows.map(r => [`${r.code}|${r.month}`, r])), [rows])
  const months = useMemo(() => {
    const ordered = rows.map(r => r.month).sort()
    return ordered.length ? calendarMonths(ordered[0], ordered[ordered.length - 1]).filter(m => year === 'All years' || m.startsWith(year)) : []
  }, [rows, year])
  const maxFilters = Math.max(1, ...rows.map(r => r.filters))
  // one row per lane, grouped by site: the site's name in the outer gutter, the lane's beside its cells
  const lanes = useMemo(() => sites.flatMap(s => {
    const group = `${s.code} · ${s.name.length > 15 ? `${s.name.slice(0, 14)}…` : s.name}`
    const first = [s.filter_first, s.daily_first].filter(Boolean).sort()[0]?.slice(0, 7) ?? ''
    const last = [s.filter_last, s.daily_last].filter(Boolean).sort().reverse()[0]?.slice(0, 7) ?? ''
    return AERONET_LANES.map(l => ({ s, l, first, last, item: { key: `${s.code}|${l.key}`, label: l.label, size: 7.5, color: INK.muted, group,
      tip: [`${s.code} · ${s.name}`, `${s.station.replace(/_/g, ' ')}, ${fmt(s.km)} km`] } as MatrixItem }))
  }), [sites])
  const items = useMemo(() => lanes.map(x => x.item), [lanes])
  if (!months.length) return <Empty>No months in this selection.</Empty>
  return <SiteMonthMatrix rows={items} months={months} colLabelPosition="top" cellWidth={[3, 30]} cellHeight={8} gap={[0.6, 1]} groupGap={9} groupLabels
    fitRows={false} cellLabels="never" ariaLabel={`${sites.length} sites by ${months.length} months: filters, daily AOD and inversion days`}
    cell={(i, month) => {
      const { s, l, first, last } = lanes[i]
      const r = byKey.get(`${s.code}|${month}`)
      if (!r && !(month >= first && month <= last)) return undefined
      const n = r?.[l.key] ?? 0
      const share = l.key === 'filters' ? Math.sqrt(n / maxFilters) : n / daysInMonth(month)
      const extra = l.key === 'filters' && r ? ` (${r.filters_aod} with an AOD in the window, ${r.filters_inv} with an inversion)` : ''
      return { fill: n ? l.color : INK.empty, opacity: n ? 0.25 + 0.75 * Math.min(1, share) : 1, tip: [`${s.code} · ${month}`, `${n} ${l.unit}${extra}`] }
    }} />
}

export function PriorCoverage({ data }: { data: NotebookAvailability }) {
  return <ChartFrame id="availability-prior-comparison" title="Prior SPARTAN–IMPROVE coverage comparison" subtitle="Saved orientation notebook table. These are the populations used in that analysis, rather than the current full network exports." exportable={false}
    about={<p>Historical analysis snapshot: SPARTAN covers the four study sites; IMPROVE covers its cleaned analysis population through July 2025. Use Filter explorer for the current exported network inventory. EC is FTIR-derived at SPARTAN and thermal-optical at IMPROVE.</p>}>
    <div className="chart-scroll" tabIndex={0} role="region" aria-label="Historical cross-network coverage"><table className="census-table availability-table"><thead><tr><th>Population</th><th>Measurement</th><th>Finite observations</th><th>Sites</th><th>First sample</th><th>Last sample</th></tr></thead><tbody>{data.orientation.map(r => <tr key={`${r.network}-${r.quantity}`}><td>{r.network === 'SPARTAN' ? 'SPARTAN · four study sites' : 'IMPROVE · cleaned snapshot'}</td><td>{r.quantity}</td><td>{fmt(r.n)}</td><td>{r.n_sites}</td><td>{r.date_min}</td><td>{r.date_max}</td></tr>)}</tbody></table></div>
    <ReadingNote>The networks are compared as separate populations, without a same-site or same-date join. Parameter-specific counts must not be summed into physical filter totals.</ReadingNote>
  </ChartFrame>
}

export function AvailabilitySources({ data }: { data: NotebookAvailability }) {
  return <ExplainOnly><div className="availability-sources"><details><summary>Notebook sources, data snapshots and counting rules</summary>
    <p>Packaged {data.generated.slice(0, 10)}. Repackaging does not refresh the underlying observations. The JSON includes each source’s SHA-256 hash.</p>
    <p><a href={dataUrl('availability.json')} download="availability.json">Download the coverage data and provenance</a></p>
    <ul>{data.sources.map(s => <li key={s.path}><span>{s.role}</span><code>{s.path}</code></li>)}</ul>
  </details></div></ExplainOnly>
}
