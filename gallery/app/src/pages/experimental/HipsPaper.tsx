import { useEffect, useMemo, useRef, type ReactNode } from 'react'
import { line } from 'd3'
import { ScatterPlot, type ScatterPoint } from '@/components/ScatterPlot'
import { BarRows } from '@/components/BarRows'
import { ChartFrame, Segmented, Select, Toggle } from '@/components/ChartFrame'
import { EquationSteps } from '@/components/FigureEquations'
import { Key } from '@/components/Key'
import { Marker } from '@/components/RefLines'
import { ScrubField } from '@/components/ScrubField'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'
import { Tex } from '@/components/Tex'
import { fmt } from '@/lib/format'
import { area, CUT, data, factors, flameResponse, soot, lossAt, modelDepth, orders, P, projection, sampleAir, screens, type Deposit, type Order, type Screen } from '@/lib/hipsPaper'
import { setThemePref, useThemePref } from '@/lib/colorTheme'
import { clumpedDeposit, omega, pixelationLimit, screenLight, twoZone, WHITE_ALPHA } from '@/lib/hipsPattern'
import { RESEARCH_SERIES } from '@/lib/palettes'
import { INK, themed } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { useImproveDensity, DensityCells } from '@/pages/hipsDensity'
import { LoadState } from '@/components/ExportState'
import { Forest, sourceOf } from './shared'
import './hipsPaper.css'

const T = String.raw
const source = sourceOf('HipsPaper')
const blue = INK.accent, gold = INK.warn, berry = INK.negative
const violet = themed(RESEARCH_SERIES[4], '#a493d6')
const num = (n: number) => n.toLocaleString('en-US')
const pct = (n: number) => fmt(n, 1) + '%'
const signed = (n: number) => (n > 0 ? '+' : '') + fmt(n, 1)
const threshold = { at: CUT, label: 'τ = 0.45', color: berry }
const parts = [
  ['air', 'Mesh effect'], ['bend', 'The bend'], ['soot', 'Flame soot'], ['flag', 'The 0.45 flag'], ['time', 'Over time'],
  ['check', 'Other instruments'], ['rules', 'Corrections'], ['test', 'Later filters'], ['trial', 'Field test'],
]
const go = (id: string) => document.getElementById('hp-' + id)?.scrollIntoView({ block: 'start' })

/** Link every control through the gallery's share state. Only offer values on the actual grid. */
function useNumber(key: string, start: number, min: number, max: number, step: number) {
  const [raw, set] = useSearchParam<string>('paper.' + key, String(start))
  const snap = (v: number) => Number.isFinite(v) ? Math.min(max, Math.max(min, +(Math.round(v / step) * step).toFixed(4))) : start
  return [snap(Number(raw)), (v: number) => set(String(snap(v)))] as const
}
function Field({ label, range, value, onChange, unit }: {
  label: string; range: [number, number, number]; value: number; onChange: (v: number) => void; unit?: string
}) {
  const [min, max, step] = range
  return <span className="control">{label}
    <ScrubField label={label} min={min} max={max} step={step} value={value} unit={unit}
      width={unit ? 112 : 79} fill={(value - min) / (max - min)} format={v => fmt(v, step < 0.1 ? 2 : step < 1 ? 1 : 0)} onChange={onChange} />
  </span>
}
function Choice({ label, name, options, selected, change }: {
  label: string; name: (s: string) => string; options: string[]; selected: string; change: (v: string) => void
}) {
  return <Segmented label={label} value={selected} options={options} onChange={change} optionLabel={name} />
}
function Aside({ title, number, children }: { title: string; number: ReactNode; children: ReactNode }) {
  return <div className="hp-aside">
    <div className="hp-tag">{title}</div><div className="hp-number">{number}</div>{children}
  </div>
}
function MathLine({ children }: { children: string }) {
  return <div className="hp-math"><Tex display>{children}</Tex></div>
}
function LineKey({ series }: { series: SweepSeries[] }) {
  return <Key items={series.map(s => ({ label: s.label, color: s.color, kind: s.line === false ? 'dot' : s.dash ? 'dash' : 'line' }))} />
}
const grid = (max: number, n = 160) => Array.from({length: n + 1}, (_, i) => i * max / n)

// The support is removed before reading. Shade only the light transmitted through the deposit.
// Changing the crop or pitch never changes the analytic, area-weighted readings.
const shade = (t: number) => 'rgb(' + [249,251,247].map(v => Math.round(v*t)).join(',') + ')'
function paintScreen(ctx: CanvasRenderingContext2D, L: number, alpha: number, h: number, screen: Screen, detail: boolean) {
  const size = ctx.canvas.width
  const { opening, support } = screenLight(L, alpha, h)
  ctx.fillStyle = shade(support)
  ctx.fillRect(0,0,size,size)
  if (alpha === 1) return
  const { pitch } = screens[screen]
  const across = pitch ? 20 * Math.sqrt(area/Math.PI) / pitch : 13.5
  const dx = size * (detail ? 5 : 1) / across
  const dy = pitch ? dx * Math.sqrt(3)/2 : dx
  const radius = Math.sqrt(h*dx*dy/Math.PI)
  const width = dx * Math.sqrt(h)
  ctx.fillStyle = shade(opening)
  ctx.beginPath()
  for (let row = -Math.ceil(size/2/dy); row <= Math.ceil(size/2/dy); row++) {
    const y = size/2 + row*dy
    const offset = pitch && row % 2 ? dx/2 : 0
    for (let x = size/2 - Math.ceil(size/2/dx + 1)*dx + offset; x < size+dx; x += dx) {
      if (pitch) {
        ctx.moveTo(x+radius,y)
        ctx.arc(x,y,radius,0,2*Math.PI)
      } else ctx.rect(x-width/2,y-width/2,width,width)
    }
  }
  ctx.fill()
}

let thickness: number[] | undefined
function Filter({ volume, ideal, deposit, screen, detail }: {
  volume: number; ideal: number; deposit: Deposit; screen: Screen; detail: boolean
}) {
  const { L, reported, tau, transmission } = sampleAir(ideal, volume, deposit)
  const canvas = useRef<HTMLCanvasElement>(null)
  const side = typeof deposit === 'string' ? 128 : 640
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    if (typeof deposit !== 'string') return paintScreen(ctx,L,deposit.alpha,deposit.h,screen,detail)
    const pixels = ctx.createImageData(side,side)
    const z = thickness ??= clumpedDeposit(P, side * side)
    for (let i = 0; i < z.length; i++) {
      const t = Math.exp(-L * (deposit === 'Uniform' ? 1 : z[i]))
      pixels.data.set([249*t, 251*t, 247*t, 255], 4*i)
    }
    ctx.putImageData(pixels, 0, 0)
  }, [L, deposit, side, screen, detail])
  return <div className="hp-filter">
    <b>{fmt(volume, 2)} m³</b>
    <canvas ref={canvas} width={side} height={side} aria-hidden="true" />
    <span>τ {fmt(tau, 3)}</span>
    <strong>{fmt(reported, 1)} <small>Mm⁻¹</small></strong>
    <span>{pct(100 * transmission)} transmitted</span>
  </div>
}

const depositTypes = ['Warren mesh','Clumped','Uniform'] as const
const screenTypes = Object.keys(screens) as Screen[]
function useMeshStudy() {
  const [kind, setKind] = useSearchParam<typeof depositTypes[number]>('paper.deposit', 'Warren mesh', depositTypes)
  const [screen, setScreen] = useSearchParam<Screen>('paper.screen', 'IMPROVE', screenTypes)
  const [alpha, setAlpha] = useNumber('alpha', WHITE_ALPHA, 1, 100, 1)
  const [custom, setCustom] = useSearchParam<string>('paper.open', 'preset')
  const open = custom === 'preset' || !Number.isFinite(+custom) ? screens[screen].open : Math.min(90, Math.max(10, Math.round(+custom*10)/10))
  const h = open/100
  const [overlay, setOverlay] = useSearchParam<string>('paper.overlay','off',['on','off'])
  return { kind, setKind, screen, setScreen, alpha, setAlpha, open, setCustom, h, overlay, setOverlay }
}
type Study = ReturnType<typeof useMeshStudy>

function Air({ study }: { study: Study }) {
  const { kind, setKind, screen, setScreen, alpha, setAlpha, open, setCustom, h, setOverlay } = study
  const [volume, setVolume] = useNumber('volume', 7.2, 1.8, 12, .05)
  const [ideal, setIdeal] = useNumber('absorption', 60, 5, 140, 1)
  const [view, setView] = useSearchParam<string>('paper.zoom', '5× detail', ['5× detail','Whole filter'])
  const mesh = kind === 'Warren mesh'
  const deposit: Deposit = kind === 'Warren mesh' ? { alpha, h } : kind
  const uniform = deposit === 'Uniform' || (mesh && alpha === 1)
  const a = sampleAir(ideal, 1.8, deposit), b = sampleAir(ideal, volume, deposit)
  const gap = Math.max(0, 100 * (1 - b.reported/a.reported))
  const { opening, support } = screenLight(b.L, alpha, h)
  const light = pct(100 * b.transmission)
  const filter = { ideal, deposit, screen, detail: view === '5× detail' }
  const reset = () => {
    setVolume(7.2); setIdeal(60); setKind('Warren mesh'); setView('5× detail')
    setScreen('IMPROVE'); setAlpha(WHITE_ALPHA); setCustom('preset'); setOverlay('off')
  }
  const point = (x: number, model: Deposit, name: string) => {
    if (x === 0) return { x, y: ideal, tip: [name, 'Zero-volume limit', fmt(ideal,1) + ' Mm⁻¹'] }
    const v = sampleAir(ideal, x, model)
    return { x, y: v.reported, tip: [name + ' · ' + fmt(x,2) + ' m³ of air', 'τ = ' + fmt(v.tau,3), 'Reported ' + fmt(v.reported,2) + ' Mm⁻¹'] }
  }
  const series: SweepSeries[] = [
    { id: 'fixed', label: 'Absorption in air', color: INK.muted, dash: '5 4', marks: false, points: [0,12].map(x => ({ x, y: ideal })) },
    { id: 'read', label: kind, color: INK.good, width: 2.8, marks: false, points: grid(12,120).map(x => point(x,deposit,kind)) },
    { id: 'filters', label: 'Two samples', color: berry, r: 5, line: false, points: [1.8, volume].map(x => point(x,deposit,kind)) },
  ]
  if (mesh) series.splice(1,0,{ id:'clumped', label:'Clumped', color:violet, dash:'4 3', marks:false,
    points:grid(12,120).map(x => point(x,'Clumped','Clumped')) })
  const steps: [string,string,string,string][] = [
    ['Load the filter', T`L=\frac{B_0 V}{100A}`, 'B₀ is ideal absorption per unit air. A is the exposed area in cm².', fmt(ideal,0) + ' Mm⁻¹ × ' + fmt(volume,2) + ' m³ ÷ (100 × ' + area + ' cm²) gives L = ' + fmt(b.L,4) + ' after unit conversion.'],
  ]
  if (mesh) steps.push(
    ['Keep the mean load fixed', T`\omega=1+h(\alpha-1)`, 'h is the area fraction above openings. The deposit there is α times thicker than over the supports.', 'h = ' + fmt(h,3) + ' and α = ' + alpha + ' give ω = ' + fmt(omega(alpha,h),3) + '. All three are dimensionless.'],
    ['Transmit light in each zone', T`T_o=e^{-\alpha L/\omega},\quad T_s=e^{-L/\omega}`, 'Each zone transmits light according to its own optical depth.', 'Openings transmit ' + pct(100*opening) + ' and supports transmit ' + pct(100*support) + ' of the incident light.'],
    ['Average light before taking the log', T`\tau=-\ln[hT_o+(1-h)T_s]`, 'White et al. (2025), Eq. 15. Only infinite contrast gives a hard limit of −ln(1−h). At finite α both zones keep darkening.', 'Mean transmission ' + light + ' gives dimensionless τ = ' + fmt(b.tau,4) + '.'],
  )
  else steps.push(['Average light across the deposit', uniform ? T`\tau=-\ln(e^{-L})=L` : T`\tau=-\ln E[e^{-X}]=\frac{L}{1+L/p}`, uniform ? 'All rays cross the same thickness.' : 'Local depths X come from a Poisson count of clumps with exponentially distributed depths. Here p = 2.2596.', 'Transmission ' + light + ' gives dimensionless τ = ' + fmt(b.tau,4) + '.'])
  steps.push(['Read the absorption back', T`B=\frac{100A\tau}{V}`, 'This reverses the conversion from reported absorption to optical depth in equation 1.', '100 × ' + area + ' × ' + fmt(b.tau,4) + ' ÷ ' + fmt(volume,2) + ' gives ' + fmt(b.reported,2) + ' Mm⁻¹.'])

  return <ChartFrame id="hp-air" title="01   ·   Sample the same air twice" source={source('Air')}
    evidence="Model experiment · identical air, 3.53 cm² deposits · the discs illustrate transmission"
    controls={<>
      <Segmented label="Deposit" options={depositTypes} value={kind} onChange={setKind} optionLabel={s=>s} />
      <Field label="Second volume" value={volume} onChange={setVolume} unit="m³" range={[1.8,12,.05]} />
      <Field label="Air absorption" value={ideal} onChange={setIdeal} unit="Mm⁻¹" range={[5,140,1]} />
      <button className="btn quiet" onClick={reset}>Reset example</button>
    </>}
    equations={<EquationSteps context={(mesh ? 'White et al. (2025) · ' + screen + ' geometry' : kind + ' deposit') + ' · second filter'} steps={steps} />}>
    {mesh && <div className="hp-options hp-screen">
      <Segmented label="Screen" options={screenTypes} value={screen} optionLabel={s=>s} onChange={s=>{ setScreen(s); setCustom('preset') }} />
      <Field label="Open area" value={open} onChange={v=>setCustom(String(v))} unit="%" range={[10,90,.1]} />
      <Field label="Contrast α" value={alpha} onChange={setAlpha} range={[1,100,1]} />
      <Segmented label="View" options={['5× detail','Whole filter']} value={view} onChange={setView} />
    </div>}
    <div className="hp-air">
      <div className="hp-samples">
        <Filter {...filter} volume={1.8} /><Filter {...filter} volume={volume} />
        <div className="hp-delta" aria-live="polite">{gap < .00001 ? 'Both filters give the same reading' : 'The second filter reads ' + (gap < .05 ? '<0.1%' : pct(gap)) + ' lower'}</div>
      </div>
      <div><SweepPlot series={series} xLabel="Volume sampled (m³)" yLabel="Absorption (Mm⁻¹)" yDomain={[0,ideal*1.12]}
        xDomain={[0,12]} height={248} minWidth={190} /><LineKey series={series} /></div>
    </div>
    {mesh ? <>
      <div className="hp-mesh">
        <div>
          <div className="hp-tag">Through the second filter</div>
          <div className="hp-row"><span><i style={{background:shade(opening)}} />Above openings · {pct(open)} of area</span><b>{pct(100*opening)} through</b></div>
          <div className="hp-row"><span><i style={{background:shade(support)}} />Above supports · {pct(100-open)} of area</span><b>{pct(100*support)} through</b></div>
          <div className="hp-row"><span><i style={{background:shade(b.transmission)}} />Whole deposit</span><b>{light} through</b></div>
        </div>
        <div>
          <h3>How the mesh changes the reading</h3>
          <p>{uniform ? 'At α = 1 both zones collect the same load per unit area. The pattern disappears and both readings recover the absorption in air.' :
            <>The deposit over the openings is {alpha}× as thick. The thinner patches over the supports cover <b>{pct(100-open)}</b> of the area but pass <b>{pct(100*(1-h)*support/b.transmission)}</b> of the transmitted light.</>} HIPS averages that light before taking the logarithm.</p>
        </div>
      </div>
      <p className="hp-take"><strong>{open !== screens[screen].open ? 'Custom open area. ' : ''}{screen} geometry.</strong>{' '}
        {screen === 'IMPROVE' ? <>Warren White and colleagues suggest α = 10 for the 63.8% open screen. Set α to 1 to remove the pattern.</> :
          screen === 'CSN' ? <>The CSN screen is 28.3% open. The standard sampler shows a nearly even deposit. Try α = 1.</> :
          <>The square grid in Oxford et al. (2026), Fig. S7, suggests 15–23% thin lines. We use 81% open as a scenario. The actual support geometry and contrast in Addis remain unverified.</>}{' '}
        These illustrations hold area fixed across screens. The mesh and clumped curves are alternative models. <a href="https://doi.org/10.1080/10962247.2024.2442634">White et al. (2025), Eq. 15 and Table 2</a>.</p>
      <button type="button" className="btn hp-compare" onClick={() => { setOverlay('on'); go('bend') }}>Compare this mesh with IMPROVE data ↓</button>
    </> : <p className="hp-take"><strong>Compare the three deposits.</strong> Thick patches block most of the light early. As more particles accumulate, clear patches dominate the transmitted light. A uniform filter keeps the same absorption per cubic metre.</p>}
  </ChartFrame>
}

const names: Record<string,string> = { linear:'Proportional', hyper:'Hyperbola', gamma:'Logarithmic', raw:'Reported HIPS', full:'Full inverse', step:'Step', excess:'Continuous', FTIR:'FTIR EC', HIPS:'Reported HIPS', OD650:'OD at 650 nm', 'b650 x V':'UV–Vis × V' }
const colour = (id: string) => ({ hyper: INK.good, gamma: violet, linear: INK.axis, raw: INK.axis, HIPS: blue, full: blue, step: berry, excess: INK.good, FTIR: gold }[id] ?? violet)
const label = (k: string) => names[k] ?? k
// Hold the hyperbola's low-load slope fixed to isolate the effect of the deposit shape.
// This is a sensitivity curve. No parameters or prediction scores are fitted to the medians.
const initialSlope = data.fits.find(f=>f.id === 'hyper')!.a
const lastBin = data.medians[data.medians.length-1]
function Bend({ study }: { study: Study }) {
  const { open, screen, h, alpha, setKind, overlay, setOverlay } = study
  const compare = overlay === 'on'
  const meshAt = (m: number) => twoZone(initialSlope*m,alpha,h)
  const settings = screen + ' · ' + pct(open) + ' open · α = ' + alpha
  const [counts, setCounts] = useSearchParam<string>('paper.counts', 'on', ['on','off'])
  const {data: density, error} = useImproveDensity(counts === 'on')
  const matching = density?.samples === 347936 && density.loading.inside === 347936
  const [view, setView] = useSearchParam<string>('paper.range', 'Medians', ['Medians','Extrapolate'])
  const [sample, setSample] = useSearchParam<string>('paper.score','All loads',['All loads','≥20 µg'])
  const end = view === 'Extrapolate' ? 130 : 45
  const series: SweepSeries[] = data.fits.map(f => ({
    id: f.id, label: label(f.id), color: colour(f.id), dash: f.id === 'hyper' ? undefined : f.id === 'gamma' ? '6 3' : '2 4',
    width: 2.4, marks: false, points: grid(end).map(x => ({ x, y: modelDepth(f,x) })),
  }))
  if (compare) series.push({ id:'screen', label:'Mesh scenario', color:gold, marks:false, width:2.6,
    points:grid(end).map(x=>({x, y:meshAt(x), tip:[settings, fmt(x,2) + ' µg TOR carbon', 'Mesh scenario τ = ' + fmt(meshAt(x),3)]})) })
  series.push({ id: 'observed', label: '17 group medians', line: false, color: INK.text, r: 4,
    points: data.medians.map(d => ({ x:d.m, y:d.tau, tip:[num(d.n) + ' filter pairs','Median EC mass ' + fmt(d.m,2) + ' µg','Median τ ' + fmt(d.tau,3), ...(compare ? ['Mesh at this mass τ = ' + fmt(meshAt(d.m),3)] : [])] })) })
  return <ChartFrame id="hp-bend" title="02   ·   Does the response have a ceiling?" source={source('Bend')}
    evidence="Figure 1A · IMPROVE 2005–2025 · 347,936 pairs at 210 sites · grouped by previous thermal EC mass"
    controls={<>
      <Toggle label="Mesh scenario" checked={compare} onChange={v=>setOverlay(v ? 'on' : 'off')} />
      <Toggle label="Filter counts" checked={counts === 'on'} onChange={v => setCounts(v ? 'on' : 'off')} />
      <Segmented label="Curve range"  options={['Medians','Extrapolate']} value={view} onChange={setView} />
      <Segmented label="Score" options={['All loads','≥20 µg']} value={sample} onChange={setSample} />
    </>}
    equations={<EquationSteps context="Figure 1A · equation 2 · the three fitted curves have separate slopes" steps={[
      ['Convert the companion filter to mass', T`M=C_{\rm TOR} V_Q,\qquad L=aM`, 'TOR is thermal–optical reflectance. Its quartz sample can have a different volume than the PTFE sample.', 'µg/m³ × m³ gives µg. Multiplying by a in µg⁻¹ gives unitless L.'],
      ['Compare the fitted curves', T`\tau_H=\frac{L}{1+L/p},\qquad \tau_G=\nu\ln(1+L/\nu)`, 'The hyperbola approaches p. The logarithmic fit continues increasing. For the proportional model τ = L.', 'Both curves give dimensionless τ. For the hyperbola a = 0.037213 µg⁻¹ and p = 2.25957. For the logarithmic curve a = 0.037597 µg⁻¹ and ν = 0.95941.'],
      ...(compare ? [[ 'Carry over the mesh', T`\tau_W=-\ln(h e^{-\alpha L/\omega}+(1-h)e^{-L/\omega})`, 'Use the hyperbola’s initial slope and ω = 1 + h(α − 1). The mesh scenario is excluded from all prediction scores.', settings + '. At ' + fmt(lastBin.m,2) + ' µg, L = ' + fmt(initialSlope*lastBin.m,3) + ' gives dimensionless τ = ' + fmt(meshAt(lastBin.m),3) + '.' ] as [string,string,string,string]] : []),
      ['Score withheld sites', T`E=\frac1n\sum_i|\ln(\widehat{\tau}_i/\tau_i)|`, 'Each site is withheld once in ten folds. Individual absolute log errors are pooled across folds.', 'Predicted and measured depths form a ratio. The mean log error is unitless.'],
    ]} />}>
    <div className="hp-pair"><div>
      <SweepPlot series={series} height={310} xLabel="TOR carbon on quartz (µg)" yLabel="Optical depth, τ"
        minWidth={200} xDomain={[0,end]} include={[0]}
        background={({x,y,iw,ih}) => counts === 'on' && matching && 'invert' in x &&
          <svg width={iw} height={ih} overflow="hidden" opacity={0.72}>
            <DensityCells grid={density.loading} x={x} y={y} color={blue} />
          </svg>}
        xMarkers={end > 45 ? [{ at: data.medians[16].m, label:'Last median' }] : []}
        yMarkers={end > 45 ? [{ at:P, label:'Fitted p', color:INK.good }] : []} />
      <LineKey series={series} />
      {counts === 'on' && (matching
        ? <p className="hp-small">Darker cells contain more filters on a log count scale. Each cell covers 1 µg × 0.04 τ within the displayed range.</p>
        : <LoadState what="the IMPROVE density grid" error={error || (density ? 'The count grid differs from the paper cohort.' : '')} />)}
    </div>
    <Aside title="Prediction at withheld sites" number={sample === 'All loads' ? '347,936 filters' : '17,112 filters'}>
      <div className="hp-small">Mean absolute log error · lower is better</div>
      {data.fits.map(f => <div key={f.id} className="hp-row"><span>{label(f.id)}</span><b>{fmt(sample === 'All loads' ? f.all : f.heavy,4)}</b></div>)}
      <p>Choose <b>Extrapolate</b> to see the curves separate beyond the dots. The largest median is only 0.94. Individual readings exceeded the fitted 2.26 asymptote on 207 occasions.</p>
    </Aside></div>
    {compare && <div className="hp-compare-note">
      <div className="hp-options">
        <strong>Mesh scenario · {settings}</strong>
        <button type="button" className="btn quiet" onClick={() => { setKind('Warren mesh'); go('air') }}>↑ Adjust mesh</button>
      </div>
      <p>At the largest median mass ({fmt(lastBin.m,2)} µg), this screen gives <b>τ = {fmt(meshAt(lastBin.m),3)}</b>. The observed median was <b>{fmt(lastBin.tau,3)}</b> across {num(lastBin.n)} pairs. The curve borrows the hyperbola’s initial slope to isolate the effect of geometry and contrast. It has no prediction score.</p>
      <p>If all particles landed above openings, τ would approach {fmt(pixelationLimit(h),3)}. With finite contrast, even the thinner regions keep darkening.</p>
    </div>}
    <p className="hp-take">The observations support a bend. Both curved models predict held-out sites about equally well, so the data leave the physical limit open.</p>
  </ChartFrame>
}

/** Illustrate the two independent measurements. The disc shade encodes t/(1−r),
 * not the photographed colour of a filter. Quartz EC has no optical shade. */
function SootPair({ row }: { row: typeof soot.pairs[number] }) {
  return <div className="hp-apparatus">
    <div>
      <svg viewBox="0 0 80 80" aria-hidden="true">
        <path d="M24 5h32v9H24zM29 15h22v6H29z" fill="currentColor" />
        <path d="M33 23C18 43 44 49 39 64C59 43 51 32 47 23Z" fill="#e47923" />
        <path d="M37 23C29 36 45 44 42 51C49 36 43 33 43 23Z" fill="#ffdb78" />
        <path d="M35 23Q40 40 45 23" fill="#fff9e2" />
        {[[24,47,2],[31,58,2.4],[46,67,2],[56,51,2.8],[37,74,2.3],[24,68,1.6],[53,61,1.3],[58,72,1.9]].map(([x,y,r])=>
          <circle key={y} cx={x} cy={y} r={r} fill="currentColor" />)}
      </svg>
      <div><div className="hp-tag">UBC · flame soot</div>
        An inverted diffusion flame produced carbon-rich particles. Two filters collected them at the same time.</div>
    </div>
    <div>
      <svg viewBox="0 0 80 80" aria-hidden="true">
        <circle cx="40" cy="40" r="33" fill="#fff" stroke={INK.axis} />
        <circle cx="40" cy="40" r="29" fill={shade(Math.exp(-row.tau))} />
        <path d="M1 40h38M34 36l5 4-5 4" stroke="#ea5b45" strokeWidth="2.5" fill="none" />
      </svg>
      <div><div className="hp-tag">PTFE · HIPS</div>
        <b>τ = {fmt(row.tau,3)}</b>
        <span>Reflected and transmitted light at 633 nm</span></div>
    </div>
    <div>
      <svg viewBox="0 0 80 80" aria-hidden="true">
        <circle cx="40" cy="40" r="33" fill="#fff" stroke={INK.axis} />
        <circle cx="40" cy="40" r="29" fill="#d4dedf" />
        <circle cx="48" cy="36" r="12" stroke="#395361" fill="#f5f8f9" strokeDasharray="3 2" strokeWidth="1.6" />
      </svg>
      <div><div className="hp-tag">Quartz · TOR</div>
        <b>{fmt(row.ec,3)} µg/cm²</b>
        <span>Elemental carbon measured on a filter punch</span></div>
    </div>
  </div>
}

function FlameSoot({ study }: { study: Study }) {
  const { pairs, fit } = soot
  const [rank, setRank] = useNumber('sootPair', pairs.length, 1, pairs.length, 1)
  const [yView, setYView] = useSearchParam<string>('paper.sootY','Optical depth',['Optical depth','Per unit EC'])
  const [baseline, setBaseline] = useSearchParam<string>('paper.sootCompare','IMPROVE p',['IMPROVE p','Warren mesh'])
  const mesh = baseline === 'Warren mesh' ? { h:study.h, alpha:study.alpha } : undefined
  const row = pairs[rank-1]
  const perEC = yView === 'Per unit EC'
  const read = (ec:number, t:number) => !perEC ? t : ec === 0 ? 100*fit.a : 100*t/ec
  const unit = perEC ? ' m²/g' : ''
  const response = flameResponse(row.ec,mesh)
  const compareLabel = mesh ? 'Mesh · ' + pct(100*mesh.h) + ' open · α ' + mesh.alpha : 'IMPROVE p = ' + fmt(P,2)
  const points = useMemo<ScatterPoint[]>(()=>pairs.map((r,i)=>({
    x:r.ec, y:perEC ? 100*r.tau/r.ec : r.tau, key:r.id, color:INK.text, r:5, opacity:1,
    tip:['Pair ' + (i+1) + ' · ' + r.id, 'Quartz EC ' + fmt(r.ec,3) + ' µg/cm²',
      'PTFE τ ' + fmt(r.tau,3), 'Apparent MAC ' + fmt(100*r.tau/r.ec,2) + ' m²/g', 'Select to inspect this pair'],
  })),[pairs,perEC])
  const lineAt = grid(26).map(ec=>({ ec, ...flameResponse(ec,mesh) }))
  const selected = (tau:number) => fmt(read(row.ec,tau),perEC ? 2 : 3) + unit
  const ratio = 100*(1-response.compare/row.tau)
  const steps: [string,string,string,string][] = [
    ['Read the PTFE filter', T`\tau=\ln\!\frac{1-r}{t}`, 'HIPS measures calibrated reflectance r and transmittance t. The workbook gives τ directly. The PTFE illustration uses the effective light ratio.', 'τ = ' + fmt(row.tau,4) + ' implies t/(1−r) = ' + pct(100*Math.exp(-row.tau)) + '. Both are dimensionless.'],
    ['Use the paired quartz result', T`\mathrm{MAC}_{\rm app}=\frac{100\,\tau}{E}`, 'E is the TOR elemental carbon per unit area. The paired filters can differ, so this is an apparent mass absorption cross-section.', '1 µg/cm² = 0.01 g/m². 100 × ' + fmt(row.tau,4) + ' ÷ ' + fmt(row.ec,4) + ' gives ' + fmt(100*row.tau/row.ec,2) + ' m²/g.'],
    ['Fit the soot response', T`L=aE,\quad \hat\tau=L/(1+L/p)`, 'Minimize squared log errors on the 12 pairs. The two fitted coefficients describe this curve within the measured range.', 'a = ' + fmt(fit.a,5) + ' cm²/µg × ' + fmt(row.ec,3) + ' µg/cm² gives L = ' + fmt(response.L,3) + '. With p = ' + fmt(fit.p,2) + ', fitted τ = ' + fmt(response.fitted,3) + '.'],
    mesh ? ['Apply the screen to the same load', T`\hat\tau_W=-\ln[h e^{-\alpha L/\omega}+(1-h)e^{-L/\omega}]`, 'Use ω = 1 + h(α − 1) and the screen settings in chapter 1. The laboratory screen is unknown.', compareLabel + ' gives dimensionless τ = ' + fmt(response.compare,3) + '.']
      : ['Change only the bend', T`\hat\tau_I=L/(1+L/p_I)`, 'Keep the laboratory starting slope and substitute the IMPROVE value for p. This tests how the field bend would behave on soot.', 'L = ' + fmt(response.L,3) + ' and pᵢ = ' + fmt(P,4) + ' give dimensionless τ = ' + fmt(response.compare,3) + '.'],
    ['Check proportionality separately', T`\ln\tau=c+b\ln(E/E_0)`, 'A slope of one would mean proportional response. The interval resamples pairs and omits systematic calibration uncertainty.', 'E₀ = 1 µg/cm². The unitless log slope is ' + fmt(fit.slope,3) + ' (95% pair bootstrap ' + fmt(fit.lo95,3) + '–' + fmt(fit.hi95,3) + ', ' + num(fit.replicates) + ' draws).'],
  ]

  return <ChartFrame id="hp-soot" title="03   ·   Can HIPS read above 2.26?" source={source('FlameSoot')}
    evidence="Figure 3B · flame-soot calibration · 12 paired loadings · UBC and UC Davis"
    controls={<>
      <Field label="Pair by EC" value={rank} onChange={setRank} range={[1,pairs.length,1]} />
      <Segmented label="Show" options={['Optical depth','Per unit EC']} value={yView} onChange={setYView} />
      <Segmented label="Compare" options={['IMPROVE p','Warren mesh']} value={baseline} onChange={setBaseline} optionLabel={s=>s} />
    </>}
    equations={<EquationSteps context={'Jeronimo · pair ' + row.id + ' · ' + compareLabel} steps={steps} />}>
    <SootPair row={row} />
    <div className="hp-pair"><div>
      <ScatterPlot points={points} xLabel="Quartz EC (µg/cm²)" yLabel={perEC ? 'Apparent MAC (m²/g)' : 'HIPS optical depth, τ'}
        xDomain={[0,26]} yDomain={[0,perEC ? 13 : 3]} nice={false} minSide={145} height={300} note={false}
        onPick={p=>setRank(pairs.findIndex(r=>r.id===p.key)+1)}
        under={({x,y,iw})=><>
          {!perEC && <Marker orient="h" at={y(P)} from={0} to={iw} color={INK.axis} label="IMPROVE p = 2.26" labelSide="left" />}
          {(['fitted','compare'] as const).map(k=><path key={k} fill="none" stroke={k==='compare' ? gold : INK.good}
            strokeDasharray={k==='compare' ? '6 4' : undefined} strokeWidth={2.5}
            d={line<typeof lineAt[number]>().x(d=>x(d.ec)).y(d=>y(read(d.ec,d[k])))(lineAt) ?? ''} />)}
          <circle cx={x(row.ec)} cy={y(read(row.ec,row.tau))} r={9} fill="none" stroke={blue} strokeWidth={2.2} />
        </>} />
      <Key items={[{label:'Lab pairs',kind:'dot',color:INK.text},{label:'Soot fit',kind:'line',color:INK.good},{label:compareLabel,kind:'dash',color:gold}]} />
      <p className="hp-small">Select a dot or change the pair number. The discs are diagrams. PTFE shading shows the effective light ratio exp(−τ).</p>
    </div>
    <div className="hp-aside" aria-live="polite">
      <div className="hp-tag">Pair {rank} of {pairs.length} · {row.id}</div>
      <h3>{perEC ? 'Apparent absorption per gram' : 'Optical depth at this loading'}</h3>
      <div className="hp-row"><span>Measured</span><b>{selected(row.tau)}</b></div>
      <div className="hp-row"><span>Soot fit</span><b>{selected(response.fitted)}</b></div>
      <div className="hp-row"><span>{mesh ? 'Mesh scenario' : 'With IMPROVE p'}</span><b>{selected(response.compare)}</b></div>
      <p><b>{pct(Math.abs(ratio))} {ratio >= 0 ? 'below' : 'above'} the measurement.</b> The dashed curve keeps the soot fit’s initial slope and {mesh ? 'uses the chapter 1 pattern as a scenario. The lab screen is unknown.' : 'changes only p to 2.26.'}</p>
    </div></div>
    <p className="hp-take"><strong>The darkest pair reached τ = {fmt(pairs[pairs.length-1].tau,2)}.</strong> That rules out 2.26 as a universal HIPS ceiling. The soot response bends slightly. A proportional response would have a log slope of 1. Here it is {fmt(fit.slope,3)} (95% interval {fmt(fit.lo95,3)}–{fmt(fit.hi95,3)}). The experiment changes the aerosol and sampling conditions together, so it cannot isolate the mesh effect.</p>
    <details className="hp-details hp-soot-source"><summary>How the flame test works and where the data came from</summary>
      <p>In a diffusion flame, fuel and air meet as they burn. Incomplete combustion produces soot particles. The researchers varied the amount collected on each pair to test the response to one aerosol over a wide range of loadings. The HIPS laser read the PTFE after sampling. The quartz analysis measured elemental carbon independently by heating a punch and tracking reflectance.</p>
      <p>We used all 12 complete HIPS and TOR pairs from <a href={'https://doi.org/' + soot.doi}>Matthew Jeronimo’s 2019 dataset</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). The 49 field rows lack paired EC. The curves and bootstrap are our reanalysis of the full-precision workbook. The original <a href="https://doi.org/10.1016/j.atmosenv.2020.117300">Jeronimo et al. study</a> evaluated image-based reflectance.</p>
    </details>
  </ChartFrame>
}


function Flag() {
  const [chosen,setChosen] = useSearchParam<Order>('paper.order','csn',Object.keys(orders).filter(k => k !== 'prev'))
  const [tau,setTau] = useNumber('depth',CUT,.20,.80,.01)
  const series: SweepSeries[] = (['prev',chosen] as const).map((k,i) => {
    const points = data.loss[k].points.filter(v => v.x >= .07 && v.x <= .86)
    if (points[points.length - 1].x < .8) points.push({x: .8, y: lossAt(k,.8)!})
    return { id:k, label:orders[k], color:i ? berry : INK.good, width:2,
      marks:k !== 'csn', points:points.map(v => ({...v,tip:[orders[k],'Median τ ' + fmt(v.x,3),'Response loss ' + pct(v.y)]})) }
  })
  const keys = ['prev',chosen] as const
  const dots: SweepSeries[] = keys.map((k,i) => ({id:'at-'+k, label:orders[k], color:series[i].color, line:false, r:5,
    points:[{x:tau,y:lossAt(k,tau),tip:[orders[k], 'τ ' + fmt(tau,2), 'Loss ' + pct(lossAt(k,tau)!)]}]}))
  return <ChartFrame id="hp-flag" title="04   ·   How much signal is lost at 0.45?" source={source('Flag')}
    evidence="Figure 1B · relative to light filters · select a point or drag the optical depth"
    controls={<>
      <Select label="Compare with" value={chosen} options={Object.keys(orders).filter(k => k !== 'prev')} optionLabel={k => orders[k as Order]} onChange={v => setChosen(v as Order)} />
      <Field label="Probe τ" value={tau} onChange={setTau} range={[.2,.8,.01]} />
      <button className="btn quiet" onClick={() => setTau(CUT)}>Return to 0.45</button>
    </>}
    equations={<EquationSteps context={'Table 2 · previous TOR vs ' + orders[chosen] + ' · τ = ' + fmt(tau,2)} steps={[
      ['Normalize the group response', T`R_j=\frac{\mathrm{median}(\tau)_j}{\mathrm{median}(M)_j},\qquad D_j=1-\frac{R_j}{R_0}`, 'R₀ is the count-weighted mean response in groups with median τ from 0.07 to 0.20. The medians are computed separately.', 'Each R has units µg⁻¹. Dividing them gives a fraction. Multiply D by 100 for percent loss.'],
      ['Use collocated CSN measurements', T`R=B_{\rm CSN}/B_{\rm IMPROVE},\qquad D=1-0.958/R`, 'CSN uses 200-pair moving medians ordered by same-day TOR. Interpolate the absorption ratio before inverting it.', 'Mm⁻¹ divided by Mm⁻¹ gives a ratio. 0.958 is the light-filter reference for these pairs.'],
      ['Compare with the model', T`D_{\rm model}=1-\tau/L=\tau/p`, 'This reference is the tangent at zero loading. The two empirical comparisons use real light filters, which may already underrespond.', 'At τ = ' + fmt(tau,2) + ' and p = 2.2596 the model gives ' + pct(100*tau/P) + '.'],
    ]} />}>
    <div className="hp-pair"><div>
      <SweepPlot series={[...series,...dots]} xLabel="IMPROVE optical depth, τ" yLabel="Relative loss (%)" height={295}
        xDomain={[.05,.87]} minWidth={190} reference={0} xMarkers={[{ at:tau,label:fmt(tau,2),color:INK.text }]}
        onPoint={(_,p) => setTau(Number(p.x))} />
      <LineKey series={series} />
    </div><Aside title={'Loss at τ = ' + fmt(tau,2)} number={pct(lossAt('prev',tau)!)}>
      {keys.map(k => <div key={k} className="hp-row"><span>{orders[k]}{tau === CUT && <small>90% interval {fmt(data.loss[k].lo,1)}–{fmt(data.loss[k].hi,1)}%</small>}</span><b>{pct(lossAt(k,tau)!)}</b></div>)}
      <p>{chosen === 'csn' ? 'The second curve uses 2,350 collocated Chemical Speciation Network pairs from four cities. The two samplers provide different comparisons.' :
        chosen === 'tau' ? 'Sorting on the optical response itself also sorts on its errors. That can hide a decline.' :
        'Ordering filters by ' + (chosen === 'neigh' ? 'the mean mass on the two adjacent dates' : 'their own thermal EC mass') + ' changes which filters contribute to each median.'}</p>
    </Aside></div>
    <p className="hp-take">The 0.45 flag marks a level worth reviewing. The decline starts earlier. Try <b>HIPS itself</b> to see how grouping can conceal it. The probe changes this graph only.</p>
  </ChartFrame>
}


function Time() {
  const [group, setGroup] = useSearchParam<string>('paper.period','same sites',['all areas','standard','same sites'])
  const [season, setSeason] = useSearchParam<string>('paper.season','2017–25',['2008–16','2017–25'])
  const r = data.periods.filter(d => d.group === group)
  const c = data.contrast
  const matched = data.seasonal.filter(d => d.start === parseInt(season))
  return <ChartFrame id="hp-time" title="05   ·   Did the response change over time?" source={source('Time')}
    evidence="Sections S1 and S3 · the period comparison and the seasonal comparison answer different questions"
    controls={<>
      <Choice label="Period comparison" options={['all areas','standard','same sites']} selected={group} change={setGroup}
        name={k => k === 'same sites' ? 'Same 153 sites' : k === 'standard' ? '3.53 cm² only' : 'All areas'} />
      <Segmented label="Seasonal comparison" value={season} onChange={setSeason} options={['2008–16','2017–25']} />
    </>}
    equations={<EquationSteps context="Two comparisons · different reference groups" steps={[
      ['Difference at a fixed optical depth', T`\Delta=100[D_{\rm late}(0.45)-D_{\rm early}(0.45)]`, 'Each period uses its own light-filter reference and the previous TOR ordering. Paired resampling keeps each selected site in both periods.', pct(r[1].loss) + ' minus ' + pct(r[0].loss) + ' is a change of ' + signed(r[1].loss-r[0].loss) + ' percentage points.'],
      ['Match the same mass, site and year', T`d_i=\overline{\ln(\tau/M)}_{\rm Jul–Oct}-\overline{\ln(\tau/M)}_{\rm Nov–Jun}`, 'The two seasonal means are calculated in the same narrow mass interval, at the same site, in the same year.', 'Taking the difference of logs gives a log ratio. Both use the same mass unit.'],
      ['Combine the matched cells', T`100\left[\exp\left(\frac{\sum_i w_i d_i}{\sum_i w_i}\right)-1\right]`, 'Each weight is the smaller of the two seasonal counts in the cell.', 'The answer is a percent change in response relative to November–June. Negative values indicate lower July–October response.'],
    ]} />}>
    <div className="hp-halves">
      <div><h3>Loss at τ = 0.45</h3>
        <BarRows rows={r.map((d,i) => ({key:String(d.start),label:i ? '2017–25':'2008–16', value:d.loss, color:i ? berry:blue, valueLabel:pct(d.loss),
          tip:[d.start + '–' + (d.start+8),num(d.n) + ' filters · ' + d.sites + ' sites',pct(d.loss) + ' relative loss']}))}
          domain={[0,30]} format={pct} rowHeight={46} barHeight={23} axis={{label:'Response loss (%)', ticks:4}} />
        <p><b>{signed(r[1].loss-r[0].loss)} percentage points.</b> {group === 'same sites'
          ? 'The 90% interval runs from +' + fmt(c.lo,1) + ' to +' + fmt(c.hi,1) + ' points. ' + c.n + ' of 500 paired site resamples covered both estimates.'
          : 'Restrict the samples to 153 common sites to hold site membership and deposit area constant.'}</p>
      </div>
      <div><h3>July–October versus November–June</h3>
        <Forest rows={matched.map(d => ({key:d.mass, label:d.mass + ' µg', color: INK.good,
          values:{effect:{v:d.value,lo:d.lo,hi:d.hi}},tip:[d.mass + ' µg · ' + d.sites + ' sites',pct(d.value) + ' change','90% interval ' + pct(d.lo) + ' to ' + pct(d.hi)]}))}
          labelWidth={74} rowHeight={26} panels={[{key:'effect',label:'Matched change (%)',ref:0,domain:[-12,14]}]} />
        <p>At 15–40 µg, response changed by <b>{pct(matched[2].value)}</b> after matching site, year and EC mass. The 90% interval crosses zero. Only {matched[3].sites} sites overlap in the heaviest band.</p>
      </div>
    </div>
    <details className="hp-details">
      <summary>Compare the pooled seasonal fits before matching · Figure 3A</summary>
      <Forest rows={data.pooled.map(d => ({key:d.start + d.group, label:(d.start === 2008 ? '2008–16 ' : '2017–25 ') + d.group,
        color:d.group === 'Jul–Oct' ? berry : blue, values:{p:{v:d.v,lo:d.lo,hi:d.hi}},
        tip:[d.start + '–' + (d.start+8) + ' · ' + d.group, num(d.n) + ' filters', 'p = ' + fmt(d.v,2), '90% interval ' + fmt(d.lo,2) + ' to ' + fmt(d.hi,2)]}))}
        labelWidth={112} rowHeight={32} panels={[{key:'p',label:'Fitted asymptote p',domain:[0,7]}]} />
      <p>The pooled 2017–25 fits give p = 1.42 in July–October and 3.20 in November–June. Smaller p means more curvature for a fixed initial slope. The matched plot above asks a narrower question about the same mass at the same sites.</p>
    </details>
    <p className="hp-take">The period difference persists on common sites. These observations cannot distinguish changes in instruments, sampling or aerosol composition. Calendar months alone do not identify fire exposure.</p>
  </ChartFrame>
}

function Check() {
  const [view,set] = useSearchParam<string>('paper.instrument','Addis Ababa',['Addis Ababa','Delhi','UV–Vis'])
  const uv = view === 'UV–Vis'
  const rows = uv ? data.uv : data.monitors.filter(r => r.site === (view === 'Delhi' ? 'INDH' : 'ETAD'))
  return <ChartFrame id="hp-check" title="06   ·   Do other instruments see the bend?" source={source('Check')}
    evidence={(uv ? 'Table S3 · Addis Ababa · ordinary least squares on log mass and depth' : 'Table 3 · Deming regression with equal log-error variances') + ' · ' + rows[0].n + ' matched windows · 90% intervals'}
    controls={<Segmented label="Comparison" value={view} onChange={set} options={['Addis Ababa','Delhi','UV–Vis']} />}
    equations={<EquationSteps context={view + ' · same matched samples within this view'} steps={[
      ['Define the reference',uv ? T`X=C_{\rm MA350} V_P` : T`X=C_{\rm MA350}`, 'The MA350 aethalometer estimates equivalent black carbon (eBC) over the filter window.',uv ? 'µg/m³ × m³ gives µg of equivalent monitor mass.' : 'Use the monitor concentration in µg/m³.'],
      ['Read the response exponent', T`\ln Y=\beta_0+b\ln X,\qquad Y(2X)/Y(X)=2^b`, uv ? 'Y is HIPS depth, UV–Vis optical density or derived absorption times air volume. All slopes use least squares on log quantities.' : 'Y is HIPS absorption in Mm⁻¹, FTIR elemental carbon in µg/m³ or HIPS after the full inverse.', 'The slope b is unitless. Doubling the monitor reading multiplies the fitted HIPS response by ' + fmt(2**rows.find(r => r.model === 'HIPS')!.v,2) + '.'],
    ]} />}>
    <div className="hp-pair"><div>
      <Forest rows={rows.map(r => ({key:r.model, label:uv && r.model === 'HIPS' ? 'HIPS depth' : label(r.model),
        color:colour(r.model),values:{b:{v:r.v,lo:r.lo,hi:r.hi}},
        tip:[label(r.model),'Slope ' + fmt(r.v,3),'90% interval ' + fmt(r.lo,3) + ' to ' + fmt(r.hi,3)]}))}
        labelWidth={97} rowHeight={44} panels={[{key:'b',label:'Log–log slope against MA350',ref:1,domain:[0,1.8]}]} />
      <p>A slope of one means the two quantities rise in proportion. A constant calibration difference can remain.</p>
    </div>
    <Aside title={uv ? 'Addis · 650 nm' : view + ' · monitor comparison'} number={fmt(rows.find(r => r.model === 'HIPS')!.v,2) + ' HIPS slope'}>
      {rows.filter(r => r.model !== 'HIPS').map(r => <div key={r.model} className="hp-row"><span>{label(r.model)}</span><b>{fmt(r.v,3)}</b></div>)}
      <p>{uv ? 'UV–Vis uses the same deposits. Its slope depends on how optical density is converted to absorption.' : view === 'Delhi' ? 'Only three months contributed. The wide FTIR interval leaves substantial uncertainty.' : 'FTIR estimates elemental carbon by infrared spectroscopy. An estimate near one does not prove it is unbiased.'}</p>
    </Aside></div>
  </ChartFrame>
}

function Rules() {
  const [tau,setTau] = useNumber('reading',.95,.01,3,.01)
  const [scope,setScope] = useSearchParam<string>('paper.scope','expanded',['expanded','direct'])
  const [rule,setRule] = useSearchParam<string>('paper.rule','excess',['full','step','excess'])
  const factor = factors(tau)[rule as keyof ReturnType<typeof factors>]
  const rows = data.scores.filter(r => r.sample === scope)
  const score = rows.find(r => r.rule === rule)!
  const series: SweepSeries[] = (['full','step','excess'] as const).map(k => ({
    id:k, label:label(k), color:colour(k), width:k === rule ? 3 : 1.6, marks:false, dash:k==='step' ? '5 4' : undefined,
    points:[...grid(1.6,160), CUT + .000001].sort((a,b) => a-b).map(x => ({x,y:factors(x)[k],
      tip:[label(k),x === CUT + .000001 ? 'Just above 0.45' : 'τ = ' + fmt(x,2), 'Multiplier ×' + fmt(factors(x)[k],3)]})),
  }))
  return <ChartFrame id="hp-rules" source={source('Rules')} title="07   ·   What happens if we correct the reading?"
    evidence={'Figure 4 · ' + score.sites + ' sites · ' + num(score.n) + ' common filters · fixed p = 2.2596 and flag at 0.45'}
    controls={<>
      <Choice label="Rule" options={['full','step','excess']} name={label} selected={rule} change={setRule} />
      <Field label="Example τ" range={[.01,3,.01]} value={tau} onChange={setTau} />
      <Choice label="Data" options={['expanded','direct']} name={k => k === 'expanded' ? 'Include reconstructed' : 'Reported only'} selected={scope} change={setScope} />
    </>}
    equations={<EquationSteps context={'Equation 3 · ' + label(rule) + ' · τ = ' + fmt(tau,2)} steps={[
      ['Full inverse', T`k=(1-\tau/p)^{-1},\quad L=k\tau,\quad B'=kB`, 'A finite inverse requires τ < p. Measurement noise increases near p.', Number.isFinite(factor) ? 'A dimensionless multiplier times Mm⁻¹ leaves B′ in Mm⁻¹.' : 'τ ≥ p. There is no finite positive inverse.'],
      ['Step or continuous', T`k_{\rm step}=k,\quad k_{\rm cont}=(1-c/p)k\quad(\tau>c)`, 'Both rules use one through c = 0.45. Just above c, the step jumps to 1.249. The continuous rule retains the light-filter scale.', Number.isFinite(factor) ? 'Selected multiplier ×' + fmt(factor,3) + ' at this depth.' : 'Outside the inverse domain.'],
      ['Score proportionality', T`b=\frac{\mathrm{cov}(\ln B',\ln PM_{2.5})}{\mathrm{cov}(\ln EC_{\rm FTIR},\ln PM_{2.5})}`, 'Fit each site on at least 40 common filters. Composition can affect both covariances. A weak EC–PM association can destabilize b.', 'Median |b − 1| is a dimensionless departure from proportionality. It does not measure absolute calibration.'],
    ]} />}>
    <div className="hp-halves">
      <div><SweepPlot series={series} minWidth={190} xLabel="Measured depth, τ" yLabel="Absorption multiplier"
        xDomain={[0,1.6]} xMarkers={tau <= 1.6 && Math.abs(CUT-tau)>.07 ? [threshold,{at:tau,label:'Example'}] : [threshold]}
        onPoint={(_,p) => setTau(Number(p.x))} height={252} /><LineKey series={series} />
        <p className="hp-readout" aria-live="polite">{Number.isFinite(factor) ? <>{label(rule)} at τ {fmt(tau,2)} gives <b>×{fmt(factor,3)}</b>{tau > 1.6 && ' beyond the plot range'}.</> : <b>τ ≥ p. No finite positive inverse exists.</b>}</p>
      </div>
      <div><h3>Distance from proportionality</h3>
        <BarRows rows={rows.map(r => ({key:r.rule, label:label(r.rule),color:colour(r.rule),value:r.value, valueLabel:fmt(r.value,3),
          tip:[label(r.rule), 'Median |b − 1| = ' + fmt(r.value,4),r.closer + ' closer · ' + r.further + ' farther']}))}
          rowHeight={37} barHeight={17} domain={[0,.26]} axis={{label:'Median |b − 1| · lower is better',ticks:4}} />
        <p>With the <b>{label(rule).toLowerCase()}</b> rule, {score.closer} sites moved closer to one and {score.further} moved farther by more than 0.02. {scope === 'expanded' ? 'This sample allows absorption reconstructed from public HIPS eBC.' : 'Only directly reported HIPS absorption is included.'}</p>
      </div>
    </div>
    <MathLine>{T`k_{\rm full}=\frac{1}{1-\tau/p},\qquad k_{\rm cont}=\frac{1-c/p}{1-\tau/p}\quad(\tau>c)`}</MathLine>
    <p className="hp-take">The full inverse changes even the light filters. The step rule introduces a jump at 0.45. The continuous rule removes that jump but still amplifies noise. Keep the original measurement with any experimental adjustment.</p>
  </ChartFrame>
}


function Test() {
  const [ref,setRef] = useSearchParam<string>('paper.predict','hyper',['hyper','gamma','FTIR'])
  const row = data.transfer.find(r => r.model === ref)!
  return <ChartFrame id="hp-test" title="08   ·   Can the model predict later filters?" source={source('Test')}
    evidence="Addis Ababa · train on 103 windows before 2024 · test on 65 windows in January–August 2024"
    controls={<Choice label="Compare with reported HIPS" name={label} options={['hyper','gamma','FTIR']} selected={ref} change={setRef} />}
    equations={<EquationSteps context={'Section 6.2 · ' + label(ref) + ' versus reported HIPS'} steps={[
      ['Set the scale on earlier samples', T`d=\mathrm{mean}_{\rm train}\left[\ln(Y/X)\right]`, 'Use the same unit log slope for every candidate Y against monitor eBC X. Fit only a constant on the earlier windows.', 'd absorbs the conversion from the units of Y to the reference scale.'],
      ['Predict later samples', T`100\left\{\exp\!\left[\mathrm{median}_{\rm test}|\ln(Y/X)-d|\right]-1\right\}`, 'Keep that scale fixed through the eight test months. All Addis filters exceed 0.45, so after scaling, the full and continuous rules produce identical predictions.', 'The normalized ratios are unitless. A result of 10% means a typical multiplicative discrepancy of 1.10.'],
      ['Resample the same months',T`\Delta=E_{\rm candidate}-E_{\rm reported}`, 'Resample the eight test months together 5,000 times. This conditions on the fitted training scale.', 'Difference in percentage points. The 95% interval is ' + signed(row.lo) + ' to ' + signed(row.hi) + '.'],
    ]} />}>
    <div className="hp-pair"><div>
      <BarRows rows={data.transfer.map(r => ({key:r.model,label:label(r.model),color:colour(r.model),value:r.error,
        valueLabel:pct(r.error),opacity:r.model === ref || r.model === 'raw' ? 1 : .5,tip:[label(r.model),pct(r.error) + ' median disagreement','65 matched windows']}))}
        rowHeight={44} barHeight={22} domain={[0,22]} axis={{label:'Disagreement with MA350 (%)',ticks:4}} />
      <p>Each method gets one scale factor from the training period. Smaller values indicate closer predictions of the monitor.</p>
    </div><Aside title={label(ref) + ' minus reported HIPS'} number={signed(row.diff) + ' points'}>
      <div className="hp-row"><span>95% interval</span><b>{signed(row.lo)} to {signed(row.hi)}</b></div>
      <p>{row.hi >= 0 ? 'The point estimate improves, but the interval includes zero. The test cannot establish a reliable gain.' : 'FTIR EC came closer to this monitor in the later months. Elemental carbon and equivalent black carbon remain distinct measurements.'}</p>
    </Aside></div>
  </ChartFrame>
}

function Trial() {
  const [code,setCode] = useSearchParam<string>('paper.city','ETAD', data.trial.map(r => r.code))
  const [key,setKey] = useSearchParam<string>('paper.p','2.26',['1.90','2.26','2.60'])
  const [volume,setVolume] = useNumber('trial',2.5,.5,8,.05)
  const site = data.trial.find(r => r.code === code)!
  const s = site.scenarios.find(t => fmt(t.ceiling,2) === key)!
  const result = projection(s,volume)
  const series: SweepSeries[] = [
    {id:'curve',label:'Projected exceedances',color: INK.good,width:2.5,marks:false,
      points:s.counts.map((n,i) => ({x:(10+i)/20,y:n*100/site.n,tip:[site.name + ' · ' + fmt((10+i)/20,2) + ' m³', n + ' of ' + site.n + ' above 0.45',pct(100*n/site.n)]}))},
    {id:'selected',label:'Trial volume',color:berry,line:false,r:5,points:[{x:volume,y:100*result.above/site.n,tip:[fmt(volume,2) + ' m³',result.above + ' of ' + site.n + ' above 0.45']}]},
  ]
  return <ChartFrame id="hp-trial" title="09   ·   Design a paired-volume experiment" source={source('Trial')}
    evidence="Table S4 · model scenarios applied to historical filters with directly reported absorption · fixed review flag of 0.45"
    controls={<>
      <Select label="Site" value={code} onChange={setCode} options={data.trial.map(r => r.code)} optionLabel={id => data.trial.find(r => r.code === id)!.name} />
      <Segmented label="Assume p" options={['1.90','2.26','2.60']} value={key} onChange={setKey} />
      <Field label="Trial volume" unit="m³" value={volume} range={[.5,8,.05]} onChange={setVolume} />
      <button type="button" className="btn quiet" onClick={() => setVolume(result.target)}>Try nearest 0.05 m³</button>
    </>}
    equations={<EquationSteps context={site.name + ' · equation S2 · p = ' + s.ceiling} steps={[
      ['Recover unsuppressed depth per volume', T`r_i=\frac{\tau_i}{(1-\tau_i/p)V_i}`, 'Invert each historical depth below p. Hold the implied loading rate, geometry and exposure conditions fixed.', 'Optical depth is unitless, so the rate is in m⁻³. Its 90th percentile here is ' + fmt(s.q90,4) + ' m⁻³.'],
      ['Replay the trial', T`\tau_i(V)=\frac{r_i V}{1+r_i V/p}`, 'Use the forward curve for every filter. Count only projected values strictly above 0.45.', 'm⁻³ × m³ is unitless. At ' + fmt(volume,2) + ' m³, ' + result.above + ' projected depths exceed 0.45.'],
      ['Solve for the target volume', T`V^*=\frac{c/(1-c/p)}{Q_{90}(r_i)},\qquad c=0.45`, 'This sets the 90th percentile of loading rate at the target under the selected model. Counts can differ slightly from 10% because filters are discrete.', 'Dimensionless depth divided by m⁻³ gives ' + fmt(result.target,3) + ' m³. This is a scenario, not an operating instruction.'],
    ]} />}>
    <div className="hp-pair"><div>
      <SweepPlot series={series} xLabel="Trial volume (m³)" yLabel="Above τ = 0.45 (%)" minWidth={195} height={286}
        yDomain={[0,102]} xDomain={[.5,8]} yMarkers={[{at:10,label:'10%',color:INK.axis}]}
        xMarkers={[{at:volume,label:fmt(volume,2) + ' m³',color:berry}]} onPoint={(_,d) => setVolume(Number(d.x))}/>
      <p><b>Observed in {site.name}</b> · {site.above} of {site.n} exceeded 0.45 at their actual sampling volumes. Select a point to replay the historical sample at a common volume.</p>
    </div><Aside title={'Projected above 0.45 · ' + site.name} number={result.above + ' of ' + site.n}>
      <div className="hp-row"><span>Projected 90th percentile τ</span><b>{fmt(result.depth,3)}</b></div>
      <h3>Volume for a 90th percentile of 0.45</h3>
      <div className="hp-row"><span>Median-volume shortcut</span><b>{fmt(site.shortcut,2)} m³</b></div>
      <div className="hp-row"><span>Linear depth per filter</span><b>{fmt(site.linear,2)} m³</b></div>
      <div className="hp-row"><span>Hyperbola · p = {key}</span><b>{fmt(result.target,2)} m³</b></div>
    </Aside></div>
    <MathLine>{T`V^*=\frac{c/(1-c/p)}{Q_{90}(r_i)},\qquad r_i=\frac{\tau_i}{(1-\tau_i/p)V_i}`}</MathLine>
    <p className="hp-take"><b>Reality check in Delhi.</b> At 1.7–1.9 m³, 41 of 57 filters exceeded the flag between November 2025 and April 2026. That includes 34 of 38 directly measured and 7 of 19 reconstructed values in different months. The Delhi trial curve uses all 145 directly reported records, so the two samples differ.</p>
  </ChartFrame>
}

function FilterStudy() {
  const study = useMeshStudy()
  return <>
    <Air study={study} />
    <div className="hp-bridge">
      <div><div className="hp-tag">From air to filter &nbsp; / &nbsp; Eq. 1</div>
        <MathLine>{T`\tau=\frac{B\,V_P}{100A}\qquad M=C_{\rm TOR}V_Q`}</MathLine>
        <p>HIPS uses a hybrid integrating plate and sphere to estimate absorption B. Optical depth τ puts it on a filter scale. At 3.53 cm² the same 0.45 flag corresponds to 4.87 Mm⁻¹ at 32.60 m³ or 21.84 Mm⁻¹ at 7.27 m³.</p>
      </div>
      <div><div className="hp-tag">From mass to response &nbsp; / &nbsp; Eq. 2</div>
        <MathLine>{T`L=aM\qquad \tau=\frac{L}{1+L/p}`}</MathLine>
        <p>Thermal–optical reflectance (TOR) measures elemental carbon on a companion quartz filter. Its carbon mass M predicts the depth L expected under proportional response. The fitted curve bends toward p.</p>
      </div>
    </div>
    <Bend study={study} />
    <FlameSoot study={study} />
  </>
}

export default function HipsPaper() {
  const theme = useThemePref()
  return <article className="hips-paper">
    <header className="hp-cover">
      <div className="hp-options">
        <div className="hp-tag">Paper walkthrough &nbsp; / &nbsp; IMPROVE · CSN · SPARTAN</div>
        <Segmented label="Theme" options={['light','dark','auto'] as const} value={theme} onChange={setThemePref}
          optionLabel={k => ({light:'Light',dark:'Dark',auto:'System'})[k]} />
      </div>
      <h1>Why can a darker filter read low?</h1>
      <p>Two samplers can draw the same air and report different absorption. Compare mesh and clumped deposits, see how a flame-soot calibration tests the explanation, then design a field trial.</p>
      <nav aria-label="Paper chapters">{parts.map(([id,title],i) => <button key={id} onClick={() => go(id)}><span>{String(i+1).padStart(2,'0')}</span>{title}</button>)}</nav>
    </header>
    <FilterStudy /><Flag /><Time /><Check /><Rules /><Test /><Trial />
    <footer className="hp-end">
      <div className="hp-tag">Proposed field experiment</div>
      <h2>Collect two filters in the same window.</h2>
      <p>Pair the standard and lower volumes in Addis Ababa and Delhi. Rotate channels and log flow, pressure drop, area and blanks. Check that the smaller sample still supports chemical analysis. Test each rule on later sampling periods before changing network practice.</p>
      <details><summary>Data, definitions and limitations</summary>
        <p>These figures reproduce fixed paper cohorts from 12 December 2026. Global sample filters do not redefine them. The investigation uses 2005–2025 IMPROVE HIPS and TOR lab pairs, four-city CSN collocations and the SPARTAN and MA350 comparison windows. The field results are aggregate. The public flame-soot series shows each of the 12 laboratory pairs. The first and last experiments are model scenarios.</p>
        <p>Period contrasts are descriptive. The individual lab status flags and calibration history still need verification. Reported absorption, optically inferred equivalent black carbon and infrared estimates of elemental carbon should remain separately labelled.</p>
        <p>Sources include <a href="https://doi.org/10.1080/02786826.2016.1211615">White et al. (2016)</a>, <a href="https://doi.org/10.1080/10962247.2024.2442634">White et al. (2025)</a>, <a href="https://www.spartan-network.org/">SPARTAN</a> and the <a href="https://doi.org/10.17632/vcn7j4jz54.1">Singh et al. UV–Vis dataset</a>.</p>
      </details>
      <button type="button" className="btn quiet" onClick={() => go('air')}>↑ Back to the first experiment</button>
    </footer>
  </article>
}
