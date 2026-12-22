import { useMemo } from 'react'
import { BarRows } from '@/components/BarRows'
import { FormulaGraph } from '@/components/FormulaGraph'
import { Key } from '@/components/Key'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'
import { Tex } from '@/components/Tex'
import { airGraph, type AirInputs } from '@/lib/hipsAirGraph'
import { fmt } from '@/lib/format'
import { composite } from '@/lib/hipsPattern'
import { area, depositFor, networkData, sampling, sampleAir, type Screen } from '@/lib/hipsPaper'
import { INK } from '@/lib/theme'

const percent = (n:number) => fmt(n,1)+' %'
const T = String.raw
const test = networkData.test
const labels = {uniform:'Uniform',mesh:'Mesh · α 10',strong:'Mesh · α 100',clumps:'Clumps',combined:'Mesh + clumps'}

export function AirEquations({screen, kind, ideal, volume, flow, exposed, alpha, h}: AirInputs & {screen:Screen}) {
  const dag = useMemo(()=>airGraph({kind,ideal,volume,flow,exposed,alpha,h}), [kind,ideal,volume,flow,exposed,alpha,h])
  return <>
    <div className="eq-context">{screen} · {kind} · second filter · {flow ? 'Actual network' : 'Equal conditions'}</div>
    <FormulaGraph dag={dag} label="From sampled air to reported absorption" unitSummary={v=>{
      const {outputs:o} = dag.compute(v)
      const steps = [
        ['Air',fmt(v.b0,1)+' Mm⁻¹'], ['Load',fmt(o.load!,3)], ['Light',percent(100*o.deposit!)],
        ['Depth',fmt(o.tau!,3)], ['Reading',fmt(o.read!,2)+' Mm⁻¹'],
      ]
      const support = 100*(1-v.h)*o.support!/o.deposit!
      return <div className="hp-unit">
        <div className="hp-unit-path">{steps.map(([label,value])=><span key={label}><small>{label}</small><b>{value}</b></span>)}</div>
        {o.support != null && <>
          <BarRows rows={[['Area',100*(1-v.h)],['Light through',support]].map(([key,v])=>({
            key:String(key),label:String(key),valueLabel:percent(Number(v)),
            segments:[{key:'support',color:INK.accent,value:Number(v),tip:['Supports',percent(Number(v))]},
              {key:'open',color:INK.grid,value:100-Number(v),tip:['Openings',percent(100-Number(v))]}],
          }))} domain={[0,100]} axis={false} rowHeight={28} barHeight={15}/>
          <div className="eq-step-explain">The zones above the supports cover {percent(100*(1-v.h))} of the area and pass {percent(support)} of the light that reaches the detector.</div>
        </>}
      </div>
    }} />
  </>
}

function MeshTest() {
  const {models, sensitivity} = test
  const hRange = sensitivity.filter(r=>r.alpha===10).map(r=>r.share)
  return <>
    <div className="hp-row"><span>Observed slope</span><b>{fmt(test.observed,3)}</b></div>
    <div className="hp-row"><span>Mesh-only slope</span><b>{fmt(test.predicted,3)}</b></div>
    <p>At 81 % open area and α = 10, the mesh reproduces {percent(test.share)} of the departure from a slope of one. The 90 % interval is {percent(test.lo)}–{percent(test.hi)} with those assumptions fixed.</p>
    <p>Calibrating on all loads gives {percent(test.allShare)}. The Addis contrast is unknown. This comparison does not identify a cause.</p>
    <details className="hp-details">
      <summary>Test other equations and mesh assumptions</summary>
      <p>Each month takes a turn as the test set. Smaller errors mean closer predictions of HIPS depth.</p>
      <BarRows rows={(Object.keys(labels) as (keyof typeof labels)[]).map(k=>({key:k,label:labels[k],
        value:models[k].error, valueLabel:fmt(models[k].error,3), color:k==='mesh'?INK.accent:INK.good,
        tip:[labels[k],fmt(models[k].error,4)+' log RMSE',...(models[k].p ? ['Full fit p = '+fmt(models[k].p!,3)] : [])]}))}
        domain={[0,.26]} rowHeight={32} barHeight={15} axis={{label:'Held-out log RMSE',ticks:4}}/>
      <p>Clumps alone and mesh plus clumps give nearly identical errors. These data cannot distinguish the two mechanisms.</p>
      <div className="hp-math"><Tex display>{T`T_p(u)=\exp[-u/(1+u/p)]`}</Tex></div>
      <p>For clumps alone use u = L. For the combined model apply this law inside each zone before averaging the light. Fitting all months gives p = {fmt(models.clumps.p!,3)} alone and {fmt(models.combined.p!,3)} with mesh. Each test fold refits the scale and, for clump models, p.</p>
      <div className="hp-math"><Tex display>{T`f=\frac{1-b_{\rm mesh}}{1-b_{\rm observed}}`}</Tex></div>
      <p>b is the slope of log optical depth against log MA350 equivalent BC mass on the filter. Fit the scale on the lightest third by reference mass, then evaluate both slopes on all 168 filters. The interval resamples {test.months} months in blocks 2,000 times.</p>
      {sensitivity.filter(r=>r.h===.81).map(r=><div className="hp-row" key={r.alpha}><span>81 % open · α = {r.alpha}</span><b>{percent(r.share)}</b></div>)}
      <p>At α = 10, varying open area from 77 % to 85 % gives {percent(Math.min(...hRange))}–{percent(Math.max(...hRange))}. The Bujumbura photo informs geometry only. Errors in the MA350 reference can also flatten the slope.</p>
    </details>
  </>
}

/** Observed concentrations have their own x axis. No actual filter is a controlled volume sweep. */
export function NetworkOverlay({screen,actual,equalVolume,equalAlpha,networkAlpha,h,kind}: {
  screen:Screen; actual:boolean; equalVolume:number; equalAlpha:number; networkAlpha:number; h:number; kind:AirInputs['kind']
}) {
  const {gain,groups,n} = networkData[screen]
  const addis = screen==='SPARTAN'
  const ref = addis ? 'MA350 eBC' : 'IMPROVE TOR EC'
  const xMax = groups[groups.length-1].x * 1.05
  const grid = Array.from({length:101},(_,i)=>i*xMax/100)
  const curve = (network:boolean):SweepSeries => {
    const {exposed,volume} = sampling(screen,network,equalVolume)
    const alpha = network ? networkAlpha : equalAlpha
    const active = actual===network
    const label = network ? 'Actual network' : 'Equal conditions'
    const deposit = depositFor(kind,alpha,h)
    return {id:label,label,color:network ? INK.good : INK.accent,width:active ? 3 : 2,dash:active ? undefined:'5 4',marks:false,
      points:grid.map(x=>{
        const y = sampleAir(gain*x,volume,deposit,exposed).reported
        return {x,y,tip:[label+' · '+kind,fmt(volume,3)+' m³ over '+exposed+' cm²',ref+' '+fmt(x,2)+' µg/m³',fmt(y,2)+' Mm⁻¹']}
      })}
  }
  const series:SweepSeries[] = [curve(actual),curve(!actual)]
  if (addis) {
    const fit = test.models.combined
    const {volume,exposed} = sampling(screen,true)
    const scale = volume/(100*exposed)
    series.push({id:'combined',label:'Fitted mesh + clumps',color:INK.warn,dash:'3 3',marks:false,
      points:grid.map(x=>({x,y:composite(fit.gain*x*scale,10,fit.p!,.81)/scale}))})
  }
  series.push({id:'observed',label:'Observed median · IQR',color:INK.text,r:4,line:false,interval:'whisker',
    points:groups.map(g=>({...g,tip:[screen+' · '+g.n+' pairs',ref+' '+fmt(g.x,3)+' µg/m³',
      'Median '+fmt(g.y,2)+' Mm⁻¹', 'Middle 50 % '+fmt(g.lo,2)+'–'+fmt(g.hi,2)+' Mm⁻¹']}))})
  return <div className="hp-observed">
    <h3>{screen} · {addis?'Addis Ababa':'four US cities'} · {n.toLocaleString('en-US')} pairs</h3>
    <div className="hp-pair">
      <div>
        <SweepPlot series={series} xLabel={ref+' (µg/m³)'} yLabel="HIPS absorption (Mm⁻¹)" xDomain={[0,xMax]} minWidth={190} height={308}/>
        <Key items={series.map(s=>({label:s.label,color:s.color,kind:s.line===false?'dot':s.dash?'dash':'line'}))}/>
        <p className="hp-small">The solid line follows the selected conditions. {addis && Math.abs(equalVolume-sampling('SPARTAN',true).volume)<.1 && networkAlpha===equalAlpha && 'The two volumes are nearly equal, so the curves overlap. '}Each point shows one of 12 groups ordered by {ref}. The whiskers show the middle half of the readings. {addis && 'The dotted curve uses a separate fit to all 168 filters.'}</p>
        <details className="hp-details"><summary>How the observations line up</summary>
          <p>{addis ? 'Addis HIPS optical depth and tape-corrected MA350 infrared eBC mass use each filter’s own volume to recover concentrations. MA350 estimates equivalent black carbon.' :
            'Birmingham, Fresno, Phoenix and Seattle contribute matched days in 2020–2025. Both networks use same-day IMPROVE TOR carbon as the reference. CSN absorption is reconstructed from the rounded CSN/IMPROVE ratio and the paired IMPROVE reading.'}</p>
          <p>The two simulations set B₀ = {fmt(gain,2)} × {ref}. This scale matches mean log absorption in the lowest third of reference concentrations at the default network settings. Changes to the simulator keep that scale fixed. The upper plot varies volume at fixed air absorption. Here the second volume stays fixed while air absorption varies.</p>
        </details>
      </div>
      <div className="hp-aside">
        {addis ? <><div className="hp-tag">Addis mesh test · fixed assumptions</div><div className="hp-number">{percent(test.share)} of the bend</div><MeshTest /></> :
          <><div className="hp-tag">Network versus equal conditions</div>
          <div className="hp-number">{fmt(sampling(screen,true).volume/networkData[screen].area,2)} m³/cm²</div>
          <p>Air sampled per unit filter area over 24 hours. Equal conditions use {fmt(equalVolume/area,2)} m³/cm².</p>
          <p>{screen==='CSN' ? 'The standard CSN deposit was nearly even in White’s comparison. The network preset uses α = 1 as a limiting case.' : 'White et al. suggest α = 10 for IMPROVE. The observed points also reflect differences in aerosol composition and measurement error.'}</p></>}
      </div>
    </div>
  </div>
}
