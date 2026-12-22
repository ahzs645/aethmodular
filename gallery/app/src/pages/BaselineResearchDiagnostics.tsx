import { useRef, useState } from 'react'
import { useExport } from '@/lib/data'
import { useSearchParam } from '@/lib/url'
import { ExportState } from '@/components/ExportState'
import * as d3 from 'd3'
import { ChartFrame, ExplainOnly, Note, ReadingNote, Segmented, Select } from '@/components/ChartFrame'
import { baselineName } from '@/lib/labels'
import { BarRows } from '@/components/BarRows'
import { INK, baselineColor } from '@/lib/theme'
import { fixed as f } from '@/lib/format'
import { useColourScheme } from '@/lib/colourSchemes'
import { useBaselineColors } from '@/lib/baselineRank'
import { useHighlightActions } from '@/lib/highlight'
import { Legend, useLegend } from '@/components/Legend'
import { BaselineFollowup } from '@/pages/BaselineFollowup'
import type { ApplicabilityData, BaselineCohort, BaselineContribution, BaselineData, BaselineMethod, BaselinePair } from '@/lib/baselineComparison'
import { FixedSetNote } from '@/lib/markedRows'
import { HeatMatrix } from '@/components/HeatMatrix'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'
import { ScatterPlot, type ScatterPoint } from '@/components/ScatterPlot'

const METHODS: BaselineMethod[] = ['AIRSpec','VIBES']
const BANDS = ['1425_1799','1800_2499','2500_2999','3000_4000'] as const
const bandName = (b:string) => b.replace('_','–')
const metricKey = (m:string) => m === 'PCA score distance' ? 't2_train_percentile' : 'q_train_percentile'

export function BaselineResearchDiagnostics({ data, rows, cohort, sample }: { data:BaselineData; rows:BaselinePair[]; cohort:BaselineCohort; sample:string }) {
  const {data:app,error} = useExport<ApplicabilityData>('baseline_applicability.json', v=>v.schema_version!==1||v.scope!=='full_pool'||v.rows.length!==5160 ? 'unexpected distance export' : null)
  return <>
    <ExplainOnly><ChartFrame id="baseline-research" title="Research diagnostics" exportable={false}>
      <p>The executed notebook follow-up compares calibration selections on one IMPROVE test population and checks a spectrum-only routing rule. The other views inspect the original frozen corrections and predictions. All follow-up outcomes are exploratory because the original test set was already examined. The distance view adds a training-only PCA fit; it is not a validated operating cutoff.</p>
      <p><a href="https://amt.copernicus.org/articles/9/441/2016/" target="_blank" rel="noreferrer">Site-transfer study</a> · <a href="https://escholarship.org/uc/item/3ms682c5" target="_blank" rel="noreferrer">Multilevel EC study</a> · <a href="https://amt.copernicus.org/articles/9/2615/2016/" target="_blank" rel="noreferrer">Baseline-correction study</a></p>
    </ChartFrame></ExplainOnly>
    <BaselineFollowup/>
    {app ? <ApplicabilityViews data={app}/> : <ExportState title="Training spectral space" what="the training-only spectral distances" error={error}/>}
    <RegionContribution data={data} sample={sample}/>
    <SiteBandPattern rows={rows} cohort={cohort}/>
    <BlankSpread data={data}/>
  </>
}

export function CompletedVibesDiagnostics() {
  const {data,error} = useExport<ApplicabilityData>('baseline_applicability_r70.json', d=>d.schema_version!==1||d.background_rank!==70||d.rows.length!==5160 ? 'unexpected rank-70 distance export' : null)
  return data ? <>
    <ExplainOnly><ChartFrame title="Completed rank-70 training spectral space" exportable={false}><p>Separate training-only PCA fits use spline spectra and rank-70 VIBES corrected over 4000–500 cm⁻¹, then restricted to the shared 4000–1425 channels. Distances and EC errors are recomputed from those spectra and their paired models.</p></ChartFrame></ExplainOnly>
    <ApplicabilityViews data={data}/>
  </> : <ExportState title="Completed spectral diagnostics" what="the rank-70 distances" error={error}/>
}

function ApplicabilityViews({data}:{data:ApplicabilityData}) {
  const COLOR = { AIRSpec:baselineColor('AIRSpec'), VIBES:baselineColor('VIBES', data.background_rank) }
  const labelOf = (m: BaselineMethod) => baselineName(m, { short: true, backgroundRank: data.background_rank })
  const diagnostics = ['PCA score distance', 'Unmodeled spectral variation'] as const
  const [metric,setMetric]=useSearchParam<typeof diagnostics[number]>('baseline-applicability.metric', diagnostics[0], diagnostics)
  const diagnosticControl = <Segmented label="Spectral diagnostic" value={metric} options={diagnostics} onChange={setMetric}/>
  const key=metricKey(metric)
  const lg=useLegend()
  const test=data.rows.filter(r=>r.kind==='test')
  const addis=data.rows.filter(r=>r.kind==='addis')
  const bins=[0,20,40,60,80].flatMap(low=>METHODS.map(method=>{
    const values=test.filter(r=>r.method===method && r[key]>=low && (low===80 ? r[key]<=100:r[key]<low+20))
    return {method,low,n:values.length,mae:d3.mean(values,r=>r.abs_error!)??0}
  }))
  const yDomain=d3.scaleLinear().domain([0,(d3.max(bins.filter(b=>lg.show(labelOf(b.method))),b=>b.mae)||1)*1.15]).nice().domain() as [number,number]
  // one line per method through the five bins, at each bin's centre (components/SweepPlot)
  const series:SweepSeries[]=METHODS.filter(m=>lg.show(labelOf(m))).map(method=>({id:method,label:labelOf(method),color:COLOR[method],group:labelOf(method),r:4.5,width:2,marks:true,interval:'none',
    points:bins.filter(b=>b.method===method).map(b=>({x:b.low+10,y:b.mae,tip:[labelOf(method),`Training percentile ${b.low}–${b.low+20}`,`${b.n} filters; mean |error| ${f(b.mae,3)} µg/filter`]}))}))
  const outside = [{ label: 'IMPROVE', rows: test }, { label: 'Addis', rows: addis }].flatMap(population =>
    METHODS.map(method => {
      const group = population.rows.filter(r => r.method === method)
      const n = group.filter(r => r[key] > 95).length
      const value = group.length ? 100 * n / group.length : null
      return { key: population.label + method, group: population.label, label: labelOf(method), value, color: COLOR[method],
        valueLabel: `${f(value, 1)} %`, tip: [`${population.label} · ${labelOf(method)}`, `${n} of ${group.length} spectra above the training 95th percentile`] }
    }))
  return <>
    <ChartFrame title="Distance from training spectra" controls={diagnosticControl}
      subtitle="Mean held-out absolute EC error by percentile of the training-only spectral distribution. Each method uses its own PCA fit.">
      <Note>Full-pool held-out IMPROVE filters only; 2,327 physical test filters per method. {metric==='PCA score distance'?'Score distance (T²) from an eight-component PCA fit. This is not the saved PLS score space.':'Residual spectral RMS (Q) after eight PCA components.'} Values are percentiles of the corresponding training spectra.</Note>
      <div className="chart-wrap" role="img" aria-label="Mean absolute held-out EC error by training spectral distance percentile">
        <SweepPlot series={series} xDomain={[0,100]} yDomain={yDomain} height={283} dim={lg.dim} xLabel="Training spectral percentile" yLabel="Mean |error| (µg/filter)"
          background={({x,ih})=><rect x={(x as d3.ScaleLinear<number,number>)(95)} width={(x as d3.ScaleLinear<number,number>)(100)-(x as d3.ScaleLinear<number,number>)(95)} height={ih} fill="#c49442" fillOpacity={.12}/>}/>
        <Legend items={METHODS.map(m=>({label:labelOf(m),color:COLOR[m],shape:'line' as const}))} {...lg.props}/>
      </div>
      <Note>This is an exploratory binning of already inspected test outcomes. Mean errors can rise with EC loading or site composition. No cutoff has been selected or validated.</Note>
      <FixedSetNote what="the frozen held-out IMPROVE test filters" />
    </ChartFrame>
    <ChartFrame title="How often are spectra beyond the training 95th percentile?" controls={diagnosticControl} tip={<><p>Full-pool models, {data.counts.test.toLocaleString()} test and {data.counts.addis} Addis physical filters. Addis has no thermal EC reference here; its bars describe spectral placement only.</p><p>Different baseline corrections produce different spectral spaces. A low percentile does not prove accuracy; a high percentile is a prompt to inspect, not grounds for excluding a filter.</p></>} subtitle={`${metric}. Share of each population above its method’s training 95th percentile.`}>
      <div role="img" aria-label="Percent of held-out IMPROVE and Addis spectra above training 95th percentile">
        <BarRows rows={outside} groupLabels domain={[0, 100]} axis={{ label: 'Spectra above the training threshold (%)' }} />
      </div>
      <FixedSetNote what="the frozen held-out IMPROVE test filters and the 253 frozen Addis spectra" />
    </ChartFrame>
  </>
}

export function RegionContribution({data,sample,onSample}:{data:BaselineData;sample:string;onSample?:(id:string)=>void}) {
  const COLOR = useBaselineColors()
  const ref=useRef<HTMLDivElement>(null);const lg=useLegend()
  const row=data.contributions.find(r=>r.cohort==='full_pool'&&r.sample_id===sample) as BaselineContribution|undefined
  if(!row)return null
  const entries=BANDS.map(b=>({name:bandName(b),spectra:row[`spectra_${b}`],coefficients:row[`coefficients_${b}`]}))
  const values=entries.flatMap(r=>[...(lg.show('Corrected spectra')?[r.spectra]:[]),...(lg.show('EC coefficients')?[r.coefficients]:[])]);const bound=Math.max(...values.map(Math.abs),1)
  const yDomain=d3.scaleLinear().domain([-bound*1.08,bound*1.08]).nice().domain() as [number,number]
  // two bars per interval, side by side (components/SweepPlot bar series on a point scale)
  const terms=[['spectra',COLOR.VIBES,'Corrected spectra'],['coefficients',COLOR.AIRSpec,'EC coefficients']] as const
  const series:SweepSeries[]=terms.filter(([,,label])=>lg.show(label)).map(([key,color,label])=>({id:key,label,color,group:label,bar:true,fill:1,
    points:entries.map(e=>({x:e.name,y:e[key],tip:[`${e.name} ${key}: ${f(e[key],3)} µg/filter`]}))}))
  return <ChartFrame title="What moves this prediction?"
    controls={onSample && <Select label="Inspection case" value={sample} options={data.spectra.map(r => r.sample_id)} onChange={onSample} />}
    subtitle="An exact algebraic split of VIBES minus the spline baseline EC prediction for the selected inspected case. Terms depend on both frozen models.">
    <Note explain>{sample}. Each interval has a change from corrected spectra and a change from fitted EC coefficients. A separate intercept and centering term contributes {f(row.intercept_and_centering_delta,3)} µg/filter.</Note>
    <div ref={ref} className="chart-wrap" role="img" aria-label="Prediction difference decomposed by spectral region and model coefficient">
      <SweepPlot series={series} xScale="point" yDomain={yDomain} reference={0} height={298} barWidth={.78} dim={lg.dim} xLabel="Wavenumber (cm⁻¹)" yLabel="Δ prediction (µg/filter)"/>
      <Legend items={[{label:'Corrected spectra',color:COLOR.VIBES,shape:'square' as const},{label:'EC coefficients',color:COLOR.AIRSpec,shape:'square' as const}]} {...lg.props}/>
    </div>
    <Note explain>All terms plus rounding sum to {f(row.prediction_delta,3)} µg/filter. The symmetric split explains saved model arithmetic; it does not identify a chemical cause. The 12 inspection cases were selected after reviewing errors.</Note>
  </ChartFrame>
}

export function SiteBandPattern({rows,cohort}:{rows:BaselinePair[];cohort:BaselineCohort}) {
  // the diverging palette is the reader's pick (lib/colourSchemes), Purple–orange by default; the ramp under the matrix opens the list
  const colours=useColourScheme('baseline-research-pattern','diverging','Purple–orange')
  const sites=Array.from(new Set(rows.map(r=>r.Site))).sort()
  const bands=['Q1','Q2','Q3','Q4']
  const cells=sites.map(site=>bands.map(band=>{
    const group=rows.filter(r=>r.Site===site&&r.loading_band===band)
    return {site,band,n:group.length,delta:d3.mean(group,r=>Math.abs(r.VIBES-r.y)-Math.abs(r.AIRSpec-r.y))??null}
  }))
  const bound=d3.quantile(cells.flat().filter(c=>c.n>=5).map(c=>Math.abs(c.delta!)).sort(d3.ascending),.9)||1
  const color=d3.scaleDiverging([-bound,0,bound],d3.interpolateRgbBasis(colours.stops)).clamp(true)
  return <ChartFrame title="Site and loading pattern" subtitle="Mean difference in absolute EC error (VIBES minus the spline baseline) in the selected frozen test population. This screens for heterogeneity; it is not a trained model-routing rule.">
    <Note explain>{cohort==='full_pool'?'Full pool':'Restricted lowest-OC/EC'}, current display subset ({rows.length} paired physical filters). Colors show ΔMAE in µg/filter: the negative end of the palette favors VIBES, the positive end favors the spline baseline (AIRSpec). Cells with fewer than five filters are gray; blank cells have none.</Note>
    <HeatMatrix rows={sites} columns={bands} cellWidth={[40,400]} cellHeight={22} gap={1.5} rowLabelSize={10} colLabelPosition="bottom" colHeader="Training-defined EC loading quartile" cellLabels="never"
      ariaLabel="Site by training loading quartile heatmap of paired absolute error difference"
      cell={(i,j)=>{const c=cells[i][j];return c.n?{value:c.delta,fill:c.n<5?INK.grid:color(c.delta!),stroke:INK.panel,
        tip:[`${c.site} / ${c.band}`,`${c.n} physical filters`,`ΔMAE ${f(c.delta,3)} µg/filter`,...(c.n<5?['Shown gray: fewer than five filters']:[])]}:undefined}}
      legend={{scale:color,scheme:colours.scheme,label:'ΔMAE, µg/filter (− VIBES closer · + spline closer)',width:220,format:v=>f(v,2)}}
      legendItems={[{label:'fewer than 5 filters',color:INK.grid,kind:'square'}]}/>
    <Note explain>Color saturates beyond ±{f(bound,2)} µg/filter, the 90th percentile of displayed cell magnitudes; hover gives exact values and counts. The quartiles use measured TOR EC, so they cannot route an Addis prediction without independent EC. The separate CLI notebook evaluates an exploratory spectrum-only router; this heatmap is not that model.</Note>
    <FixedSetNote what="the frozen paired IMPROVE test filters of this benchmark" />
  </ChartFrame>
}

export function BlankSpread({data}:{data:BaselineData}) {
  const COLOR = useBaselineColors()
  const [source,setSource]=useState('ETAD')
  const points=data.blank_details.filter(r=>r.source===source.toLowerCase())
  const hl=useHighlightActions()
  // one blank, every correction: the drawer shows all methods side by side, not just the dot clicked
  const openBlank=(id:string)=>hl.openRecord({id,source:'the held-out blank spread',site:source,fields:data.blank_details.filter(r=>r.sample_id===id).map(r=>[`${r.method} residual RMS (10⁻⁴ absorbance)`,r.rms_from_zero*1e4]),note:'A field blank: residual after baseline correction, where smaller is closer to zero absorbance. It tests background removal, not EC accuracy.'})
  const ymax=d3.max(points,p=>p.rms_from_zero*1e4)||1
  // one strip of blanks per method, jittered across its band (components/ScatterPlot); a click opens the blank
  const dots:ScatterPoint[]=points.map((p,i)=>({x:METHODS.indexOf(p.method)+.5,dx:((i%9)-4)*2.4,y:p.rms_from_zero*1e4,key:p.sample_id+p.method,
    r:source==='ETAD'?4:2.7,color:COLOR[p.method],opacity:.55,tip:[`${p.sample_id} ${p.method}: ${f(p.rms_from_zero,7)} absorbance`],open:()=>openBlank(p.sample_id)}))
  return <ChartFrame title="Held-out blank spread" controls={<Segmented label="Blank source" value={source} options={['ETAD','IMPROVE']} onChange={setSource}/>} subtitle="Every paired held-out blank, beyond the medians shown above.">
    <Note>{source}: {new Set(points.map(r=>r.sample_id)).size} physical field blanks. Residual RMS after correction; smaller is closer to zero absorbance.</Note>
    <div className="chart-wrap" role="img" aria-label="Individual held-out blank residual RMS by correction method">
      <ScatterPlot points={dots} xBands={METHODS.map(m=>({key:m,label:m}))} yDomain={[0,ymax*1.12]} height={215} margin={{top:20,right:30,bottom:46,left:75}}
        xLabel="Correction method" yLabel="RMS (10⁻⁴ absorbance)" note={false}/>
    </div>
    <ReadingNote>Field blanks can carry artifacts or residual material. This assesses background removal, not ambient EC accuracy. The nine ETAD blanks are independent parents; synthetic injections reuse parents at multiple amplitudes.</ReadingNote>
  </ChartFrame>
}
