import { useSearchParam } from '@/lib/url'
import { BarRows } from '@/components/BarRows'
import { baselineName } from '@/lib/labels'
import { Key } from '@/components/Key'
import { dataUrl, useExport } from '@/lib/data'
import { ExportState } from '@/components/ExportState'
import * as d3 from 'd3'
import { ChartFrame, ExplainOnly, Note, ReadingNote, Segmented } from '@/components/ChartFrame'
import { INK, baselineColor } from '@/lib/theme'
import { fmt as f } from '@/lib/format'
import type { BaselineMethod } from '@/lib/baselineComparison'
import { FixedSetNote } from '@/lib/markedRows'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'

const BASE = dataUrl('')
/** Baseline colours follow the run's rank; the per-filter router is its own series. */
const methodColor = (method: string, rank?: number | null) => method === 'routed' ? '#4D7C68' : baselineColor(method, rank)
const MODEL_ORDER = ['full_pool','locked800','analog_full','analog_exclude_1800_2500',
  'analog_exclude_1800_2500_above_3600','analog_exclude_1800_2500_above_3500']
const MODEL_NAME: Record<string,string> = {
  full_pool:'Full pool', locked800:'Lowest OC/EC', analog_full:'Analog · no cut',
  analog_exclude_1800_2500:'Analog · 1800–2500',
  analog_exclude_1800_2500_above_3600:'Analog · + >3600',
  analog_exclude_1800_2500_above_3500:'Analog · + >3500',
}

interface SelectionMetric {
  model:string; method:BaselineMethod; n_train:number; n_train_sites:number; components:number; n:number
  RMSE:number; MAE:number; bias:number; predictive_R2:number
  delta_RMSE_vs_full_AIRSpec:number; delta_RMSE_CI_low:number; delta_RMSE_CI_high:number
}
interface RoutingMetric {
  population:'training_site_nested'|'prior_inspected_test'; method:'AIRSpec'|'VIBES'|'routed'
  n:number; n_sites:number; selected_VIBES:number|null; RMSE:number; MAE:number
  bias:number; predictive_R2:number; delta_RMSE_vs_AIRSpec:number
  delta_RMSE_CI_low:number; delta_RMSE_CI_high:number
}
interface FollowupData {
  schema_version:number; source_run_signature:string; scope:string; background_rank?:number
  common_test_n:number; common_test_sites:number; train_n:number; train_sites:number
  selection_metrics:SelectionMetric[]
  selection_overlap:Record<string,{replaced_vs_unmasked:number;n_training_sites:number}>
  restricted_sensitivity:{method:BaselineMethod;in_historical_membership:boolean;n:number;RMSE:number;MAE:number;bias:number}[]
  routing_metrics:RoutingMetric[]
  routing_extreme:{sample_id:string;Site:string;y:number;VIBES:number;choice:string}[]
  addis_readiness:{status:string;n_addis_targets:number;n_independent_thermal_matches:number}
  source_sha256:Record<string,string>
}

export function BaselineFollowup({ completed = false }: { completed?: boolean } = {}) {
  const prefix = completed ? 'baseline_followup_r70_' : 'baseline_followup_'
  const {data,error}=useExport<FollowupData>(completed ? 'baseline_followup_r70.json' : 'baseline_followup.json', v=>
    v.schema_version!==1||v.scope!=='new_exploratory_followup_on_saved_corrections'
      ||(completed && v.background_rank !== 70)||v.common_test_n!==2327||v.selection_metrics.length!==12||v.routing_metrics.length!==6
      ? 'unexpected notebook follow-up export' : null)
  if(!data) return <ExportState title="Notebook follow-up" what="the executed notebook results" error={error}/>
  return <>
    {completed && <ExplainOnly><ChartFrame title="Completed rank-70 calibration selection and routing" exportable={false}><p>VIBES is corrected on 4000–500 cm⁻¹ with background rank 70. These EC models use the shared 4000–1425 channels, the original site split and the same training-only routing protocol. Outcomes are exploratory because this IMPROVE test set was previously inspected.</p></ChartFrame></ExplainOnly>}
    <ExplainOnly><ChartFrame id="baseline-followup" title="Executed notebook follow-up" exportable={false}>
      <p>{completed ? 'The common-test and routing analyses below were rerun through the migration CLI on the completed rank-70 corrections.' : 'The common-test and routing analyses below were run separately through the Jupyter CLI on the earlier Colab corrections.'} They refit EC calibrations; the original 12,808 corrected spectra and outer site split remain frozen. The original test outcomes had already been inspected, so these comparisons are exploratory.</p>
      <p style={{display:'flex',gap:16,flexWrap:'wrap',fontSize:13}}>
        {!completed && <a href={BASE+'baseline_followup_executed.ipynb'} download>Executed notebook</a>}
        <a href={BASE+prefix+'common_test_metrics.csv'} download>Selection metrics</a>
        <a href={BASE+prefix+'common_test_predictions.csv'} download>All common-test predictions</a>
        <a href={BASE+prefix+'routing_metrics.csv'} download>Routing metrics</a>
        <a href={BASE+prefix+'routing_prior_test_predictions.csv'} download>Routing predictions</a>
        <a href={BASE+prefix+'analog_membership.csv'} download>Analog membership</a>
      </p>
      <ReadingNote>All selection candidates share {data.common_test_n.toLocaleString()} IMPROVE filters across {data.common_test_sites} test sites. Addis has {data.addis_readiness.n_independent_thermal_matches} independently matched thermal EC references here, so no Addis EC accuracy is reported.</ReadingNote>
      <details><summary style={{cursor:'pointer',fontSize:12}}>Notebook sources and SHA-256</summary><p style={{fontSize:11}}>Original run signature: {data.source_run_signature}</p>{Object.entries(data.source_sha256).map(([name,hash])=><p key={name} style={{fontSize:11,overflowWrap:'anywhere'}}><code>{name}</code><br/>{hash}</p>)}</details>
    </ChartFrame></ExplainOnly>
    <SelectionChart data={data}/>
    <RestrictedCheck data={data}/>
    <RoutingChart data={data}/>
  </>
}

function SelectionChart({data}:{data:FollowupData}) {
  // one correction method, or both side by side in each calibration selection's band
  const [view,setView]=useSearchParam<BaselineMethod|'Both'>('baseline-selection.method', 'AIRSpec', ['AIRSpec','VIBES','Both'])
  const methods:BaselineMethod[]=view==='Both'?['AIRSpec','VIBES']:[view]
  const baseline = data.selection_metrics.find(r => r.model === 'full_pool' && r.method === 'AIRSpec')
  const labelOf = (m: string) => baselineName(m, { short: true, backgroundRank: data.background_rank })
  const colorOf = (m: BaselineMethod) => methodColor(m, data.background_rank)
  const rows = MODEL_ORDER.flatMap(model => methods.flatMap(method => {
    const r = data.selection_metrics.find(row => row.model === model && row.method === method)
    if (!r) return []
    return [{
      key: model + method, label: view === 'Both' ? labelOf(method) : MODEL_NAME[model],
      group: view === 'Both' ? MODEL_NAME[model] : undefined,
      color: colorOf(method), opacity: model === 'full_pool' ? 1 : 0.77,
      value: r.RMSE, valueLabel: f(r.RMSE),
      tip: [`${MODEL_NAME[model]} · ${labelOf(method)}`, `RMSE ${f(r.RMSE)}; MAE ${f(r.MAE)} µg/filter`,
        `${r.n_train} training filters / ${r.n_train_sites} sites; ${r.components} PLS components`,
        `ΔRMSE vs full-pool spline baseline ${f(r.delta_RMSE_vs_full_AIRSpec)} [${f(r.delta_RMSE_CI_low)}, ${f(r.delta_RMSE_CI_high)}]`],
    }]
  }))
  return <ChartFrame title="Common-test calibration selection" tip={<p>The 500-filter analog memberships use spectral similarity after spline baseline correction (AIRSpec) to Addis targets, with masks applied to ranking only; every PLS fit retains 2,002 channels. The lowest-OC/EC membership uses historical carbon labels. All intervals are exploratory site-cluster intervals conditional on the fits.</p>} controls={<Segmented label="Correction method" value={view} options={['AIRSpec','VIBES','Both'] as const} onChange={setView} optionLabel={labelOf}/>} subtitle="All fits scored against the same 2,327 IMPROVE TOR-labelled outer-site filters; lower RMSE is better." provenance={data.background_rank === 70 ? 'Rank-70 migration CLI · newly fitted EC models on completed corrections' : 'Executed CLI notebook · EC fits on archived corrections'}>
    <div role="img" aria-label={`${methods.map(labelOf).join(' and ')} calibration selection RMSE on the common test`}>
      <BarRows rows={rows} groupLabels={view === 'Both'} axis={{ label: 'RMSE vs TOR EC (µg/filter)' }} marker={baseline?.RMSE} />
    </div>
    <Key items={[
      ...methods.map(method => ({ label: view === 'Both' ? labelOf(method) : `${labelOf(method)} RMSE per calibration selection`, color: colorOf(method), kind: 'square' as const })),
      ...(baseline ? [{ label: `Full-pool spline reference, RMSE ${f(baseline.RMSE)}`, color: INK.text, kind: 'dash' as const }] : []),
    ]} />
    <FixedSetNote what="the notebook's common test filters and 500-filter analog memberships" />
  </ChartFrame>
}

function RestrictedCheck({data}:{data:FollowupData}) {
  const rows=data.restricted_sensitivity
  return <ChartFrame title="Lowest-OC/EC transfer check" exportable={false} subtitle="The historical low-OC/EC calibration is scored both inside and outside its membership on the same outer sites.">
    <div style={{overflowX:'auto'}}><table className="census-table"><thead><tr><th>Method</th><th>Test membership</th><th>Filters</th><th>RMSE</th><th>MAE</th><th>Bias</th></tr></thead><tbody>{rows.map(r=><tr key={r.method+String(r.in_historical_membership)}><td>{baselineName(r.method, { short: true, backgroundRank: data.background_rank })}</td><td>{r.in_historical_membership?'Inside':'Outside'}</td><td>{r.n.toLocaleString()}</td><td>{f(r.RMSE)}</td><td>{f(r.MAE)}</td><td>{f(r.bias)}</td></tr>)}</tbody></table></div>
    <ReadingNote>The prior restricted-cohort score covered only the 137 members. The 2,190 other test filters expose the cost of applying that fit broadly; this does not identify the physical cause.</ReadingNote>
    <FixedSetNote what="the notebook's outer test sites" />
  </ChartFrame>
}

function RoutingChart({data}:{data:FollowupData}) {
  const populations=['training_site_nested','prior_inspected_test'] as const
  const names:Record<string,string>={training_site_nested:'Training-site folds',prior_inspected_test:'Previously inspected test'}
  const methods=['AIRSpec','VIBES','routed'] as const
  const labelOf = (m: string) => m === 'routed' ? 'Routed' : baselineName(m, { short: true, backgroundRank: data.background_rank })
  const yDomain=d3.scaleLinear().domain([0,(d3.max(data.routing_metrics,r=>r.RMSE)||1)*1.12]).nice().domain() as [number,number]
  // three bars per evaluation population (components/SweepPlot bar series on a point scale)
  const series:SweepSeries[]=methods.map(method=>({id:method,label:labelOf(method),color:methodColor(method, data.background_rank),bar:true,fill:1,
    points:populations.flatMap(pop=>data.routing_metrics.filter(r=>r.population===pop&&r.method===method).map(r=>({x:pop,y:r.RMSE,
      tip:[`${names[r.population]} · ${labelOf(r.method)}`,`RMSE ${f(r.RMSE)}; MAE ${f(r.MAE)} µg/filter`,`${r.n.toLocaleString()} filters / ${r.n_sites} sites`,r.method==='routed'?`VIBES chosen for ${r.selected_VIBES?.toLocaleString()} filters`:undefined].filter(Boolean) as string[]})))}))
  const routed=data.routing_metrics.find(r=>r.population==='prior_inspected_test'&&r.method==='routed')
  const extreme=data.routing_extreme[0]
  return <ChartFrame title="Spectrum-only method routing" subtitle="A training-only spectral classifier chooses the spline baseline or VIBES per filter. Both base methods are retained for comparison." provenance={data.background_rank === 70 ? 'Rank-70 migration CLI · grouped training-site folds refit EC calibration and router' : 'Executed CLI notebook · grouped training-site folds refit EC calibration and router'}>
    <div className="chart-wrap" role="img" aria-label="Spline, VIBES and routed EC error across training-site folds and previously inspected test sites">
      <SweepPlot series={series} xScale="point" yDomain={yDomain} height={293} barWidth={.75} yLabel="RMSE (µg/filter)" xLabel="Evaluation population" xFormat={v=>names[v]}/>
      <Key items={methods.map(method => ({
        label: labelOf(method), color: methodColor(method, data.background_rank), kind: 'square',
      }))} />
    </div>
    {routed&&<Note>Routing versus the spline baseline on the previously inspected test: ΔRMSE {f(routed.delta_RMSE_vs_AIRSpec)} µg/filter; paired 95 % site interval {f(routed.delta_RMSE_CI_low)} to {f(routed.delta_RMSE_CI_high)}. {routed.delta_RMSE_CI_low <= 0 && routed.delta_RMSE_CI_high >= 0 ? 'The interval includes zero.' : 'The interval excludes zero; this remains an exploratory comparison.'} The large training-fold VIBES RMSE includes {extreme.sample_id} at {extreme.Site} (VIBES {f(extreme.VIBES)} vs TOR {f(extreme.y)}); that filter was not excluded.</Note>}
    <FixedSetNote what="the notebook's common test filters" />
  </ChartFrame>
}
