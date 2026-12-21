import { readXYChart, readAnalysis, type Figure, type XYSeries } from '@ahzs645/graph-kit/report'
import type { FigureSpec } from '../components/Figure'
import { ecdf } from './stats.ts'
import { densities, summarize, uniq, num, type Row, type Value } from './table.ts'

// Bound printed label density without dropping either end of an ordered selection.
function reportTicks<T>(ticks: T[]): T[] {
  if (ticks.length <= 12) return ticks
  return Array.from({ length: 12 }, (_, i) => ticks[Math.round(i * (ticks.length - 1) / 11)])
}

/** A separate, editable copy of selected measurements. Keep the original interactive figure intact. */
export function canEditFigure(spec: FigureSpec) {
  return spec.kind!=='custom' && spec.kind!=='table'
}

export function reportFigure(spec: FigureSpec, rows: Row[], colour: (key: Value) => string): Figure {
  if (!canEditFigure(spec)) throw Error('This figure needs the scientific renderer.')
  const title = spec.title.slice(0, 200)
  const source = (spec.table || spec.id || title).slice(0, 200)
  const options = { title, width: 960, height: 490, grid: true, legend: 'bottom' as const }
  if (spec.kind==='heatmap' || spec.kind==='histogram' || spec.kind==='spectrum'||spec.kind==='intervals'||spec.kind==='ecdf'||
      (spec.kind==='sweep'&&(spec.aggregate||spec.lo||spec.hi||spec.xScale&&spec.xScale!=='linear'||spec.yScale==='log'))){
    return scienceCopy(spec,rows,colour,title,source)
  }
  if (spec.kind === 'bars') {
    const factor = spec.format === 'pct' || spec.format === 'pct1' ? 100 : 1
    const values = rows.flatMap(row => {
      const v = num(row[spec.value])
      return v === null ? [] : [{ name: String(row[spec.label] ?? '—'), value: v * factor }]
    })
    if (spec.sort && spec.sort !== 'none') values.sort((a,b) => (spec.sort === 'desc' ? -1 : 1) * (a.value - b.value))
    return readXYChart({kind:'xy', version:1, source, options:{
      ...options, view:'bar', horizontal:true, legend:'none', yLabel:spec.xLabel ?? spec.value,
      categories:values.map(v => v.name), dataLabels:true,
      yFormat: factor === 100 || spec.format === 'percent' ? 'percent' : 'number',
      annotations:spec.reference === undefined ? undefined : [{axis:'y',value:spec.reference * factor,label:'Reference'}],
    }, series:[{name:spec.xLabel ?? spec.value,points:values.map((v,i) => [i,v.value])}]})
  }
  if (spec.kind !== 'scatter' && spec.kind !== 'crossplot' && spec.kind !== 'sweep') throw Error('Unsupported chart.')
  const group = spec.kind === 'sweep' ? spec.series : spec.color
  const groups = new Map<string,XYSeries>()
  for (const row of rows) {
    const x = num(row[spec.x]), y = num(row[spec.y])
    if (x === null || y === null) continue
    const key = group ? row[group] : spec.yLabel
    const facet = spec.facet ? String(row[spec.facet] ?? '—') + ' · ' : ''
    const name = facet + String(key ?? '—')
    const color = group ? colour(key) : undefined
    const series = groups.get(name) ?? { name, color: color && /^#[0-9a-f]{6}$/i.test(color) ? color : undefined, points: [] as [number,number][] }
    series.points.push([x,y])
    groups.set(name,series)
  }
  const series = [...groups.values()]
  if (spec.kind === 'sweep') for (const s of series) s.points.sort((a,b) => a[0]-b[0])
  return readXYChart({kind:'xy',version:1,source,series,options:{...options,
    xLabel:spec.xLabel,yLabel:spec.yLabel,view:spec.kind === 'sweep' ? 'line' : 'scatter',
    annotations:spec.kind === 'sweep' && spec.reference !== undefined ? [{axis:'y',value:spec.reference,label:'Reference'}] : undefined,
    description:'Selected measurements. Fit statistics and marked exclusions are omitted. Panel groups are listed as series.',
  }})
}

type Science = Extract<FigureSpec,{kind:'spectrum'|'histogram'|'ecdf'|'intervals'|'heatmap'|'sweep'}>
function scienceCopy(spec:Science, rows:Row[], colour:(key:Value)=>string,title:string,source:string){
 const meta={version:1,source,options:{title}}
 if(spec.kind==='heatmap'){
   const columns=uniq(rows,spec.column),labels=uniq(rows,spec.row)
   const cells=labels.map(()=>columns.map(():number|null=>null))
   const seen=new Set<number>()
   for(const row of rows){
     const i=labels.indexOf(row[spec.row]),j=columns.indexOf(row[spec.column])
     const cell=i*columns.length+j
     if(seen.has(cell))throw Error('Select one value per heatmap cell.')
     seen.add(cell);cells[i][j]=num(row[spec.value])
   }
   return readAnalysis({...meta,kind:'matrix',rows:labels.map(String),columns:columns.map(String),unit:spec.valueLabel||spec.value,cells})
 }
 const key=spec.series
 const groups=key?uniq(rows,key):[null]
 const grouped=groups.map(g=>{
   const shade=colour(g)
   return {name:key?String(g):title,color:/^#[0-9a-f]{6}$/i.test(shade)?shade:undefined,rows:key?rows.filter(r=>r[key]===g):rows}
 })
 const band=(lo:number|null,hi:number|null)=>lo!==null&&hi!==null?[lo,hi]:null
 const base={...meta,kind:'panels'}
 if(spec.kind==='histogram'){
   // Use precisely the visible gallery's binning and tail policy.
   const d=densities(grouped.map(g=>({key:g.name,values:g.rows.map(r=>num(r[spec.value])).filter((n):n is number=>n!==null)})),
     {bins:spec.bins??40,log:spec.log,tail:spec.log?0.005:0})
   const series=d.series.map(({key:name,density},i)=>({name,color:grouped[i].color,
     points:density.flatMap((y,j)=>[d.edges[j],d.edges[j+1]].map(edge=>({x:spec.log?Math.log10(edge):edge,y,note:String(edge)})))}))
   return readAnalysis({...base,xLabel:spec.log?'log10 '+spec.xLabel:spec.xLabel,panels:[{label:spec.xLabel,unit:'Density',series}]})
 }
 if(spec.kind==='ecdf'){
   const series=grouped.map(({name,color,rows:rs})=>{
     const pts=ecdf(rs.map(r=>num(r[spec.value])),spec.count?rs.map(r=>num(r[spec.count!])):undefined)
     return {name,color,points:pts.flatMap(({x,y},i)=>[{x,y:pts[i-1]?.y??0},{x,y}])}
   }).filter(g=>g.points.length)
   return readAnalysis({...base,xLabel:spec.xLabel,panels:[{label:'Cumulative fraction',unit:'Fraction',domain:[0,1],series}]})
 }
 if(spec.kind==='intervals'){
   const fields=spec.block?[spec.block,spec.row]:[spec.row]
   const id=(r:Row)=>JSON.stringify(fields.map(f=>r[f]))
   const labels=new Map(rows.map(r=>[id(r),fields.map(f=>String(r[f])).join(' · ')]))
   const ticks=[...labels.values()].map((label,value)=>({label,value}))
   const panels=spec.panels.map(p=>({label:p.label,unit:p.value,series:grouped.map(({name,color,rows:rs})=>{
     const data=p.lo&&p.hi?rs.map(r=>({...r,mid:num(r[p.value]),lo:num(r[p.lo!]),hi:num(r[p.hi!])})):summarize(rs,fields,p.value,spec.aggregate??{})
     const byId=new Map(data.map(r=>[id(r),r]))
     return {name,color,marksOnly:true,band:p.label,points:[...labels.keys()].map((k,x)=>{
       const r=byId.get(k)
       return {x,y:num(r?.mid),range:band(num(r?.lo),num(r?.hi)),note:ticks[x].label}
     })}
   })}))
   return readAnalysis({...base,xLabel:spec.row,panels,ticks:reportTicks(ticks)})
 }
 const spectrum=spec.kind==='spectrum'
 const xKey=spectrum?spec.wn:spec.x
 const xKind=spectrum?'linear':spec.xScale
 const categories=uniq(rows,xKey)
 const label=spectrum?'Wavenumber (cm⁻¹)':spec.xLabel
 const xLabel=xKind==='log'?'log10 '+label:xKind==='time'?label+' (UTC milliseconds)':label
 const unit=spec.yLabel||spec.y
 const series=grouped.flatMap(({name,color,rows:rs})=>{
   const facet=spec.facet
   return (facet?uniq(rs,facet):[null]).map(f=>{
     const subset=facet?rs.filter(r=>r[facet]===f):rs
     const data=!spectrum&&spec.aggregate?summarize(subset,[xKey],spec.y,spec.aggregate).map(r=>({key:r[xKey],y:r.mid,lo:r.lo,hi:r.hi})):
       subset.map(r=>({key:r[xKey],y:num(r[spec.y]),lo:spec.lo?num(r[spec.lo]):null,hi:spec.hi?num(r[spec.hi]):null}))
     const points=data.flatMap(r=>{
       const raw=xKind==='point'?categories.indexOf(r.key):xKind==='time'?Date.parse(String(r.key)):num(r.key)
       if(raw===null||!Number.isFinite(raw)||xKind==='log'&&raw<=0)return []
       if(spectrum&&spec.window&&(raw<Math.min(...spec.window)||raw>Math.max(...spec.window)))return []
       return [{x:xKind==='log'?Math.log10(raw):raw,y:r.y,range:band(r.lo,r.hi),note:String(r.key)}]
     }).sort((a,b)=>a.x-b.x)
     return {name:facet?String(f)+' · '+name:name,color,points,band:spec.bandLabel||'Interval',marksOnly:!spectrum&&spec.interval==='whisker'}
   })
 }).filter(s=>s.points.length)
 return readAnalysis({...base,xLabel,options:{title,description:spectrum?'Selected spectrum in ascending wavenumber. Annotations remain in the gallery.':'Original Y values on a linear axis. Fit and overlay controls remain in the gallery.'},
   panels:[{label:unit,unit,series}],ticks:xKind==='point'?reportTicks(categories.map((label,value)=>({label:String(label),value}))):undefined})
}
