import { dim } from './formulaUnits.ts'
import { formulaDag, type FormulaSpec, type ParameterSpec } from './formulaDag.ts'
import { opticalDepth, saturate } from './hipsLinearise.ts'
import { omega } from './hipsPattern.ts'
import { P, type DepositKind } from './hipsPaper.ts'

const T = String.raw
export interface AirInputs {
  kind: DepositKind
  ideal: number
  exposed: number
  volume: number
  flow: number | null
  h: number
  alpha: number
}

/** Rebuild the same forward experiment inside the dialog. Nothing here writes to the page. */
export function airGraph({kind, ideal, exposed, volume, flow, h, alpha}: AirInputs) {
  const mesh = kind === 'Warren mesh' || kind === 'Mesh + clumps'
  const clumps = kind === 'Clumped' || kind === 'Mesh + clumps'
  const inputs: Record<string,ParameterSpec> = {
    b0: {unitLabel:'Air absorption', symbol:'B_0', label:'Air absorption', value:ideal, min_value:1, max_value:150, step:1, unit:'Mm⁻¹'},
    area: {unitLabel:'Exposed area', symbol:'A', label:'Exposed area', value:exposed, min_value:1, max_value:15, step:.01, digits:2, unit:'cm²'},
  }
  const nodes: Record<string,FormulaSpec> = {}
  if (flow) {
    inputs.q = {symbol:'Q', label:'Sampler flow', value:flow, min_value:1, max_value:30, step:.05, digits:2, unit:'L/min'}
    inputs.time = {symbol:'t', label:'Duration', value:24, min_value:1, max_value:24, step:1, unit:'h'}
    nodes.vol = {dimensions: dim('Sampled volume', T`@q \times @time`, T`\times \tfrac{60}{1000}`),
      tex:T`V=\frac{60\,\tangle{time}\,\tangle{q}}{1000}`, label:'Sampled volume', unit:'m³', flow:'Multiply hours by 60 min/h and divide litres by 1,000 L/m³.',
      args:['q','time'],fn:v=>60*v.time*v.q/1000}
  } else inputs.vol = {unitLabel:'Sampled volume', symbol:'V',label:'Sampled volume',value:volume,min_value:.1,max_value:40,step:.05,digits:2,unit:'m³'}
  const vol = flow ? T`\use{vol}` : T`\tangle{vol}`
  nodes.load = {dimensions: dim('Filter load', T`\frac{@b0 \times @vol}{@area}`),
    tex:T`L=\frac{\tangle{b0}\cdot ${vol}}{100\cdot\tangle{area}}`, unit:'1', label:'Load the filter', digits:4,
    flow:'1 Mm⁻¹ = 10⁻⁶ m⁻¹ and 1 cm² = 10⁻⁴ m². The metres cancel and 10⁻⁶ ÷ 10⁻⁴ gives 1/100.',
    args:['b0','vol','area'],fn:v=>opticalDepth(v.b0,v.vol,v.area)}
  if (clumps) inputs.p = {symbol:'p',label:'Clump parameter',unit:'1',value:P,min_value:.1,max_value:12,step:.01,digits:4}
  if (mesh) {
    inputs.h = {symbol:'h',label:'Open fraction',value:h,min_value:.1,max_value:.9,step:.001,digits:3,unit:'1'}
    inputs.alpha = {symbol:T`\alpha`,label:'Deposit contrast',value:alpha,min_value:1,max_value:100,step:1,unit:'1'}
    nodes.w = {dimensions: dim('Mean thickness', T`@h \times @alpha`),
      tex:T`\omega=1+\tangle{h}(\tangle{alpha}-1)`,unit:'1', label:'Keep the mean load fixed',
      flow:'Area fraction h and thickness ratio α have no units. Normalizing by ω preserves total loading.',
      args:['h','alpha'],fn:v=>omega(v.alpha,v.h)}
  }
  for (const zone of mesh ? ['opening','support'] : ['deposit']) {
    const top = zone === 'opening'
    const numerator = top ? T`\tangle{alpha}\use{load}` : T`\use{load}`
    const denominator = mesh ? T`\use{w}` : '1'
    const symbol = mesh ? (top ? 'T_o' : 'T_s') : 'T'
    // Use 1/(1/u + 1/p) for clumps so each incoming quantity appears once.
    const depth = clumps ? T`\frac{1}{\frac{${denominator}}{${numerator}}+\frac{1}{\tangle{p}}}`
      : mesh ? T`\frac{${numerator}}{${denominator}}` : numerator
    const local = !mesh ? '@load' : top ? T`\frac{@alpha \times @load}{@w}` : T`\frac{@load}{@w}`
    const label = mesh ? (top ? 'Through openings' : 'Through supports') : 'Transmission'
    nodes[zone] = {dimensions: dim(label, clumps ? T`${local},\,@p` : local, clumps ? T`\mathrm{clump},\,\exp` : T`\exp`),
      tex:T`${symbol}=\exp\!\left(-${depth}\right)`, label, unit:'1', digits:5,
      flow:clumps ? 'Add clumps within each zone using u/(1 + u/p) for local depth u. Transmission is a fraction.' : 'The exponential takes a unitless local depth and returns the fraction of light transmitted.',
      args:['load',...(mesh?['w']:[]),...(top?['alpha']:[]),...(clumps?['p']:[])],
      fn:v=>{
        const u = v.load * (top ? v.alpha : 1) / (mesh ? v.w : 1)
        return Math.exp(-(clumps ? saturate(u,v.p) : u))
      }}
  }
  if (mesh) nodes.deposit = {dimensions: dim('Area-weighted light', T`@h \times @opening + @h \times @support`),
    tex:T`T=\tangle{h}\use{opening}+(1-\tangle{h})\use{support}`,label:'Average the light', unit:'1', digits:5,
    flow:'Weight each light fraction by its share of the filter area before taking the logarithm.',
    args:['h','opening','support'],fn:v=>v.h*v.opening+(1-v.h)*v.support}
  nodes.tau = {dimensions: dim('Apparent depth', '@deposit', T`-\ln`),
    tex:T`\tau=-\ln\use{deposit}`, unit:'1', label:'Apparent optical depth', digits:4,
    flow:'The logarithm of a fraction gives a unitless optical depth.',args:['deposit'],fn:v=>-Math.log(v.deposit)}
  nodes.read = {dimensions: dim('Reported absorption', T`\frac{@area \times @tau}{@vol} \to \mathrm{m}^{-1}`, T`\times 10^6`),
    tex:T`B=\frac{100\cdot\tangle{area}\cdot\use{tau}}{${vol}}`, unit:'Mm⁻¹', label:'Reported absorption', digits:2,
    flow:'Area ÷ volume gives inverse length. Converting cm² to m² and m⁻¹ to Mm⁻¹ gives the factor 100.',
    args:['area','tau','vol'],fn:v=>100*v.area*v.tau/v.vol}
  return formulaDag(nodes,inputs)
}
