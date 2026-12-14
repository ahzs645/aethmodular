import assert from 'node:assert/strict'
import { test } from 'node:test'
import { unitGraph } from './formulaUnits.ts'
import { CUT, P, data, depositFor, fieldWidth, factors, lossAt, modelDepth, projection, sampleAir, screens, soot, flameResponse } from './hipsPaper.ts'
import { screenLight, WHITE_ALPHA, twoZoneInverse } from './hipsPattern.ts'
import { ols } from './stats.ts'
import { linearise, opticalDepth } from './hipsLinearise.ts'

const close = (x,y,eps = 1e-5) => assert.ok(Math.abs(x-y)<eps, x + ' ≠ ' + y)
test('two filters exposed to identical air recover the original only in the uniform limit', () => {
  for (const v of [1.8, 7.2, 12]) {
    const f = sampleAir(60,v)
    close(f.tau,opticalDepth(f.reported,v))
    close(linearise(f.tau,P),f.L)
    close(sampleAir(60,v,'Uniform').reported,60)
    close(f.transmission,Math.exp(-f.tau))
  }
  assert.ok(sampleAir(60,1.8).reported > sampleAir(60,7.2).reported)
})
test('the 17 IMPROVE medians cover the paper population and curves diverge outside support', () => {
  assert.equal(data.medians.length,17)
  assert.equal(data.medians.reduce((sum,d)=>sum+d.n,0),347936)
  const h=data.fits.find(f=>f.id==='hyper'), g=data.fits.find(f=>f.id==='gamma')
  assert.ok(modelDepth(h,500)<P && modelDepth(g,500)>P)
  close(h.heavy,.244701)
  close(g.heavy,.24294)
})
test('interpolation on each original scale independently reproduces all five point estimates', () => {
  for (const [k,v] of Object.entries(data.loss)) {
    close(lossAt(k,CUT),v.at45)
    assert.ok(v.lo < v.at45 && v.hi > v.at45)
    for(let i=20;i<=80;i++) assert.ok(Number.isFinite(lossAt(k,i/100)))
  }
  assert.equal(lossAt('csn',.1),null)
  close(lossAt('csn',.45),14.215357)
  close(lossAt('prev',.45),20.143726)
})
test('continuous rule joins the measured scale and invalid inverses do not return plausible values', () => {
  close(factors(CUT).excess,1)
  close(factors(CUT).step,1)
  close(factors(CUT+1e-7).excess,1)
  close(factors(CUT+1e-7).step,1.248675,.0001)
  for(const v of [P,3]) assert.ok(Object.values(factors(v)).every(Number.isNaN))
})
test('fixed populations and the later-month contrast stay distinct', () => {
  const common=data.periods.filter(d=>d.group==='same sites')
  assert.deepEqual(common.map(d=>d.sites),[153,153])
  close(common[1].loss-common[0].loss,15.042761)
  assert.equal(data.contrast.n,482)
  for(const r of data.transfer) close(r.diff,r.error-data.transfer[0].error)
  assert.ok(data.transfer[1].lo<0 && data.transfer[1].hi>0)
})
test('all six volume trials use the historical sample size and an ordered count grid', () => {
  assert.equal(data.trial.length,6)
  for (const site of data.trial) for (const s of site.scenarios) {
    assert.equal(s.counts.length,151)
    s.counts.forEach((n,i) => assert.ok(n>=0 && n<=site.n && (!i || n>=s.counts[i-1])))
    assert.throws(()=>projection(s,.475))
  }
  const addis=data.trial.find(s=>s.code==='ETAD').scenarios[1]
  assert.equal(projection(addis,2.5).above,124)
  assert.equal(projection(addis,1.35).above,24)
  close(projection(addis,1.35).target,1.348803)
  const delhi=data.trial.find(s=>s.code==='INDH')
  assert.equal(projection(delhi.scenarios[1],1.8).above,47)
})


test('mesh settings reproduce the two-volume example and conserve mean optical load', () => {
  const model = { h: screens.IMPROVE.open / 100, alpha: WHITE_ALPHA }
  const a = sampleAir(60,1.8,model), b = sampleAir(60,7.2,model)
  close(a.reported,56.10272)
  close(b.reported,44.22023)
  close(100*(1-b.reported/a.reported),21.17989)
  for (const h of [.1, .9, ...Object.values(screens).map(s=>s.open/100)]) {
    for (const alpha of [1,10,100]) for (const v of [1.8,7.2,12]) {
      const f = sampleAir(140,v,{h,alpha})
      const { opening, support } = screenLight(f.L,alpha,h)
      close(Math.log(opening), alpha*Math.log(support),1e-10)
      close(-h*Math.log(opening)-(1-h)*Math.log(support), f.L,1e-10)
      close(h*opening+(1-h)*support, f.transmission,1e-10)
      close(twoZoneInverse(f.tau,alpha,h),f.L,1e-10)
      if(alpha===1) close(f.reported,140)
      else assert.ok(f.reported < 140)
    }
  }
})


test('Jeronimo calibration uses all 12 paired laboratory rows and preserves the units', () => {
  const {pairs, fit} = soot
  assert.equal(pairs.length, 12)
  assert.equal(new Set(pairs.map(r=>r.id)).size, 12)
  assert.ok(pairs.every((r,i)=>r.tau>0 && r.ec>0 && (!i || r.ec>pairs[i-1].ec)))
  const row = pairs.at(-1)
  assert.equal(row.id,'0911-03')
  close(row.ec,24.434890991,1e-10)
  close(row.tau,2.5604349,1e-10)
  close(100*row.tau/row.ec,10.478602)
  assert.equal(pairs.filter(r=>r.tau>P).length,1)
  const slope = ols(pairs.map(r=>Math.log(r.ec)),pairs.map(r=>Math.log(r.tau))).slope
  close(slope,fit.slope,1e-10)
  assert.ok(fit.lo95<slope && fit.hi95>slope && fit.hi95<1)
  assert.equal(fit.replicates,4000)
})

test('soot field comparison changes the bend only and mesh uses its own settings', () => {
  const {ec,tau} = soot.pairs.at(-1)
  const s = flameResponse(ec)
  close(s.fitted,2.519743)
  close(s.compare,1.243430)
  close(100*(1-s.compare/tau),51.436759)
  close(linearise(s.compare,P),linearise(s.fitted,soot.fit.p),1e-10)
  const uniform = flameResponse(ec,{alpha:1,h:.638})
  close(uniform.compare, s.L)
  const mesh = flameResponse(ec,{alpha:10,h:.638})
  close(mesh.fitted, s.fitted)
  close(twoZoneInverse(mesh.compare,10,.638),s.L)
})

test('changing the field of view magnifies each pitch by five on the common deposit', () => {
  close(fieldWidth(false),21.2,.01)
  close(fieldWidth(true),4.24,.01)
  close(fieldWidth(false)/screens.SPARTAN.pitch,13.6)
  close(screens.IMPROVE.pitch,.3935,.0001)
  close(screens.CSN.pitch,.2)
  for (const {pitch} of Object.values(screens)) {
    close(pitch/fieldWidth(true),5*pitch/fieldWidth(false))
  }
})

test('clumps act within each zone, reducing to clumps alone at equal loading', () => {
  for (const {open} of Object.values(screens)) {
    const h = open/100
    for (const volume of [1.8,7.2,12]) {
      const read = (kind, alpha) => sampleAir(60,volume,depositFor(kind,alpha,h))
      close(read('Warren mesh',1).reported,60)
      close(read('Mesh + clumps',1).tau,read('Clumped',10).tau)
      const combined = read('Mesh + clumps',10)
      const u = combined.L / (1+9*h)
      const t = x => Math.exp(-x/(1+x/P))
      close(combined.transmission, h*t(10*u)+(1-h)*t(u))
      assert.ok(combined.tau < read('Warren mesh',10).tau)
      assert.ok(combined.tau < read('Clumped',1).tau)
      close(flameResponse(combined.L/soot.fit.a,depositFor('Mesh + clumps',10,h)).compare, combined.tau)
    }
  }
})

import { airGraph } from './hipsAirGraph.ts'
import { sampling,networkData,depositTypes } from './hipsPaper.ts'

test('all air DAGs compute the displayed reading and honor network volume, area and geometry',()=>{
  for (const screen of Object.keys(screens)) for (const actual of [false,true]) {
    const {volume,first,exposed,alpha,flow} = sampling(screen,actual)
    close(volume/first,4)
    close(exposed,actual && screen==='CSN'?11.86:3.53)
    close(volume,actual ? {IMPROVE:32.832,CSN:9.648,SPARTAN:7.272}[screen] : 7.2)
    const h = screens[screen].open/100
    for(const kind of depositTypes) {
      const dag=airGraph({kind,volume,flow,exposed,alpha,ideal:60,h})
      const units = unitGraph(dag)
      assert.ok(units)
      const rules = Object.fromEntries(units.state.formulas.map(f => [f.name, f.tex]))
      assert.match(rules.b0, /10\^\{-6\}/)
      assert.match(rules.area, /10\^\{-4\}/)
      assert.ok(rules.read.includes('10^6'))
      assert.ok(rules.load.includes(String.raw`\frac{\use{b0} \times \use{vol}}{\use{area}}`))
      assert.ok(rules.read.includes(String.raw`\frac{\use{area} \times \use{tau}}{\use{vol}}`))
      for (const f of [...dag.state.formulas, ...units.state.formulas]) assert.doesNotMatch(f.tex, /\/|\\div\b/, f.name)
      assert.equal(rules.vol.includes(String.raw`\tfrac{60}{1000}`), !!flow)
      assert.deepEqual(units.edges.filter(([a]) => !(a in dag.unitInputs)).sort(), [...dag.edges].sort())
      assert.deepEqual(units.edges.filter(([, b]) => b === 'load').map(([a]) => a).sort(), ['area','b0','vol'])
      const {outputs:v,errors} = dag.compute(dag.state.values)
      const read=sampleAir(60,volume,depositFor(kind,alpha,h),exposed)
      assert.deepEqual(errors,{})
      close(v.load,read.L)
      close(v.deposit,read.transmission)
      close(v.tau,read.tau)
      close(v.read,read.reported)
      if (flow) close(dag.compute({...dag.state.values,time:6}).outputs.vol,first)
    }
  }
})

test('field overlays and Addis sensitivity reproduce the frozen comparison',()=>{
  for (const name of Object.keys(screens)) {
    const net = networkData[name]
    assert.equal(net.groups.length,12)
    assert.equal(net.groups.reduce((a,g)=>a+g.n,0),name==='SPARTAN'?168:2350)
    for (const g of net.groups) assert.ok(g.lo<=g.y && g.y<=g.hi)
  }
  const x=networkData.test
  close(x.share,100*(1-x.predicted)/(1-x.observed))
  close(x.observed,.46149315)
  close(x.share,50.11431)
  close(x.allShare,40.79824)
  assert.ok(x.lo<x.share && x.share<x.hi)
  assert.equal(x.months,21)
  for (const v of x.sensitivity.filter(r=>r.alpha===1)) close(v.share,0)
  close(x.models.mesh.error,.16737)
  close(x.models.clumps.error,.09505)
  close(x.models.combined.error,.094284)
})
