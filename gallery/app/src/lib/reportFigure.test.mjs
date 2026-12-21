import test from 'node:test'
import assert from 'node:assert/strict'
import { reportFigure, canEditFigure } from './reportFigure.ts'
const colour = () => '#112233'
test('selected observations keep their units, groups and null gaps without changing the rows', () => {
  const spec = { kind:'scatter', title:'Stations', x:'a', y:'b', xLabel:'A', yLabel:'B', color:'site' }
  const rows = [{site:'North',a:0,b:1},{site:'South',a:1,b:null},{site:'South',a:1,b:2}]
  const chart = reportFigure(spec,rows,colour)
  assert.deepEqual(chart.series.map(s=>s.points),[[[0,1]],[[1,2]]])
  assert.equal(chart.series[1].color,'#112233')
  chart.series[0].points[0][1] = 8
  assert.equal(rows[0].b,1)
  assert.equal(canEditFigure({...spec,kind:'sweep',aggregate:{stat:'median'}}),true)
})
test('ordered bars convert fractions once and retain the reference', () => {
  const chart=reportFigure({title:'Sites',kind:'bars',label:'site',value:'v',format:'pct',sort:'desc',reference:.5},
    [{site:'A',v:0},{site:'B',v:.75}],colour)
  assert.deepEqual(chart.options.categories,['B','A'])
  assert.deepEqual(chart.series[0].points,[[0,75],[1,0]])
  assert.equal(chart.options.annotations[0].value,50)
})

test('advanced scientific copies keep bins, weights, limits and missing cells', () => {
  const rows = [{a:1,b:3,lo:2,hi:4,n:3},{a:2,b:5,lo:4,hi:7,n:1}]
  const copy = x => reportFigure({title:'Lab',value:'b',xLabel:'Measured',...x},rows,colour)
  const trace = x => copy(x).panels[0].series[0]
  assert.deepEqual(copy({kind:'heatmap',row:'a',column:'b'}).cells,[[3,null],[null,5]])
  assert.equal(trace({kind:'ecdf',count:'n'}).points[1].y,.75)
  assert.ok(trace({kind:'histogram',bins:8}).points.length>1)
  assert.deepEqual(trace({kind:'spectrum',wn:'a',y:'b',window:[2,3]}).points.map(p=>p.x),[2])
  assert.equal(trace({kind:'sweep',x:'a',y:'b',aggregate:{stat:'median'}}).points[1].y,5)
  const intervals = trace({kind:'intervals',row:'a',panels:[{label:'Test',value:'b',lo:'lo',hi:'hi'}]})
  assert.deepEqual(intervals.points[1].range,[4,7])
  assert.equal(intervals.marksOnly,true)
  for(const kind of ['custom','table']) assert.equal(canEditFigure({kind}),false)
})

test('the first and last interval labels survive a dense report copy', () => {
  const rows = Array.from({length: 20}, (_, i) => ({name: 'Site '+(i+1), v:i, lo:i-1, hi:i+1}))
  const copy=reportFigure({title:'Interval study',kind:'intervals',row:'name',
    panels:[{label:'Range',value:'v',lo:'lo',hi:'hi'}]},rows,colour)
  assert.equal(copy.ticks.length,12)
  assert.equal(copy.ticks[0].label,'Site 1')
  assert.equal(copy.ticks.at(-1).label,'Site 20')
  assert.equal(copy.panels[0].series[0].points.length,20)
})
