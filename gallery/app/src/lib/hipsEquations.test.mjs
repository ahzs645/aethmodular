import { test } from 'node:test'
import assert from 'node:assert/strict'
import katex from 'katex'
import { unitAnnotator, unitGraph, unitLayout, withInlineUnits } from './formulaUnits.ts'
import { splitFormulas, formulaText } from './formulaViews.ts'
import { macGraph } from './macEquations.ts'
import { loadingGraph } from './aethEquations.ts'
import { curveGraph, readingGraph, siteFitGraph } from './hipsEquations.ts'

// reference values from the Python pipeline (scripts/hips_loading.py, reference_closure.py; White Eq. 15 by brentq)
const near = (got, want, tol = 2e-5) => assert.ok(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), `${got} vs ${want}`)

test('reading one filter: ETAD-0017 at τ∞ 2.26, α 10', () => {
  const dag = readingGraph({ hips_bc: 4.0238, volume_m3: 7.1136, mac: 10, ceiling: 2.2596 })
  assert.deepEqual([dag.state.values.fabs, dag.state.values.vol, dag.state.values.tinf], [40.238, 7.1136, 2.2596])
  const o = dag.state.outputs
  const want = { tau: 0.810870, bc: 4.0238, u: 0.358855, k: 1.559711, tlin: 1.264722, bclin: 6.275964, w: 6.742, xw: 1.048930, kw: 1.293586, bcw: 5.205131 }
  for (const [k, v] of Object.entries(want)) near(o[k], v)
})

test('past the ceiling our factor has no answer; White still does', () => {
  const dag = readingGraph({ hips_bc: 4.0238, volume_m3: 7.1136, mac: 10, ceiling: 2.2596 })
  const { outputs } = dag.compute({ ...dag.state.values, fabs: 200, vol: 40 })
  assert.equal(outputs.k, null)
  assert.equal(outputs.bclin, null)
  assert.ok(outputs.kw > 1)
})

test('the forward curve and where the two models meet', () => {
  const dag = curveGraph({ a_per_ug: 0.037213, area: 3.53, ceiling: 2.2596 })
  near(dag.state.values.sigma, 13.136189, 1e-10)
  const o = dag.state.outputs
  const want = { a: 0.037213, x: 1.48852, tau: 0.897372, w: 6.742, tauw: 1.020470, vc: 0.885112, vw: 0.411563, teq: 4.85952, pix: 1.016111 }
  for (const [k, v] of Object.entries(want)) near(o[k], v)
})

test('unit flow covers every argument and output, resolving widget tokens in every equation', () => {
  const dags = [
    readingGraph({ hips_bc: 4, volume_m3: 7, mac: 10, ceiling: 2.26 }),
    curveGraph({ a_per_ug: 0.037213, area: 3.53, ceiling: 2.2596 }),
    siteFitGraph({ load: 33.599, slope: 0.04137, ceiling: 1.896, publishedSlope: 0.03555, published: 2.2596 }),
    loadingGraph(),
    macGraph({ sums: { n: 3, sff: 150, syy: 2, sfy: 15 }, mac0: 10, lambda0: 2 }),
  ]
  for (const dag of dags) {
    const { graph, standalone } = splitFormulas(dag)
    const units = unitGraph(dag)
    assert.ok(units, graph.formulas[0].name)
    const render = f => katex.renderToString(f, { throwOnError: true, strict: 'ignore', trust: true })
    for (const f of withInlineUnits(unitAnnotator(dag), dag.state.formulas)) {
      const tex = formulaText(dag, f)
      assert.doesNotMatch(tex, /\/|\\div\b/, f.name)
      const html = render(tex)
      assert.ok(html.includes('data-fdag-unit="' + f.name + '"'))
    }
    assert.deepEqual(units.state.parameters, {})
    assert.deepEqual(units.edges.filter(([a]) => !(a in dag.unitInputs)).sort(), [...dag.edges].sort())
    for (const columns of [1, 2]) {
      const { layers, routes } = unitLayout(units, columns)
      assert.deepEqual(routes.map(r => [r[0], r.at(-1)]), units.edges)
      for (const row of layers) assert.ok(row.filter(k => !k.startsWith('!')).length <= columns)
      for (const route of routes) {
        const first = layers.findIndex(row => row.includes(route[0]))
        route.forEach((key, i) => assert.ok(layers[first + i].includes(key)))
      }
    }
    for (const f of units.state.formulas) {
      const tex = formulaText(units, f)
      assert.doesNotMatch(tex, /\/|\\div\b/, f.name)
      render(tex)
      assert.equal(f.has_fn, false)
      assert.doesNotMatch(f.tex, /@|undefined|tangle/)
      assert.ok(!standalone.some(isolated => isolated.name === f.name))
      const producer = graph.formulas.find(src => src.name === f.name)
      if (producer) assert.deepEqual(f.color, producer.color)
    }
    assert.deepEqual(new Set([...graph.formulas, ...standalone]), new Set(dag.state.formulas))
    for (const f of dag.state.formulas) {
      assert.doesNotMatch(formulaText(dag, f), /\\(?:tangle|use|note)\{/)
      assert.ok(dag.steps[f.name].flow, f.name)
      for (const key of [f.name, ...dag.steps[f.name].args]) assert.ok(dag.units[key], key)
      for (const input of dag.steps[f.name].args.filter(k => !(k in dag.state.parameters))) {
        assert.ok(dag.edges.some(([a, b]) => a === input && b === f.name), input + ' → ' + f.name)
      }
    }
  }
  assert.deepEqual(splitFormulas(dags[1]).standalone.map(f => f.name), ['vc', 'pix'])
  assert.equal(dags[1].compute({ ...dags[1].state.values, alpha: 1 }).outputs.teq, null)
  near(dags[2].state.outputs.fit, 0.80192, 0.0005)
  near(dags[2].state.outputs.published, 0.781, 0.0005)
})

test('unloaded filter has unit multipliers and zero BC in both models', () => {
  const { outputs } = readingGraph({ hips_bc: 0, volume_m3: 7, mac: 10, ceiling: 2.26 }).state
  assert.deepEqual([outputs.k, outputs.kw, outputs.bclin, outputs.bcw], [1, 1, 0, 0])
})
