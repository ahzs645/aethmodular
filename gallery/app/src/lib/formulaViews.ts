import { stripNotes, type Formula, type FormulaDag } from './formulaDag.ts'

/** Only output-to-input relationships are arrows. Two equations sharing a control can be independent. */
export function splitFormulas(dag: FormulaDag) {
  const connected = new Set(dag.edges.flat())
  const standalone = dag.state.formulas.filter(f => !connected.has(f.name))
  if (!connected.size || !standalone.length) return { graph: dag.state, standalone: [] }
  // Keep all parameters and route waypoints. Only the isolated output cards move to their own view.
  const omit = new Set(standalone.map(f => f.name))
  const graph = { ...dag.state,
    formulas: dag.state.formulas.filter(f => !omit.has(f.name)),
    layers: dag.state.layers.map(row => row.filter(k => !omit.has(k))).filter(row => row.length),
  }
  return { graph, standalone }
}

/** Replace widget tokens by their actual symbols for the stand-alone and dimension views. */
export function formulaText(dag: FormulaDag, f: Formula) {
  return stripNotes((f.lhs ? f.lhs + ' = ' : '') + f.tex)
    .replace(/\\(use|tangle)\{([^}]+)\}/g, (_, kind, key) => {
      const symbol = kind === 'tangle' ? dag.state.parameters[key]?.symbol : dag.state.formulas.find(x => x.name === key)?.symbol
      return '{' + (symbol ?? key) + '}'
    })
}
