/**
 * Old PMF links, rewritten to the settings the PMF pages read now (pure, for main.tsx and the node test).
 *
 *  - `pmf.view=advanced` is part of Fixed profiles.
 *  - Single and Repeated share one pair and one measure. `networkpmf.validation` was the mode's older key: a link that
 *    has it as Repeated keeps the pair and the measure it had under `temporal.*`, defaults included.
 *  - `pair.open` was the profile dialog's older key. It shared its spectral window with Fixed profiles, so a link with
 *    the dialog open keeps that window under the dialog's own key.
 *  - 'Changed dominant' was one of the filter groups; it is now a switch on top of them.
 *
 * Works under any prefix, so Dashboard tiles saved earlier keep their settings too. Null when nothing is old.
 */
const measures: Record<string, string> = { 'Paired gap': 'Gap to local', 'P90 error': '90th percentile' }
const old = ['networkpmf.validation', 'temporal.source', 'temporal.target', 'temporal.metric', 'pair.open'] as const

export function mapPmfLink(search: string): string | null {
  const q = new URLSearchParams(search)
  const has = (v: string | null): v is string => v !== null && v !== ''
  let changed = false
  const put = (key: string, value: string | null) => { changed = true; if (has(value)) q.set(key, value); else q.delete(key) }
  if (q.get('pmf.view') === 'advanced') put('pmf.view', 'fixed')
  const prefixes = new Set([...q.keys()].flatMap(k => old.filter(o => k.endsWith(o)).map(o => k.slice(0, -o.length))))
  for (const p of prefixes) {
    const get = (key: string) => q.get(p + key)
    if (get('networkpmf.validation') === 'Repeated') {
      const metric = get('temporal.metric') ?? 'Paired gap'
      const next = { mode: 'Repeated', source: get('temporal.source') ?? 'ZAJB', target: get('temporal.target') ?? 'ZAPR',
        metric: measures[metric] ?? metric }
      for (const [k, v] of Object.entries(next)) put(p + 'networkpmf.' + k, v)
    }
    if (get('networkpmf.validation') === 'Repeated') for (const [from, to] of [['temporal', 'networkpmf'], ['temporalgap', 'networkpmfgap']])
      for (const k of ['.palette', '.reverse']) if (has(get(from + k))) { put(p + to + k, get(from + k)); put(p + from + k, null) }
    const open = get('pair.open')
    if (has(open)) {
      put(p + 'pair.compare', open === 'no' ? null : 'yes')
      if (open !== 'no') for (const k of ['window', 'zoom']) {
        if (has(get('fixed.' + k)) && !has(get('networkpmf.' + k))) put(p + 'networkpmf.' + k, get('fixed.' + k))
      }
    }
    for (const k of old) if (get(k) !== null) put(p + k, null)
  }
  for (const k of [...q.keys()].filter(k => k.endsWith('replay.group'))) {
    if (q.get(k) !== 'Changed dominant') continue
    put(k.slice(0, -'group'.length) + 'changed', 'on')
    put(k, null)
  }
  return changed ? q.toString() : null
}

/** Rewrites the address in place; the charts read it afterwards (main.tsx, before the first render and on popstate). */
export function upgradePmfLink() {
  const next = mapPmfLink(window.location.search)
  if (next === null) return
  window.history.replaceState(null, '', window.location.pathname + (next ? '?' + next : '') + window.location.hash)
}
