#!/usr/bin/env node
/**
 * The ⌘K search's index (src/chartIndex.json): every chart title in the gallery, the tab (and
 * meeting page) it sits on, and the component that draws it, read from the source so a new
 * ChartFrame is searchable without being registered. A file's tab comes from where it lives
 * (FILE_TABS), else from the nearest file that imports it.
 *
 *   node scripts/build-chart-index.mjs          write src/chartIndex.json
 *   node scripts/build-chart-index.mjs --check  exit 1 if it is out of date (npm test runs the same check)
 */
import fs from 'node:fs'
import { visualTypes } from './visual-types.mjs'
import path from 'node:path'
import ts from 'typescript'
import { fileURLToPath } from 'node:url'

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src')
const OUT = path.join(SRC, 'chartIndex.json')

/** where a file is drawn: a tab, or 'meeting:<key>' for a meeting page; first match wins */
const FILE_TABS = [
  [/^pages\/HipsWarren/, () => 'meeting:hips-warren'],
  [/^pages\/HipsBendChecks/, () => 'meeting:hips-checks'],
  [/^pages\/HipsStoryPage/, () => 'meeting:hips-story'],
  [/^pages\/HipsPartsPage/, () => 'meeting:hips-parts'],
  [/^pages\/HipsLinearisePage/, () => 'meeting:hips-linearise'],
  [/^charts\/(correlation|distribution|evolution|ranking|partOfWhole|map|flow|pmf|calibration|weather|aeronet)\//, (m) => m[1]],
  [/^pages\/WeatherPage/, () => 'weather'],
  [/^pages\/AeronetPage/, () => 'aeronet'],
  [/^pages\/CalibrationPage/, () => 'calibration'],
  [/^pages\/Baseline|^components\/FullRangeVibes/, () => 'baseline'],
  [/^pages\/SimilarityPage|^components\/SimilaritySpectra/, () => 'similarity'],
  [/^pages\/MeetingFollowupPage/, () => 'meeting:followup'],
  [/^pages\/SatoshiFollowupPage|^components\/SatoshiSpectra/, () => 'meeting:satoshi'],
  [/^pages\/BlanksPage/, () => 'blanks'],
  [/^pages\/CensusPage/, () => 'census'],
  [/^meetings\/(.+)\.meeting\.ts$/, (m) => `meeting:${meetingId(m.input)}`],
]

const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
  const p = path.join(dir, e.name)
  return e.isDirectory() ? walk(p) : /\.(tsx|ts)$/.test(e.name) && !e.name.endsWith('.d.ts') ? [p] : []
})
const rel = (p) => path.relative(SRC, p).split(path.sep).join('/')
const read = (r) => fs.readFileSync(path.join(SRC, r), 'utf8')
function meetingId(r) { return read(r).match(/\bid:\s*'([^']+)'/)?.[1] ?? path.basename(r, '.meeting.ts') }

/** a title as written: a string, or a template literal with its ${…} parts shown as "…" */
function literal(s) {
  const m = s.match(/^\s*(?:"([^"]*)"|'((?:[^'\\]|\\.)*)'|\{\s*(?:'((?:[^'\\]|\\.)*)'|"([^"]*)"|`((?:[^`\\]|\\.)*)`)\s*\}|`((?:[^`\\]|\\.)*)`)/)
  if (!m) return null
  const t = m.slice(1).find((x) => x !== undefined)
  return t.replace(/\$\{[^}]*\}/g, '…').replace(/\\(.)/g, '$1').replace(/\s+/g, ' ').trim()
}

/** the first string inside a {…} expression (a ternary, a `?? 'fallback'`), or the literal a variable was set to */
const FIRST_STRING = /"([^"]+)"|'((?:[^'\\]|\\.)+)'|`((?:[^`\\]|\\.)+)`/
/** a template literal's text from its opening backtick, every ${…} (nested templates included) as "…" */
function templateText(s, i) {
  let out = ''
  for (i += 1; i < s.length && s[i] !== '`'; i++) {
    if (s[i] === '\\') { out += s[++i] ?? ''; continue }
    if (s[i] === '$' && s[i + 1] === '{') {
      let depth = 0
      for (i += 1; i < s.length; i++) {
        if (s[i] === '`') { i = skipTemplate(s, i); continue }
        if (s[i] === '{') depth++
        else if (s[i] === '}' && --depth === 0) break
      }
      out += '…'
      continue
    }
    out += s[i]
  }
  return out.replace(/\s+/g, ' ').trim()
}
function skipTemplate(s, i) {
  for (i += 1; i < s.length && s[i] !== '`'; i++) {
    if (s[i] === '\\') i++
    else if (s[i] === '$' && s[i + 1] === '{') { let d = 0; for (i += 1; i < s.length; i++) { if (s[i] === '`') { i = skipTemplate(s, i); continue } if (s[i] === '{') d++; else if (s[i] === '}' && --d === 0) break } }
  }
  return i
}

function titleOf(s, before) {
  const t = s.match(/^\s*\{?\s*`/)
  if (t) return templateText(s, t[0].length - 1)
  const direct = literal(s)
  if (direct) return direct
  if (!s.startsWith('{')) return null
  let depth = 0, i = 0
  for (; i < s.length; i++) { if (s[i] === '{') depth++; else if (s[i] === '}' && --depth === 0) break }
  const expr = s.slice(1, i).trim()
  const inner = expr.match(FIRST_STRING)
  if (inner) return literal(inner[0])
  if (/^\w+$/.test(expr)) {
    // a default parameter (title = '…'), else the last const / let before the chart
    const param = [...before.matchAll(new RegExp(`[({,]\\s*${expr}\\s*=\\s*(['"][\\s\\S]{0,300})`, 'g'))].pop()
    const pl = param?.[1].match(FIRST_STRING)
    if (pl) return literal(pl[0])
    const set = [...before.matchAll(new RegExp(`\\b(?:const|let)\\s+${expr}\\s*=\\s*([\\s\\S]{0,400})`, 'g'))].pop()
    const lit = set?.[1].match(FIRST_STRING)
    if (lit) return literal(lit[0])
  }
  return null
}

// Resolve the investigation component and its subpage from the two route registries.
function experimentRoutes() {
  const byKey = new Map(Array.from(read('experiments/index.ts').matchAll(/key: '([^']+)', area: '([^']+)'/g), m=>[m[1],m[2]]))
  const routes = new Map()
  const src = read('pages/ExperimentalPage.tsx')
  for (const [,key,line] of src.matchAll(/experiment === '([^']+)' && (.*)/g)) {
    const component = [...line.matchAll(/<([A-Z]\w*)\b/g)].at(-1)?.[1]
    if (component && byKey.has(key)) routes.set(`pages/experimental/${component}.tsx`, `section:${byKey.get(key)}:${key}`)
  }
  return routes
}

/** Follow the page registry, including the one instrument study that is lazy-loaded outside its section. */
function instrumentRoutes() {
  const routes = new Map()
  for (const [, key, component] of read('sections/instruments/pages.ts').matchAll(/key: '([^']+)', label: .*?Page: (\w+)/g)) {
    const file = component === 'LoadingK' ? 'pages/experimental/AethLoadingStudy.tsx' : `sections/instruments/pages/${component}.tsx`
    routes.set(file, `section:aethalometer:${key}`)
  }
  return routes
}

/** The availability views share files. Route each chart by its containing view component. */
function availabilityRoutes() {
  const src = read('pages/DataAvailabilityPage.tsx')
  const routes = new Map([['NetworkAvailability', 'Network coverage']])
  for (const [, key, component] of src.matchAll(/view === '([^']+)' \? <(\w+)/g)) routes.set(component, key)
  return routes
}

function chartsIn(r) {
  const src = read(r)
  const out = []
  // PageChoices contributes controls to several pages, with no chart of its own.
  if (r === 'lib/pageChoices.tsx') return out
  const engines = r.startsWith('charts/') || r.startsWith('sections/instruments/pages/')
  if (r.endsWith('.tsx') && (engines || /<(?:ChartFrame|Figure|SavedFigure)\b/.test(src))) {
    const source = ts.createSourceFile(r, src, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX)
    const tags = new Set(['ChartFrame', 'Figure', 'SavedFigure', ...(engines ? ENGINES : [])])
    function visit(node) {
      if ((ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) && tags.has(node.tagName.getText(source))) {
        const props = node.attributes.properties.filter(ts.isJsxAttribute)
        const attr = name => props.find(p => p.name.getText(source) === name)?.initializer
        const before = src.slice(0, node.getStart(source))
        const titleValue = attr('title')
        // A conditional's comparison string (e.g. by === 'site') is not a chart title.
        const expr = titleValue && ts.isJsxExpression(titleValue) && titleValue.expression
        const branch = expr && ts.isConditionalExpression(expr) && [expr.whenTrue, expr.whenFalse].find(ts.isStringLiteral)
        const title = branch ? branch.text : titleValue && titleOf(titleValue.getText(source), before)
        if (title) {
          const idValue = attr('id')
          // findChart also accepts the common prefix of a chart with a mode suffix.
          const id = idValue && (ts.isStringLiteral(idValue) ? idValue.text : titleOf(idValue.getText(source), before)?.replace(/-…$/, ''))
          const component = [...before.matchAll(/function\s+([A-Z]\w*)\s*[(<]/g)].pop()?.[1]
          // Skip missing-export placeholders and the unpublished Phoenix study.
          if ((id?.endsWith('-missing') && id !== 'aq-min-missing') || id === 'wp-drain') return
          const frame = ts.isJsxOpeningElement(node) ? node.parent : node
          const tags = [...frame.getText(source).matchAll(/<([A-Za-z][\w]*)\b/g)].map(m=>m[1])
          const kind = attr('kind')
          if (kind && ts.isStringLiteral(kind)) tags.push(kind.text)
          const types = visualTypes([component ?? '', ...tags])
          const findingValue = attr('finding')
          const finding = findingValue && titleOf(findingValue.getText(source), before)
          out.push({ title, ...(finding ? { finding } : {}), types, ...(id ? { id } : {}), ...(component ? { component } : {}) })
        }
      }
      ts.forEachChild(node, visit)
    }
    visit(source)
  }
  // declared meeting pages: figures' `title: '…'` (src/meetings/*.meeting.ts)
  if (r.endsWith('.meeting.ts')) {
    for (const m of src.matchAll(/\bkind:\s*'(\w+)'[^\n]*?\bid:\s*'([^']+)'[\s\S]{0,600}?\btitle:\s*('(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)(?:,\s*finding:\s*('(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`))?/g)) {
      out.push({ title: literal(m[3]), ...(m[4] ? { finding: literal(m[4]) } : {}), id: m[2], component: m[1], types: visualTypes([m[1]]) })
    }
  }
  return out
}

/** components whose ChartFrame takes its title from a prop: a call to one with its own title is a chart */
let ENGINES = []

export function buildIndex() {
  const files = walk(SRC).map(rel)
  ENGINES = files.filter((f) => f.startsWith('charts/')).flatMap((f) => {
    const src = read(f)
    return /<ChartFrame\b[^>]*?\btitle=\{title\}/.test(src) ? [...src.matchAll(/export function\s+([A-Z]\w*)/g)].map((m) => m[1]).slice(0, 1) : []
  })
  const importers = new Map()
  for (const f of files) {
    // static imports and lazy ones (import('@/…')), so a chart split out of the main bundle keeps its tab
    for (const m of read(f).matchAll(/(?:from\s+|import\()'(@\/|\.\.?\/)([^']+)'/g)) {
      const target = m[1] === '@/' ? m[2] : path.posix.normalize(path.posix.join(path.posix.dirname(f), m[1] + m[2]))
      const hit = files.find((x) => x === target || x === `${target}.tsx` || x === `${target}.ts`)
      if (hit) importers.set(hit, [...(importers.get(hit) ?? []), f])
    }
  }
  const pages = new Map([...experimentRoutes(), ...instrumentRoutes()])
  const availability = availabilityRoutes()
  const direct = (f) => { if (pages.has(f)) return pages.get(f)
    for (const [re, fn] of FILE_TABS) { const m = f.match(re); if (m) return fn(m) } return null }
  // a shared component takes the place(s) of the nearest files that import it
  const placesOf = (f, seen = new Set()) => {
    const d = direct(f)
    if (d) return [d]
    if (seen.has(f)) return []
    seen.add(f)
    return [...new Set((importers.get(f) ?? []).flatMap((g) => placesOf(g, seen)))]
  }
  const charts = []
  for (const f of files.sort()) {
    const found = chartsIn(f)
    if (!found.length) continue
    const places = placesOf(f)
    for (const c of found) for (const p of places.length ? places : ['']) {
      const view = (f === 'components/NotebookAvailability.tsx' || f === 'pages/DataAvailabilityPage.tsx') && availability.get(c.component)
      const [tab, meeting, page] = view ? ['availability', undefined, view]
        : p.startsWith('section:') ? [p.split(':')[1], undefined, p.split(':')[2]]
        : p.startsWith('meeting:') ? ['meeting', p.slice(8), undefined] : [p, undefined, undefined]
      if (!tab) continue
      if (!charts.some(chart => chart.tab === tab && chart.meeting === meeting && chart.page === page && chart.id === c.id && chart.title === c.title && chart.file === f)) {
        charts.push({ ...c, tab, ...(meeting ? { meeting } : {}), ...(page ? { page } : {}), file: f })
      }
    }
  }
  return { note: 'Generated by scripts/build-chart-index.mjs; do not edit by hand.', charts }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
if (isMain) {
  const next = JSON.stringify(buildIndex(), null, 1) + '\n'
  if (process.argv.includes('--check')) {
    const cur = fs.existsSync(OUT) ? fs.readFileSync(OUT, 'utf8') : ''
    if (cur !== next) { console.error('src/chartIndex.json is out of date: run npm run index:charts'); process.exit(1) }
  } else {
    fs.writeFileSync(OUT, next)
    console.log(`wrote src/chartIndex.json (${JSON.parse(next).charts.length} charts)`)
  }
}
