/**
 * Builds the paper: `npm run build` writes output/hips-paper.docx (Document Kit) and output/hips-paper.zip (Researcher),
 * with every figure drawn by GraphKit from figures.mjs. See README.md for the two kits it needs.
 */
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Resvg } from '@resvg/resvg-js'
import { strToU8, zipSync } from 'fflate'
import { build } from './figures.mjs'
import { kit } from './kits.mjs'

const HERE = fileURLToPath(new URL('.', import.meta.url))
const OUT = join(HERE, 'output')
const { renderChartSvg, readFigure } = await kit('GRAPH_KIT', 'dist/report.js')
const dk = await kit('DOCUMENT_KIT', 'dist/index.js')
const { writeDocx } = await kit('DOCUMENT_KIT', 'dist/docx.js')
if (!dk.equation || !dk.parseEquation) throw new Error('This Document Kit has no equation block. Apply patches/document-kit-manuscripts.patch to it.')

const text = (path) => readFileSync(join(HERE, path), 'utf8')
const paper = JSON.parse(text('paper.json'))
const references = JSON.parse(text('references.csl.json'))
const { figures, values, tables: computed } = build()

// ------------------------------------------------------------------ text: values, then asset numbers
const fill = (source, where) =>
  source.replace(/\{\{(\w+)\}\}/g, (_, name) => {
    if (!(name in values)) throw new Error(`${where}: no value called {{${name}}} in figures.mjs`)
    return String(values[name])
  })
const sections = paper.sections.map((s) => ({ ...s, content: fill(text(`sections/${s.file}`), s.file).trim() }))
const assets = new Map(paper.assets.map((a) => [a.key, { placement: 'MAIN', ...a, caption: a.caption && fill(a.caption, a.key) }]))
const sulfate = JSON.parse(text('data/improve_sulfate_fifths.json'))
for (const a of assets.values()) {
  if (a.kind === 'FIGURE') {
    const { parts = [figures[a.key]], gapMm = 0, shade = [] } = figures[a.key]
    Object.assign(a, { parts: parts.map(readFigure), gapMm, shade })
  }
  if (a.kind === 'TABLE')
    a.table = a.key === 'tab-sulfate'
      ? ['| Group | Ammonium sulfate share of PM2.5 | Ceiling $\\tau_\\infty$ | 5 to 95 % |', '|---|---|---|---|', ...sulfate.rows.map((r) => `| ${r.join(' | ')} |`)].join('\n')
      : computed[a.key] ?? fill(text(`tables/${a.key}.md`), a.key).trim()
}
// Numbered where they are placed, in order; a figure or table must be placed exactly once.
const counts = {}
for (const s of sections)
  for (const [, key] of s.content.matchAll(/\[\[asset:([^\]]+)\]\]/g)) {
    const a = assets.get(key)
    if (!a) throw new Error(`${s.file}: no asset ${key}`)
    if (a.number) throw new Error(`${key} is placed twice`)
    if ((s.placement === 'SUPPLEMENT') !== (a.placement === 'SUPPLEMENT')) throw new Error(`${key} is placed in the wrong part`)
    const series = `${a.placement}/${a.kind}`
    counts[series] = (counts[series] ?? 0) + 1
    a.number = (a.placement === 'SUPPLEMENT' ? 'S' : '') + counts[series]
    a.section = s.file
  }
for (const a of assets.values()) if (!a.number) throw new Error(`${a.key} is never placed`)
const anchor = (key) => key.replaceAll('-', '_') // Word allows no hyphen in a bookmark
const label = (a) => (a.kind === 'EQUATION' ? `Eq.\u00a0(${a.number})` : `${a.kind === 'FIGURE' ? 'Fig.' : 'Table'}\u00a0${a.number}`)

// ------------------------------------------------------------------ Markdown to blocks, through pandoc for the citations
const citeText = (s) =>
  s.replace(/\[#([^\]\s]+)\]/g, (_, key) => {
    if (!assets.has(key)) throw new Error(`no asset ${key}`)
    return `[${label(assets.get(key))}](#${anchor(key)})`
  }).replace(/\[\[asset:([^\]]+)\]\]/g, 'ASSETPLACE$1').replace(/PM2\.5/g, 'PM~2.5~').replace(/(\d) (?=%|µg|m³|m²|cm²|Mm⁻¹|nm)/g, '$1\u00a0')
const pandoc = (markdown) =>
  JSON.parse(
    execFileSync(
      'pandoc',
      ['-f', 'markdown-smart-implicit_figures', '-t', 'json', '--citeproc', '--bibliography', join(HERE, 'references.csl.json'),
        '--csl', join(HERE, '../citations/styles/copernicus-publications.csl')],
      { input: markdown, maxBuffer: 1 << 26 },
    ),
  ).blocks
const marker = (name) => `# MARK ${name}\n\n`
const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim())
const tables = [...assets.values()].filter((a) => a.kind === 'TABLE')
for (const a of tables) a.cells = a.table.split('\n').map(cells).filter((_, i) => i !== 1)
const captioned = [...assets.values()].filter((a) => a.caption)
const ast = pandoc(
  sections.map((s) => marker(s.file) + citeText(s.content)).join('\n\n') +
    '\n\n' + captioned.map((a) => marker(a.key) + citeText(a.caption)).join('\n\n') +
    '\n\n' + tables.flatMap((a) => a.cells.flatMap((row, r) => row.map((c, i) => marker(`${a.key}/${r}/${i}`) + citeText(c)))).join('\n\n') +
    `\n\n${marker('references')}::: {#refs}\n:::\n`,
)

function mathRuns(nodes, style = {}) {
  return nodes.flatMap((n) => {
    if (n.type === 'run') {
      const gap = n.kind === 'operator' && '=≈≤≥+−-'.includes(n.text)
      return [{ type: 'text', ...style, text: gap && !style.superscript && !style.subscript ? ` ${n.text} ` : n.text, ...(n.kind === 'variable' ? { italic: true } : {}) }]
    }
    if (n.type === 'script')
      return [...mathRuns(n.base, style), ...(n.sub ? mathRuns(n.sub, { ...style, subscript: true }) : []), ...(n.sup ? mathRuns(n.sup, { ...style, superscript: true }) : [])]
    if (n.type === 'group') return [{ type: 'text', ...style, text: n.open }, ...mathRuns(n.body, style), { type: 'text', ...style, text: { '(': ')', '[': ']', '⟨': '⟩' }[n.open] }]
    throw new Error(`a ${n.type} does not fit in a line of text: make it an equation asset`)
  })
}
function inlines(list, style = {}) {
  const runs = list.flatMap(({ t, c }) => {
    switch (t) {
      case 'Str': return [{ type: 'text', ...style, text: c }]
      case 'Space': case 'SoftBreak': return [{ type: 'text', ...style, text: ' ' }]
      case 'LineBreak': return [{ type: 'break' }]
      case 'Emph': return inlines(c, { ...style, italic: true })
      case 'Strong': return inlines(c, { ...style, bold: true })
      case 'Superscript': return inlines(c, { ...style, superscript: true })
      case 'Subscript': return inlines(c, { ...style, subscript: true })
      case 'Quoted': return [{ type: 'text', ...style, text: '“' }, ...inlines(c[1], style), { type: 'text', ...style, text: '”' }]
      case 'Span': return inlines(c[1], style)
      case 'Cite': return inlines(c[1], style)
      case 'Link': return inlines(c[1], { ...style, link: c[2][0] })
      case 'Math': return mathRuns(dk.parseEquation(c[1]), style)
      default: throw new Error(`Markdown: ${t} has no Word form here yet`)
    }
  })
  const same = (a, b) => ['bold', 'italic', 'superscript', 'subscript', 'link'].every((k) => a[k] === b[k])
  return runs.reduce((out, run) => {
    const last = out.at(-1)
    if (last?.type === 'text' && run.type === 'text' && same(last, run)) out[out.length - 1] = { ...last, text: last.text + run.text }
    else out.push(run)
    return out
  }, [])
}

// Drawn at the printed size: one unit of the SVG is a point. The panels of a figure go side by side in one file, as journals ask.
const POINTS_PER_MM = 72 / 25.4
/** Shades a range of X behind the marks. The plot is the only unfilled rectangle in the drawing. */
function shaded(svg, { from, to, axis: [lo, hi], color }) {
  const [left, top, width, height] = /<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" fill="none"/.exec(svg).slice(1).map(Number)
  const at = (v) => left + ((v - lo) / (hi - lo)) * width
  const patch = `<rect x="${at(from).toFixed(2)}" y="${top}" width="${(at(to) - at(from)).toFixed(2)}" height="${height}" fill="${color}"/>`
  return svg.replace(/<rect width="100%" height="100%"[^>]*\/>/, (page) => page + patch)
}
function draw({ parts, gapMm, shade }) {
  const drawn = parts.map((spec, i) => {
    const svg = shade[i] ? shaded(renderChartSvg(spec), shade[i]) : renderChartSvg(spec)
    const [, , width, height] = /viewBox="([^"]+)"/.exec(svg)[1].split(' ').map(Number)
    return { svg, width, height }
  })
  if (drawn.length === 1) return drawn[0]
  const height = Math.max(...drawn.map((d) => d.height))
  let width = 0
  const groups = drawn.map((d) => {
    const inner = d.svg.replace(/^<svg[^>]*>/, '').replace(/<\/svg>$/, '').replace(/<title>.*?<\/title>/, '').replace(/<rect width="100%" height="100%"[^>]*\/>/, '')
    const at = width
    width += d.width + gapMm * POINTS_PER_MM
    return `<g transform="translate(${at.toFixed(2)} 0)">${inner}</g>`
  })
  width -= gapMm * POINTS_PER_MM
  const size = `width="${((width * 96) / 72).toFixed(2)}" height="${((height * 96) / 72).toFixed(2)}" viewBox="0 0 ${width.toFixed(2)} ${height}"`
  return { svg: `<svg xmlns="http://www.w3.org/2000/svg" ${size} role="img"><rect width="100%" height="100%" fill="#ffffff"/>${groups.join('')}</svg>`, width, height }
}
const TEXT_WIDTH = 468
const DPI = 600
const pictures = new Map()
for (const a of assets.values()) {
  if (a.kind !== 'FIGURE') continue
  const { svg, width: printed } = draw(a)
  if (printed > TEXT_WIDTH) throw new Error(`${a.key} is wider than the text of the Word file, which would shrink its type`)
  const image = new Resvg(svg, { fitTo: { mode: 'width', value: Math.round((printed / 72) * DPI) }, background: '#ffffff', font: { loadSystemFonts: true, defaultFontFamily: 'Liberation Sans' } }).render()
  pictures.set(a.key, { svg, png: new Uint8Array(image.asPng()), width: image.width, height: image.height, printed })
}
const parts = new Map()
for (const block of ast) {
  const name = block.t === 'Header' && block.c[0] === 1 && block.c[2][0]?.c === 'MARK' ? block.c[2].at(-1).c : null
  if (name) parts.set(name, [])
  else [...parts.values()].at(-1).push(block)
}
const captionOf = (a) => [{ type: 'text', text: `${{ FIGURE: 'Figure', TABLE: 'Table' }[a.kind]} ${a.number}. `, bold: true }, ...inlines(parts.get(a.key)[0].c)]
function assetBlocks(a) {
  if (a.kind === 'EQUATION') return [dk.equation(a.latex, { number: `(${a.number})`, bookmark: anchor(a.key) })]
  const caption = { text: captionOf(a), numbered: false, bookmark: anchor(a.key) }
  if (a.kind === 'TABLE') {
    const [head, ...rows] = a.cells.map((row, r) => row.map((_, c) => inlines(parts.get(`${a.key}/${r}/${c}`)[0]?.c ?? [])))
    return [dk.table([dk.headerRow(head), ...rows.map((r) => dk.row(r))], { caption, columnWidths: a.columns, keepTogether: true, size: 9 })]
  }
  const p = pictures.get(a.key)
  return [dk.figure({ bytes: p.png, width: p.width, height: p.height, svg: p.svg }, { caption, fit: { width: p.printed, height: 640, upscale: true }, alt: a.alt, align: 'left' })]
}
function blocks(list, heading = () => []) {
  return list.flatMap((b) => {
    if (b.t === 'Header') return heading(b)
    if (b.t === 'Para' || b.t === 'Plain') {
      const only = b.c.length === 1 && b.c[0].t === 'Str' && /^ASSETPLACE(.+)$/.exec(b.c[0].c)
      return only ? assetBlocks(assets.get(only[1])) : [dk.paragraph(inlines(b.c))]
    }
    if (b.t === 'OrderedList' || b.t === 'BulletList') {
      const items = b.t === 'OrderedList' ? b.c[1] : b.c
      return [{ type: 'list', ordered: b.t === 'OrderedList', items: items.map((i) => inlines(i.flatMap((p) => p.c))) }]
    }
    if (b.t === 'Div') return blocks(b.c[1], heading)
    throw new Error(`Markdown: ${b.t} has no Word form here yet`)
  })
}
let main = 0
const body = { FRONT_MATTER: [], MAIN: [], BACK_MATTER: [], SUPPLEMENT: [] }
let extra = 0
for (const s of sections) {
  const number = s.placement === 'MAIN' ? `${++main}` : s.placement === 'SUPPLEMENT' ? `S${++extra}` : ''
  let sub = 0
  body[s.placement].push(
    dk.heading(1, number ? `${number} ${s.name}` : s.name),
    ...blocks(parts.get(s.file), (b) => [dk.heading(2, [{ type: 'text', text: `${number}.${++sub} ` }, ...inlines(b.c[2])])]),
  )
}
const bibliography = blocks(parts.get('references')).map((p) => ({ ...p, indent: { left: 18, hanging: 18 }, text: { size: 9.5 } }))
const footer = [dk.paragraph([{ type: 'field', field: 'page' }], { align: 'center' })]
const document = dk.document(
  [
    dk.section(
      [
        dk.paragraph(paper.title, { style: 'title' }),
        dk.paragraph(paper.authorLine),
        dk.paragraph(paper.affiliations),
        ...body.FRONT_MATTER, ...body.MAIN, ...body.BACK_MATTER,
        dk.heading(1, 'References'), ...bibliography,
      ],
      { footer, lineNumbers: true },
    ),
    dk.section([dk.paragraph('Supplement', { style: 'title' }), ...body.SUPPLEMENT], { footer, lineNumbers: true }),
  ],
  {
    metadata: { title: paper.title },
    theme: {
      captions: { figure: 'Figure', table: 'Table', separator: '. ' },
      body: { font: 'Times New Roman', size: 11, color: '#000000', line: 1.5 },
      caption: { size: 9.5, italic: false, bold: false, color: '#000000' },
      link: { color: '#000000', underline: false },
      page: { paper: 'letter', margins: { top: 72, right: 72, bottom: 72, left: 72 } },
    },
  },
)
mkdirSync(join(OUT, 'figures'), { recursive: true })
writeFileSync(join(OUT, 'hips-paper.docx'), await writeDocx(document))

// ------------------------------------------------------------------ the same paper for Researcher
const words = (s) => s.replace(/\[\[[^\]]*\]\]/g, ' ').split(/\s+/).filter(Boolean).length
const files = {}
const keyOf = new Map(sections.map((s, i) => [s.file, `section-${i + 1}`]))
const manifest = {
  format: 'researcher-manuscript',
  schemaVersion: 1,
  exportedAt: new Date().toISOString(),
  metadata: { title: paper.title, manuscriptType: paper.manuscriptType, status: paper.status, targetVenue: paper.targetVenue, authorLine: paper.authorLine, affiliations: paper.affiliations },
  contributors: { affiliations: [], authors: [] },
  sections: sections.map((s, i) => ({
    key: keyOf.get(s.file), name: s.name, sectionType: s.type, placement: s.placement, content: s.content, status: 'DRAFTING',
    orderIndex: i, level: 1, wordCount: words(s.content), includeInExport: true,
  })),
  figures: [...assets.values()].map((a, i) => {
    const common = {
      key: `figure-${i + 1}`, name: a.name, refKey: a.key, caption: a.caption ?? '', assetKind: a.kind, placement: a.placement,
      imageSource: 'NONE', orderIndex: i, sectionKey: keyOf.get(a.section),
    }
    if (a.kind === 'EQUATION') return { ...common, equationLatex: a.latex }
    if (a.kind === 'TABLE') return { ...common, tableData: a.table }
    const imagePath = `portable-assets/${a.key}.png`
    files[imagePath] = pictures.get(a.key).png
    const picture = { ...common, imagePath, altText: a.alt, widthPercent: Math.round((100 * pictures.get(a.key).printed) / TEXT_WIDTH) }
    // Researcher redraws a figure from diagramSource when it can, and shows the picture when it cannot. It holds one chart
    // for each figure, so one made of several charts goes in as a picture.
    return a.parts.length > 1 ? { ...picture, imageSource: 'UPLOAD' } : { ...picture, imageSource: 'DIAGRAM', diagramSource: JSON.stringify(a.parts[0]) }
  }),
  references: references.map((r, i) => ({
    key: `reference-${i + 1}`, name: r.title, citationKey: r.id, cslType: r.type, authors: r.author.map((p) => (p.family ? `${p.family}, ${p.given}` : p.literal)).join('; '),
    year: r.issued['date-parts'][0][0], containerTitle: r['container-title'], volume: r.volume, issue: r.issue, pages: r.page, doi: r.DOI,
    url: `https://doi.org/${r.DOI}`, cslJson: JSON.stringify(r),
  })),
  exportStyle: {},
  submissionMaterials: {},
}
files['research-paper.json'] = strToU8(JSON.stringify(manifest, null, 2))
writeFileSync(join(OUT, 'hips-paper.zip'), zipSync(files))
for (const [key, p] of pictures) {
  writeFileSync(join(OUT, 'figures', `${key}.svg`), p.svg)
  writeFileSync(join(OUT, 'figures', `fig${assets.get(key).number.padStart(2, '0')}.png`), p.png)
  assets.get(key).parts.forEach((spec, i, all) => writeFileSync(join(OUT, 'figures', `${key}${all.length > 1 ? '-' + 'abcdef'[i] : ''}.graphkit.json`), JSON.stringify(spec, null, 1)))
}
const cited = new Set([...sections.map((s) => s.content), ...tables.map((t) => t.table)].flatMap((s) => [...s.matchAll(/@([A-Z][A-Za-z]+\d{4})/g)].map((m) => m[1])))
const known = new Set(references.map((r) => r.id))
for (const k of cited) if (!known.has(k)) throw new Error(`[@${k}] is not in references.csl.json`)
const idle = [...known].filter((k) => !cited.has(k))
console.log(`${sections.reduce((n, s) => n + words(s.content), 0)} words, ${pictures.size} figures, ${cited.size} references cited${idle.length ? `; not cited: ${idle.join(', ')}` : ''}`)
