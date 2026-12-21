// Run from gallery/app against prebuilt full galleries with the same data, browser and fonts.
// The catalogue contains conditional and repeated entries. Compare actual mounted panels per
// route, including anonymous and repeated instances, rather than assuming one node per entry.
import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { preview } from 'vite'
import { chromium } from 'playwright'

const [, , dist, output, reference] = process.argv
if (!output) throw new Error('Usage: node scripts/check-chart-parity.mjs DIST OUTPUT.json [REFERENCE.json]')
const { charts } = JSON.parse(readFileSync('src/chartIndex.json'))
function route({ tab, meeting, page }) {
  const hash = new URLSearchParams({ tab })
  const query = new URLSearchParams({ view: 'page' })
  if (meeting) hash.set('meeting', meeting)
  if (page) {
    if (tab === 'availability') query.set('availability.view', page)
    else hash.set(tab === 'aethalometer' ? 'aep' : 'xp', page)
  }
  return '/?' + query + '#' + hash
}
const routes = Object.groupBy(charts, route)
// Several cards only mount after opting into a topic, an explanation or a site.
const variants = [
  'fixture=procedure#tab=meeting&meeting=hips-linearise', 'fixture=procedure#tab=meeting&meeting=hips-parts',
  'fixture=warren#tab=meeting&meeting=hips-warren', 'fixture=grid#tab=meeting&meeting=followup',
  'fixture=daily&aq.topic=smoothing#tab=aethalometer&aep=quality',
  'view=page#tab=correlation&x=HIPS+BC&y=HIPS+BC',
  'fixture=missing#tab=calibration', 'fixture=empty#tab=calibration',
  'sfocus=ETAD#tab=aeronet', 'sfocus=ETAD#tab=weather', 'sfocus=ETAD&wsrc=station#tab=weather',
  'sfocus=ETAD#tab=aethalometer&aep=overview', 'barchive=show#tab=baseline',
  'hl.der.open=1#tab=meeting&meeting=hips-linearise', 'view=page#tab=calibration&fits=ols%7Cdeming%7Cyork',
  'view=page#tab=dashboard&net=focus&dsites=Test:s1:t1:siterank:0:0:12:12',
  ...['flow', 'smoothing', 'spots'].map(t => 'aq.topic=' + t + '#tab=aethalometer&aep=quality'),
]
for (const variant of variants) routes['/?' + variant] = []
const snapshot = dist === '--compare' ? JSON.parse(readFileSync(output)) : {}
if (dist !== '--compare') {
  const server = await preview({ configFile: false, build: { outDir: resolve(dist) }, preview: { host: '127.0.0.1', port: 0 } })
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined })
  try {
    for (const [url, entries] of Object.entries(routes)) {
      const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, timezoneId: 'UTC', reducedMotion: 'reduce' })
      await page.addInitScript(() => localStorage.setItem('aeth-gallery:explain', '1'))
      const errors = new Set()
      // Several loading, empty and unavailable states reuse the normal panel id.
      // Exercise them independently without touching the files on disk.
      const alter = (pattern, transform) => page.route(pattern, async r => {
        const response = await r.fetch()
        await r.fulfill({ response, json: transform(await response.json()) })
      })
      if (url.includes('fixture=missing')) {
        await page.route(/\/data\/calibration(_runs)?\.json/, r => r.abort('failed'))
      } else if (url.includes('fixture=empty')) {
        await alter(/\/data\/calibration_runs\.json/, data => ({ ...data, runs: [] }))
      } else if (url.includes('fixture=procedure')) {
        await page.route(/\/meetings\/hips-procedure-20261111\.json/, r => r.abort('failed'))
      } else if (url.includes('fixture=warren')) {
        await page.route(/\/hips_linearise\/(csn|improve_periods)\.json/, r => r.abort('failed'))
      } else if (url.includes('fixture=grid')) {
        await alter(/\/meeting-r70\/followup_20260917\.json/, data => ({ ...data, grid: null }))
      } else if (url.includes('fixture=daily')) {
        await alter(/\/quality\/processing\.json/, data => {
          for (const key in data.tables.daily) data.tables.daily[key] = []
          return data
        })
      }
      page.on('pageerror', e => errors.add(e.message))
      page.on('response', r => { if (r.status() >= 400) errors.add(r.status() + ' ' + new URL(r.url()).pathname) })
      await page.goto(server.resolvedUrls.local[0].replace(/\/$/, '') + url, { waitUntil: 'networkidle', timeout: 90000 })
      const requiredPanel = url.includes('fixture=') ? null : url.includes('meeting=hips-warren') ? '#wp-sites'
        : url.includes('meeting=hips-parts') ? '#h1111-options' : null
      const expected = requiredPanel ?? (url.includes('fits=') ? '#hips-york' : url.includes('fixture=missing') ? '[data-chart-key="calibration"]'
        : url.includes('fixture=empty') ? '[data-chart-key="no-run"]' : 'section.panel[data-chart-key]')
      await page.locator(expected).first().waitFor({ state: 'attached', timeout: 60000 })
      // Calibration loads its specification curve after the run/grid requests finish.
      if (url.includes('tab=calibration') && !url.includes('fixture=missing')) {
        await page.locator('[data-chart-key^="spec-curve"] .frame-chart svg').first().waitFor({ state: 'attached', timeout: 60000 })
      }
      if (url.includes('xp=vibes-tool')) {
        await page.locator('#xt-tool').getByText(/in the solver/).first().waitFor({ state: 'attached', timeout: 60000 })
      }
      await page.evaluate(() => document.fonts.ready.then(() => {}))
      // Some studies fetch follow-up tables after the first page render. Let the
      // panel list, plotted marks and text settle before fingerprinting the DOM.
      await page.waitForFunction(() => {
        const panels = [...document.querySelectorAll('section.panel[data-chart-key]')]
        const key = panels.map(el => [el.dataset.chartKey, el.childElementCount, el.querySelectorAll('svg, path, circle, rect, td').length, el.textContent.length]).join('|')
        const now = performance.now()
        if (key !== window.lastPanelState) {
          window.lastPanelState = key
          window.lastPanelChange = now
        }
        return now - window.lastPanelChange >= 1200
      }, undefined, { polling: 250, timeout: 60000 })
      await page.waitForLoadState('networkidle')
      const panels = await page.locator('section.panel[data-chart-key]').evaluateAll(async els => {
        const digest = async str => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(str))), b => b.toString(16).padStart(2, '0')).join('')
        return Promise.all(els.map(async el => {
          const plot = el.querySelector('.frame-chart') || el
          const marks = [...plot.querySelectorAll('svg,canvas,path,rect,circle,ellipse,polyline,polygon,line,text,image,td')]
          const counts = {}
          for (const m of marks) counts[m.localName] = (counts[m.localName] || 0) + 1
          const geometry = marks.map(m => [m.localName, ...m.getAttributeNames().filter(k => /^(d|cx|cy|r|x|y|x1|x2|y1|y2|width|height|points|transform|fill|stroke|opacity)$/.test(k)).map(k => m.getAttribute(k).replace(/url\(#.*?\)/g, 'url(#)'))])
          // WebAssembly runtime varies per execution. Keep the certification,
          // numerical result and all other text in this plot's comparison.
          const labels = el.id === 'xt-tool'
            ? plot.textContent.replace(/\d+(?:\.\d+)? (?:ms|s) in the solver/, '<elapsed> in the solver')
            : plot.textContent
          return { id: el.id, key: el.dataset.chartKey, title: el.dataset.chartTitle, counts,
            controls: el.querySelectorAll('input,select,button,[role="combobox"]').length,
            labels: await digest(labels), marks: await digest(JSON.stringify(geometry)) }
        }))
      })
      snapshot[url] = { entries: entries.map(c => [c.id ?? '', c.title]), panels, errors: [...errors].sort() }
      console.log(url, entries.length, panels.length, [...errors].slice(0, 3))
      await page.close()
      writeFileSync(output, JSON.stringify(snapshot, null, 2) + '\n')
    }
  } finally {
    await browser.close()
    server.httpServer.close()
  }
}
for (const url of Object.keys(routes)) {
  const state = snapshot[url]
  if (!state?.panels.length || state.errors.length) {
    console.error('Missing or failed route', url, state?.errors)
    process.exitCode = 1
  }
}
// Match a card on its page or one of that page's variants. Weather and
// dashboard wrap the catalogue id in a site, comparison or tile namespace.
const missing = charts.filter(c => {
  const fallbackByTitle = {
    'How many decimal places a linearised HIPS BC can carry': 'procedure',
    'How Warren got there, and how we got there': 'warren',
    'The IMPROVE groups by period': 'warren',
    'Category grid': 'grid',
    'Calibration': 'missing',
    'No run': 'empty',
  }
  const fixture = c.id === 'processing-daily' && c.title === 'Daily method agreement' ? 'daily' : fallbackByTitle[c.title]
  const tab = c.id === 'siterank' ? 'dashboard' : c.tab
  const prefix = c.title.replace(/^…\s*/, '').split(' — ')[0].split('…')[0].trim().slice(0, 48).toLowerCase()
  return !Object.entries(snapshot).some(([url, { panels }]) => {
    const hash = new URLSearchParams(url.split('#')[1])
    const query = new URL(url, 'http://localhost').searchParams
    if (query.get('fixture') !== (fixture ?? null)) return false
    if (tab === 'correlation' && hash.has('x') !== (!c.id && c.title === 'Scatterplot')) return false
    if (hash.get('tab') !== tab || hash.get('meeting') !== (c.meeting ?? null)) return false
    if (c.page && c.page !== (hash.get('aep') ?? hash.get('xp') ?? query.get('availability.view'))) return false
    return panels.some(p => {
      if (!c.id) return prefix && p.title.toLowerCase().startsWith(prefix)
      const key = p.key.replace(/^weather-(site|compare)-/, 'weather-')
        .replace(/^(aeth-overview-(?:peaks|spectrum))-(?:one|site|season)$/, '$1')
      if (fixture && !p.title.startsWith(c.title.split(' — ')[0])) return false
      return key === c.id || key.endsWith('.' + c.id) || p.id === c.id
    })
  })
})
console.log(charts.length - missing.length, 'of', charts.length, 'catalogue entries found by id or title')
if (missing.length) {
  console.error('Unmatched', missing.map(c => c.id || c.title))
  process.exitCode = 1
}
if (reference) {
  const before = JSON.parse(readFileSync(reference))
  let matched = 0
  for (const url of new Set([...Object.keys(before), ...Object.keys(snapshot)])) {
    if (isDeepStrictEqual(snapshot[url], before[url])) {
      matched += snapshot[url].panels.length
      continue
    }
    console.error('Difference', url, snapshot[url]?.panels.filter((p,i) => !isDeepStrictEqual(p, before[url]?.panels[i])).map(p => p.id || p.title))
    process.exitCode = 1
  }
  console.log(matched, 'panel observations on unchanged routes out of', Object.values(snapshot).reduce((count, route) => count + route.panels.length, 0))
}
