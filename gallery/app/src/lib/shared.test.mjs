import test from 'node:test'
import assert from 'node:assert/strict'
import { chemText, fmt, fixed, f2, f3, signed, pct, percent, trim, adaptive, tickLabels, sci, fitLine, fitSummary } from './format.ts'
import { ALL_ADDIS, inSeasonGroup, isAllAddis, normalizeSeasonName, seasonOfMonth, seasonPhrase, shortSeason } from './seasons.ts'
import { BASELINE_COLOR, baselineColor } from './theme.ts'
import { baselineName, ecAxis } from './labels.ts'

test('ramp tick labels add decimals only when adaptive would print ticks alike', () => {
  const tiny = [-0.001, 0, 0.001, 0.002]
  assert.deepEqual(tiny.map(tickLabels(tiny)), ['−0.001', '0.000', '0.001', '0.002'])
  const usual = [0, 0.5, 1, 1.5]
  assert.deepEqual(usual.map(tickLabels(usual)), ['0.00', '0.50', '1.00', '1.50'])
  assert.deepEqual([-0.0001].map(tickLabels([-0.0001, 0.0001])), ['−0.0001'])
  assert.equal(tickLabels([0, 1e-8, 2e-8])(2e-8), '2.0e-8')
  assert.equal(tickLabels([-0.001, 0])(-0.0004), '0.000')
})

test('formatters print a dash for missing values and keep their digit defaults', () => {
  for (const missing of [null, undefined, '', NaN, Infinity, 'x']) {
    assert.equal(fmt(missing), '—'); assert.equal(f2(missing), '—'); assert.equal(signed(missing), '—'); assert.equal(pct(missing), '—')
  }
  assert.equal(fmt(0.12345), '0.123')
  assert.equal(fixed(0.12345), '0.12')
  assert.equal(f2('1.5'), '1.50')
  assert.equal(f3(2), '2.000')
  assert.equal(signed(0.4), '+0.40')
  assert.equal(signed(-0.4), '−0.40')
  assert.equal(signed(-1.2345, 3), '−1.234')
  assert.equal(pct(0.256), '26 %')
  assert.equal(sci(0.000123), '1.2e-4')
  assert.equal(fitLine(0.82, -1.06), '0.82x − 1.06')
  assert.equal(fitLine(1, 0.5), '1.00x + 0.50')
  assert.equal(fitLine(0.82, -1.06, 3), '0.820x − 1.060')
  assert.equal(fitLine(null, 1), '—'); assert.equal(fitLine(1, null), '—')
  assert.equal(pct(0.2567, 1), '25.7 %'); assert.equal(pct(null, 1), '—')
  assert.equal(percent(25.64), '26 %'); assert.equal(percent(25.64, 1), '25.6 %'); assert.equal(percent(undefined), '—')
  assert.equal(fitSummary({ slope: 0.95, intercept: -1.23, r2: 0.9, n: 40 }), 'slope 0.950 · intercept −1.230 · R² 0.900 · n 40')
  assert.equal(fitSummary({ slope: 0.95, intercept: 0.5 }, { digits: 2, interceptDigits: 1, sep: ', ' }), 'slope 0.95, intercept 0.5')
  assert.equal(fitSummary({ slope: 1, intercept: -0.2, r2: null }, { signedIntercept: true, unit: 'µg/m³', label: 'Deming' }), 'Deming slope 1.000 · intercept −0.200 µg/m³ · R² —')
  assert.equal(fitSummary(null), '—')
  assert.equal(trim(0.5), '0.5'); assert.equal(trim(2), '2'); assert.equal(trim(0.12345, 3), '0.123'); assert.equal(trim(null), '—')
  assert.equal(adaptive(123.4), '123'); assert.equal(adaptive(-12.34), '−12.3'); assert.equal(adaptive(1.234), '1.23')
})

test('drawn text has one name per measurement and one way to print a number', () => {
  assert.equal(chemText('EC (FTIR) vs EC (TOR)'), 'FTIR EC vs TOR EC')
  assert.equal(chemText('EC (FTIR, spline)'), 'FTIR EC (spline)')
  assert.equal(chemText('PM2.5 mass'), 'PM₂.₅ mass')
  assert.equal(chemText('slope -0.5, 20% of n=31'), 'slope −0.5, 20\u00a0% of n = 31')
  assert.equal(chemText('Dry look-alikes'), 'Dry analogs')
  // a range, an id and a date keep their hyphens
  for (const t of ['ETAD-0123-1', '2026-11-20', '2-3 filters', 'EC (HIPS)']) assert.equal(chemText(t), t)
})

test('season helpers agree on names, the all-Addis group and month bins', () => {
  assert.equal(normalizeSeasonName('Dry (Oct–Feb)'), 'Dry (Oct-Feb)')
  assert.equal(normalizeSeasonName('Dry (Oct-Feb)'), 'Dry (Oct-Feb)')
  assert.equal(shortSeason('Kiremt (Jun-Sep)'), 'Kiremt')
  assert.equal(shortSeason(ALL_ADDIS), ALL_ADDIS)
  // one shortSeason for the whole gallery: the site prefix and the month range go, a multi-word name stays whole
  assert.equal(shortSeason('Addis Ababa · Belg Rainy Season (Feb-May)'), 'Belg Rainy Season')
  assert.equal(shortSeason('Second Dry'), 'Second Dry')
  assert.equal(seasonPhrase(ALL_ADDIS), 'all seasons')
  assert.ok(isAllAddis('all') && isAllAddis(ALL_ADDIS) && !isAllAddis('Dry (Oct-Feb)'))
  assert.ok(inSeasonGroup('Belg (Mar-May)', ALL_ADDIS))
  assert.ok(inSeasonGroup('Belg (Mar-May)', 'Belg (Mar-May)'))
  assert.ok(!inSeasonGroup('Belg (Mar-May)', 'Dry (Oct-Feb)'))
  const dryFeb = [{ name: 'Dry (Oct-Feb)', months: [10, 11, 12, 1, 2] }, { name: 'Belg (Mar-May)', months: [3, 4, 5] }]
  assert.equal(seasonOfMonth(2, dryFeb)?.name, 'Dry (Oct-Feb)')
  assert.equal(seasonOfMonth(7, dryFeb), null)
  assert.equal(seasonOfMonth(null, dryFeb), null)
})

test('a VIBES run is coloured and named by its rank', () => {
  assert.equal(baselineColor('AIRSpec'), '#2C6E9E')
  assert.equal(baselineColor('VIBES'), BASELINE_COLOR.VIBES)
  assert.equal(baselineColor('VIBES', 70), BASELINE_COLOR['VIBES-full-r70'])
  assert.equal(baselineColor('VIBES', 28), BASELINE_COLOR.VIBES)
  assert.notEqual(BASELINE_COLOR.AIRSpec, '#2171b5', 'the accent / OLS blue is not a baseline colour')
  assert.equal(baselineName('VIBES', { backgroundRank: 70 }), baselineName('VIBES-full-r70'))
  assert.equal(baselineName('VIBES-full-r70', { short: true }), 'VIBES')
  assert.equal(baselineName('unknown-method'), 'unknown-method')
  assert.equal(ecAxis('hips'), 'HIPS Fabs / MAC 10 (µg/m³)')
  assert.equal(ecAxis('ftir', 'µg per filter'), 'FTIR EC (µg per filter)')
})

test('cell labels pick readable ink from the fill', async () => {
  // dark labels use CELL_INK, the page ink one step off, so the dark theme's CSS leaves it dark
  const { inkOn, CELL_INK } = await import('./theme.ts')
  const INK = { text: CELL_INK }
  assert.equal(inkOn('#ffffff'), INK.text)
  assert.equal(inkOn('#f7f7f7'), INK.text)
  assert.equal(inkOn('#2166ac'), '#fff')
  assert.equal(inkOn('#b2182b'), '#fff')
  assert.equal(inkOn('rgb(8, 48, 107)'), '#fff')
  assert.equal(inkOn('rgb(222, 235, 247)'), INK.text)
  assert.equal(inkOn('not a colour'), INK.text)
})

test('the dark theme is CSS over light marks: paint pairs, inline colours, dot steps', async () => {
  const { DOT_OPACITY, INK, INK_LIGHT, INK_DARK, CELL_INK, darkTwin, dotOpacity, inkOn, inkOnFill, paintPair, setInkTheme, themed } = await import('./theme.ts')
  const { pairRules, themeCss } = await import('./themeCss.ts')
  setInkTheme('dark')
  try {
    // marks keep the light colours and opacities whatever the theme
    assert.deepEqual({ ...INK }, INK_LIGHT)
    assert.equal(dotOpacity('dense'), DOT_OPACITY.dense.light)
    assert.equal(themed('#123456', '#abcdef'), '#123456')
    assert.equal(darkTwin('#123456'), '#abcdef')
    assert.equal(darkTwin(INK_LIGHT.text), INK_DARK.text)
    // an empty cell shows dark on the dark page, so its label is white there and dark ink in the light figure
    assert.equal(inkOn(INK_LIGHT.empty), '#fff')
    assert.equal(inkOnFill(INK_LIGHT.empty), CELL_INK)
    assert.equal(darkTwin(CELL_INK), null, 'cell label ink is never remapped')
  } finally { setInkTheme('light') }
  const css = themeCss()
  assert.match(css, /:root\[data-theme="dark"\],\.panel\[data-chart-theme="dark"\]\{--p-1f2933:#e3e7ec\}/)
  assert.match(css, /:where\(svg \[fill="#1f2933" i\]:not\(\[data-print\] \*\)\)\{fill:var\(--p-1f2933, #1f2933\)\}/)
  assert.ok(css.includes('[style^="color: rgb(31, 41, 51)"]'), 'inline HTML colour as the browser serialises it')
  assert.match(css, /\[data-dot="dense"\]:not\(\[data-print\] \*\)\{fill-opacity:0\.6\}/)
  assert.ok(!css.includes('[data-dot="dimmed"]'), 'dimmed is the same in both themes')
  // a bare <text> (no fill of its own or inherited) takes the dark text ink instead of the browser's black
  assert.ok(css.includes(`:where(:root[data-theme="dark"] svg text:not([fill], [fill] *, [style*="fill"], [data-print] *), .panel[data-chart-theme="dark"] svg text:not([fill], [fill] *, [style*="fill"], [data-print] *)){fill:${INK_DARK.text}}`))
  assert.ok(css.includes(`{fill:${INK_LIGHT.text}}`), 'a chart set to light on the dark page keeps the light ink')
  assert.deepEqual(pairRules('red', '#000000'), [], 'only hex pairs become rules')
  paintPair('#0a0b0c', '#0a0b0c')
  assert.equal(darkTwin('#0a0b0c'), null, 'a colour that does not change is not a pair')
})
