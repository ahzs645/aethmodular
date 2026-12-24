import { expect, test, type Page } from '@playwright/test'
import { fixture } from './fixedPmfFixture.mjs'

/** the file, blank weights and review limit, once for the whole PMF page */
const barOf = (page: Page) => page.locator('.pmf-bar')
async function openFixedPmf(page: Page) {
  await page.goto('/?pmf.view=fixed#tab=pmf&net=focus')
  const panel = page.locator('[data-chart-key="fixedprofiles"]').first()
  await barOf(page).locator('input[type=file]').setInputFiles({
    name: 'synthetic.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1' })),
  })
  await expect(panel).toContainText('1 of 1 eligible filters within limit')
  return panel
}

test('a private scan joins the sample drawer and chart pin, then unloads', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const panel = await openFixedPmf(page)
  await expect(panel).toContainText('Matched by filter ID')
  const bar = barOf(page)
  await bar.getByRole('radiogroup', { name: 'Blank weights' }).getByRole('radio', { name: 'Alternative' }).click()
  await expect(panel).toContainText('Residual 49.80')
  await bar.getByRole('radio', { name: 'Custom' }).click()
  await expect(panel).toContainText('0 of 1 eligible filters within limit')
  await panel.getByRole('button', { name: 'Open record' }).click()
  await page.getByRole('button', { name: 'Inspect fixed PMF' }).click()
  await panel.getByRole('button', { name: 'Time series' }).click()
  await expect(page).toHaveURL(/tab=evolution/)
  const hash = new URLSearchParams(new URL(page.url()).hash.slice(1))
  expect(hash.get('f')).toBe('Organic matter (fixed PMF)')
  expect(hash.get('pin')).toBe('ETAD-0155')
  await page.evaluate(() => { location.hash = location.hash.replace('tab=evolution', 'tab=pmf') })
  await bar.getByRole('button', { name: 'Unload' }).click()
  await expect(bar.getByRole('button', { name: 'Open PMF file' })).toBeVisible()
  expect(errors).toEqual([])
})

test('the fitted mixture stays centred beside each view and stacks below it on phones', async ({ page }) => {
  const panel = await openFixedPmf(page)
  const row = panel.locator('.panels').first()
  for (const view of ['Profiles', 'Reconstruction', 'Weights']) {
    await panel.getByRole('radio', { name: view, exact: true }).click()
    await expect.poll(() => row.evaluate(el => {
      const [a, b] = Array.from(el.children, child => child.getBoundingClientRect())
      return a.right <= b.left && Math.abs((a.top + a.bottom - b.top - b.bottom) / 2) < 1
    })).toBe(true)
  }
  const actions = panel.locator('.frame-chart > .frame-controls')
  await expect.poll(() => actions.evaluate(el => {
    const { left, right } = el.getBoundingClientRect()
    const start = el.firstElementChild!.getBoundingClientRect().left - left
    const end = right - el.lastElementChild!.getBoundingClientRect().right
    return Math.abs(start - end)
  })).toBeLessThan(1)
  await page.setViewportSize({ width: 390, height: 920 })
  await expect.poll(() => row.evaluate(el => {
    const [a, b] = Array.from(el.children, child => child.getBoundingClientRect())
    return a.bottom <= b.top && Math.abs((a.left + a.right - b.left - b.right) / 2) < 1 &&
      document.body.scrollWidth <= window.innerWidth
  })).toBe(true)
})

test('the across-sites part keeps display, review flags and model changes separate', async ({ page }) => {
  const panel = await openFixedPmf(page)
  const bar = barOf(page)
  const transfer = page.locator('[data-chart-key="fixedtransfer"]').first()
  await expect(transfer).toContainText('1 of 1')
  await panel.getByRole('radio', { name: 'Normalized area' }).click()
  await expect(panel).toContainText('Residual 44.72')
  await bar.getByRole('radio', { name: 'Custom' }).click()
  await expect(transfer).toContainText('0 of 1')
  await expect(panel).toContainText('Residual 44.72')
  await bar.getByRole('radio', { name: /Alternative 60/ }).click()
  await expect(transfer).toContainText('1 of 1')
  await panel.getByRole('button', { name: 'Profile library & papers' }).click()
  const library = page.getByRole('dialog', { name: 'Profile library' })
  await expect(library.getByRole('link', { name: 'Anwar et al. · 2026' })).toHaveAttribute('href', /44408-026-00172-9/)
  await library.getByRole('button', { name: 'Close' }).click()
  await panel.getByRole('button', { name: 'Save or restore view' }).click()
  const views = page.getByRole('dialog', { name: 'PMF views' })
  await views.getByRole('textbox').fill('Check transfer')
  await views.getByRole('button', { name: 'Save', exact: true }).click()
  await views.getByRole('button', { name: 'Close' }).click()
  await bar.locator('input[accept=".pmf"]').setInputFiles({
    name: 'second.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1', se: 4 })),
  })
  await expect(panel).toContainText('Model differs from the saved view')
  await bar.getByRole('combobox', { name: 'Active file' }).click()
  await page.getByRole('option').filter({ hasText: 'synthetic.pmf' }).click()
  await expect(panel).toContainText('Residual 44.72')
  await expect(panel).not.toContainText('Model differs from the saved view')
  await panel.getByRole('button', { name: 'Reset settings' }).click()
  await panel.getByRole('button', { name: 'Save or restore view' }).click()
  await views.getByRole('button', { name: 'Check transfer', exact: true }).click()
  await expect(bar.getByRole('radio', { name: /Alternative 60/ })).toHaveAttribute('aria-checked', 'true')
  await bar.getByRole('button', { name: 'Unload all' }).click()
  await expect(transfer).toHaveCount(0)
})

test('mixed toolbar actions line up with the fields below stacked labels', async ({ page }) => {
  await openFixedPmf(page)
  const toolbar = page.locator('[data-chart-key="fixedtransfer"] .frame-controls').first()
  await expect(toolbar.getByRole('button', { name: 'Next changed filter' })).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  for (const width of [1440, 1280, 1150, 1024, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 950 })
    const positions = await toolbar.evaluate(row => {
      const fields = [...row.querySelectorAll(':scope > button, .seg, .combobox-trigger')].map(x => x.getBoundingClientRect()).filter(r => r.width)
      const bottoms = fields.map(f => f.bottom)
      return { count: bottoms.length, range: Math.max(...bottoms) - Math.min(...bottoms),
        overflow: fields.some(f => f.left < row.getBoundingClientRect().left - 1 || f.right > row.getBoundingClientRect().right + 1) }
    })
    expect(positions.overflow).toEqual(false)
    if (width >= 1150) {
      expect(positions.count).toEqual(4)
      expect(positions.range).toBeLessThan(1)
    }
  }
})

test('a site model trains in a worker, round-trips and shares residuals with the correlation chart', async ({ page }) => {
  await page.goto('/?pmf.view=advanced&localpmf.rank=2#tab=pmf&net=focus')
  const input = barOf(page).locator('input[accept=".pmf"]')
  await input.setInputFiles({ name: 'test.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1', training: true })) })
  const site = page.locator('[data-chart-key="sitepmf"]').first()
  await site.getByRole('button', { name: 'Refit' }).click()
  await site.getByRole('button', { name: 'Fit site profiles' }).click()
  await expect(site).toContainText('2 factors · Quadratic')
  await expect(site).toContainText('15 trained through 2023')
  await site.getByRole('radio', { name: 'Local profiles' }).click()
  await expect(site).toContainText('Factor 2')
  const [download] = await Promise.all([page.waitForEvent('download'), site.getByRole('button', { name: 'Save private model' }).click()])
  await site.getByRole('button', { name: 'Clear fit' }).click()
  await expect(site).not.toContainText('15 trained')
  await site.locator('input[accept=".json"]').setInputFiles(await download.path())
  await expect(site).toContainText('15 trained through 2023')
  await site.getByRole('radio', { name: 'Reconstruction' }).click()
  const disclosure = site.getByRole('button', { name: /Training diagnostics/ })
  await disclosure.focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog', { name: 'Training diagnostics' }).getByText(/Seed 1 · objective/)).toBeVisible()
  await page.keyboard.press('Escape')
  await page.evaluate(() => document.fonts.ready)
  for (const width of [1440, 1150, 850]) {
    await page.setViewportSize({ width, height: 960 })
    const centers = await site.getByRole('button', { name: 'Previous pair' }).evaluate(button =>
      [...button.parentElement!.children].map(e => {
        const r = e.getBoundingClientRect()
        return r.top + r.height / 2
      }))
    expect(Math.max(...centers) - Math.min(...centers)).toBeLessThan(1)
  }
  await site.getByRole('button', { name: 'Compare residuals' }).click()
  await expect(page).toHaveURL(/tab=correlation/)
  const params = new URLSearchParams(new URL(page.url()).hash.slice(1))
  expect(params.get('x')).toBe('Addis residual (paired)')
  expect(params.get('y')).toBe('ZAPR residual (paired)')
})

test('network matrix holds dates out, switches display without training and restores libraries', async ({ page }) => {
  await page.goto('/?pmf.view=network&networkpmf.rank=2#tab=pmf&net=focus')
  const panel = page.locator('[data-chart-key="networkpmf"]').first()
  const bar = barOf(page)
  await bar.locator('input[accept=".pmf"]').setInputFiles({ name: 'test.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1', training: true, dated: true })) })
  await panel.getByRole('button', { name: 'Refit' }).click()
  await panel.getByRole('button', { name: 'Fit all sites' }).click()
  await expect(panel).toContainText('1 of 2 libraries · 2 comparisons')
  await expect(panel).toContainText('4 held out')
  const heat = panel.getByRole('application', { name: /Single split transfer/ })
  await heat.focus()
  await heat.press('ArrowDown')
  await heat.press('Enter')
  await expect(page.locator('.expanded-panel')).toContainText('Single split')
  await page.keyboard.press('Escape')
  await panel.getByRole('button', { name: 'Reverse pair' }).click()
  await expect(panel.getByRole('combobox', { name: 'Trained at' })).toContainText('ETAD')
  const id = await panel.getByText(/Model [a-f0-9]{12}/).textContent()
  await panel.getByRole('radio', { name: 'Gap to local' }).click()
  await panel.getByRole('radio', { name: 'Within limit' }).click()
  await bar.getByRole('radio', { name: 'Custom' }).click()
  await bar.getByRole('radiogroup', { name: 'Blank weights' }).getByRole('radio', { name: 'Alternative' }).click()
  expect(await panel.getByText(/Model [a-f0-9]{12}/).textContent()).toEqual(id)
  await panel.getByRole('radio', { name: /30[ ]*%/ }).click()
  await expect(panel).toContainText('Pending settings')
  const [download] = await Promise.all([page.waitForEvent('download'), panel.getByRole('button', { name: 'Save private libraries' }).click()])
  await panel.locator('input[accept=".json"]').setInputFiles(await download.path())
  await expect(panel).not.toContainText('Pending settings')
  const [csv] = await Promise.all([page.waitForEvent('download'), panel.getByRole('button', { name: 'Export matrix CSV' }).click()])
  expect(csv.suggestedFilename()).toMatch(/\.csv$/)
  await bar.getByRole('button', { name: 'Unload', exact: true }).click()
  await expect(panel).not.toContainText('comparisons')
})

test('calendar validation runs custom windows in workers and retains the individual libraries', async ({ page }) => {
  await page.goto('/?pmf.view=network&networkpmf.rank=2&networkpmf.starts=1&networkpmf.budget=600&temporal.first=2023-04&temporal.last=2023-06#tab=pmf&net=focus')
  const panel = page.locator('[data-chart-key="networkpmf"]').first()
  await barOf(page).locator('input[accept=".pmf"]').setInputFiles({ name: 'dated.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1', training: true, dated: true, monthly: true })) })
  await panel.getByRole('button', { name: 'Refit' }).click()
  await panel.getByRole('button', { name: 'Fit all sites' }).click()
  await expect(panel).toContainText('1 of 2 libraries')
  await panel.getByRole('radio', { name: 'Repeated windows' }).click()
  await panel.getByRole('button', { name: 'Refit' }).click()
  await panel.getByRole('button', { name: 'Run time windows' }).click()
  await expect(panel).toContainText('1 test window')
  await expect(panel).toContainText('1 of 2 sites fitted')
  await panel.getByRole('button', { name: 'Compare profiles' }).click()
  const profiles = page.locator('.expanded-panel')
  await expect(profiles).toContainText('no fit')
  await expect(profiles.locator('.legend-item')).toHaveCount(1)
  await profiles.getByRole('application', { name: /^Shape similarity/ }).hover()
  await expect(page.getByRole('tooltip')).toContainText('No paired fit')
  await page.keyboard.press('Escape')
  await panel.getByRole('button', { name: 'Coverage and colors' }).click()
  await expect(page.getByRole('dialog', { name: 'Heatmap coverage and colors' })).toContainText('at least 4 earlier filters')
  await page.keyboard.press('Escape')
  const [saved] = await Promise.all([page.waitForEvent('download'), panel.getByRole('button', { name: 'Save window profiles' }).click()])
  await panel.getByRole('radiogroup', { name: 'Test months' }).getByRole('radio', { name: '1', exact: true }).click()
  await expect(panel).toContainText('Pending settings')
  await panel.getByRole('button', { name: 'Run time windows' }).click()
  await expect(panel).toContainText('3 test windows')
  await panel.locator('input[accept=".pmfprofiles"]').setInputFiles(await saved.path())
  await expect(panel).toContainText('1 test window')
  await expect(panel).not.toContainText('Pending settings')
  await expect(panel.getByRole('radiogroup', { name: 'Test months' }).getByRole('radio', { name: '3', exact: true })).toHaveAttribute('aria-checked', 'true')
  await panel.getByRole('radio', { name: 'Single split' }).click()
  await expect(panel).toContainText('1 of 2 libraries')
  await page.getByRole('radio', { name: 'Published PMF vs Recreated PMF' }).click()
  await expect(page.locator('[data-chart-key="addisreplay"]').first()).toContainText('This file has no saved Addis replay')
})

test('expanded PMF spectra fit the dialog, stack their legend and edit the same visible regions', async ({ page }) => {
  const panel = await openFixedPmf(page)
  await panel.getByRole('button', { name: 'Open Profiles larger' }).click()
  const modal = page.locator('.expanded-panel')
  for (const width of [1440, 940, 390]) {
    await page.setViewportSize({ width, height: 900 })
    await expect.poll(() => modal.evaluate(el => {
      const svg = el.querySelector('.spectrum-canvas svg')!.getBoundingClientRect()
      const key = el.querySelector('.legend-item')!.getBoundingClientRect()
      const parent = el.getBoundingClientRect()
      return svg.right <= parent.right && svg.left >= parent.left && key.top >= svg.bottom - 1 &&
        svg.width > parent.width * .8 && el.scrollWidth <= el.clientWidth
    })).toBe(true)
  }
  await modal.getByRole('button', { name: 'Spectral regions' }).click()
  const editor = page.getByRole('dialog', { name: 'Spectral regions' })
  const gap = editor.getByRole('checkbox', { name: 'Shade the PMF gap' })
  await expect(gap).toBeChecked()
  await gap.uncheck()
  await expect(editor.getByText('PTFE C–F')).toHaveCount(0)
  await editor.getByRole('radiogroup', { name: /^C–H / }).getByRole('radio', { name: 'Highlight' }).click()
  await page.keyboard.press('Escape')
  await expect(editor).toHaveCount(0)
  await expect(modal.locator('[data-spectrum-highlight] rect')).toHaveCount(1)
  await modal.getByRole('combobox', { name: 'Window' }).click()
  await page.getByRole('option', { name: /C–H · 3000–2800/ }).click()
  await modal.getByRole('button', { name: /Spectral regions/ }).click()
  await expect(editor.getByRole('radiogroup')).toHaveCount(1)
  await editor.getByRole('button', { name: 'Done' }).click()
  await page.keyboard.press('Escape')
  await expect(modal).toHaveCount(0)
  await expect(panel.locator('[data-spectrum-highlight] rect')).toHaveCount(1)
  await expect(panel).toContainText('Residual 44.72')
})

test('fixed display controls share zoom and traces, gate mixture and flag settings and preserve the fit', async ({ page }) => {
  const panel = await openFixedPmf(page)
  await panel.getByRole('checkbox', { name: 'Fitted mixture' }).uncheck()
  await expect(panel.getByRole('radiogroup', { name: 'Organic matter' })).toHaveCount(0)
  await expect(panel.getByRole('button', { name: 'Open Fitted mixture larger' })).toHaveCount(0)
  await expect(panel).not.toContainText('Ticks show')
  const bar = barOf(page)
  await bar.getByRole('checkbox', { name: 'Follow weights' }).check()
  await expect(bar.getByRole('radio', { name: 'Custom' })).toHaveCount(0)
  await bar.getByRole('radiogroup', { name: 'Blank weights' }).getByRole('radio', { name: 'Alternative' }).click()
  await expect(bar).toContainText('Review limit · 60.00')
  await bar.getByRole('checkbox', { name: 'Follow weights' }).uncheck()
  await expect(bar.getByRole('radio', { name: /Alternative 60/ })).toHaveAttribute('aria-checked', 'true')
  // a Custom limit survives a round trip through Follow weights
  await bar.getByRole('radio', { name: 'Custom' }).click()
  await bar.getByRole('checkbox', { name: 'Follow weights' }).check()
  await bar.getByRole('checkbox', { name: 'Follow weights' }).uncheck()
  await expect(bar.getByRole('radio', { name: 'Custom' })).toHaveAttribute('aria-checked', 'true')
  await panel.locator('.legend-item').first().click()
  await panel.getByRole('button', { name: 'Open Profiles larger' }).click()
  const modal = page.locator('.expanded-panel')
  await expect(modal.locator('.legend-item').first()).toHaveAttribute('aria-pressed', 'false')
  await modal.getByRole('button', { name: 'Show all traces' }).click()
  await modal.getByRole('slider', { name: 'Spectrum height' }).click()
  const value = modal.getByRole('textbox', { name: 'Spectrum height value' })
  await value.fill('380')
  await value.press('Enter')
  await expect(modal.locator('.spectrum-canvas svg')).toHaveAttribute('height', '380')
  const hit = modal.locator('rect[fill="transparent"]').last()
  const box = (await hit.boundingBox())!
  await page.mouse.move(box.x + box.width * .85, box.y + 50)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * .5, box.y + 50, { steps: 6 })
  await page.mouse.up()
  await expect(modal.getByRole('button', { name: 'Reset zoom' })).toBeVisible()
  await page.keyboard.press('Escape')
  await panel.getByRole('button', { name: 'Reset zoom' }).click()
  await expect(panel.locator('.legend-item.off')).toHaveCount(0)
  await expect(panel).toContainText('Residual 49.80')
})

test('the network view keeps its own spectral window, and says when the pin is not a test filter', async ({ page }) => {
  const warnings: string[] = []
  page.on('console', m => { if (m.text().includes('URL key')) warnings.push(m.text()) })
  await page.goto('/?pmf.view=network&networkpmf.rank=2&networkpmf.starts=1&networkpmf.budget=600&networkpmf.source=ZAPR#tab=pmf&net=focus&pin=ETAD-0155')
  const panel = page.locator('[data-chart-key="networkpmf"]').first()
  await barOf(page).locator('input[accept=".pmf"]').setInputFiles({ name: 'test.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1', training: true, dated: true })) })
  await panel.getByRole('button', { name: 'Refit' }).click()
  await panel.getByRole('button', { name: 'Fit all sites' }).click()
  await expect(panel).toContainText('1 of 2 libraries')
  const card = panel.getByRole('region', { name: 'Chosen pair' })
  await expect(card).toContainText('The pinned filter ETAD-0155 is not among Pretoria’s test filters. Showing ZAPR-')
  await card.getByRole('button', { name: 'Compare profiles' }).click()
  const modal = page.getByRole('dialog', { name: /profiles/ })
  await modal.getByRole('combobox', { name: 'Window' }).click()
  await page.getByRole('option', { name: /C–H · 3000–2800/ }).click()
  await expect(page).toHaveURL(/networkpmf\.window=/)
  expect(page.url()).not.toContain('fixed.window')
  expect(warnings).toEqual([])
})

test('old links open the merged views, and the tab opens on its questions', async ({ page }) => {
  await page.goto('/?pmf.view=advanced#tab=pmf&net=focus')
  await expect(page.locator('[data-chart-key="fixedprofiles"]')).toBeVisible()
  await expect(page).toHaveURL(/pmf\.view=fixed/)
  await page.goto('/?networkpmf.validation=Repeated&pmf.view=network&temporal.source=ETBI#tab=pmf')
  await expect(page.getByRole('radio', { name: 'Repeated windows' })).toHaveAttribute('aria-checked', 'true')
  await expect(page).toHaveURL(/networkpmf\.source=ETBI/)
  // a link without a view is the published archive's
  await page.goto('/?a=1#tab=pmf')
  await expect(page.locator('[data-chart-key="sourcestack"]')).toBeVisible()
  await page.goto('/?a=2#tab=map')
  await page.getByRole('navigation', { name: 'Pages' }).getByRole('button', { name: /Charts/ }).click()
  await page.getByRole('menuitem', { name: 'PMF sources' }).or(page.getByRole('navigation', { name: 'Pages' }).getByText('PMF sources', { exact: true })).first().click()
  const questions = page.locator('[data-chart-key="pmfquestions"]')
  await expect(questions.locator('[data-question]')).toHaveCount(6)
  // with no file open, the Addis questions are answered from the public scans and the two about other sites are not
  await expect(questions.locator('[data-question=split]')).toContainText('No, though the sum moves less')
  await expect(questions.locator('[data-question=paper]')).toContainText('Closely, within 9.9 % misfit', { timeout: 45_000 })
  await expect(questions.locator('[data-question=library]')).toContainText('Needs the study file')
  await questions.getByRole('button', { name: 'See the split' }).click()
  await expect(page.locator('[data-chart-key="addisreplay"]')).toContainText('50,388')
})

test('the public scans rebuild the Addis comparison without a file, and stay unloaded once unloaded', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/?pmf.view=replication&replay.view=Crossplots#tab=pmf&net=focus')
  const panel = page.locator('[data-chart-key="addisreplay"]'), bar = barOf(page)
  await expect(panel).toContainText('Refitting the three closest solutions', { timeout: 30_000 })
  await expect(panel).toContainText('101 paired filters', { timeout: 45_000 })
  await expect(panel).toContainText('Deming y = 0.969x + 0.067')
  await panel.getByRole('radio', { name: 'Changed filters' }).click()
  await expect(panel).toContainText('ETAD-')
  await bar.getByRole('button', { name: 'Unload' }).click()
  await expect(panel).toContainText('Choose Use public Addis scans')
  await expect(bar.getByText('Public Addis scans', { exact: true })).toHaveCount(0)
  await bar.getByRole('button', { name: 'Use public Addis scans' }).click()
  await expect(bar.getByText('Public Addis scans', { exact: true })).toBeVisible({ timeout: 30_000 })
  expect(errors).toEqual([])
})
