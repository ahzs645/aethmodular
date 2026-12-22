import { test, expect } from '@playwright/test'
import { showOptions } from './phoneOptions'

test.use({ reducedMotion: 'reduce' })
const tor = '#tab=protocol&xp=tor'

for (const width of [320, 930]) {
  test(`the loading plane follows its measure and counted pilot filters at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    const chart = page.locator('#xd-plane')
    const rows = chart.locator('tbody tr')
    const toggle = chart.getByRole('checkbox', { name: 'Volume needed' })
    const plot = page.getByRole('tab', { name: /^Plot/ })
    const url = '/?view=single&chart=xd-plane' + tor
    await page.goto(url)
    await expect(rows).toHaveCount(3)
    await expect(chart).not.toContainText('The band and any site')
    await expect(plot).toHaveCount(0)
    const median = rows.nth(1).getByRole('cell')
    const initial = await median.nth(2).innerText()
    await showOptions(chart)
    await toggle.check()
    await expect(chart.locator('#xd-arrow')).toHaveCount(1)
    await chart.getByRole('radio', { name: 'HIPS BC', exact: true }).click()
    await expect(toggle).toHaveCount(0)
    await expect(chart.locator('table')).toHaveCount(0)
    await expect(plot).toBeVisible()
    await chart.getByRole('radio', { name: 'PM₂.₅', exact: true }).click()
    await expect(plot).toHaveCount(0)
    await expect(chart.locator('table')).toHaveCount(0)
    await chart.getByRole('radio', { name: 'EC', exact: true }).click()
    await expect(toggle).toBeChecked()
    await expect(median.nth(2)).toHaveText(initial)
    await page.goto(url + '&drop=J1269')
    await page.reload()
    await expect(rows).toHaveCount(3)
    await expect(median.nth(2)).not.toHaveText(initial)
    const numbers = (await median.allInnerTexts()).slice(1).map(Number.parseFloat)
    expect(Math.abs(numbers[3] - numbers[2] * 24)).toBeLessThan(1)
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1)
  })
}

test('a single graph gets only its applicable HIPS settings', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 860 })
  const tab = page.getByRole('tab', { name: /^Page/ })
  const panel = page.getByRole('complementary', { name: 'Page options' })
  const visit = (id: string) => page.goto('/?view=single&chart=' + id + '#tab=meeting&meeting=hips-checks')
  await visit('hl-bend')
  await expect(page.locator('#hl-bend')).toBeVisible()
  await tab.click()
  await expect(panel.getByRole('combobox', { name: 'Ceiling τ∞' })).toBeVisible()
  await expect(panel.getByText('IMPROVE grouping', { exact: true })).toHaveCount(0)
  await visit('hc-ceiling')
  await expect(page.locator('#hc-ceiling')).toBeVisible()
  if (await tab.getAttribute('aria-expanded') !== 'true') await tab.click()
  await expect(panel.getByRole('combobox', { name: 'Group by' })).toBeVisible()
  await expect(page.getByRole('button', { name: /Use τ∞ .* on this page/ })).toHaveCount(1)
  await visit('hc-fits')
  await expect(page.locator('#hc-fits')).toBeVisible()
  await expect(tab).toHaveCount(0)
})

test('pilot flags stay with points, and panel axes appear only with several panels', async ({ page }) => {
  await page.goto('/' + tor)
  const pilot = page.locator('#xd-pilot')
  await expect(pilot.locator('table')).toBeVisible()
  await expect(pilot).not.toContainText('candidate dates ·')
  await page.goto('/#tab=correlation')
  const scatter = page.locator('#scatter')
  await expect(scatter).toBeVisible()
  const axes = scatter.getByRole('radiogroup', { name: 'Panel axes' })
  await expect(axes).toHaveCount(0)
  await scatter.getByRole('radio', { name: 'Per season' }).click()
  await expect(axes).toBeVisible()
  await page.getByRole('tab', { name: /^Plot/ }).click()
  await expect(page.getByRole('complementary', { name: 'Plot options' }).getByText('Panel axes')).toHaveCount(0)
  await expect(axes).toHaveCount(1)
})

test('the Plot tab follows the active correlation chart on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 840 })
  const plot = page.getByRole('complementary', { name: 'Plot options' })
  for (const id of ['scatter', 'coverage', 'species-graph']) {
    await page.goto('/?view=single&chart=' + id + '#tab=correlation')
    await expect(page.locator('#' + id)).toBeVisible()
    if (!(await plot.isVisible())) await page.getByRole('tab', { name: /^Plot/ }).click()
    await expect(plot).toBeVisible()
    await expect(plot.getByText('axes', { exact: true })).toHaveCount(id === 'species-graph' ? 0 : 1)
    await expect(plot.getByText('Log axes', { exact: true })).toHaveCount(id === 'scatter' ? 1 : 0)
  }
})

test('site comparisons share one picker, even in a narrow sidebar', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 })
  for (const [meeting, chart] of [['hips-checks', 'hc-fabs'], ['hips-warren', 'hl-against-hips'], ['hips-parts', 'hw-volume']]) {
    await page.goto('/?view=single&chart=' + chart + '#tab=meeting&meeting=' + meeting)
    const frame = page.locator('#' + chart)
    await expect(frame).toBeVisible()
    const panel = page.getByRole('complementary', { name: 'Page options' })
    await page.getByRole('tab', { name: /^Page/ }).click()
    const site = panel.getByRole('combobox', { name: 'Site', exact: true })
    await expect(site).toBeVisible()
    await expect(frame.getByRole('combobox', { name: 'Site', exact: true })).toHaveCount(0)
    await expect.poll(() => panel.evaluate(e => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
    await panel.getByRole('button', { name: 'Close page options' }).click()
    await expect(panel).toBeHidden()
  }
})

test('desktop page selectors stay inside their column', async ({ page }) => {
  for (const hash of ['calibration', 'meeting&meeting=satoshi']) {
    await page.goto('/#tab=' + hash)
    const tab = page.getByRole('tab', { name: /^(Calibration|Page)/ })
    await expect(tab).toBeVisible()
    if (await tab.getAttribute('aria-expanded') !== 'true') await tab.click()
    const groups = page.locator('.page-sidebar-controls:visible')
    await expect(groups.first()).toBeVisible()
    await expect.poll(() => groups.evaluateAll(nodes => Math.max(...nodes.map(e => e.scrollWidth - e.clientWidth)))).toBeLessThanOrEqual(1)
  }
})
