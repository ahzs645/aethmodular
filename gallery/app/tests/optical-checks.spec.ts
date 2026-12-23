import { expect, test, type Locator, type Page } from '@playwright/test'

const entry = (process.env.GALLERY_URL ?? '/') + '#tab=meeting&meeting=optical-checks-20261211'
const radio = (chart: Locator, name: string) => chart.getByRole('radio', { name, exact: true }).click()
const cells = (chart: Locator) => chart.locator('svg rect[fill="transparent"]').first().locator('..').locator(':scope > rect:not([fill="transparent"])')

async function hover(page: Page, cell: Locator, label: string, value: string) {
  await cell.evaluate(e => e.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' }))
  await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))))
  const tip = page.locator('.tooltip')
  const box = (await cell.boundingBox())!
  for (const f of [0.06, 0.5, 0.94]) {
    await page.mouse.move(box.x + box.width * f, box.y + box.height * f)
    await expect(tip).toContainText(label)
    await expect(tip).toContainText(value)
  }
  await page.mouse.move(1, 1)
}

test('held-month scores and PMF tracers follow the pointed cell and active adjustment', async ({page}) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  await page.goto(entry)
  await expect(page.locator('[id^="oc-"]')).toHaveCount(17)
  await expect(page.locator('body')).not.toContainText('No rows to draw.')
  const scores = page.locator('#oc-scores')
  const tracers = page.locator('#oc-tracers')
  await expect(cells(scores)).toHaveCount(20)
  await hover(page, cells(scores).nth(2), 'Addis · 168 · 2.26', '10.8 %')
  await radio(scores, '90th percentile')
  await hover(page, cells(scores).nth(2), 'Addis · 168 · 2.26', '31.4 %')
  await expect(cells(tracers)).toHaveCount(98)
  await hover(page, cells(tracers).nth(2), 'Aeth BC · Charcoal', '0.56')
  await radio(tracers, 'Add PM₂.₅')
  await hover(page, cells(tracers).nth(2), 'Aeth BC · Charcoal', '0.47')
  const limits = page.locator('#oc-limits')
  await expect(limits).toContainText('1.25')
  await radio(limits, '90 %')
  await expect(limits).toContainText('1.14')
  await page.reload()
  await expect(limits).toContainText('1.14')
  await page.setViewportSize({width:390,height:840})
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
  await hover(page, cells(tracers).nth(2), 'Aeth BC · Charcoal', '0.47')
  await hover(page, cells(scores).nth(4), 'Addis · 168 · White α 10', '32.8 %')
  expect(errors).toEqual([])
})

test('new equation dialogs show unit conversions and all selected controls', async ({page}) => {
  await page.goto(entry)
  const modal = page.getByRole('dialog', { name: 'Chart equations' })
  for (const [id, n, part] of [
    ['scores', 4, 'µg/m³ × m³'], ['sites', 3, 'percentage point'], ['within', 3, 'sampled volume rank'],
    ['adjusted', 3, 'PM₂.₅ rank'], ['limits', 4, 'limit in m³'],
  ] as const) {
    const frame = page.locator('#oc-' + id)
    if (id === 'within') await radio(frame, 'Add weather, PM₂.₅ and volume')
    if (id === 'adjusted') await radio(frame, 'Add PM₂.₅')
    await frame.getByRole('button', { name:'Equations' }).click()
    await radio(modal, 'Unit flow')
    await expect(modal.locator('.eq-result')).toHaveCount(n)
    await expect(modal.locator('.eq-math .katex')).toHaveCount(n)
    await expect(modal.locator('.tex-source,.katex-error')).toHaveCount(0)
    await expect(modal).toContainText(part)
    await modal.getByRole('button', { name:'Close' }).click()
  }
})
