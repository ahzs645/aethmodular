import { test, expect, type Locator } from '@playwright/test'

async function checkCentre(card: Locator, selector: string) {
  await expect(card.locator(selector).first()).toBeVisible()
  await expect.poll(() => card.evaluate((el, query) => {
    const frame = el.getBoundingClientRect()
    const child = el.querySelector(query)!.getBoundingClientRect()
    return Math.abs(child.left + child.width / 2 - frame.left - frame.width / 2)
  }, selector)).toBeLessThan(2)
}

test('SSA and its legend share the centre of the card at both widths', async ({ page }) => {
  await page.goto('/#tab=aeronet&net=focus')
  const card = page.locator('[data-chart-key="aeronet-ssa-spectrum"] .frame-chart')
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 1000 })
    await checkCentre(card, 'svg[font-family]')
    await checkCentre(card, '.legend')
  }
})

test('moisture summary sits beside the plot, then below it on a phone', async ({ page }) => {
  await page.goto('/#tab=weather&net=focus')
  const card = page.locator('[data-chart-key="weather-pw-moisture"]')
  const panels = card.locator('.panels')
  await expect(panels.locator('.panel-cell')).toHaveCount(2)
  for (const label of ['Dew point', 'Relative humidity']) {
    await card.getByRole('radio', { name: label, exact: true }).click()
    await expect.poll(() => panels.evaluate(el => {
      const [plot, table] = Array.from(el.children, c => c.getBoundingClientRect())
      const box = el.getBoundingClientRect()
      return plot.right < table.left && Math.abs(plot.top + plot.height / 2 - table.top - table.height / 2) < 2
        && Math.abs(plot.left - box.left - (box.right - table.right)) < 2
    })).toBe(true)
  }
  await page.setViewportSize({ width: 390, height: 1000 })
  await checkCentre(panels, 'svg[font-family]')
  await checkCentre(panels, 'table')
  await expect.poll(() => panels.evaluate(el => el.children[0].getBoundingClientRect().bottom
    <= el.children[1].getBoundingClientRect().top && el.scrollWidth <= el.clientWidth)).toBe(true)
})

test('a short final row of monthly plots is centred without stretching the plots', async ({ page }) => {
  await page.goto('/#tab=aethalometer&net=focus')
  const card = page.locator('[data-chart-key="aeth-overview-monthly-sites"] .frame-chart')
  await expect(card.locator('.panel-cell')).toHaveCount(4)
  await checkCentre(card, '.panel-cell:last-child')
  await expect.poll(() => card.evaluate(el => {
    const [a, b, c, d] = Array.from(el.querySelectorAll('.panel-cell'), cell => cell.getBoundingClientRect())
    return a.right < b.left && b.right < c.left && c.bottom < d.top && a.width === d.width
  })).toBe(true)
})

test('the minute flow plots stay aligned with their own keys', async ({ page }) => {
  await page.goto('/?aq.topic=flow&aq.site=USPA#tab=aethalometer&aep=quality')
  const classes = page.locator('[data-chart-key="aq-min-flow-classes"] .frame-chart')
  const flows = page.locator('[data-chart-key="aq-min-flow"] .panel-cell').last()
  for (const container of [classes, flows]) {
    await checkCentre(container, 'svg[font-family]')
    await checkCentre(container, '.legend')
  }
})
