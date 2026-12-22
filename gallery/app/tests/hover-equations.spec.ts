import { expect, test, type Locator } from '@playwright/test'

const base = process.env.GALLERY_URL ?? '/'
const meeting = '#tab=meeting&meeting=seasonal-carbon-20261211'
const alpha = '?investigations.view=areas&ce-aeth.site=USPA#tab=hips-loading&xp=alpha-tau'
const siteFit = '?investigations.view=areas&focus=ce-aeth#tab=hips-loading&xp=ceiling-evidence'
const view = (frame: Locator, name: string) => frame.getByRole('radio', { name, exact: true }).click()

for (const [mode, width] of [['regular', 1440], ['single', 1620], ['phone', 390]] as const) {
  test('seasonal weather reports the pointed cell at the centre and edges in ' + mode, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 })
    await page.goto(base + (mode === 'regular' ? '' : '?view=single&chart=sc-season-weather') + meeting)
    const frame = page.locator('#sc-season-weather')
    const grid = frame.locator('svg rect[fill="transparent"]').first().locator('..')
    const cells = grid.locator(':scope > rect:not([fill="transparent"])')
    await expect(cells).toHaveCount(15)
    if (mode === 'single') await expect.poll(() => cells.first().evaluate(e => (e as SVGRectElement).getScreenCTM()!.a)).toBeGreaterThan(1.1)
    const row = ['Mixing height', 'Rain', 'Humidity', 'Wind', 'Temperature']
    const column = ['Bega · 87', 'Belg · 89', 'Kiremt · 70']
    const tip = page.locator('.tooltip')
    // Scrolling dismisses open tooltips. Settle the grid once, then only scroll for offscreen cells.
    await grid.evaluate(e => e.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' }))
    for (let i = 0; i < 15; i++) {
      const cell = cells.nth(i)
      const label = await cell.evaluate(e => e.nextElementSibling!.textContent!)
      expect(label.length).toBeGreaterThan(0)
      if (i === 1) expect(label).toBe('−0.55')
      await cell.scrollIntoViewIfNeeded()
      await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))))
      for (const fraction of [0.5, 0.06, 0.94]) {
        const r = (await cell.boundingBox())!
        await page.mouse.move(r.x + r.width * fraction, r.y + r.height * fraction)
        await expect(tip).toContainText(row[Math.floor(i / 3)] + ' · ' + column[i % 3])
        await expect(tip).toContainText(label)
      }
    }
    await page.mouse.move(1, 1)
    await expect(tip).toHaveCount(0)
  })
}

test('aethalometer dots and the equation dialog agree at each site and keep chart focus', async ({ page }) => {
  await page.goto(base + siteFit)
  const frame = page.locator('#ce-aeth')
  const popup = page.getByRole('dialog', { name: 'Chart equations' })
  await expect(frame).toHaveClass(/focused/)
  for (const site of ['Addis Ababa', 'Delhi', 'Beijing', 'Pasadena']) {
    await view(frame, site)
    const dot = frame.locator('.scatter-dots circle[data-fid]').first()
    const id = await dot.getAttribute('data-fid')
    const r = (await dot.boundingBox())!
    await page.mouse.move(r.x + r.width / 2, r.y + r.height / 2)
    const tip = page.locator('.tooltip')
    await expect(tip).toContainText(id!)
    const text = await tip.innerText()
    const observed = text.match(/HIPS τ [\d.]+/)![0]
    const load = text.match(/[\d.]+ µg/)![0]
    await frame.getByRole('button', { name: 'Equations' }).click()
    await expect(popup.locator('.eq-context')).toContainText(id!)
    await expect(popup.locator('.eq-context')).toContainText(observed)
    await expect(popup.locator('.eq-context')).toContainText(load)
    await view(popup, 'Unit flow')
    await expect(popup.locator('.eq-unit-graph [data-node=fit]')).toBeVisible()
    await view(popup, 'Worked steps')
    await expect(popup.locator('.eq-step')).toHaveCount(4)
    await expect(popup.locator('[data-equation=fit] .eq-flow')).toContainText('unitless')
    await expect(popup.locator('.formula-graph-error,.katex-error')).toHaveCount(0)
    await page.keyboard.press('Escape')
    await expect(popup).toHaveCount(0)
    await expect(frame).toHaveClass(/focused/)
    await expect(frame.getByRole('button', { name: 'Equations' })).toBeFocused()
  }
})

test('the screen model shares inputs across views and isolates only independent formulas', async ({ page }) => {
  await page.goto(base + alpha)
  const frame = page.locator('#xat-equations')
  await expect(frame.locator('.formula-dag')).toBeVisible()
  await view(frame, 'Correction')
  await expect(frame.locator('.eq-result').first()).toContainText('19.9 %')
  await expect(frame.locator('.eq-result').first()).toContainText('24.9 %')
  await frame.getByRole('slider', { name: 'Example measured τ' }).press('End')
  await expect(frame.locator('.eq-limit')).toContainText('No finite positive correction')
  await view(frame, 'Standalone')
  await expect(frame.locator('[data-equation]')).toHaveCount(2)
  const inline = frame.getByRole('checkbox', { name: 'Show units' })
  await inline.check()
  await expect(frame.locator('[data-equation=pix] .katex-html [data-fdag-unit]')).toHaveCount(2)
  await expect(frame.locator('[data-equation=pix]')).toBeVisible()
  await expect(frame.locator('[data-equation=vc]')).toBeVisible()
  await view(frame, 'Unit flow')
  await expect(frame.locator('.eq-unit-graph [data-node=x]')).toBeVisible()
  await expect(frame.locator('.eq-unit-graph [data-node=pix],.eq-unit-graph [data-node=vc]')).toHaveCount(0)
  await view(frame, 'Worked steps')
  await expect(frame.locator('.eq-step')).toHaveCount(9)
  await expect(frame.locator('[data-equation=a] .eq-flow')).toContainText('µg⁻¹')
  await expect(frame.locator('[data-equation=a] .eq-flow small .katex-html .mfrac')).toBeVisible()
  const mass = frame.getByRole('slider', { name: /TOR EC/ })
  await mass.press('ArrowRight')
  await expect(mass).toHaveAttribute('aria-valuenow', '41')
  await view(frame, 'Connected')
  await expect(inline).toBeChecked()
  await expect(frame.locator('[data-node=a] .katex-html [data-fdag-unit]')).toHaveCount(3)
  await expect(frame.locator('[data-node=a] .katex-html [data-fdag-unit=sigma] .mfrac')).toBeVisible()
  await inline.uncheck()
  await view(frame, 'Separate equations')
  await expect(mass).toHaveAttribute('aria-valuenow', '41')
  await expect(frame.locator('[data-equation=x] .eq-result')).toContainText((0.0372 * 41).toFixed(3))
  await frame.getByRole('button', { name: 'Reset inputs' }).click()
  await expect(mass).toHaveAttribute('aria-valuenow', '40')
  await view(frame, 'Derivation')
  await expect(frame.locator('.math-columns')).toContainText('White et al.')
  await expect(frame.locator('.formula-graph-error,.katex-error')).toHaveCount(0)
})

test('seasonal equation dialogs explain the active adjustment and volume scenario', async ({ page }) => {
  await page.goto(base + meeting)
  const modal = page.getByRole('dialog', { name: 'Chart equations' })
  for (const id of ['shares', 'bases', 'weather', 'season-weather', 'pmf', 'pmf-weather', 'volume']) {
    const chart = page.locator('#sc-' + id)
    if (id === 'volume') await chart.getByText('3.6 m³', { exact: true }).click()
    await chart.getByRole('button', { name: 'Equations' }).click()
    await view(modal, 'Unit flow')
    await expect(modal.locator('.eq-result')).toHaveCount(3)
    await expect(modal.locator('.eq-math .katex')).toHaveCount(3)
    await expect(modal.locator('.tex-source,.katex-error')).toHaveCount(0)
    if (id === 'season-weather') await expect(modal).toContainText('Within month and year')
    if (id === 'pmf') await expect(modal).toContainText('Plus weather')
    if (id === 'volume') await expect(modal).toContainText('7.2 m³ → 3.6 m³')
    await modal.getByRole('button', { name: 'Close' }).click()
  }
})
