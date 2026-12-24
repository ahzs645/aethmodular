import { expect, test, type Locator } from '@playwright/test'

const root = process.env.GALLERY_URL ?? '/'
const meeting = '#tab=meeting&meeting=meeting-20261028'
const samples = '?vc.window=full&vc.panels=ETAD-0001%7CAUMN-0011&vc.fit=newton#tab=vibes&xp=vibes-comparison'

// Wait for the actual chart, including the legend and any tables, to settle inside its frame.
async function fillsFrame(frame: Locator) {
  await expect.poll(() => frame.evaluate(box => {
    const body = box.querySelector('.frame-chart')!
    const gap = box.getBoundingClientRect().bottom - body.getBoundingClientRect().bottom
    return {
      horizontalOverflow: Math.max(0, box.scrollWidth - box.clientWidth - 1),
      verticalOverflow: Math.max(0, box.scrollHeight - box.clientHeight - 1),
      extraSpace: gap >= 0 && gap < 25 ? 0 : gap,
    }
  })).toEqual({ horizontalOverflow: 0, verticalOverflow: 0, extraSpace: 0 })
}

test('expanded sample keeps both traces, the cursor and all measurements in view', async ({ page }) => {
  await page.setViewportSize({ width: 1117, height: 519 })
  await page.goto(root + samples)
  const open = page.getByRole('button', { name: 'Open AUMN-0011 larger' })
  await open.click()
  const panel = page.getByRole('dialog', { name: 'AUMN-0011', exact: true })
  await expect(panel.getByRole('heading')).toHaveText('AUMN-0011')
  await expect(panel.locator('.legend')).toContainText('Original pyvibes')
  await expect(panel.locator('.legend')).toContainText('Newton refit')
  const plot = panel.locator('.frame-chart svg[height]').filter({ has: page.locator('rect[tabindex]') })
  const readout = panel.locator('.vc-readout')
  const table = panel.getByRole('table')
  await expect(table).toContainText('EC (µg/filter)')
  await expect(panel.locator('.vc-metrics')).toContainText('29.98')
  await fillsFrame(panel)
  await page.screenshot({ path: test.info().outputPath('short.png') })
  const bounds = (await plot.boundingBox())!
  expect(bounds.width).toBeGreaterThan(1000)
  expect(bounds.height).toBeGreaterThan(175)
  expect(bounds.y + bounds.height).toBeLessThanOrEqual((await readout.boundingBox())!.y + 1)
  expect((await readout.boundingBox())!.y).toBeLessThan((await table.boundingBox())!.y)
  await plot.locator('rect[tabindex]').hover()
  await expect(readout).toContainText('cm⁻¹')
  await panel.locator('.export-btn').click()
  const preview = page.getByRole('dialog', { name: 'Export AUMN-0011' })
  await expect(preview.locator('.export-download')).toBeEnabled()
  await page.keyboard.press('Escape')
  await expect(preview).toBeHidden()
  await page.setViewportSize({ width: 1605, height: 1295 })
  await fillsFrame(panel)
  await expect.poll(async () => (await plot.boundingBox())!.height).toBe(440)
  await page.screenshot({ path: test.info().outputPath('sample.png') })
  await page.setViewportSize({ width: 390, height: 844 })
  await fillsFrame(panel)
  await page.screenshot({ path: test.info().outputPath('phone.png') })
  await page.keyboard.press('Escape')
  await expect(panel).toBeHidden()
  await expect(open).toBeFocused()
  await expect(page.locator('.vc-study .vc-metrics')).toHaveCount(2)
})

test('meeting spectra, sweeps and histograms fit in focus and return to their inline height', async ({ page }) => {
  await page.setViewportSize({ width: 1605, height: 1295 })
  await page.goto(root + '?focus=m1028-vip-seasons' + meeting)
  const vip = page.locator('#m1028-vip-seasons')
  const spectrum = vip.locator('svg:has(.spectrum-hit)')
  await expect(vip.locator('.legend')).toContainText('Kiremt')
  await fillsFrame(vip)
  await page.screenshot({ path: test.info().outputPath('vip.png') })
  const size = (await spectrum.boundingBox())!
  expect(size.height).toBeGreaterThan(320)
  expect(size.height).toBeLessThanOrEqual(size.width / 3 + 1)
  expect((await vip.boundingBox())!.height).toBeLessThan(660)
  await page.setViewportSize({ width: 1117, height: 519 })
  await fillsFrame(vip)
  expect((await spectrum.boundingBox())!.height).toBeLessThan(460)
  await vip.getByRole('button', { name: /Close/ }).click()
  await expect(spectrum).toHaveAttribute('height', '320')
  await expect(page).not.toHaveURL(/focus=/)
  await page.setViewportSize({ width: 1280, height: 870 })
  for (const id of ['m1028-loading', 'm1028-ocec']) {
    const chart = page.locator('#' + id)
    await chart.getByRole('button', { name: 'Focus on this chart' }).click()
    await fillsFrame(chart)
    expect((await chart.locator('.frame-chart svg').first().boundingBox())!.height).toBeGreaterThan(640)
    await page.keyboard.press('Escape')
    await expect(page).not.toHaveURL(/focus=/)
  }
})

test('an expanded facet stays square and Escape returns to the focused chart', async ({ page }) => {
  await page.goto(root + '?focus=m1028-deficit' + meeting)
  const chart = page.locator('#m1028-deficit.focused')
  const expand = chart.locator('.panel-cell .panel-expand-float').first()
  await expand.click()
  const panel = page.getByRole('dialog')
  await expect(panel.getByRole('heading')).not.toHaveText('Panel')
  await expect(panel.locator('.legend')).toBeVisible()
  await fillsFrame(panel)
  const size = (await panel.locator('.frame-chart svg').first().boundingBox())!
  expect(size.height).toBeGreaterThan(750)
  expect(Math.abs(size.width - size.height)).toBeLessThan(50)
  await page.keyboard.press('Escape')
  await expect(panel).toBeHidden()
  await expect(chart).toBeVisible()
  await expect(expand).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(chart).toHaveCount(0)
})

test('a focused comparison refits both plots when controls or sample details change', async ({ page }) => {
  await page.goto(root + samples.replace('?', '?focus=vc-comparison&'))
  const frame = page.locator('#vc-comparison.focused')
  await expect(frame.locator('.vc-metrics')).toHaveCount(2)
  await fillsFrame(frame)
  await page.screenshot({ path: test.info().outputPath('comparison.png') })
  const plot = frame.locator('.panel-cell svg[height]').filter({ has: page.locator('rect[tabindex]') })
  const height = (await plot.first().boundingBox())!.height
  expect(height).toBeGreaterThan(218)
  expect(height).toBeLessThan(300)
  expect((await plot.last().boundingBox())!.height).toBe(height)
  await frame.getByRole('radio', { name: /Hold σ fixed/ }).click()
  await expect(frame.locator('.vc-metrics')).toHaveCount(2)
  await expect(frame.locator('.vc-metrics').first()).toContainText('Fixed σ')
  await fillsFrame(frame)
  await frame.getByRole('button', { name: 'Open AUMN-0011 larger' }).click()
  const panel = page.getByRole('dialog', { name: 'AUMN-0011' })
  await expect(panel.locator('.legend')).toContainText('Browser at saved σ')
  await fillsFrame(panel)
  await panel.getByRole('button', { name: /Close/ }).click()
  await expect(frame).toBeVisible()
  await expect(page).toHaveURL(/vc.panels=ETAD-0001%7CAUMN-0011/)
})

test('a chart that computes its own scales resizes without altering its neighbours', async ({ page }) => {
  await page.goto(root + '#tab=evolution')
  const chart = page.locator('#monthly')
  const plot = chart.locator('svg.animated').first()
  const neighbour = page.locator('#timeseries .frame-chart svg[height]').first()
  await expect(plot).toHaveAttribute('height', '420')
  await expect(neighbour).toBeAttached()
  const before = await neighbour.getAttribute('height')
  await chart.getByRole('button', { name: 'Focus on this chart' }).click()
  await fillsFrame(chart)
  await expect.poll(async () => (await plot.boundingBox())!.height).toBeGreaterThan(720)
  expect(await neighbour.getAttribute('height')).toBe(before)
  await page.setViewportSize({ width: 1117, height: 519 })
  await fillsFrame(chart)
  await expect.poll(async () => (await plot.boundingBox())!.height).toBeLessThan(440)
  await page.keyboard.press('Escape')
  await expect(plot).toHaveAttribute('height', '420')
})

test('the single-spectrum VIBES tool keeps its zoom through a fullscreen resize', async ({ page }) => {
  await page.goto(root + '?focus=xt-tool&vt-filter=ETAD-0053#tab=vibes&xp=vibes-tool')
  const chart = page.locator('#xt-tool.focused')
  const plot = chart.locator('.chart-scroll svg').first()
  await expect(plot).toBeVisible()
  await fillsFrame(chart)
  expect((await plot.boundingBox())!.width).toBeGreaterThan(1200)
  await chart.getByRole('button', { name: 'Zoom spectrum in' }).click()
  const window = chart.locator('.spectrum-window')
  await expect(window).toContainText('2.0×')
  const zoomed = await window.innerText()
  await page.setViewportSize({ width: 1117, height: 650 })
  await fillsFrame(chart)
  await expect(window).toHaveText(zoomed)
})

test('a sample drawer opens the same fullscreen layout and keeps its current sample', async ({ page }) => {
  await page.goto(root + meeting)
  const dot = page.locator('#m1028-highwn-si circle[data-fid^="ETAD-"]').first()
  await dot.scrollIntoViewIfNeeded()
  const point = (await dot.boundingBox())!
  await page.mouse.click(point.x + point.width / 2, point.y + point.height / 2)
  const drawer = page.getByRole('dialog', { name: /^Sample ETAD/ })
  await expect(drawer).toBeVisible()
  const name = await drawer.getAttribute('aria-label')
  const expand = drawer.getByRole('button', { name: 'Expand', exact: true }).first()
  await drawer.getByRole('button', { name: 'Zoom spectrum in' }).first().click()
  const window = await drawer.locator('.spectrum-window').first().innerText()
  expect(window).toContain('2.0×')
  await expand.click()
  const spectrum = page.getByRole('dialog', { name: /FTIR spectrum · ETAD/ })
  await expect(spectrum.locator('.chart-scroll svg')).toBeVisible()
  await expect(spectrum.locator('.spectrum-window')).toHaveText(window)
  await fillsFrame(spectrum)
  await spectrum.getByRole('button', { name: 'Reset zoom' }).click()
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('Escape')
  await expect(spectrum).toBeHidden()
  await expect(drawer).toHaveAttribute('aria-label', name!)
  await expect(drawer.locator('.spectrum-window').first()).not.toContainText('×')
  await expect(expand).toBeFocused()
})
