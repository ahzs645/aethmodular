import { expect, test, type Locator } from '@playwright/test'
import { showOptions } from './phoneOptions'

test.use({ reducedMotion: 'reduce' })
const correlation = '/?view=page&scatter.colorBy=Season#tab=correlation&net=focus'

async function checkBar(bar: Locator) {
  const outside = await bar.evaluate(row => {
    const { left, right } = row.getBoundingClientRect()
    return [...row.querySelectorAll('button, .toggle, .combobox-label, [role=slider]')].filter(el => {
      const r = el.getBoundingClientRect()
      return r.width && (r.left < left - 1 || r.right > right + 1)
    }).map(el => el.textContent)
  })
  expect(outside).toEqual([])
}

test('the combined scatter keeps its height when Colour or a field changes', async ({ page }) => {
  await page.goto(correlation)
  const panel = page.locator('#scatter')
  const bar = panel.locator('.frame-controls').first()
  const colour = bar.getByRole('radiogroup', { name: 'Colour', exact: true })
  await expect(panel.locator('.frame-head .frame-readout')).toHaveText(/^[1-9]\d* points$/)
  const height = () => bar.evaluate(row => row.offsetHeight)
  for (const width of [1440, 1366, 1280, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await showOptions(panel)
    await colour.getByRole('radio', { name: 'Season' }).click()
    const before = await height()
    await colour.getByRole('radio', { name: 'Value' }).click()
    const field = bar.getByRole('combobox', { name: 'Colour by' })
    await expect(field).toBeVisible()
    expect(await height(), String(width)).toEqual(before)
    if (width >= 1280) expect(before).toBeLessThan(60)
    await field.click()
    const next = (await field.innerText()).includes('Iron') ? 'PMF source (dominant)' : 'Iron ('
    await page.getByRole('option').filter({ hasText: next }).first().click()
    await expect(field).toContainText(next)
    expect(await height()).toEqual(before)
    await checkBar(bar)
  }
})

test('conditional panels, grouping actions and the size reset stay inside narrow cards', async ({ page }) => {
  await page.goto('/?view=page&scatter.group=nb-rain-era5&scatter.colorBy=Value#tab=correlation&net=focus')
  const bar = page.locator('#scatter .frame-controls').first()
  const layout = bar.getByRole('radiogroup', { name: 'Layout' })
  await layout.getByRole('radio', { name: 'Per group' }).click()
  const slider = bar.getByRole('slider', { name: 'Panel size' })
  await slider.press('ArrowRight')
  const reset = bar.getByRole('button', { name: 'Panel size: back to Auto' })
  await expect(reset).toBeVisible()
  for (const width of [1440, 1024, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await showOptions(page.locator('#scatter'))
    await checkBar(bar)
    await expect(bar.getByRole('button', { name: 'Build on this…' })).toBeVisible()
  }
  await reset.click()
  await expect(reset).toHaveCount(0)
  await layout.getByRole('radio', { name: 'Combined' }).click()
  await expect(slider).toHaveCount(0)
  await checkBar(bar)
})

test('global selection actions clear the phone dock and fit beside the ticked rows', async ({ page }) => {
  await page.goto('/?view=page&scatter.brushing=1#tab=correlation&net=focus')
  const area = page.locator('#scatter .brush-layer .overlay').first()
  // The chart replaces the brush overlay during initial sizing. Hover waits for a stable target.
  await area.hover()
  const box = (await area.boundingBox())!
  await page.mouse.move(box.x + box.width * 0.08, box.y + box.height * 0.92)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.54, box.y + box.height * 0.5, { steps: 5 })
  await page.mouse.up()
  const brush = page.getByRole('region', { name: 'Brushed filters' })
  await expect(brush).toContainText('All charts')
  await page.setViewportSize({ width: 320, height: 800 })
  await page.evaluate(() => window.scrollTo(0, 0))
  const tabs = page.locator('.side-dock-tab').first()
  await expect.poll(async () => {
    const bounds = (await brush.boundingBox())!
    return bounds.y + bounds.height <= (await tabs.boundingBox())!.y
  }).toBe(true)
  await checkBar(brush)
  await page.locator('#split-fit').getByRole('button', { name: 'Review selected' }).click()
  const actions = page.locator('.group-tick-bar')
  await actions.getByRole('checkbox').check()
  await expect(actions).toContainText('All charts')
  await checkBar(actions)
  const tops = await actions.getByRole('button').evaluateAll(els => els.map(el => el.getBoundingClientRect().top))
  expect(tops).toHaveLength(2)
  expect(tops[0]).toBe(tops[1])
})

test('a cancelled drag leaves the matrix unchanged and a completed box offers chart-only actions', async ({ page }) => {
  await page.goto('/?view=page&correlogram.encoding=Scatter+matrix#tab=correlation&net=focus')
  const matrix = page.locator('#correlogram')
  const actions = matrix.locator('.matrix-subset')
  const cell = matrix.locator('[data-menu-action] rect[fill=transparent]').first()
  await cell.evaluate(el => el.scrollIntoView({ block: 'center', inline: 'center' }))
  const box = (await cell.boundingBox())!
  const start = { clientX: box.x + box.width * 0.03, clientY: box.y + box.height * 0.98 }
  const end = { clientX: box.x + box.width * 0.63, clientY: box.y + box.height * 0.3 }
  const touch = { pointerId: 5, pointerType: 'touch', isPrimary: true, button: 0 }
  await cell.dispatchEvent('pointerdown', { ...touch, ...start })
  await cell.dispatchEvent('pointermove', { ...touch, ...end })
  await expect(matrix.locator('.region-brush path[d]:not([d=""])')).toHaveCount(1)
  await cell.dispatchEvent('pointercancel', { ...touch, ...end })
  await expect(matrix.locator('.region-brush path[d]:not([d=""])')).toHaveCount(0)
  const keep = actions.getByRole('button', { name: 'Keep' })
  await expect(keep).toBeDisabled()
  await expect(page.locator('.brush-bar')).toHaveCount(0)

  await page.mouse.move(start.clientX, start.clientY)
  await page.mouse.down()
  await page.mouse.move(end.clientX, end.clientY, { steps: 5 })
  await page.mouse.up()
  await expect(keep).toBeEnabled()
  await expect(actions).toContainText('this chart only')
  await expect(page.locator('.brush-bar')).toContainText('All charts')
  const count = page.locator('#scatter .frame-readout')
  const original = await count.innerText()
  await page.setViewportSize({ width: 320, height: 800 })
  await actions.evaluate(el => el.scrollIntoView({ block: 'center' }))
  // the settings fold on a phone, the actions on the selection stay in view
  await expect(matrix.locator('.frame-options-btn')).toHaveAttribute('aria-expanded', 'false')
  await expect(matrix.getByRole('radiogroup', { name: 'Encoding' })).toBeHidden()
  await checkBar(actions)
  const tops = await actions.getByRole('button').evaluateAll(els => els.map(el => el.getBoundingClientRect().top))
  expect(tops).toHaveLength(4)
  expect(new Set(tops).size).toBe(1)
  await keep.click()
  await expect(actions).toContainText('narrowed in this chart only')
  await expect(count).toHaveText(original)
  await actions.getByRole('button', { name: 'Reset' }).click()
  await expect(actions).toContainText('Keep / Exclude act on this chart only')
})
