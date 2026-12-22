import { test, expect, type Page } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { showOptions } from './phoneOptions'

const original = '/?view=single&chart=netrank&netrank.minN=100&netrank.scale=Log#tab=ranking&ssites=ETAD&f=EC+%28FTIR%29+%2F+PM2.5+mass'
const marks = (page: Page) => page.locator('#netrank [data-network-site]')
const network = (page: Page, name: string) => page.locator(`#netrank [data-network-site^="${name}:"]`)
const quantityAxis = (page: Page) => page.locator('#netrank').getByRole('button', { name: /^Change the measurement:/ })
const chooseQuantity = async (page: Page, field: string) => {
  await quantityAxis(page).click()
  const picker = page.getByRole('dialog', { name: 'Choose the measurement field', exact: true })
  await picker.getByRole('textbox', { name: 'Search measurements', exact: true }).fill(field)
  await picker.getByRole('option').filter({ hasNotText: 'Define a ratio' }).first().click()
}
const ready = async (page: Page, url = original) => {
  await page.goto(url)
  await expect(network(page, 'SPARTAN').first()).toBeVisible({ timeout: 30000 })
  await expect(page.locator('#netrank')).toHaveAttribute('data-single-active', '')
  await page.evaluate(() => document.fonts.ready)
}

test('all sites appear once, IMPROVE marks open the right sidebar, and network modes persist', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  await ready(page)
  expect(await network(page, 'SPARTAN').count()).toBeGreaterThan(4)
  expect(await network(page, 'IMPROVE').count()).toBeGreaterThan(100)
  const ids = await marks(page).evaluateAll(els => els.map(el => el.getAttribute('data-network-site')))
  expect(new Set(ids).size).toBe(ids.length)
  const active = page.locator('#netrank [data-network-site="SPARTAN:ETAD"]')
  const activeColour = await active.getAttribute('data-export-color')
  expect(await active.locator('path').getAttribute('fill')).toBe(activeColour)
  const colours = () => page.locator('#netrank [data-network-site^="SPARTAN:"]:not([data-active-site])').evaluateAll(els => new Set(els.map(el => el.getAttribute('data-export-color'))).size)
  expect(await colours()).toBe(1)
  await page.getByRole('radio', { name: 'Site colours', exact: true }).click()
  expect(await colours()).toBeGreaterThan(1)
  await expect(active).toHaveAttribute('data-export-color', activeColour!)
  const point = network(page, 'IMPROVE').nth(25).locator('circle')
  const code = (await network(page, 'IMPROVE').nth(25).getAttribute('data-network-site'))!.split(':')[1]
  await point.scrollIntoViewIfNeeded()
  await expect(point).toBeInViewport()
  const b = await point.boundingBox()
  await page.mouse.click(b!.x + b!.width / 2, b!.y + b!.height / 2)
  const popup = page.getByRole('dialog', { name: new RegExp(`\\(${code}\\) · IMPROVE`) })
  await expect(popup).toBeVisible()
  await expect(popup).toHaveClass('drawer')
  await expect(popup).not.toHaveAttribute('aria-modal', 'true')
  await expect(page.locator('.map-dialog-backdrop')).toHaveCount(0)
  await expect.poll(async () => { const box = await popup.boundingBox(); return Math.round(box!.x + box!.width) }).toBe(1440)
  await expect(popup).toContainText('25th percentile')
  await expect(popup).toContainText('Reference quantity: EC (TOR) / PM2.5 mass')
  await expect(popup).toContainText('All dates and seasons')
  await page.screenshot({ path: '../../tmp/network-rank-sidebar.png', fullPage: true })
  await page.keyboard.press('Escape')
  await expect(popup).toHaveCount(0)

  await page.getByRole('radio', { name: 'SPARTAN only', exact: true }).click()
  await expect(network(page, 'IMPROVE')).toHaveCount(0)
  await expect(page.locator('#netrank svg[aria-label]')).toContainText('SPARTAN sites, ranked by median')
  await page.reload()
  await expect(network(page, 'SPARTAN').first()).toBeVisible()
  await expect(network(page, 'IMPROVE')).toHaveCount(0)
  await page.getByRole('radio', { name: 'Sites / filters in view', exact: true }).click()
  await expect(network(page, 'SPARTAN')).toHaveCount(1)
  await expect(network(page, 'SPARTAN')).toHaveAttribute('data-network-site', 'SPARTAN:ETAD')
  expect(errors).toEqual([])
})

test('the y-axis picker replaces Notebook view, offers all six site ratios, and keeps the selection on reload', async ({ page }) => {
  await ready(page)
  await page.getByRole('combobox', { name: 'Site details', exact: true }).click()
  await page.getByRole('searchbox', { name: 'Search Site details' }).fill('Addis')
  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog', { name: /\(ETAD\) · SPARTAN/ })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('combobox', { name: 'Notebook view', exact: true })).toHaveCount(0)
  await quantityAxis(page).focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog', { name: 'Choose the measurement field', exact: true })).toBeVisible()
  await page.keyboard.press('Escape')
  for (const field of ['HIPS Fabs / EC (FTIR)', 'OC (FTIR) / EC (FTIR)', 'OC (FTIR) / HIPS Fabs', 'Iron / HIPS Fabs', 'Iron / EC (FTIR)', 'Iron / PM2.5 mass']) {
    await chooseQuantity(page, field)
    await expect(network(page, 'SPARTAN').first()).toBeVisible()
    await expect(network(page, 'IMPROVE').first()).toBeVisible()
  }
  await page.reload()
  await expect(quantityAxis(page)).toHaveAttribute('aria-label', 'Change the measurement: Iron / PM₂.₅ mass')
  await page.screenshot({ path: '../../tmp/network-rank-desktop.png', animations: 'disabled' })
})

test('the shared axis picker defines custom ratios and provides recovery for unsupported measurements', async ({ page }) => {
  await ready(page)
  await quantityAxis(page).click()
  await page.getByRole('option', { name: 'Define a ratio…', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Define a ratio', exact: true })
  await dialog.getByRole('combobox', { name: 'Numerator', exact: true }).click()
  await page.getByRole('option', { name: /^Iron \(/ }).click()
  await dialog.getByRole('combobox', { name: 'Denominator', exact: true }).click()
  await page.getByRole('option', { name: /^HIPS BC \(/ }).click()
  await dialog.getByRole('button', { name: 'Add and use', exact: true }).click()
  await expect(quantityAxis(page)).toHaveAttribute('aria-label', 'Change the measurement: Iron / HIPS BC')
  await expect(network(page, 'IMPROVE').first()).toBeVisible()
  await chooseQuantity(page, 'Alkane CH')
  await expect(page.locator('#netrank')).toContainText('cannot be ranked')
  await page.locator('#netrank').getByRole('combobox', { name: 'Measurement', exact: true }).click()
  await page.getByRole('option', { name: /^Iron \/ FTIR EC/ }).click()
  await expect(quantityAxis(page)).toHaveAttribute('aria-label', 'Change the measurement: Iron / FTIR EC')
})

test('legacy notebook links remain clickable and active-site labels draw above every mark in dark mode', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('aeth-gallery:theme', 'dark'))
  await ready(page, original.replace('?', '?netrank.quantity=fe_ec&'))
  await expect(quantityAxis(page)).toHaveAttribute('aria-label', 'Change the measurement: Iron / FTIR EC')
  const labels = page.locator('#netrank [data-active-site-labels]')
  await expect(labels).toContainText('Addis Ababa')
  await expect(labels).toHaveAttribute('pointer-events', 'none')
  expect(await labels.evaluate(el => el.parentElement?.lastElementChild === el)).toBe(true)
  expect(await labels.evaluate(el => [...el.parentElement!.querySelectorAll('[data-network-site]')].every(mark => !!(mark.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)))).toBe(true)
  await expect(page.locator('#netrank [data-network-site] text')).toHaveCount(0)
  await page.screenshot({ path: '../../tmp/network-rank-active-labels-dark.png', animations: 'disabled' })
  await chooseQuantity(page, 'Iron / HIPS Fabs')
  await expect(quantityAxis(page)).toHaveAttribute('aria-label', 'Change the measurement: Iron / HIPS Fabs')
})

test('clustered active-site names stay apart and inside the plot on linear/log scales and small screens', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('aeth-gallery:theme', 'dark'))
  const group = 'W1siZ212cmgzMmRzazYiLCJJcm9uIMK3IG1lZGlhbiBzcGxpdCIsIklyb24iLCJtZWRpYW4iLFtdLFtdLCJhYm92ZSIsWyIjMTI3ZWYzIiwiIl1dXQ'
  await ready(page, `/?view=single&chart=netrank&netrank.networks=improve&netrank.scale=Log#tab=ranking&grp=${group}`)
  const labels = page.locator('#netrank [data-site-label]')
  for (const width of [1440, 860, 390]) {
    await page.setViewportSize({ width, height: 1000 })
    await showOptions(page.locator('#netrank'))
    for (const scale of ['Log', 'Linear']) {
      await page.getByRole('radio', { name: scale, exact: true }).click()
      await expect(labels).toHaveCount(4)
      await expect.poll(() => page.locator('#netrank svg[aria-label]').evaluate(svg => {
        const plot = svg.getBoundingClientRect()
        const boxes = [...svg.querySelectorAll('[data-site-label]')].map(el => el.getBoundingClientRect())
        const marks = [...svg.querySelectorAll('[data-active-site] path')].map(el => el.getBoundingClientRect())
        const overlaps = (a: DOMRect, b: DOMRect) => a.left < b.right + 2 && b.left < a.right + 2 && a.top < b.bottom + 2 && b.top < a.bottom + 2
        return boxes.every((a, i) => a.left >= plot.left + 68 && a.right <= plot.right - 24
          && a.top >= plot.top + 28 && a.bottom <= plot.bottom - 52
          && boxes.slice(i + 1).every(b => !overlaps(a, b)) && marks.every(b => !overlaps(a, b)))
      })).toBe(true)
    }
  }
})

test('active sites keep their Samples colours and stay visible in either comparison network without duplicates', async ({ page }) => {
  await ready(page)
  const active = page.locator('#netrank [data-network-site="SPARTAN:ETAD"]')
  const colour = await active.getAttribute('data-export-color')
  expect(colour).not.toBe(await page.locator('#netrank [data-network-site^="SPARTAN:"]:not([data-active-site])').first().getAttribute('data-export-color'))
  for (const label of ['IMPROVE only', 'SPARTAN only', 'IMPROVE + SPARTAN']) {
    await page.getByRole('radio', { name: label, exact: true }).click()
    await expect(active).toHaveCount(1)
    await expect(active).toHaveAttribute('data-active-site', 'true')
    await expect(active).toHaveAttribute('data-export-color', colour!)
  }
  await page.getByRole('radio', { name: 'IMPROVE only', exact: true }).click()
  await page.getByRole('button', { name: /^IMPROVE \d+ sites$/ }).click()
  await expect(active).toBeVisible()
  await expect(network(page, 'IMPROVE')).toHaveCount(0)
})

test('a selected IMPROVE site remains a single coloured star with SPARTAN-only comparisons', async ({ page }) => {
  const ref = JSON.parse(readFileSync(new URL('../public/data/improve_site_quantiles.json', import.meta.url), 'utf8'))
  const code = ref.sites[ref.quantities.paired['EC (TOR)'].site[0]]
  await ready(page, `/?view=single&chart=netrank#tab=ranking&net=improve&isites=${code}&f=EC+%28TOR%29`)
  await expect(page.locator(`#netrank [data-network-site="IMPROVE:${code}"]`)).toHaveCount(1)
  await expect(page.locator(`#netrank [data-network-site="SPARTAN:${code}"]`)).toHaveCount(0)
  const active = page.locator(`#netrank [data-network-site="IMPROVE:${code}"]`)
  const colour = await active.getAttribute('data-export-color')
  await expect(active).toHaveAttribute('data-active-site', 'true')
  await page.getByRole('radio', { name: 'SPARTAN only', exact: true }).click()
  await expect(active).toHaveCount(1)
  await expect(active).toHaveAttribute('data-export-color', colour!)
  await expect(active).toHaveAttribute('data-active-site', 'true')
})

test('SPARTAN-only works without the IMPROVE quantiles; small screens use the standard details sheet', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.route('**/data/improve_site_quantiles.json', r => r.abort())
  await ready(page, '/?view=single&chart=netrank&netrank.networks=spartan#tab=ranking&ssites=ETAD&f=EC+%28FTIR%29')
  await showOptions(page.locator('#netrank'))
  await page.getByRole('combobox', { name: 'Site details', exact: true }).click()
  await page.getByRole('searchbox', { name: 'Search Site details' }).fill('Addis')
  await page.getByRole('option', { name: /Addis.*ETAD/ }).click()
  const popup = page.getByRole('dialog', { name: /\(ETAD\) · SPARTAN/ })
  await expect(popup).toBeVisible()
  const box = await popup.boundingBox()
  expect(box!.x).toBeGreaterThanOrEqual(0)
  expect(box!.x + box!.width).toBeLessThanOrEqual(390)
  await page.screenshot({ path: '../../tmp/network-rank-mobile.png', fullPage: true })
  await popup.getByRole('button', { name: 'Close site details' }).click()
  await expect(popup).toHaveCount(0)
})
