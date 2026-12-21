import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

const flow = '/?aq.topic=flow&aq.site=USPA#tab=aethalometer&aep=quality'
const cards = [
  [flow, 'aq-min-flow-classes', 'Median R'],
  ['/?aq.topic=spots&aq.site=USPA#tab=aethalometer&aep=quality', 'aq-atn-corr', 'Mean r'],
  ['/#tab=pmf', 'pmf-dominance', 'Days at or below'],
  ['/?sfocus=ETAD#tab=weather', 'weather-humidity', 'Filters per side'],
] as const

for (const [url, key, text] of cards) {
  test(`${key} keeps the summary below each plot at desktop and phone widths`, async ({ page }) => {
    await page.goto(url)
    const frame = page.locator(`[data-chart-key="${key}"] .frame-chart`)
    const summaries = frame.locator('.plot-summary[data-export="text"]')
    await expect(summaries.first()).toContainText(text)
    if (key === 'pmf-dominance') await expect(summaries).toHaveCount(2)
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 1000 })
      await expect.poll(() => summaries.evaluateAll(nodes => nodes.length > 0 && nodes.every(node => {
        const box = node.getBoundingClientRect()
        const host = node.closest('.panel-cell')!
        const plot = Array.from(host.querySelectorAll('svg'), e => e.getBoundingClientRect())
          .sort((a, b) => b.width * b.height - a.width * a.height)[0]
        const cell = host.getBoundingClientRect()
        return box.top >= plot.bottom - 1 && box.width > 0 && Math.abs(box.left + box.width / 2 - cell.left - cell.width / 2) < 2
          && node.scrollWidth <= node.clientWidth + 1 && box.right <= window.innerWidth
      }))).toBe(true)
    }
  })
}

test('flow summary and class legend survive the SVG export', async ({ page }) => {
  await page.goto(flow)
  const card = page.locator('[data-chart-key="aq-min-flow-classes"]')
  await expect(card.locator('.plot-summary dd')).toHaveCount(4)
  await expect(card.locator('.frame-chart svg[font-family]')).not.toContainText('r(Flow1, Flow2)')
  await card.locator('.export-btn').click()
  await page.getByRole('radio', { name: /^SVG/ }).check()
  const event = page.waitForEvent('download')
  await page.getByRole('button', { name: /^Download SVG/ }).click()
  const file = await event
  const svg = await readFile(await file.path(), 'utf8')
  for (const label of ['r(Flow1, Flow2)', 'Expected Flow2 / Flow1', 'Median R', 'pass (within']) expect(svg).toContain(label)
})

test('scatter matrix correlations have their own space under each cell', async ({ page }) => {
  await page.goto('/?correlogram.encoding=Scatter+matrix#tab=correlation')
  const labels = page.locator('[data-chart-key="correlogram"] .splom-summary')
  await expect(labels.first()).toBeVisible()
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 1000 })
    await expect.poll(() => labels.evaluateAll(nodes => {
      if (nodes.length < 2) return false
      // Points and labels are in separate SVG layers. Match by cell, even when a pair has no r.
      const rects = nodes[0].closest('.frame-chart')!.querySelectorAll('.splom-cell > rect')
      const cells = new Map(Array.from(rects, r => [r.parentElement!.parentElement!.getAttribute('transform'), r.getBoundingClientRect()]))
      return nodes.every(node => {
        const box = node.getBoundingClientRect()
        const plot = cells.get(node.parentElement!.getAttribute('transform'))
        return plot && box.top >= plot.bottom && Math.abs(box.left + box.width / 2 - plot.left - plot.width / 2) < 2
      })
    })).toBe(true)
  }
})
