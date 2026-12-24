import { expect, test } from '@playwright/test'
import { fixture } from './fixedPmfFixture.mjs'

test('a private scan joins the sample drawer and chart pin, then unloads', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/?pmf.view=fixed#tab=pmf&net=focus')
  const panel = page.locator('[data-chart-key="fixedprofiles"]').first()
  await panel.locator('input[type=file]').setInputFiles({
    name: 'synthetic.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1' })),
  })
  await expect(panel).toContainText('1 of 1 eligible filters within limit')
  await expect(panel).toContainText('Matched by filter ID')
  await panel.getByRole('radio', { name: 'Alternative' }).click()
  await expect(panel).toContainText('Residual 49.80')
  await panel.getByRole('radio', { name: 'Custom' }).click()
  await expect(panel).toContainText('0 of 1 eligible filters within limit')
  await panel.getByRole('button', { name: 'Open record' }).click()
  await page.getByRole('button', { name: 'Inspect fixed PMF' }).click()
  await panel.getByRole('button', { name: 'Time series' }).click()
  await expect(page).toHaveURL(/tab=evolution/)
  const hash = new URLSearchParams(new URL(page.url()).hash.slice(1))
  expect(hash.get('f')).toBe('Organic matter (fixed PMF)')
  expect(hash.get('pin')).toBe('ETAD-0155')
  await page.evaluate(() => { location.hash = location.hash.replace('tab=evolution', 'tab=pmf') })
  await panel.getByRole('button', { name: 'Unload' }).click()
  await expect(panel.getByRole('button', { name: 'Open PMF file' })).toBeVisible()
  expect(errors).toEqual([])
})
