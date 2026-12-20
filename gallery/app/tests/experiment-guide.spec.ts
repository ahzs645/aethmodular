import { expect, test } from '@playwright/test'

test.use({ reducedMotion: 'reduce', viewport: { width: 360, height: 820 } })
const guide = '/?investigations.view=experiments#tab=investigations'
const frame = (id: string) => `section[data-frame-key="${id}"]`

test('the guide respects the build and exposes the selected experiment on phones', async ({ page }) => {
  await page.goto(guide)
  const picker = page.getByRole('combobox', { name: 'Experiment', exact: true })
  await expect(picker.locator('option[data-experiment]')).toHaveCount(process.env.VITE_PUBLIC_BUILD === '1' ? 16 : 19)
  await page.getByRole('searchbox', { name: 'Find an experiment' }).fill('elapsed time')
  await expect(page.locator('.experiment-detail')).toContainText('192–216 hours')
  await page.locator('.experiment-steps button').first().click()
  const audit = page.locator(frame('sampling-audit'))
  await expect(audit).toContainText('ETAD-0178')
  await audit.getByRole('radio', { name: 'Candidates', exact: true }).click()
  await expect(audit).toContainText('Verified overlap is unknown')
  await expect(audit).toContainText('Same day')
  await audit.getByRole('radio', { name: 'Sep audit', exact: true }).click()
  await expect(audit).toContainText('—')
  await audit.getByRole('button', { name: '← Experiments' }).click()
  await expect(picker).toHaveValue('hours')
  await picker.selectOption('retention')
  await page.locator('.experiment-steps button').first().click()
  const retention = page.locator(frame('analog-stability'))
  await retention.getByRole('radio', { name: 'Stable core' }).click()
  await expect(retention).toContainText('227/500')
  await retention.getByRole('button', { name: /Choices across site splits/ }).click()
  await expect(page.locator(frame('component-frequency'))).toContainText('100 saved site splits')
})

test('selecting a configuration shows source and target scores even without a target count', async ({ page }) => {
  const params = new URLSearchParams({ trapx: 'IMPROVE cross-validation R²', trapy: 'Target RMS gap (µg/m³)' })
  await page.goto('/?' + params + '#tab=calibration')
  const plot = page.locator(frame('slope-trap')).first()
  const button = plot.locator('tbody button').nth(1)
  await button.press('Enter')
  const summary = plot.locator('p[aria-live]')
  await expect(summary).toContainText(await button.innerText())
  await expect(summary).toContainText('TOR CV R²')
  await expect(summary).toContainText('HIPS RMS gap')
  await expect(summary).not.toHaveText(/n =\s*$/)
})

test('season matrix keeps the selection, spectra and predictions together across widths', async ({ page }) => {
  await page.goto(guide)
  await page.locator('.experiment-index select').selectOption('transfer')
  await page.locator('.experiment-steps button').first().click()
  const transfer = page.locator(frame('season-transfer'))
  const summary = transfer.locator('p[aria-live]')
  await expect(summary).toContainText('Dry selection → Dry test')
  const matrix = transfer.locator('.heat-keys')
  await matrix.focus()
  await matrix.press('ArrowRight')
  await matrix.press('Enter')
  await expect(summary).toContainText('Dry selection → Belg test')
  await expect(summary).toContainText('60 filters')
  await expect(page).toHaveURL(/transfer.pair=1-1/)
  await transfer.getByRole('radio', { name: 'R²', exact: true }).click()
  await expect(transfer).toContainText('Squared correlation')
  const panels = transfer.locator('.experiment-pair')
  await expect(panels).toContainText('Belg predictions')
  await expect(panels).toContainText('Addis Belg')
  for (const width of [320, 390, 1280]) {
    await page.setViewportSize({ width, height: 840 })
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1)
    await expect.poll(() => panels.evaluate(el => {
      const [a, b] = Array.from(el.children, child => child.getBoundingClientRect())
      return b.top >= a.bottom - 1 ? 'stacked' : 'paired'
    })).toBe(width < 500 ? 'stacked' : 'paired')
  }
})
