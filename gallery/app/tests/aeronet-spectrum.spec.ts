import { test, expect } from '@playwright/test'

for (const mode of ['site', 'season'] as const) {
  test(`overlapping SSA spectra can be isolated and restored by ${mode}`, async ({ page }) => {
    await page.goto(`/${mode === 'season' ? '?sfocus=ETAD' : ''}#tab=aeronet&net=focus`)
    const chart = page.locator('#aeronet-ssa-spectrum')
    const groups = chart.locator(`svg g[data-export-${mode}]`)
    const controls = chart.locator('.legend-item[aria-pressed]')
    await expect(controls.first()).toBeVisible()
    const total = await controls.count()
    expect(total).toBeGreaterThan(1)
    await expect(groups).toHaveCount(total)
    for (let i = 1; i < total; i++) await controls.nth(i).click()
    await expect(groups).toHaveCount(1)
    await expect(groups.locator('circle')).toHaveCount(4)
    await controls.first().click()
    await expect(chart.getByText(`Select a ${mode} in the legend to show its spectrum.`)).toBeVisible()
    for (const control of await controls.all()) await control.click()
    await expect(groups).toHaveCount(total)
  })
}
