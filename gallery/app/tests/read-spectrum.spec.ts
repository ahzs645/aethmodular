import { expect, test } from '@playwright/test'

test('a spectrum comes apart into measured ingredients, bands are scored, and gypsum is shown by site', async ({ page }) => {
  await page.goto('/?pmf.view=questions#tab=pmf&net=focus')
  await page.getByRole('button', { name: 'Read a spectrum', exact: true }).click()
  const chart = (key: string) => page.locator('[data-chart-key="' + key + '"]').first()

  const made = chart('ingredients')
  await expect(made.getByText(/The Fossil Fuel Combustion factor is 9\d % ammonium sulfate, and Sea Salt Mixed is [67]\d % dust/)).toBeVisible({ timeout: 60_000 })
  // what is left without sulfate is lower than the measured spectrum
  const picture = made.locator('svg').filter({ hasText: 'The five PMF factors' }), fills = picture.locator('path[fill="#2f7fc1"]')
  await expect(fills).toHaveCount(3)
  await made.getByRole('checkbox', { name: 'Ammonium sulfate' }).uncheck()
  await expect(fills).toHaveCount(0)
  await expect(made.getByText('Measured, less what you took away')).toBeVisible()
  await picture.getByText('Charcoal', { exact: true }).click()
  await expect(picture.getByText('Charcoal', { exact: true })).toHaveCount(2)

  await expect(chart('bandskill').getByText(/Copper cannot be read at all/)).toBeVisible()
  await expect(chart('bandskill').getByRole('img', { name: 'Scores by species and part of the spectrum' })).toBeVisible()

  const gypsum = chart('gypsum')
  await expect(gypsum.getByText(/Addis has a clear gypsum band on \d+ % of filters from October to May, and on \d+ % from June to September/)).toBeVisible()
  await gypsum.getByRole('button', { name: 'Show Abu Dhabi, UAE' }).click()
  await gypsum.getByRole('radio', { name: 'Calcium' }).click()
  await expect(gypsum.getByText(/filters, rank correlation 0\.\d+/)).toBeVisible()
})
