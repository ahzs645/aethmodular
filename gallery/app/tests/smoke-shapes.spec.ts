import { expect, test } from '@playwright/test'

test('laboratory smoke is scored against the public Addis factors', async ({ page }) => {
  await page.goto('/?pmf.view=smoke#tab=pmf&net=focus')
  const shapes = page.locator('[data-chart-key="smokeshapes"]').first()
  await expect(shapes.getByRole('row', { name: /^Fresh wood smoke/ })).toContainText('0.97 (0.97 to 0.99)', { timeout: 60_000 })
  await shapes.getByRole('radio', { name: 'Mixture' }).click()
  await expect(shapes.getByText('As wood smoke ages, its nearest mixture moves from Charcoal to Wood Burning.')).toBeVisible()
  // fresh to aged: the Charcoal part goes from 66 % to nothing, the Wood Burning part from 5 to 51 %
  await expect(shapes.getByRole('row', { name: /^Fresh wood smoke/ })).toContainText('66 (59 to 74)')
  await expect(shapes.getByRole('row', { name: /^Aged wood smoke/ })).toContainText('51 (38 to 69)')
})
