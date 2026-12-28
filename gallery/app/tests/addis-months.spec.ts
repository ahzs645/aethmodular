import { expect, test } from '@playwright/test'

test('the 2015–16 study sits beside our months with its rank agreement', async ({ page }) => {
  await page.goto('/?pmf.view=smoke#tab=pmf&net=focus')
  const months = page.locator('[data-chart-key="addismonths"]').first()
  await expect(months.getByText('2385')).toBeVisible()
  await expect(months.getByRole('row', { name: /Lignin peak/ })).toContainText('0.69')
})
