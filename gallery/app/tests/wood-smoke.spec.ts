import { expect, test } from '@playwright/test'

test('the wood smoke view opens on Addis without a PMF file control', async ({ page }) => {
  await page.goto('/?pmf.view=smoke#tab=pmf&net=focus')
  const marker = page.locator('[data-chart-key="woodsmoke"]').first()
  await expect(marker.getByText('Wood smoke shows clearly in Talca, Bujumbura and Addis Ababa, and probably in Ilorin.')).toBeVisible()
  await expect(page.locator('.pmf-bar input[accept=".pmf"]')).toHaveCount(0)
  // the arrows start on Addis, all year; four to the right is April
  await marker.locator('.heat-keys').focus()
  for (let i = 0; i < 4; i++) await page.keyboard.press('ArrowRight')
  await page.keyboard.press('Enter')
  await expect(marker.getByRole('heading', { name: 'Addis Ababa · Apr' })).toBeVisible()
  await expect(page).toHaveURL(/smoke\.month=Apr/)
})
