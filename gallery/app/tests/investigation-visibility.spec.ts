import { test, expect } from '@playwright/test'

test('investigation area cards show the listed pages in the current build', async ({ page }) => {
  await page.setViewportSize({ width: 1800, height: 1000 })
  await page.goto('/?investigations.view=areas#tab=investigations')

  const cards = page.locator('.area-card')
  const publicBuild = process.env.VITE_PUBLIC_BUILD === '1'
  // Census is link-only in both builds. HIPS paper belongs inside the existing HIPS area.
  await expect(cards).toHaveCount(publicBuild ? 6 : 8)
  await expect(cards.getByText('Census', { exact: true })).toHaveCount(0)
  const hips = cards.filter({ has: page.getByText('HIPS loading effect', { exact: true }) })
  await expect(hips.getByRole('button', { name: 'HIPS paper', exact: true })).toBeVisible()
  for (const card of await cards.all()) {
    const count = await card.locator('.area-card-n').innerText()
    await expect(card.getByRole('listitem')).toHaveCount(Number.parseInt(count, 10))
  }

  const nav = page.locator('.navmenu')
  await nav.getByRole('button', { name: 'Investigations', exact: true }).click()
  await expect(nav.getByRole('menuitem', { name: 'Census', exact: true })).toHaveCount(0)
  for (const name of ['HIPS loading effect', 'Calibration protocol review', 'VIBES baseline']) {
    await expect(nav.getByRole('menuitem', { name, exact: true })).toBeVisible()
  }
  await page.keyboard.press('Escape')

  const plan = cards.getByRole('button', { name: 'Test plan', exact: true })
  await expect(plan).toBeVisible()
  await plan.click()
  await expect(page).toHaveURL(/tab=protocol.*xp=plan/)
  await expect(page.locator('[data-chart-key="xp-plan"]')).toBeVisible()

  if (!publicBuild) {
    await page.goto('/?investigations.view=areas#tab=investigations')
    await cards.getByRole('button', { name: 'Index', exact: true }).click()
    await expect(page).toHaveURL(/tab=research.*aep=index/)
    await expect(page.locator('[data-chart-key="research-index"]')).toBeVisible()
  }
})
