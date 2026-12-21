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

  for (const name of ['Test plan', 'Quick fixes']) {
    await expect(cards.getByRole('button', { name, exact: true })).toHaveCount(0)
  }
  await cards.getByRole('button', { name: /What the flag sees/ }).click()
  await expect(page).toHaveURL(/tab=protocol/)
  await expect(page.locator('#xflag-ladder')).toBeVisible()

  if (!publicBuild) {
    await page.goto('/?investigations.view=areas#tab=investigations')
    await cards.getByRole('button', { name: 'Index', exact: true }).click()
    await expect(page).toHaveURL(/tab=research.*aep=index/)
    await expect(page.locator('[data-chart-key="research-index"]')).toBeVisible()
  }
})

test('retired protocol links open the first remaining study and keep unrelated settings', async ({ page }) => {
  for (const [tab, xp, chart] of [['protocol', 'plan', 'xp-plan'], ['experimental', 'fixes', 'xq-season']]) {
    await page.goto('/?investigations.order=date&focus=' + chart + '#tab=' + tab + '&xp=' + xp)
    await expect(page.locator('#xflag-ladder')).toBeVisible()
    await expect(page).toHaveURL(/investigations.order=date.*#tab=protocol/)
    await expect(page).not.toHaveURL(/xp=(plan|fixes)|focus=/)
  }
})
