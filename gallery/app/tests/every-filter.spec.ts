import { expect, test } from '@playwright/test'

test('every filter can be ordered, mapped, selected and mixed', async ({ page }) => {
  await page.goto('/?pmf.view=questions#tab=pmf&net=focus')
  await page.getByRole('button', { name: 'See every filter' }).click()
  const chart = (key: string) => page.locator('[data-chart-key="' + key + '"]').first()
  const wall = chart('filterwall')
  await expect(wall.getByText(/The air changes with the season/)).toBeVisible({ timeout: 60_000 })
  await expect(wall.locator('svg image')).toHaveCount(2)
  await expect(chart('sootdays').getByText(/ordered by Charcoal: evening soot is 2\.\d times as high/)).toBeVisible()
  await expect(chart('factorties').getByText(/Closer to Wood Burning: other C=O, COOH, potassium/)).toBeVisible()

  // a box on the map compares its filters with the others, and dims the others in the picture above
  const map = chart('filtermap')
  await expect(map.getByText('Nov–Jan and Jul–Sep')).toBeVisible()
  const layer = map.locator('.brush-layer .overlay')
  await layer.scrollIntoViewIfNeeded()
  const box = (await layer.boundingBox())!
  await page.mouse.move(box.x + 6, box.y + box.height * .3)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * .3, box.y + box.height * .7, { steps: 5 })
  await page.mouse.up()
  await expect(map.getByRole('heading', { name: /^Your \d+ filters and the other \d+$/ })).toBeVisible()
  await map.getByRole('button', { name: /^Clear \d+ selected$/ }).click()
  await expect(map.getByText('Nov–Jan and Jul–Sep')).toBeVisible()

  const mixer = chart('smokemixer')
  await expect(mixer.getByText('The other four factors together make 96 % of the Charcoal shape.')).toBeVisible()
  await mixer.getByRole('button', { name: 'Empty' }).click()
  await expect(mixer.getByText('Your mix fills 0 % of the Charcoal shape. The best possible is 96 %.')).toBeVisible()
})
