import { test, expect } from '@playwright/test'

test('the Beijing three-filter wind bin has a median and a gap in the interquartile band', async ({ page }) => {
  await page.goto('/?weather-compare-wind-speed.bin=0.25&weather-compare-wind-speed.field=EC%20(FTIR)#tab=weather&net=focus')
  const chart = page.locator('#weather-compare-wind-speed')
  const site = chart.locator('g[data-export-site="Beijing"]')
  const median = site.locator('path[fill="none"]')
  const band = site.locator('path[fill-opacity]')
  // Beijing has 5, 3 and 5 filters in the three bins from 2.75 to 3.5 m/s.
  // The bins at 3.5 and 3.75 m/s have only two filters each, so both paths break there.
  await expect(site.locator('circle')).toHaveCount(11)
  expect((await median.getAttribute('d'))?.match(/M/g)).toHaveLength(2)
  expect((await band.getAttribute('d'))?.match(/M/g)).toHaveLength(3)
  const toggle = chart.getByText('IQR bands', { exact: true })
  await toggle.click()
  await expect(band).toHaveCount(0)
  await expect(site.locator('circle')).toHaveCount(11)
  await toggle.click()
  await expect(band).toHaveCount(1)
})
