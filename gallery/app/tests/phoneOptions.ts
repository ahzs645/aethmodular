import type { Locator } from '@playwright/test'

/** On a phone a chart with three settings or more folds them behind a Chart options button; open it if it is there. */
export async function showOptions(chart: Locator) {
  const button = chart.locator('.frame-options-btn').first()
  if (await button.isVisible() && await button.getAttribute('aria-expanded') === 'false') await button.click()
}
