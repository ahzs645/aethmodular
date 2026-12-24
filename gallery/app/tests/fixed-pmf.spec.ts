import { expect, test, type Page } from '@playwright/test'
import { fixture } from './fixedPmfFixture.mjs'

async function openFixedPmf(page: Page) {
  await page.goto('/?pmf.view=fixed#tab=pmf&net=focus')
  const panel = page.locator('[data-chart-key="fixedprofiles"]').first()
  await panel.locator('input[type=file]').setInputFiles({
    name: 'synthetic.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1' })),
  })
  await expect(panel).toContainText('1 of 1 eligible filters within limit')
  return panel
}

test('a private scan joins the sample drawer and chart pin, then unloads', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const panel = await openFixedPmf(page)
  await expect(panel).toContainText('Matched by filter ID')
  await panel.getByRole('radiogroup', { name: 'Blank weights' }).getByRole('radio', { name: 'Alternative' }).click()
  await expect(panel).toContainText('Residual 49.80')
  await panel.getByRole('radio', { name: 'Custom' }).click()
  await expect(panel).toContainText('0 of 1 eligible filters within limit')
  await panel.getByRole('button', { name: 'Open record' }).click()
  await page.getByRole('button', { name: 'Inspect fixed PMF' }).click()
  await panel.getByRole('button', { name: 'Time series' }).click()
  await expect(page).toHaveURL(/tab=evolution/)
  const hash = new URLSearchParams(new URL(page.url()).hash.slice(1))
  expect(hash.get('f')).toBe('Organic matter (fixed PMF)')
  expect(hash.get('pin')).toBe('ETAD-0155')
  await page.evaluate(() => { location.hash = location.hash.replace('tab=evolution', 'tab=pmf') })
  await panel.getByRole('button', { name: 'Unload' }).click()
  await expect(panel.getByRole('button', { name: 'Open PMF file' })).toBeVisible()
  expect(errors).toEqual([])
})

test('the fitted mixture stays centred beside each view and stacks below it on phones', async ({ page }) => {
  const panel = await openFixedPmf(page)
  const row = panel.locator('.panels').first()
  for (const view of ['Profiles', 'Reconstruction', 'Weights']) {
    await panel.getByRole('radio', { name: view, exact: true }).click()
    await expect.poll(() => row.evaluate(el => {
      const [a, b] = Array.from(el.children, child => child.getBoundingClientRect())
      return a.right <= b.left && Math.abs((a.top + a.bottom - b.top - b.bottom) / 2) < 1
    })).toBe(true)
  }
  const actions = panel.locator('.frame-chart > .frame-controls')
  await expect.poll(() => actions.evaluate(el => {
    const { left, right } = el.getBoundingClientRect()
    const start = el.firstElementChild!.getBoundingClientRect().left - left
    const end = right - el.lastElementChild!.getBoundingClientRect().right
    return Math.abs(start - end)
  })).toBeLessThan(1)
  await page.setViewportSize({ width: 390, height: 920 })
  await expect.poll(() => row.evaluate(el => {
    const [a, b] = Array.from(el.children, child => child.getBoundingClientRect())
    return a.bottom <= b.top && Math.abs((a.left + a.right - b.left - b.right) / 2) < 1 &&
      document.body.scrollWidth <= window.innerWidth
  })).toBe(true)
})

test('advanced PMF keeps display, review flags and model changes separate', async ({ page }) => {
  const panel = await openFixedPmf(page)
  await page.getByRole('radio', { name: 'Advanced dashboard' }).click()
  const transfer = page.locator('[data-chart-key="fixedtransfer"]').first()
  await expect(transfer).toContainText('1 of 1')
  await panel.getByRole('radio', { name: 'Normalized area' }).click()
  await expect(panel).toContainText('Residual 44.72')
  await panel.getByRole('radio', { name: 'Custom' }).click()
  await expect(transfer).toContainText('0 of 1')
  await expect(panel).toContainText('Residual 44.72')
  await panel.getByRole('radio', { name: /Alternative 60/ }).click()
  await expect(transfer).toContainText('1 of 1')
  await panel.getByRole('button', { name: 'Profile library & papers' }).click()
  const library = page.getByRole('dialog', { name: 'Profile library' })
  await expect(library.getByRole('link', { name: 'Anwar et al. · 2026' })).toHaveAttribute('href', /44408-026-00172-9/)
  await library.getByRole('button', { name: 'Close' }).click()
  await panel.getByRole('button', { name: 'Save or restore view' }).click()
  const views = page.getByRole('dialog', { name: 'PMF views' })
  await views.getByRole('textbox').fill('Check transfer')
  await views.getByRole('button', { name: 'Save', exact: true }).click()
  await views.getByRole('button', { name: 'Close' }).click()
  await panel.locator('input[accept=".pmf"]').setInputFiles({
    name: 'second.pmf', mimeType: 'application/octet-stream',
    buffer: Buffer.from(fixture({ id: 'ETAD-0155-1', se: 4 })),
  })
  await expect(panel).toContainText('Model differs from the saved view')
  await panel.getByRole('combobox', { name: 'Active bundle' }).click()
  await page.getByRole('option').filter({ hasText: 'synthetic.pmf' }).click()
  await expect(panel).toContainText('Residual 44.72')
  await expect(panel).not.toContainText('Model differs from the saved view')
  await panel.getByRole('button', { name: 'Reset settings' }).click()
  await panel.getByRole('button', { name: 'Save or restore view' }).click()
  await views.getByRole('button', { name: 'Check transfer', exact: true }).click()
  await expect(panel.getByRole('radio', { name: /Alternative 60/ })).toHaveAttribute('aria-checked', 'true')
  await panel.getByRole('button', { name: 'Unload all' }).click()
  await expect(transfer).toHaveCount(0)
})
