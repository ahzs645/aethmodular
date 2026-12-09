// The guided tour's step logic and geometry (lib/pageTour.ts, components/PageTour): stepping, keys, which steps are
// shown, the spotlight's hole, where the popover goes and when the page scrolls.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { holePath, idOf, keyAction, placePopover, presentSteps, scrollTarget, spotlight, tourStep } from './pageTour.ts'

test('steps: Next walks on and closes after the last, Back stops at the first, a dot jumps', () => {
  const s = (index) => ({ open: true, index })
  assert.deepEqual(tourStep(s(0), 'next', 3), s(1))
  assert.deepEqual(tourStep(s(2), 'next', 3), { open: false, index: 2 })
  assert.deepEqual(tourStep(s(0), 'back', 3), s(0))
  assert.deepEqual(tourStep(s(2), 'back', 3), s(1))
  assert.deepEqual(tourStep(s(1), 'first', 3), s(0))
  assert.deepEqual(tourStep(s(0), 'last', 3), s(2))
  assert.deepEqual(tourStep(s(1), 'close', 3), { open: false, index: 1 })
  assert.deepEqual(tourStep(s(0), { go: 7 }, 3), s(2), 'a jump is kept in range')
  assert.deepEqual(tourStep(s(0), { go: -1 }, 3), s(0))
  assert.equal(tourStep(s(0), 'next', 0).open, false, 'no steps, no tour')
})

test('keys: arrows and Page Up/Down step, Home and End jump, Escape closes, anything else is left alone', () => {
  assert.equal(keyAction('ArrowRight'), 'next')
  assert.equal(keyAction('PageDown'), 'next')
  assert.equal(keyAction('ArrowLeft'), 'back')
  assert.equal(keyAction('PageUp'), 'back')
  assert.equal(keyAction('Home'), 'first')
  assert.equal(keyAction('End'), 'last')
  assert.equal(keyAction('Escape'), 'close')
  for (const k of ['Enter', ' ', 'Tab', 'ArrowUp', 'a']) assert.equal(keyAction(k), null, k)
})

test('only steps whose target is on the page are shown; a bare #id is a chart id', () => {
  const steps = [{ target: '#a' }, { target: '#missing' }, { target: '.c' }]
  assert.deepEqual(presentSteps(steps, (t) => t !== '#missing').map((s) => s.target), ['#a', '.c'])
  assert.equal(idOf('#wp-claims'), 'wp-claims')
  assert.equal(idOf('#wp-claims .x'), null)
  assert.equal(idOf('.panel'), null)
})

const view = { width: 1000, height: 800, top: 60 }

test('the spotlight is the target grown by its padding, cut to the window under the header', () => {
  assert.deepEqual(spotlight({ left: 100, top: 200, width: 300, height: 200 }, view, 8), { left: 92, top: 192, width: 316, height: 216 })
  assert.deepEqual(spotlight({ left: 0, top: 20, width: 1000, height: 2000 }, view, 8), { left: 0, top: 60, width: 1000, height: 740 }, 'a tall chart fills the window under the header')
  assert.equal(spotlight({ left: 0, top: 900, width: 100, height: 100 }, view), null, 'below the window')
  assert.equal(spotlight({ left: 0, top: 100, width: 0, height: 0 }, view), null, 'hidden')
  assert.equal(spotlight(null, view), null)
})

test('the popover goes under the chart, else over it, else beside it, else inside its corner; centred with no chart', () => {
  const pop = { width: 300, height: 150 }
  assert.deepEqual(placePopover({ left: 100, top: 100, width: 400, height: 300 }, pop, view), { left: 100, top: 412, side: 'bottom' })
  assert.equal(placePopover({ left: 100, top: 500, width: 400, height: 280 }, pop, view).side, 'top')
  assert.equal(placePopover({ left: 50, top: 70, width: 500, height: 720 }, pop, view).side, 'right')
  assert.equal(placePopover({ left: 450, top: 70, width: 500, height: 720 }, pop, view).side, 'left')
  const over = placePopover({ left: 0, top: 60, width: 1000, height: 740 }, pop, view)
  assert.equal(over.side, 'over')
  assert.ok(over.left + pop.width <= view.width && over.top + pop.height <= view.height && over.top >= view.top, 'inside the window')
  const mid = placePopover(null, pop, view)
  assert.equal(mid.side, 'center'); assert.equal(mid.left, 350)
  // a narrow window: the popover never leaves it
  const tight = placePopover({ left: 900, top: 100, width: 90, height: 100 }, pop, view)
  assert.ok(tight.left >= 12 && tight.left + pop.width <= view.width - 12)
})

test('the dim layer is the window less a rounded hole', () => {
  assert.equal(holePath({ width: 100, height: 50 }, null), 'M0 0H100V50H0Z')
  const p = holePath({ width: 100, height: 50 }, { left: 10, top: 10, width: 40, height: 20 }, 4)
  assert.ok(p.startsWith('M0 0H100V50H0ZM14 10H46A4 4 0 0 1 50 14'), p)
  assert.equal((p.match(/A/g) ?? []).length, 4, 'four rounded corners')
  assert.ok(holePath({ width: 100, height: 50 }, { left: 0, top: 0, width: 6, height: 6 }, 10).includes('A3 3'), 'the radius fits the hole')
})

test('the page scrolls only when the chart and its popover do not fit where they are', () => {
  assert.equal(scrollTarget({ left: 0, top: 100, width: 10, height: 400 }, view, 500, 16, 200), null, 'room under it')
  assert.equal(scrollTarget({ left: 0, top: 300, width: 10, height: 400 }, view, 500, 16, 200), 500 + 300 - 60 - 16, 'no room for the popover')
  assert.equal(scrollTarget({ left: 0, top: -400, width: 10, height: 300 }, view, 1000, 16), 1000 - 400 - 60 - 16, 'above the window')
  assert.equal(scrollTarget({ left: 0, top: 76, width: 10, height: 2000 }, view, 300, 16), null, 'already under the header')
  assert.equal(scrollTarget({ left: 0, top: -50, width: 10, height: 100 }, view, 20, 16), 0, 'never above the top')
})
