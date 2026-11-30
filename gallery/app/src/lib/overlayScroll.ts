import { OverlayScrollbars, type OverlayScrollbars as Instance } from 'overlayscrollbars'
import 'overlayscrollbars/overlayscrollbars.css'

/**
 * The page's scrollbar floats over the content and fades out when the page is still (an overlay
 * scrollbar, as macOS draws when no mouse is attached), so it takes no width from the page. Where the
 * system already draws overlay scrollbars (a phone, a trackpad-only Mac) the native one is kept.
 * Scrolling stays native: window.scrollY, scrollTo and the scroll events work as before.
 * Every scrolling region inside the page (side panels, drawers, menus, wide charts) gets the thin
 * scrollbar that shows only while the pointer is over it (styles.css, "Scrollbars").
 */
let page: Instance | null = null

export function installPageScrollbar() {
  if (page || typeof document === 'undefined') return
  page = OverlayScrollbars({ target: document.body, cancel: { nativeScrollbarsOverlaid: true } }, {
    scrollbars: { theme: 'os-theme-gallery', autoHide: 'move', autoHideDelay: 900, clickScroll: true },
  }) ?? null
}

let locks = 0
let saved: [string, string] = ['', '']

/** stop the page behind a focused chart or a dialog from scrolling; returns the undo (locks nest) */
export function lockPageScroll(): () => void {
  const html = document.documentElement, body = document.body
  if (locks++ === 0) {
    saved = [html.style.overflow, body.style.overflow]
    html.style.overflow = 'hidden'
    body.style.overflow = 'hidden'
    page?.options({ overflow: { x: 'hidden', y: 'hidden' } })
  }
  let done = false
  return () => {
    if (done) return
    done = true
    if (--locks > 0) return
    html.style.overflow = saved[0]
    body.style.overflow = saved[1]
    page?.options({ overflow: { x: 'scroll', y: 'scroll' } })
  }
}
