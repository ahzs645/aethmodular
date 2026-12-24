import { useSyncExternalStore } from 'react'
import { INK } from '@/lib/theme'

/** One shared coordinate. Only the line and readouts subscribe, never the series paths. */
export function createCursor() {
  let at: number | null = null
  const ls = new Set<() => void>()
  return {
    get: () => at,
    set: (v: number | null) => { if (v === at) return; at = v; for (const l of ls) l() },
    subscribe: (l: () => void) => { ls.add(l); return () => { ls.delete(l) } },
  }
}

export type ChartCursor = ReturnType<typeof createCursor>
export function useCursorValue(store: ChartCursor) {
  return useSyncExternalStore(store.subscribe, store.get, store.get)
}

/** Stacked plots store pixels. Linked spectra store wavenumbers and project onto their own axes. */
export function CursorLine({ store, y1, y2, project }: {
  store: ChartCursor; y1: number; y2: number; project?: (value: number) => number
}) {
  const value = useCursorValue(store)
  if (value === null) return null
  const at = project ? project(value) : value
  return <line x1={at} x2={at} y1={y1} y2={y2} stroke={INK.text} strokeOpacity={0.35} strokeDasharray="3 3" pointerEvents="none" data-export="skip" />
}
