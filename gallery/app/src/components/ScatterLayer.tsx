import { useFilterEdits } from '@/lib/filterEdits'
import { FocusLayer, PinRing, useHighlightActions } from '@/lib/highlight'
import { createScatterLayer } from '@ahzs645/graph-kit/react/ScatterLayer'
export * from '@ahzs645/graph-kit/react/ScatterLayer'

export const ScatterLayer = createScatterLayer({ useFilterEdits, FocusLayer, PinRing, useHighlightActions })
