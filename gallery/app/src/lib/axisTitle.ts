import { clipText, textWidth } from './fitLabel.ts'
import { wrapCategory } from '@ahzs645/graph-kit/react/CategoryAxis'

/** the axis title's drawn size and weight (graph-kit react/Axes) */
const SIZE = 12, WEIGHT = 600
/** a title may run this far past its axis (into the plot's side margins) before it is broken */
const OVERHANG = 24
/** graph-kit never wraps an axis title narrower than this */
const MIN_ROOM = 100

/**
 * How an axis title is drawn on an axis `length` px long: as given when it fits, else broken over two lines,
 * with whatever is left after two lines cut to an ellipsis. Measured as drawn (lib/fitLabel).
 */
export function fitAxisTitle(label: string | undefined, length: number): { text: string | undefined; wrap: boolean } {
  if (!label || textWidth(label, SIZE, WEIGHT) <= length + OVERHANG) return { text: label, wrap: false }
  const room = Math.max(MIN_ROOM, length - 8)
  const lines = wrapCategory(label, room, SIZE, WEIGHT)
  if (lines.length <= 2) return { text: label, wrap: true }
  return { text: `${lines[0]} ${clipText(lines.slice(1).join(' '), room, { size: SIZE, weight: WEIGHT })}`, wrap: true }
}
