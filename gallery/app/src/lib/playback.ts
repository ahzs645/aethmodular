import { useEffect, useState } from 'react'

/** the step after `at`; the first when nothing is shown yet or the last has been reached; null when there are none */
export function nextStep(steps: readonly number[], at: number | null): number | null {
  const i = at === null ? -1 : steps.indexOf(at)
  return steps[i + 1] ?? steps[0] ?? null
}

/**
 * A path as far as step `at`: every later point sits on the last one reached, so the drawn path always has the same
 * number of points and its growing end can slide (CSS `d`). Null before the path's first step.
 */
export function walkTo<P extends { key: number }>(pts: readonly P[], at: number): { trail: P[]; head: P; here: boolean } | null {
  const reached = pts.filter((p) => p.key <= at), head = reached[reached.length - 1]
  return head ? { trail: pts.map((p) => (p.key <= at ? p : head)), head, here: head.key === at } : null
}

/**
 * Steps through a chart's months or years on a timer, only ever started by the reader. It stops on the last step,
 * waits while the tab is hidden, and never writes the URL: a playing chart must not fill the history.
 */
export function usePlayback(steps: readonly number[], ms = 900) {
  const [state, setState] = useState<{ at: number | null; playing: boolean }>({ at: null, playing: false })
  // a step the data no longer has (other sites, years instead of months) is no step
  const at = state.at !== null && steps.includes(state.at) ? state.at : null
  const playing = state.playing && at !== null
  const last = at !== null && at === steps[steps.length - 1]
  useEffect(() => {
    if (!playing) return
    if (last) { setState({ at, playing: false }); return }
    const timer = window.setInterval(() => { if (!document.hidden) setState({ at: nextStep(steps, at), playing: true }) }, ms)
    return () => window.clearInterval(timer)
  }, [playing, at, last, ms, steps.join()]) // eslint-disable-line react-hooks/exhaustive-deps
  return {
    at, playing, last,
    play: () => setState({ at: at === null || last ? nextStep(steps, null) : at, playing: true }),
    pause: () => setState({ at, playing: false }),
    go: (to: number | null) => setState({ at: to, playing: false }),
  }
}
