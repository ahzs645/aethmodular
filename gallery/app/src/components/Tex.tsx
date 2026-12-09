import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { loadKatex, renderTex, type Katex } from '@/lib/katex'

/**
 * Maths typeset by KaTeX (lib/katex loads it on first use). Write the TeX with String.raw so backslashes stay:
 *
 *   <Eq n={1} label="tau equals x over one plus x over tau infinity">{String.raw`\tau = \frac{x}{1 + x/\tau_\infty}`}</Eq>
 *   … the ceiling <Tex>{String.raw`\tau_\infty`}</Tex> …
 *
 * `Tex` is inline maths in running text; every symbol in a definition list should go through it, so the symbols in
 * the prose and in the displayed equations look the same. `Eq` is a displayed equation with its number on the right.
 * Until KaTeX arrives the space is held by the source, hidden; if it cannot load, the source shows.
 */

let ready: Katex | null = null
let failed = false

export function useKatex(): { katex: Katex | null; failed: boolean } {
  const [, bump] = useState(0)
  useEffect(() => {
    if (ready || failed) return
    let live = true
    loadKatex().then((k) => { ready = k }, () => { failed = true }).finally(() => { if (live) bump((n) => n + 1) })
    return () => { live = false }
  }, [])
  return { katex: ready, failed }
}

export function Tex({ children, display = false }: { children: string; display?: boolean }) {
  const { katex, failed: broken } = useKatex()
  const html = useMemo(() => (katex ? renderTex(katex, children, display) : null), [katex, children, display])
  if (html) return <span className={display ? 'tex tex-display' : 'tex'} dangerouslySetInnerHTML={{ __html: html }} />
  return <span className={broken ? 'tex tex-source' : 'tex tex-pending'} aria-busy={!broken}>{children}</span>
}

/** a displayed equation, centred, with its number on the right; `label` is read by screen readers */
export function Eq({ n, label, when, children }: { n?: number | string; label?: string; when?: ReactNode; children: string }) {
  return <div className="math-display" role="math" aria-label={label}>
    <Tex display>{children}</Tex>
    {when != null && <span className="math-when">{when}</span>}
    {n != null && <span className="math-number">({n})</span>}
  </div>
}

/** a definitions list: each symbol on the left, what it means on the right */
export const Defs = ({ children }: { children: ReactNode }) => <dl className="math-defs">{children}</dl>
export const Def = ({ sym, children }: { sym: string; children: ReactNode }) => <><dt><Tex>{sym}</Tex></dt><dd>{children}</dd></>
