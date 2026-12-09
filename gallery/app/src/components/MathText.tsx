import type { ReactNode } from 'react'

/**
 * Typeset maths without LaTeX: a serif math face, italic variables, upright numbers and operators, stacked
 * fractions, superscripts and subscripts, and a displayed equation with its number on the right (styles.css .math).
 *
 *   <Eq n={1}><V>τ</V> <Op>=</Op> <Frac num={<V>L</V>} den={<>1 <Op>+</Op> <Frac num={<V>L</V>} den={<V>τ</V>} sub="∞" /></>} /></Eq>
 *
 * `M` is inline maths in running text; every symbol in a definition list should go through it, so the symbols in
 * the prose and in the displayed equations look the same.
 */

/** inline maths in running text */
export const M = ({ children }: { children: ReactNode }) => <span className="math">{children}</span>

/** an italic variable, optionally with a subscript (upright when it is a word, e.g. EC) and a superscript */
export function V({ children, sub, sup }: { children: ReactNode; sub?: ReactNode; sup?: ReactNode }) {
  return <span className="math-var">{children}{sub != null && <sub className="math-sub">{sub}</sub>}{sup != null && <sup className="math-sup">{sup}</sup>}</span>
}

/** an operator or relation, spaced as in a displayed equation (=, +, −, ×, ≈) */
export const Op = ({ children }: { children: ReactNode }) => <span className="math-op">{children}</span>

/** an upright function name (ln, exp) */
export const Fn = ({ children }: { children: ReactNode }) => <span className="math-fn">{children}</span>

/** a superscript, e.g. the exponent of e */
export const Sup = ({ children }: { children: ReactNode }) => <sup className="math-sup">{children}</sup>

/** a stacked fraction */
export function Frac({ num, den }: { num: ReactNode; den: ReactNode }) {
  return <span className="math-frac" role="math"><span className="math-num">{num}</span><span className="math-den">{den}</span></span>
}

/** brackets that grow with what they hold */
export function Paren({ children, kind = '[' }: { children: ReactNode; kind?: '(' | '[' }) {
  const [l, r] = kind === '[' ? ['[', ']'] : ['(', ')']
  return <span className="math-paren"><span className="math-delim" aria-hidden>{l}</span><span className="math-paren-in">{children}</span><span className="math-delim" aria-hidden>{r}</span></span>
}

/** a displayed equation, centred, with its number on the right; `label` is read by screen readers */
export function Eq({ n, label, children }: { n?: number | string; label?: string; children: ReactNode }) {
  return <div className="math-display" role="math" aria-label={label}>
    <span className="math math-body">{children}</span>
    {n != null && <span className="math-number">({n})</span>}
  </div>
}
