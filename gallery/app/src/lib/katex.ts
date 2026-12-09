/**
 * KaTeX, loaded on first use: the gallery's one maths renderer (components/Tex, components/FormulaGraph and
 * components/TangleFormula). It is bundled from npm (no CDN, so the gallery works offline and under its share
 * builds) and split into its own chunk with its stylesheet and fonts, so pages without maths do not load it.
 *
 * Colours inside a formula: \red{…} \orange{…} \green{…} \blue{…} \purple{…} wrap a part in a wiggly-math-* class
 * (styles.css picks the light or dark shade), the same macros as the vendored equation widgets.
 */
import type katexType from 'katex'

export type Katex = typeof katexType

let loading: Promise<Katex> | null = null

export function loadKatex(): Promise<Katex> {
  if (!loading) {
    loading = Promise.all([import('katex'), import('katex/dist/katex.min.css')]).then(([m]) => (m.default ?? m) as Katex)
    loading.catch(() => { loading = null })
  }
  return loading
}

export const MATH_COLORS = ['red', 'orange', 'green', 'blue', 'purple'] as const

/** a fresh object per render: KaTeX writes \gdef definitions into `macros` */
export function mathMacros(): Record<string, string> {
  const macros: Record<string, string> = {}
  for (const name of MATH_COLORS) macros[`\\${name}`] = `\\htmlClass{wiggly-math-${name}}{#1}`
  return macros
}

/** only the colour classes and data attributes the macros above produce */
export function katexTrust(context: { command: string; class?: string }): boolean {
  if (context.command === '\\htmlData') return true
  return context.command === '\\htmlClass' && (context.class ?? '').startsWith('wiggly-math-')
}

export const katexStrict = (code: string): 'ignore' | 'warn' => (code === 'htmlExtension' ? 'ignore' : 'warn')

/** TeX to an HTML string; a parse error renders in place (red source) rather than throwing */
export function renderTex(katex: Katex, tex: string, displayMode = false): string {
  return katex.renderToString(tex, { displayMode, throwOnError: false, output: 'htmlAndMathml', macros: mathMacros(), trust: katexTrust, strict: katexStrict })
}
