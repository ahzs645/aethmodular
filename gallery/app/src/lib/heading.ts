/**
 * A section title is written as one sentence, "3. Season: winter at Santiago …" or "2. Air or volume? Delhi's air …".
 * The page shows the part before the first colon or question mark as the heading (and in the contents list), and the
 * rest under it as the finding (components/SectionTitle).
 */
export function splitHeading(title: string): { topic: string; finding: string | null } {
  const m = /^(.*?(?:\?|:)) (.+)$/s.exec(title)
  if (!m) return { topic: title, finding: null }
  const rest = m[2]
  // a symbol or a quantity keeps its case ("tau 0.05", "τ∞", "k 4")
  const finding = /^(?:tau\b|[a-z]\s?\d|[^a-z])/.test(rest) ? rest : rest[0].toUpperCase() + rest.slice(1)
  return { topic: m[1].endsWith(':') ? m[1].slice(0, -1) : m[1], finding }
}
