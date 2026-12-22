import { useEffect } from 'react'

const SITE = 'Air Gallery'

/** the browser tab's title, most specific part first: "HIPS on dark filters · 16 Nov 2026 · Air Gallery" */
export function pageTitle(parts: readonly (string | null | undefined)[]): string {
  const seen: string[] = []
  // a page named after its tab ("Census · Census") is said once
  for (const p of parts) if (p && !seen.some((s) => s.toLowerCase() === p.toLowerCase())) seen.push(p)
  return [...seen, SITE].join(' · ')
}

/** names the browser tab, history entry and bookmark after the open page */
export function PageTitle({ parts }: { parts: readonly (string | null | undefined)[] }) {
  const title = pageTitle(parts)
  useEffect(() => { document.title = title }, [title])
  return null
}
