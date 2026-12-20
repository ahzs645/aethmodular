import type { ComponentType } from 'react'
import type { SectionPage, SectionPageProps } from './types'

/** A flagged section's tab: render the sub-page selected by the shared area navigation (URL `aep`). */
export function SectionShell({ pages, props }: {
  pages: (SectionPage & { Page: ComponentType<SectionPageProps> })[]
  props: SectionPageProps
}) {
  const current = pages.find((p) => p.key === props.page) ?? pages[0]
  const Page = current.Page
  return <Page {...props} />
}
