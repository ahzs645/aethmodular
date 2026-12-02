import type { ComponentType } from 'react'
import { AreaHeader } from '@/components/AreaHeader'
import type { SectionPage, SectionPageProps } from './types'

/** A flagged section's tab: the shared area heading with its sub-page picker (URL `aep`), and the open sub-page. */
export function SectionShell({ name, pages, props }: {
  name: string
  pages: (SectionPage & { Page: ComponentType<SectionPageProps> })[]
  props: SectionPageProps
}) {
  const current = pages.find((p) => p.key === props.page) ?? pages[0]
  const Page = current.Page
  return (
    <>
      <AreaHeader area={name} pages={pages} value={current.key} onPage={props.onPage} />
      <Page {...props} />
    </>
  )
}
