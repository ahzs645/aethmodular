import type { FigureSpec } from '@/components/Figure'

/**
 * A meeting page, declared instead of coded: sections of text and figures,
 * drawn by pages/MeetingSpecPage. The data is one bundle written by a Python
 * exporter (gallery/data/meeting_bundle.py); figures name its tables and
 * columns. Text is Markdown, or "@key" for a paragraph the exporter wrote
 * from the numbers (so prose cannot drift from the charts).
 *
 * To add a meeting: write gallery/data/export_meeting_<date>.py (tables + text
 * through write_bundle), then a `<id>.meeting.ts` file here. It appears in the
 * Meeting tab's picker by itself (meetings/index.ts).
 */
export interface MeetingSpec {
  /** also the bundle's file name: data/meetings/<id>.json */
  id: string
  /** picker label, the date as "Oct 9, 2026" (meetings/index meetingLabel sets it from `date`) */
  label: string
  /** ISO date of the meeting; the picker lists newest first */
  date: string
  /** a few words after the date in the picker, for when two pages share a date */
  short?: string
  title: string
  /** command that rebuilds the bundle, shown if it cannot be loaded */
  command: string
  /**
   * a second bundle from the same workflow run on every filter (Samples → filter set: All filters), drawn instead of
   * the presented one when the reader explores with All filters; its text is written from its own numbers
   */
  allFilters?: { id: string; command: string; about: string }
  intro?: string
  sections: MeetingSection[]
}
export interface MeetingSection {
  id: string
  title: string
  text?: string
  /** A repeated table keeps its meeting snapshot and can point to the other presentation. */
  figures?: (FigureSpec & { sameTableAs?: string })[]
  /** figures side by side on wide screens */
  columns?: 1 | 2
  /** an overview the reader can do without: the section, figures and all, shows only with Explain on */
  explain?: boolean
}
