import { tableCell } from '@/components/SiteDot'
import type { ReactNode } from 'react'
import { chemNode } from '@/lib/format'
import { FONT } from '@/lib/theme'

export interface Column<T> { key: string; label: ReactNode; value: (row: T) => ReactNode; num?: boolean; title?: string }

/** a results table in the gallery's table style; scrolls sideways on a phone instead of the page */
export function DataTable<T>({ rows, columns, rowKey, highlight }: { rows: T[]; columns: Column<T>[]; rowKey: (r: T, i: number) => string; highlight?: (r: T) => boolean }) {
  return (
    <div style={{ overflowX: 'auto', maxWidth: '100%' }}>
      <table className="census-table" style={{ minWidth: Math.min(880, columns.length * 88) }}>
        <thead><tr>{columns.map((c) => <th key={c.key} title={c.title} style={{ textTransform: 'none', letterSpacing: 0, textAlign: c.num ? 'right' : 'left' }}>{chemNode(c.label) as ReactNode}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={rowKey(r, i)} style={highlight?.(r) ? { background: 'var(--accent-soft)' } : undefined}>
          {columns.map((c) => <td key={c.key} style={c.num ? { fontFamily: FONT.mono, textAlign: 'right', whiteSpace: 'nowrap' } : undefined}>{tableCell(c.label, c.value(r))}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
  )
}
