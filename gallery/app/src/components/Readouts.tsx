import type { ReactNode } from 'react'

/** a row of headline numbers under a chart */
export function Readouts({ items }: { items: { label: string; value: ReactNode; color?: string; sub?: string }[] }) {
  return <div className="readouts">
    {items.map((it) => <div key={it.label} className="stat-tile">
      <div className="stat-label">{it.label}</div>
      <div className="stat-value"><strong style={it.color ? { color: it.color } : undefined}>{it.value}</strong></div>
      {it.sub && <div className="stat-sub">{it.sub}</div>}
    </div>)}
  </div>
}
