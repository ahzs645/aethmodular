/** Keep each panel's numbers with its plot, clear of the marks and above any shared key.
 * The export composer reads the wrapped lines at their actual positions. */
export function PlotSummary({ items, caption }: {
  items: readonly (readonly [label: string, value: string | number])[]
  caption?: string
}) {
  return <div className="plot-summary" data-export="text">
    {caption && <div>{caption}</div>}
    <dl>
      {items.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
  </div>
}
