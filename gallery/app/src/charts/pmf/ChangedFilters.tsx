import { DataTable } from '@/components/DataTable'
import { Empty } from '@/components/ChartFrame'
import { leading, type AddisRow } from '@/lib/addisReplay'
import { patterns } from '@/lib/fixedPmf'
import { baseFilterId } from '@/lib/filterId'
import { fmt } from '@/lib/format'
import { useHighlightActions } from '@/lib/highlight'
import { pmfColor } from '@/lib/pmfPaper'
import { terms } from './PmfArea'

const Factor = ({ index }: { index: number }) => <span className="pmf-share-name">
  <i className="pmf-dot" style={{ background: pmfColor(patterns[index]) }} />{patterns[index]}</span>
const points = (v: number) => fmt(100 * v, 1) + ' pp'

/** Filters whose leading factor depends on which library is applied, with how close the call is under each. */
export function ChangedFilters({ all, rows }: { all: AddisRow[]; rows: AddisRow[] }) {
  const { pinnedId, setPinned } = useHighlightActions()
  const changed = rows.filter(r => r.changed)
  const count = (archived: boolean) => {
    const group = all.filter(r => !r.archived !== archived)
    return group.filter(r => r.changed).length + ' of ' + group.length
  }
  const total = all.filter(r => r.changed).length
  return <>
    <p className="chart-note"><strong>{total} of {all.length} filters change leading factor</strong> · {count(false)} additional · {count(true)} archive matches.
      {' '}A small margin means either library could have put either factor first.</p>
    {changed.length ? <DataTable rows={changed} rowKey={r => r.id} highlight={r => r.id === baseFilterId(pinnedId ?? '')} columns={[
      { key: 'id', label: 'Filter', value: r => <button className="btn quiet" onClick={() => setPinned(r.id)}>{r.id}</button> },
      { key: 'date', label: 'Date', value: r => r.date },
      { key: 'set', label: 'Set', value: r => r.archived ? 'Archive' : 'Additional' },
      { key: 'from', label: terms.recovered + ' leads with', value: r => <Factor index={leading(r.reference)!.index} /> },
      { key: 'to', label: terms.fixed + ' leads with', value: r => <Factor index={leading(r.projected)!.index} /> },
      { key: 'a', label: terms.recovered + ' margin', num: true, title: 'First minus second factor, as a share of modelled organic matter', value: r => points(leading(r.reference)!.margin) },
      { key: 'b', label: terms.fixed + ' margin', num: true, title: 'First minus second factor, as a share of modelled organic matter', value: r => points(leading(r.projected)!.margin) },
    ]} /> : <Empty>No filter in this group changes its leading factor.</Empty>}
  </>
}
