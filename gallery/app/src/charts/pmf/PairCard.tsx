import type { ReactNode } from 'react'
import { Segmented, Select } from '@/components/Controls'
import { Readouts } from '@/components/Readouts'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt, pct } from '@/lib/format'
import type { Verdict } from '@/lib/pmfTransfer'
import { useSearchParam } from '@/lib/url'

export const allowances = ['1', '2', '3', '5'] as const
export const useAllowedGap = () => useSearchParam<typeof allowances[number]>('temporal.tolerance', '2', allowances)
export const usePair = () => {
  const [source, setSource] = useSearchParam<string>('networkpmf.source', 'ETAD')
  const [target, setTarget] = useSearchParam<string>('networkpmf.target', 'ZAPR')
  return { source, target, setSource, setTarget, setPair: (a: string, b: string) => { setSource(a); setTarget(b) } }
}
export const points = (v?: number | null) => v == null ? '—' : (v > 0 ? '+' : '') + fmt(100 * v, 2) + ' pp'

/** One direction under one blank weighting. */
export type PairScore = { from: string; to: string; mode: number; error: number; local: number | null; gap: number | null
  p90: number; zero: number; tests: number; extra?: string }

/** The chosen pair, both ways and under both blank weightings, with what it means in a sentence. */
export function PairCard({ sites, name, scores, verdict, onCompare, children }: {
  sites: string[]; name: (code: string) => string; scores: PairScore[]; verdict: Verdict | null
  onCompare?: () => void; children?: ReactNode
}) {
  const { run, modes } = useFixedPmf()
  const { source, target, setSource, setTarget, setPair } = usePair()
  const [gap, setGap] = useAllowedGap()
  const a = sites.includes(source) ? source : sites[0], b = sites.includes(target) ? target : sites[0]
  const label = (code: string) => name(code) === code ? code : code + ' · ' + name(code)
  return <section className="pmf-pair-card" aria-label="Chosen pair">
    <div className="frame-controls">
      <Select label="Trained at" options={sites} optionLabel={label} value={a} onChange={setSource} />
      <Select label="Tested at" options={sites} optionLabel={label} value={b} onChange={setTarget} />
      <button className="btn" onClick={() => setPair(b, a)}>Reverse pair</button>
      {onCompare && <button className="btn" onClick={onCompare}>Compare profiles</button>}
      {verdict && <Segmented label="Allowed gap" value={gap} options={allowances} optionLabel={v => v + ' pp'} onChange={setGap} />}
    </div>
    <p className="pmf-verdict" data-verdict={verdict?.label}>
      <strong>{verdict ? verdict.label + ' · ' + name(a) + ' ↔ ' + name(b) : name(a) + ' · own earlier profiles'}</strong>
      {verdict ? verdict.why : 'Choose two sites to compare their libraries.'}</p>
    {scores.length ? <Readouts items={scores.map(s => ({
      label: name(s.from) + ' → ' + name(s.to) + ' · ' + (s.mode ? run!.alternative : modes[0]),
      value: s.from === s.to ? pct(s.error, 2) : points(s.gap),
      sub: (s.from === s.to ? 'Median error' : 'Median error ' + pct(s.error, 2) + ' · local ' + (s.local == null ? '—' : pct(s.local, 2))) +
        ' · P90 ' + pct(s.p90, 2) + (s.extra ? ' · ' + s.extra : '') + ' · zero fits ' + s.zero + ' / ' + s.tests,
    }))} /> : <p className="chart-note">No scores for this pair.</p>}
    {children}
  </section>
}
