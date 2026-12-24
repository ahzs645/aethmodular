/**
 * The pages that used to sit under one "Experimental" tab, now grouped by topic into three investigation areas
 * (each its own tab, drawn by pages/ExperimentalPage with that area's pages): the HIPS loading effect, the 22 Oct
 * calibration protocol review, and the VIBES baseline. Each page reads its own export under public/data/experimental/
 * (gallery/data/export_experimental.py for the flag study, gallery/data/export_experiments.py and the per-study
 * exporters for the rest). The aethalometer loading-k page moved to the Aethalometer area (sections/instruments).
 * Old links (#tab=experimental&xp=<key>) are rewritten to the page's new home before the app reads them.
 */
export const TOPIC_TABS = ['hips-loading', 'protocol', 'vibes'] as const
export type TopicTab = typeof TOPIC_TABS[number]
export const isTopicTab = (t: string | null | undefined): t is TopicTab => !!t && (TOPIC_TABS as readonly string[]).includes(t)

export interface Experiment { key: string; label: string; title: string
  /** the area (tab) the page belongs to */
  area: TopicTab }

export const EXPERIMENTS: Experiment[] = [
  { key: 'flag', area: 'protocol', label: '1–2. What the flag sees', title: 'Ablation ladder, coverage curves and missed failures for the "impacted" flag' },
  { key: 'analogs', area: 'protocol', label: '3. Loading-matched analogs', title: 'Calibration neighbours chosen by deposited mass as well as spectral shape' },
  { key: 'attribution', area: 'protocol', label: '4. Attribution grid', title: 'Preprocessing × window × pool × k on the same filters, with interactions' },
  { key: 'selector', area: 'protocol', label: '5. Error-predicting selector', title: 'Pick the model with the smallest predicted error, or abstain' },
  { key: 'forward', area: 'protocol', label: '6. Earlier → later years', title: 'Train on 2020–22, test on 2023, against new-site and random splits' },
  { key: 'lots', area: 'vibes', label: 'Lot-aware VIBES blanks', title: 'Filter lots in the VIBES blank background: held-out blanks by lot, added peaks, and the lot 241/241a fix (26 Oct)' },
  { key: 'season', area: 'protocol', label: 'Season or composition?', title: 'Addis FTIR EC by season against the TOR yardstick: how much the organic stand-in explains, and where in the spectrum the rest sits (3 Nov)' },
  { key: 'continuum', area: 'vibes', label: 'Continuum and the baseline', title: 'What the existing data show: baseline preservation, source-reference performance, seasonal structure and optical-response sensitivity' },
  { key: 'vibes-newton', area: 'vibes', label: 'VIBES solved to convergence', title: 'The v2 run next to 19 Oct: what the 155 premature optimizer stops change, and the independent checks at Addis' },
  { key: 'vibes-comparison', area: 'vibes', label: 'VIBES side by side', title: 'Start with ETAD-0053 and ETAD-0001 or search the SPARTAN scan library. Hold the noise scale fixed, then refit it to see why the corrections differ.' },
  { key: 'vibes-tool', area: 'vibes', label: 'VIBES on one spectrum', title: 'Run the converged VIBES baseline in your browser on any network scan or your own file, at a chosen rank and tau' },
  { key: 'spartan-curve', area: 'hips-loading', label: 'SPARTAN’s own HIPS curve', title: 'Loading or the air? Delhi’s run lengths, Addis against the aethalometer, the MAC at each ceiling, and the paired light/dark experiment (24 Nov)' },
  { key: 'hips-paper', area: 'hips-loading', label: 'HIPS paper', title: 'Explore Warren White’s mesh effect, a flame-soot calibration, the 0.45 flag and paired sampling with IMPROVE and SPARTAN' },
  { key: 'ceiling-evidence', area: 'hips-loading', label: 'Which ceiling, and one per site?', title: 'Every HIPS ceiling estimate by what it is calibrated against, the Addis MAC each implies, and per-site ceilings from the aethalometers and FTIR EC (30 Nov)' },
  { key: 'alpha-tau', area: 'hips-loading', label: 'Warren’s alpha and our ceiling', title: 'White’s screen contrast α beside our ceiling τ∞, and whether IMPROVE’s dark filters are fire smoke (30 Nov)' },
  { key: 'filter-checks', area: 'hips-loading', label: 'Delhi placebo and filters above 1:1', title: 'Why FTIR EC per PM₂.₅ rises with Delhi run length, and whether filters above the 1:1 line are more than scatter (30 Nov)' },
  { key: 'tor', area: 'protocol', label: 'Adama TOR study', title: 'The Adama TOR pilot against IMPROVE and SPARTAN: where it sits, where it would need to sit, and what counts as a pass' },
]
export const EXPERIMENT_KEYS = EXPERIMENTS.map((e) => e.key)
/** an area's pages, in menu order */
export const experimentsOf = (tab: TopicTab) => EXPERIMENTS.filter((e) => e.area === tab)
/** the page an area opens on */
export const defaultExperiment = (tab: TopicTab) => experimentsOf(tab)[0].key
export const areaOfExperiment = (key: string): TopicTab | undefined => EXPERIMENTS.find((e) => e.key === key)?.area

/** pages that left the topic areas for another tab: the old key, and the tab and `aep` page they open now */
const MOVED: Record<string, { tab: string; aep: string }> = { 'aeth-k': { tab: 'aethalometer', aep: 'loading-k' } }

/**
 * Rewrite an old Experimental link in the address bar (#tab=experimental&xp=<key>) to the page's new home, keeping
 * every other setting in the link. Run before the app reads the hash, and on every hash change.
 */
export function upgradeExperimentalLink() {
  const h = window.location.hash.replace(/^#/, '')
  if (!h) return
  const p = new URLSearchParams(h)
  const xp = p.get('xp') ?? ''
  // Bookmarks to retired protocol pages open the first remaining study.
  if ((p.get('tab') === 'protocol' || p.get('tab') === 'experimental') && (xp === 'plan' || xp === 'fixes')) {
    p.set('tab', 'protocol')
    p.delete('xp')
    const query = new URLSearchParams(window.location.search)
    for (const key of ['chart', 'focus']) {
      if (['xp-plan', 'xq-season', 'xq-etad'].includes(query.get(key) ?? '')) query.delete(key)
    }
    query.delete('xq-season.what')
    window.history.replaceState(null, '', window.location.pathname + (query.size ? '?' + query : '') + '#' + p)
    return
  }
  if (p.get('tab') !== 'experimental') return
  const moved = MOVED[xp]
  if (moved) { p.set('tab', moved.tab); p.set('aep', moved.aep); p.delete('xp') }
  else p.set('tab', areaOfExperiment(xp) ?? 'protocol')
  window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#${p.toString()}`)
}
