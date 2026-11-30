/**
 * The Experimental tab's pages, in menu order (the header's Experimental group, like Meetings).
 * Each page reads its own export under public/data/experimental/ (gallery/data/export_experimental.py
 * for the flag study, gallery/data/export_experiments.py for the rest).
 */
export interface Experiment { key: string; label: string; title: string
  /** left out of the header menu, the Investigations card and the page picker; opens only from a link (#tab=experimental&xp=<key>) */
  hidden?: boolean }

export const EXPERIMENTS: Experiment[] = [
  { key: 'plan', label: 'Test plan', title: 'The 22 Oct protocol review: every test, what it asks and where it stands', hidden: true },
  { key: 'flag', label: '1–2 · What the flag sees', title: 'Ablation ladder, coverage curves and missed failures for the "impacted" flag' },
  { key: 'analogs', label: '3 · Loading-matched analogs', title: 'Calibration neighbours chosen by deposited mass as well as spectral shape' },
  { key: 'attribution', label: '4 · Attribution grid', title: 'Preprocessing × window × pool × k on the same filters, with interactions' },
  { key: 'selector', label: '5 · Error-predicting selector', title: 'Pick the model with the smallest predicted error, or abstain' },
  { key: 'forward', label: '6 · Earlier → later years', title: 'Train on 2020–22, test on 2023, against new-site and random splits' },
  { key: 'fixes', label: 'Quick fixes', title: 'ETAD-0241/0248 identity and the February season calendar' },
  { key: 'lots', label: 'Lot-aware VIBES blanks', title: 'Filter lots in the VIBES blank background: held-out blanks by lot, added peaks, and the lot 241/241a fix (26 Oct)' },
  { key: 'season', label: 'Season or composition?', title: 'Addis FTIR EC by season against the TOR yardstick: how much the organic stand-in explains, and where in the spectrum the rest sits (3 Nov)' },
  { key: 'continuum', label: 'Continuum and the baseline', title: 'Existing-data closeout: baseline preservation, source-reference performance, seasonal structure and optical-response sensitivity' },
  { key: 'vibes-newton', label: 'VIBES solved to convergence', title: 'The v2 run next to 19 Oct: what the 155 premature optimizer stops change, and the independent checks at Addis' },
  { key: 'vibes-tool', label: 'VIBES on one spectrum', title: 'Run the converged VIBES baseline in your browser on any network scan or your own file, at a chosen rank and tau' },
  { key: 'spartan-curve', label: 'SPARTAN’s own HIPS curve', title: 'Loading or the air? Delhi’s run lengths, Addis against the aethalometer, the MAC at each ceiling, and the paired light/dark experiment (24 Nov)' },
  { key: 'aeth-k', label: 'Aethalometer loading k', title: 'Kyan’s manual loading compensation for the MA350: how it works, what each k does to BC, and the same idea as the HIPS correction' },
  { key: 'ceiling-evidence', label: 'Which ceiling, and one per site?', title: 'Every HIPS ceiling estimate by what it is calibrated against, the Addis MAC each implies, and per-site ceilings from the aethalometers and FTIR EC (30 Nov)' },
  { key: 'alpha-tau', label: 'Warren’s alpha and our ceiling', title: 'White’s screen contrast α beside our ceiling τ∞, and whether IMPROVE’s dark filters are fire smoke (30 Nov)' },
  { key: 'filter-checks', label: 'Delhi placebo and filters above 1:1', title: 'Why FTIR EC per PM2.5 rises with Delhi run length, and whether filters above the 1:1 line are more than scatter (30 Nov)' },
  { key: 'tor', label: 'Adama TOR study', title: 'The Adama TOR pilot against IMPROVE and SPARTAN: where it sits, where it would need to sit, and what counts as a pass' },
]
export const EXPERIMENT_KEYS = EXPERIMENTS.map((e) => e.key)
/** the pages the menu, the Investigations card and the page picker list */
export const LISTED_EXPERIMENTS = EXPERIMENTS.filter((e) => !e.hidden)
/** the page #tab=experimental opens on */
export const DEFAULT_EXPERIMENT = LISTED_EXPERIMENTS[0].key
