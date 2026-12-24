/**
 * The Research diagnostics tab's sub-pages, in menu order. Each is its own file under ./pages and takes
 * SectionPageProps; list it here.
 */
import { lazyView } from '@/components/LazyView'
import type { ComponentType } from 'react'
import type { SamplePreset } from '@/lib/samplePresets'
import type { SectionPage, SectionPageProps } from '../types'
const Index = lazyView(() => import('./pages/Index').then(m => m.Index))
// research-spectra: FTIR spectral and calibration diagnostics (gallery/data/export_research_spectral.py)
const Band1617 = lazyView(() => import('./pages/Band1617').then(m => m.Band1617))
const MacChoice = lazyView(() => import('./pages/MacChoice').then(m => m.MacChoice))
const ProvisionalSeries = lazyView(() => import('./pages/ProvisionalSeries').then(m => m.ProvisionalSeries))
const Applicability = lazyView(() => import('./pages/Applicability').then(m => m.Applicability))
const NetworkMap = lazyView(() => import('./pages/NetworkMap').then(m => m.NetworkMap))
const EthiopiaCalibrations = lazyView(() => import('./pages/EthiopiaCalibrations').then(m => m.EthiopiaCalibrations))
const Generalise = lazyView(() => import('./pages/Generalise').then(m => m.Generalise))

// research-hips-met: the HIPS offset and meteorology pages
const RhSweep = lazyView(() => import('./pages/RhSweep').then(m => m.RhSweep))
const OffsetDrivers = lazyView(() => import('./pages/OffsetDrivers').then(m => m.OffsetDrivers))
const TwoProblem = lazyView(() => import('./pages/TwoProblem').then(m => m.TwoProblem))
const OffsetShift = lazyView(() => import('./pages/OffsetShift').then(m => m.OffsetShift))
const MoistureMac = lazyView(() => import('./pages/MoistureMac').then(m => m.MoistureMac))
const HipsEnvelope = lazyView(() => import('./pages/HipsEnvelope').then(m => m.HipsEnvelope))
const ImproveEnvelope = lazyView(() => import('./pages/ImproveEnvelope').then(m => m.ImproveEnvelope))
const ImproveOrigin = lazyView(() => import('./pages/ImproveOrigin').then(m => m.ImproveOrigin))
const SpartanImprove = lazyView(() => import('./pages/SpartanImprove').then(m => m.SpartanImprove))
const SourceWeather = lazyView(() => import('./pages/SourceWeather').then(m => m.SourceWeather))
const BlankLines = lazyView(() => import('./pages/BlankLines').then(m => m.BlankLines))
const MassLead = lazyView(() => import('./pages/MassLead').then(m => m.MassLead))
const FilterOnly = lazyView(() => import('./pages/FilterOnly').then(m => m.FilterOnly))
const CharcoalScores = lazyView(() => import('./pages/CharcoalScores').then(m => m.CharcoalScores))
const LotSpectra = lazyView(() => import('./pages/LotSpectra').then(m => m.LotSpectra))
const BaselineLab = lazyView(() => import('./pages/BaselineLab').then(m => m.BaselineLab))
// research-python-pmf: the independent Python PMF package (gallery/data/export_python_pmf.py)
const PythonPmf = lazyView(() => import('./pages/PythonPmf').then(m => m.PythonPmf))

/**
 * What each page is presented on, as the notebooks ran it: a visit opens with these Samples (lib/samplePresets), and
 * the reader adds to them. `excl: '1'` where the page's printed numbers count the export's exclusions;
 * `cal: 'dry_feb'` where the notebook's seasons put February in Dry. An empty set is the four focus sites.
 */
const FOCUS: SamplePreset = { label: 'The four focus sites', samples: {} }
const ADDIS: SamplePreset = { label: 'Addis Ababa', samples: { ssites: 'ETAD' } }
const FIVE_CODES = 'ETAD,ETBI,CHTS,INDH,USPA'
const FIVE: SamplePreset = { label: 'The five calibration sites', samples: { ssites: FIVE_CODES } }
const COUNTED = { excl: '1' }
const NOTEBOOK = { excl: '1', cal: 'dry_feb' }

export const RESEARCH_PAGES: (SectionPage & { Page: ComponentType<SectionPageProps> })[] = [
  // research-spectra
  { key: 'band-1617', label: '1617 cm⁻¹ band', title: 'ftir_12, ftir_38: what the Addis ~1600 cm⁻¹ band is, by peak position, companion bands and PMF', samples: FIVE, Page: Band1617 },
  { key: 'index', label: 'Index', title: 'What each page here reproduces', Page: Index },
  { key: 'mac-choice', label: 'MAC 6 vs 10', title: 'ftir_16, ftir_19: MAC 6 and 10 applied across every calibration, and the IMPROVE implied-MAC bridge', samples: { label: 'Addis Ababa, the export\'s exclusions counted', samples: { ssites: 'ETAD', ...COUNTED } }, Page: MacChoice },
  { key: 'provisional-ec', label: 'Provisional Addis EC', title: 'ftir_29, ftir_30: the corrected calibration’s Addis EC series as a product, and where its validation stops', samples: { label: 'Addis Ababa, the explorer\'s filters and calendar', samples: { ssites: 'ETAD', ...NOTEBOOK } }, Page: ProvisionalSeries },
  { key: 'applicability', label: 'Applicability domain', title: 'ftir_36, ftir_39, ftir_50, char_12: in-domain at Addis, and why that is not validity', samples: { label: 'The five calibration sites, the export\'s exclusions counted', samples: { ssites: FIVE_CODES, ...COUNTED } }, Page: Applicability },
  { key: 'network-map', label: 'Network spectral map', title: 'ftir_52: Ward classes over the IMPROVE network, site similarity, a validated match threshold, seasonal analogs', samples: FIVE, Page: NetworkMap },
  { key: 'ethiopia-june', label: 'Ethiopia calibrations (Jun 2026)', title: 'ftir_ec_calibration_2026_06_25 02/03/07/08/09/10/12/15, spartan_ec 02/03/05/07/08, July07: ETAD EC by sample choice, components and lots; the lot-251 smoke tool; the Adama TOR set', samples: { label: 'Addis Ababa, the export\'s exclusions counted', samples: { ssites: 'ETAD', ...COUNTED } }, Page: EthiopiaCalibrations },
  { key: 'generalise', label: 'Does it generalise', title: 'ftir_53: five-site intercepts and slopes, Bishoftu replication, the deck lessons restated', samples: { label: 'The five calibration sites, the export\'s exclusions counted', samples: { ssites: FIVE_CODES, ...COUNTED } }, Page: Generalise },
  // research-hips-met
  { key: 'rh-sweep', label: 'RH threshold sweep', title: 'Method agreement split at every humidity threshold, by season', samples: ADDIS, Page: RhSweep },
  { key: 'offset-drivers', label: 'What tracks the offset', title: 'Residuals, nested models, the recursive split scan, Bland–Altman and influential filters', samples: ADDIS, Page: OffsetDrivers },
  { key: 'two-problem', label: 'Two-problem decomposition', title: 'The HIPS offset as a baseline plus a compressed sensitivity, by site', samples: FOCUS, Page: TwoProblem },
  { key: 'offset-shift', label: 'EC shift and the offset', title: 'Deming against the error ratio, the EC shift that zeros the intercept, and the implied missing EC by season', samples: ADDIS, Page: OffsetShift },
  { key: 'moisture-mac', label: 'Moisture and MAC', title: 'Effective MAC against precipitable water and humidity; does moisture move the slope or the intercept?', samples: ADDIS, Page: MoistureMac },
  { key: 'hips-envelope', label: 'HIPS operating envelope', title: 'Raw HIPS optics, mass per area, lot screen, blank domain and the Addis windows', samples: FOCUS, Page: HipsEnvelope },
  { key: 'improve-envelope', label: 'Addis vs IMPROVE loading', title: 'The IMPROVE network in loading space: Addis windows, matched subsets, the fAbs sweep, smoke and R/T proxies', samples: FOCUS, Page: ImproveEnvelope },
  { key: 'improve-origin', label: 'IMPROVE HIPS at EC = 0', title: 'Does IMPROVE HIPS read a nonzero Fabs at zero EC, and is its response curved? (ftir_26, ftir_37)', samples: ADDIS, Page: ImproveOrigin },
  { key: 'spartan-improve', label: 'SPARTAN vs IMPROVE', title: 'The shared parameters as one set: distributions, ratios, fits and Addis-like IMPROVE sites', samples: FOCUS, Page: SpartanImprove },
  { key: 'pmf-weather', label: 'PMF sources and weather', title: 'Factor × meteorology, rain washout, temperature range, and method agreement by dominant source (Addis)', samples: ADDIS, Page: SourceWeather },
  { key: 'blank-lines', label: 'Blank lines per deployed line', title: 'ftir_47, ftir_53 01: field-blank R1–T1 lines per deployed HIPS calibration line, and the Fabs each implies', samples: FOCUS, Page: BlankLines },
  { key: 'mass-lead', label: 'The mass lead', title: 'ftir_46: does PM2.5 mass explain the calibration residual at fixed prediction? Live, at every site', samples: { label: 'The five calibration sites, the explorer\'s filters and calendar', samples: { ssites: FIVE_CODES, ...NOTEBOOK } }, Page: MassLead },
  { key: 'filter-only', label: 'Filter-only transfer limits', title: 'filter_only_diagnostics, filter_proportionality, filter_relationship_stability: how far the filter relationships carry over time', samples: { label: 'The four focus sites, the release\'s filters', samples: COUNTED }, Page: FilterOnly },
  { key: 'charcoal', label: 'Charcoal similarity', title: 'char_05–char_09: how closely each Addis spectrum matches the charcoal reference classes, by season, lot and loading', samples: { label: 'Addis Ababa, the char notebooks\' filters and calendar', samples: { ssites: 'ETAD', ...NOTEBOOK } }, Page: CharcoalScores },
  { key: 'lot-spectra', label: 'PTFE lot comparison', title: 'char_12 §4 for any site or sites: spectra by filter lot, all filters and season-controlled, raw, 2nd derivative and AIRSpec', samples: { label: 'Addis Ababa, char_12\'s filters and calendar', samples: { ssites: 'ETAD', ...NOTEBOOK, from: '2022-12-07', to: '2026-01-04' } }, Page: LotSpectra },
  { key: 'baseline-lab', label: 'Baseline lab', title: 'Executed existing-data controls: filter diagnostics, signed native spectra, baseline controls, forward checks and Ethiopian matched cohorts', samples: FIVE, Page: BaselineLab },
  // research-python-pmf
  { key: 'python-pmf', label: 'Python PMF (Oct 2026)', title: 'An independent Python PMF of the Addis and Bishoftu spectra: five-factor profiles and contributions, rank screen, residual floor, held-out total OM, archived-KF and measurement checks, QC inventory', samples: { label: 'Addis Ababa and Bishoftu', samples: { ssites: 'ETAD,ETBI' } }, Page: PythonPmf },
]
