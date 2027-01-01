import { lazyView } from '@/components/LazyView'
import { RegressionProvider, RegressionControls, parseEstimators, estimatorParam, type Estimator } from '@/lib/regressionPrefs'
import { startTransition, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { FixedPmfContext, useFixedSession } from '@/lib/fixedPmfSession'
import { PmfAreaContext, PmfBar, views as pmfViews, type PmfView } from '@/charts/pmf/PmfArea'
import { useGalleryData } from '@/hooks/useGalleryData'
import { replacePublicFilter, supplementFilter } from '@/lib/filterMerge'
import { GallerySamplesProvider, MEETING_PRESETS } from '@/lib/gallerySamples'
import { useSpartanSource } from '@/lib/spartanSource'
import { SpartanDataProvider } from '@/components/SpartanDataSettings'
import { HighlightProvider, baseFilterId, type FilterRecord, useHighlightActions } from '@/lib/highlight'
import { NO_PMF, PMF_GROUP, PMF_SOURCE, isPmfField, pmfGroups, pmfKeyByDate, pmfLabel, pmfShareFields, withPmf, type PmfScheme } from '@/lib/pmfGroups'
import { PrefsProvider, usePrefs } from '@/lib/prefs'
import { PanelAxesProvider } from '@/lib/panelAxes'
import { listParam, listToParam, readParams, writeParams } from '@/lib/url'
import { linkSetsSamples, NO_PRESET_KEY, noPresetMark, sampleParams, sameSamples, samplesFor, samplesIn, withPreset, type SampleSet } from '@/lib/samplePresets'
import { useShared } from '@/lib/stable'
import { PAPER_CALENDAR } from '@/lib/pmfPaper'
import { NO_WEATHER, isDatedCalendar, seasonOfDate } from '@/lib/seasons'
import { DEFAULT_RAIN_RULE, RAIN_SEASONS, parseRainRule, rainRuleParam, type RainRule } from '@/lib/rainSeasons'
import { useRainCalendars } from '@/hooks/useRainCalendars'
import { AVAILABILITY_VIEWS, AVAILABILITY_VIEW_PARAM, DataAvailabilityPage } from '@/pages/DataAvailabilityPage'
import { ExperimentProvider } from '@/components/ExperimentGuide'
import { EXPERIMENTS } from '@/lib/experiments'
import { InvestigationsPage } from '@/pages/InvestigationsPage'
import { combineInvestigationHistories } from '@/lib/investigationHistory'
import { PageTitle } from '@/lib/pageTitle'
import { AreaHeader, HUB_TAB, type AreaPage, type InvestigationArea } from '@/components/AreaHeader'
import { SiteBubbleMap, SpartanCompositionMap } from '@/charts/map/lazy'
import { SPEC_MEETINGS, meetingLabel } from '@/meetings'
import { TOPIC_TABS, areaOfExperiment, defaultExperiment, experimentsOf, isTopicTab, type TopicTab } from '@/experiments'
import { DashboardPage } from '@/pages/DashboardPage'
import { dashParams, parseDash, type DashState, type Scope } from '@/lib/dashboard'
import type { DashFilters } from '@/components/dashboard/DashHeader'
import { SAMPLING_GROUPS, samplingInventory, type SamplingGroup } from '@/lib/availability'
import { COMPARISONS, FTIR_EC, matchedFilters, type Comparison } from '@/lib/siteCards'
import { AxisFieldsProvider, type AxisRole } from '@/components/AxisFieldPopover'
import { ViewsMenu } from '@/components/ViewsMenu'
import { EmbedExportBridge } from '@/components/EmbedExportBridge'
import { SectionsMenu } from '@/components/SectionsMenu'
import { HeaderMore } from '@/components/HeaderMore'
import { LINK_PROBLEM_EVENT, clearLinkProblem, currentView, isEmbed, isEmbedChart, linkProblem, reportLinkProblem, viewHref } from '@/lib/views'
import { useExport } from '@/lib/data'
import { customSeasonMeta, customSeasonsParam, parseCustomSeasons } from '@/components/SeasonEditor'
import { HIPS_EXPLAIN, HipsControl, MacControl, Row, SubsetBar, type HipsViewState, type SubsetActions, type SubsetCaps, type SubsetState } from '@/components/SubsetBar'
import { HIPS_MODEL_KEYS, parseHipsAlpha, parseHipsCut, parseHipsModel, parseHipsScope, scopeSites, siteExposure, siteReading, type HipsModelKey, type HipsScope } from '@/lib/hipsLinearise'
import { ExportSitesProvider } from '@/lib/exportSites'
import { SampleDrawer } from '@/components/SampleDrawer'
import { RecordDrawer } from '@/components/RecordDrawer'
import { linkRecord, lookupTarget, type LinkedRows } from '@/lib/linkRecord'
import type { PilotRecord } from '@/lib/pilotFilters'
import { PilotDrawer } from '@/components/PilotDrawer'
import type { DateRange } from '@/components/DateBrush'
import type { FilterRow, SeasonMeta, SiteMeta } from '@/lib/types'
import { AXES_MODES, DEFAULT_AXES, PAX_PARAM, paxFromParam, type AxesMode, type AxesOpts } from '@/lib/axes'
import { calendarNote, calendarVariants, hasLocalCalendar, localSeasonsFor, qualifySeason, seasonSources } from '@/siteSeasons'
import { dynamicPlaceholder, parseSiteRules, siteRulesParam, type SiteRules } from '@/lib/dynamicSeasons'
import { useDynamicCalendars } from '@/hooks/useDynamicCalendars'
import { MAX_IMPROVE_SITES, MONTH_QUARTERS, NETWORK_DEFAULTS, hasImprove, hasSpartan, isNetwork, mergeGroups, networkColor, useNetworkData, type Network } from '@/lib/networks'
import { siteAka, siteCountry, type SiteItem } from '@/components/SitePicker'
import { hasHips, keepUnderSsr, parseSsrHide, ssrCounts, type SsrHide } from '@/lib/ssrFilters'
import { ExplainOnly, Segmented } from '@/components/ChartFrame'
import { markNonPm25, nonPm25Reason } from '@/lib/nonPm25'
import { FILTER_SETS, FILTER_SET_LABEL, OUTSIDE_PUBLISHED, filterSetParam, outsidePublished, parseFilterSet, type FilterSet } from '@/lib/filterSet'
import { FilterEditsProvider, HandEditsBadge, type FilterGroup } from '@/lib/filterEdits'
import { exclModeParam, exclusionReason, exportIn, parseExclMode, type ExclMode } from '@/lib/exclusionMode'
import type { AttritionCut } from '@/lib/attrition'
import { MarkedRowsProvider } from '@/lib/markedRows'
import { GroupDrawer } from '@/components/GroupDrawer'
import { HIDDEN_DUPLICATES } from '@/fieldLineage'
import { PageSidebarProvider, SampleControls, SamplesTabSlot, usePageSidebarNote, usePageTab } from '@/lib/pageSidebar'
import { HIPS_BC, HIPS_LOADING_GROUP, HIPS_LOADING_UNITS, HIPS_TAU, RATIO_GROUP, RATIO_PRESETS, VOLUME, hipsCounts, hipsScopeIds, withHipsLoading, parseRatios, ratioKey, ratiosParam, viewRows, viewUnits, type Basis, type RatioDef } from '@/lib/viewFields'
import { RatiosProvider } from '@/components/RatioDialog'
import { GroupingsProvider } from '@/components/GroupingDialog'
import { groupingsParam, mergeGroupings, parseGroupings, readSavedGroupings, writeSavedGroupings, type GroupingDef } from '@/lib/groupings'
import { GlossaryButton } from '@/components/Glossary'
import { PresentationProvider, PresentationSwitch, type Presentation } from '@/lib/presentation'
import { LAMBDA_10, MacProvider, demingLambda } from '@/lib/mac'
import { PlotUseProvider, usePlotUsed } from '@/lib/plotUse'
import { useSearchParam } from '@/lib/url'
import { CommandPaletteButton } from '@/components/CommandPalette'
import { UndoToast } from '@/components/UndoToast'
import { HeaderNavProvider, useHeaderNav, SHOW_CHART_EVENT, type ChartTarget } from '@/lib/headerNav'
import { NavMenu, type NavGroup, type NavItem } from '@/components/NavMenu'
import { DashboardIcon, SidebarIcon, SingleChartIcon, XIcon } from '@/components/Icons'
import { DisplayControls } from '@/components/DisplayControls'
import { SingleFit, SingleViewProvider, SingleViewToggle, useSingleViewPref } from '@/lib/singleView'
import { WEATHER_GROUP, useWeather } from '@/lib/weather'
import { AERONET_GROUP, useAeronet } from '@/lib/aeronet'
// flagged sections (src/sections/sections.json): a public build resolves a private one to sections/omitted.ts
import SECTIONS_MANIFEST from '@/sections/sections.json'
import instruments from '@/sections/instruments'
import research from '@/sections/research'
import ml from '@/sections/ml'
import { defaultPage } from '@/sections/types'
import { useHeaderHeight } from '@/hooks/useSidePanel'
import { SideDock } from '@/components/SideDock'
import { EQUIVALENTS } from '@/lib/fieldEquivalents'
import { ChartBuilderPage } from '@/pages/ChartBuilderPage'
import { useChartBuilderEnabled } from '@/lib/chartBuilderPrefs'

const CensusPage = lazyView(() => import('@/pages/CensusPage').then(m => m.CensusPage))
const CalibrationPage = lazyView(() => import('@/pages/CalibrationPage').then(m => m.CalibrationPage))
const BaselineComparisonPage = lazyView(() => import('@/pages/BaselineComparisonPage').then(m => m.BaselineComparisonPage))
const SimilarityPage = lazyView(() => import('@/pages/SimilarityPage').then(m => m.SimilarityPage))
const MeetingFollowupPage = lazyView<NonNullable<Parameters<typeof import('@/pages/MeetingFollowupPage')['MeetingFollowupPage']>[0]>>(() => import('@/pages/MeetingFollowupPage').then(m => m.MeetingFollowupPage))
const SectionPage = lazyView(() => import('@/pages/SectionPage').then(m => m.SectionPage))
const SatoshiFollowupPage = lazyView(() => import('@/pages/SatoshiFollowupPage').then(m => m.SatoshiFollowupPage))
const HipsLinearisePage = lazyView(() => import('@/pages/HipsLinearisePage').then(m => m.HipsLinearisePage))
const HipsPartsPage = lazyView(() => import('@/pages/HipsPartsPage').then(m => m.HipsPartsPage))
const HipsStoryPage = lazyView(() => import('@/pages/HipsStoryPage').then(m => m.HipsStoryPage))
const HipsChecksPage = lazyView(() => import('@/pages/HipsBendChecks').then(m => m.HipsChecksPage))
const HipsWarrenPage = lazyView(() => import('@/pages/HipsWarrenPage').then(m => m.HipsWarrenPage))
const MeetingSpecPage = lazyView(() => import('@/pages/MeetingSpecPage').then(m => m.MeetingSpecPage))
const BlanksPage = lazyView(() => import('@/pages/BlanksPage').then(m => m.BlanksPage))
const ExperimentalPage = lazyView(() => import('@/pages/ExperimentalPage').then(m => m.ExperimentalPage))
const WeatherPage = lazyView(() => import('@/pages/WeatherPage').then(m => m.WeatherPage))
const AeronetPage = lazyView(() => import('@/pages/AeronetPage').then(m => m.AeronetPage))

const Scatterplot = lazyView(() => import('@/charts/correlation/Scatterplot').then(m => m.Scatterplot))
const Correlogram = lazyView(() => import('@/charts/correlation/Correlogram').then(m => m.Correlogram))
const AvailabilityHeatmap = lazyView(() => import('@/charts/correlation/AvailabilityHeatmap').then(m => m.AvailabilityHeatmap))
const FilterAttrition = lazyView(() => import('@/charts/correlation/FilterAttrition').then(m => m.FilterAttrition))
const DensityHexbin = lazyView(() => import('@/charts/correlation/DensityHexbin').then(m => m.DensityHexbin))
const ConnectedScatter = lazyView(() => import('@/charts/correlation/ConnectedScatter').then(m => m.ConnectedScatter))
const SpeciesGraph = lazyView(() => import('@/charts/correlation/SpeciesGraph').then(m => m.SpeciesGraph))
const DistributionPanel = lazyView(() => import('@/charts/distribution/DistributionPanel').then(m => m.DistributionPanel))
const Histogram = lazyView(() => import('@/charts/distribution/Histogram').then(m => m.Histogram))
const Ridgeline = lazyView(() => import('@/charts/distribution/Ridgeline').then(m => m.Ridgeline))
const Timeseries = lazyView(() => import('@/charts/evolution/Timeseries').then(m => m.Timeseries))
const MonthlyBand = lazyView(() => import('@/charts/evolution/MonthlyBand').then(m => m.MonthlyBand))
const SeasonalClock = lazyView(() => import('@/charts/evolution/SeasonalClock').then(m => m.SeasonalClock))
const MonthlyHeatmap = lazyView(() => import('@/charts/evolution/MonthlyHeatmap').then(m => m.MonthlyHeatmap))
const SiteRank = lazyView(() => import('@/charts/ranking/SiteRank').then(m => m.SiteRank))
const Barplot = lazyView(() => import('@/charts/ranking/Barplot').then(m => m.Barplot))
const CorrelationRanking = lazyView(() => import('@/charts/ranking/CorrelationRanking').then(m => m.CorrelationRanking))
const SiteRadar = lazyView(() => import('@/charts/ranking/SiteRadar').then(m => m.SiteRadar))
const ParallelCoordinates = lazyView(() => import('@/charts/ranking/ParallelCoordinates').then(m => m.ParallelCoordinates))
const CompositionTreemap = lazyView(() => import('@/charts/partOfWhole/CompositionTreemap').then(m => m.CompositionTreemap))
const FunctionalGroups = lazyView(() => import('@/charts/partOfWhole/FunctionalGroups').then(m => m.FunctionalGroups))
const MethodSankey = lazyView(() => import('@/charts/flow/MethodSankey').then(m => m.MethodSankey))
const FixedProfiles = lazyView(() => import('@/charts/pmf/FixedProfiles').then(m => m.FixedProfiles))
const PmfQuestions = lazyView(() => import('@/charts/pmf/PmfQuestions').then(m => m.PmfQuestions))
const AddisReplay = lazyView(() => import('@/charts/pmf/AddisReplay').then(m => m.AddisReplay))
const WoodSmoke = lazyView(() => import('@/charts/pmf/WoodSmoke').then(m => m.WoodSmoke))
const AddisMonths = lazyView(() => import('@/charts/pmf/AddisMonths').then(m => m.AddisMonths))
const SmokeShapes = lazyView(() => import('@/charts/pmf/SmokeShapes').then(m => m.SmokeShapes))
const Ingredients = lazyView(() => import('@/charts/pmf/Ingredients').then(m => m.Ingredients))
const BandSkill = lazyView(() => import('@/charts/pmf/BandSkill').then(m => m.BandSkill))
const Gypsum = lazyView(() => import('@/charts/pmf/Gypsum').then(m => m.Gypsum))
const FilterWall = lazyView(() => import('@/charts/pmf/EveryFilter').then(m => m.FilterWall))
const SootDays = lazyView(() => import('@/charts/pmf/EveryFilter').then(m => m.SootDays))
const FilterMap = lazyView(() => import('@/charts/pmf/FilterMap').then(m => m.FilterMap))
const FactorTies = lazyView(() => import('@/charts/pmf/FilterMap').then(m => m.FactorTies))
const SmokeNight = lazyView(() => import('@/charts/pmf/SmokeAddis').then(m => m.SmokeNight))
const SmokeRose = lazyView(() => import('@/charts/pmf/SmokeAddis').then(m => m.SmokeRose))
const SmokeMixer = lazyView(() => import('@/charts/pmf/SmokeMixer').then(m => m.SmokeMixer))
const NetworkPmf = lazyView(() => import('@/charts/pmf/NetworkPmf').then(m => m.NetworkPmf))
const SitePmf = lazyView(() => import('@/charts/pmf/SitePmf').then(m => m.SitePmf))
const FixedTransfer = lazyView(() => import('@/charts/pmf/FixedTransfer').then(m => m.FixedTransfer))
const FixedCoverage = lazyView(() => import('@/charts/pmf/FixedCoverage').then(m => m.FixedCoverage))
const SourceStack = lazyView(() => import('@/charts/pmf/SourceStack').then(m => m.SourceStack))
const SplitFit = lazyView(() => import('@/charts/correlation/SplitFit').then(m => m.SplitFit))
const NetworkRankPlacement = lazyView(() => import('@/charts/ranking/NetworkRankPlacement').then(m => m.NetworkRankPlacement))
const PmfDiagnostics = lazyView(() => import('@/charts/pmf/PmfDiagnostics').then(m => m.PmfDiagnostics))

/** Tabs mirror the react-graph-gallery categories and include the investigation areas. */
const TABS = [
  { key: 'census', label: 'Census', title: 'What the notebooks already draw, mapped onto the gallery’s chart types' },
  { key: 'dashboard', label: 'Dashboard', title: 'Your own page of gallery charts: add, arrange and size tiles' },
  { key: 'builder', label: 'Chart builder', title: 'Free-form measures and facets with Graphic Walker' },
  { key: 'custom', label: 'Custom sections', title: 'Your own pages of charts picked from anywhere in the gallery, each with its settings, shared as one link' },
  { key: 'correlation', label: 'Correlation' },
  { key: 'distribution', label: 'Distribution' },
  { key: 'evolution', label: 'Evolution' },
  { key: 'ranking', label: 'Ranking' },
  { key: 'partOfWhole', label: 'Composition', title: 'What the PM₂.₅ is made of, and the FTIR organic functional groups, per site and season' },
  { key: 'map', label: 'Map' },
  { key: 'investigations', label: 'Investigations', title: 'Research questions, concept map, experiment timeline and evidence graphs' },
  { key: 'availability', label: 'Data availability', title: 'Notebook coverage analyses, product inventory, sample-day overlap and filter history' },
  { key: 'weather', label: 'Weather', title: 'Weather over each filter’s sampling window: ERA5 at every SPARTAN site, the airport station at Addis' },
  { key: 'aethalometer', label: 'Aethalometer', title: 'MA350 aethalometers at the focus sites (Instruments section)' },
  { key: 'research', label: 'Research diagnostics', title: 'Notebook analyses brought into the gallery (Research section; private in public builds)' },
  { key: 'ml', label: 'Machine learning', title: 'The notebooks’ model-fitting results, as they ran: static (Machine learning section; private in public builds)' },
  { key: 'aeronet', label: 'AERONET', title: 'The sun photometer column over each filter’s sampling window: AOD, absorption AOD and SSA at every SPARTAN site with a station' },
  { key: 'flow', label: 'Flow' },
  { key: 'pmf', label: 'PMF sources' },
  { key: 'calibration', label: 'Calibration' },
  { key: 'baseline', label: 'Spline vs VIBES', title: 'The two baseline corrections compared on the same filters: the spline baseline (AIRSpec) and VIBES' },
  { key: 'similarity', label: 'Spectral similarity' },
  { key: 'meeting', label: 'Meeting', title: 'Meeting follow-ups and Satoshi’s 2 Oct questions' },
  { key: 'blanks', label: 'Blanks', title: 'PTFE field blanks behind the VIBES background' },
  // the topic areas that replaced the one Experimental tab (experiments/index.ts; old links are rewritten in main.tsx)
  { key: 'hips-loading', label: 'HIPS loading effect', title: 'Why HIPS reads low on dark filters: SPARTAN’s own curve, which ceiling, Warren’s α, and the Delhi checks' },
  { key: 'protocol', label: 'Protocol review', title: 'The 22 Oct protocol review: what the FTIR EC flag sees, analogs, attribution, the selector, forward tests, season and the Adama TOR pilot' },
  { key: 'vibes', label: 'VIBES method', title: 'How the VIBES baseline works: solved to convergence, run on one spectrum, lot-aware blanks, and what the continuum keeps' },
] as const

type TabKey = (typeof TABS)[number]['key']
/** A share build (VITE_SHARE_TABS=meeting,map; gallery/share/build_share.py) offers only these tabs, the first as landing tab. */
const SHARE_TABS: string[] = (import.meta.env.VITE_SHARE_TABS ?? '').split(',').map((t: string) => t.trim()).filter(Boolean)
/** the flagged sections compiled into this build, their tabs, and every tab a section owns (compiled or not) */
const SECTIONS = [instruments, research, ml].filter((s) => s.tabs.length)
const INVESTIGATION_HISTORY = combineInvestigationHistories(SECTIONS.flatMap(s => s.history ? [s.history] : []))
const SECTION_TABS = new Map(SECTIONS.flatMap((s) => s.tabs.map((t) => [t.key, t] as const)))
const SECTION_OWNED = new Set<string>(Object.values(SECTIONS_MANIFEST.sections).flatMap((s) => s.tabs))
const shared = (key: string) => (!SECTION_OWNED.has(key) || SECTION_TABS.has(key)) && (SHARE_TABS.length === 0 || SHARE_TABS.includes(key))
/** Tabs left out of the menu, the cards and the search in every build; a link (#tab=census) still opens them. */
const HIDDEN_TABS: readonly string[] = ['census']
/** Hidden tabs, and in a public build those of sections marked "unlisted", open from links and appear in the menu while open. */
const UNLISTED_TABS = new Set<string>([...HIDDEN_TABS, ...(import.meta.env.VITE_PUBLIC_BUILD === '1'
  ? Object.values(SECTIONS_MANIFEST.sections as Record<string, { public: boolean | 'unlisted'; tabs: string[] }>).filter((s) => s.public === 'unlisted').flatMap((s) => s.tabs) : [])])
const isTab = (v: string | null): v is TabKey => !!v && shared(v) && TABS.some((t) => t.key === v)
/** whether a link can open a tab in this build (`satoshi` is an old name for a meeting page) */
const isOpenable = (t: string) => isTab(t) || t === 'satoshi'
const studies = [...EXPERIMENTS, ...SECTIONS.flatMap(s => s.experiments ?? [])]
  .map(s => ({ ...s, steps: s.steps.filter(step => isOpenable(step.tab)) }))
  .filter(s => s.steps.length)
/** say so when a link names a page this build leaves out (a private section, an old tab); without it the wrong page opens in silence */
const reportMissingTab = (p: URLSearchParams, then: string) => {
  const t = p.get('tab')
  if (t && !isOpenable(t)) reportLinkProblem(`This link is to a page that is not in this version of the gallery, so ${then}.`)
}
const LANDING_TAB = (SHARE_TABS.find((t) => TABS.some((x) => x.key === t)) ?? 'correlation') as TabKey

// the hand-built meeting pages and every declared one (src/meetings/*.meeting.ts), newest first, each named by its date
const MEETINGS: AreaPage[] = [
  { key: 'followup', date: '2026-09-17', short: 'Analog bias and follow-up', title: 'The 17 Sep meeting’s follow-ups: the analog bias check and the figures behind it' },
  { key: 'satoshi', date: '2026-10-02', short: 'Satoshi’s questions', title: 'Satoshi’s 2 Oct questions: analog overlap, the swap test, VIP, the fit ladder and the envelope' },
  { key: 'hips-linearise', date: '2026-11-10', short: 'Linearising HIPS', title: 'Linearising HIPS at Addis: the IMPROVE bend, the inversion, the correction on every filter and the intercept it removes, at any ceiling' },
  { key: 'hips-parts', date: '2026-11-16', short: 'HIPS on dark filters', title: 'HIPS on dark filters, part by part: where IMPROVE shows it, what linearising does to a filter, Addis, and how it is made for every SPARTAN site' },
  { key: 'hips-checks', date: '2026-11-24', short: 'HIPS bend checks', title: 'HIPS bend checks from the 19 Nov meeting: every IMPROVE filter and the curve fitted to single filters, the curve in Fabs against EC, and Addis and Delhi below an optical-depth cut with the MAC for slope 1' },
  { key: 'hips-warren', date: '2026-11-24', short: 'Warren’s deposit model', title: 'Warren White’s deposit model and ours: whether ours is an extreme version of his, what each does to Addis and the network, and how much SPARTAN’s unknown support screen matters' },
  { key: 'hips-story', date: '2026-11-19', short: 'HIPS across SPARTAN', title: 'Linearising HIPS across SPARTAN: the effect, the fix, where it is expected and seen, and the same filters before and after when it is applied per filter or per site' },
  ...SPEC_MEETINGS.map((m) => ({ key: m.id, date: m.date, short: m.short, title: m.title })),
].sort((a, b) => b.date.localeCompare(a.date)).map(({ date, short, ...m }) => ({
  ...m, group: meetingLabel(date), topic: short ?? m.title, label: meetingLabel(date, short ?? m.title),
}))
type MeetingKey = string
/** the header's page menu (components/NavMenu): tabs in groups, the meeting pages under Meetings */
const tabItem = (key: string): NavItem[] => TABS.filter((t) => t.key === key && shared(t.key))
  .map((t) => ({ key: t.key, label: t.label, title: 'title' in t ? t.title : undefined, tab: t.key }))
/**
 * The Investigations tab's areas, in card and menu order: tabs with pages of their own (each drawn under
 * components/AreaHeader). Every compiled section's tab is one, so a new section joins without a change here.
 */
const AREA_TABS = [...new Set(['meeting', ...TOPIC_TABS, 'research', 'ml', 'aethalometer', ...SECTION_TABS.keys(), 'availability', 'census'])].filter(shared)
const areaPages = (t: string): readonly AreaPage[] =>
  t === 'meeting' ? MEETINGS : isTopicTab(t) ? experimentsOf(t) : t === 'availability' ? AVAILABILITY_VIEWS : t === 'census' ? CENSUS_PAGES
    : SECTION_TABS.get(t)?.pages ?? []
/** the Census is one page */
const CENSUS_PAGES: AreaPage[] = [{ key: 'census', label: 'Notebook chart census', title: 'Every figure-producing notebook cell, classified by chart type, against what the gallery already draws' }]
const tabTitle = (t: string) => { const x = TABS.find((y) => y.key === t); return x && 'title' in x ? x.title : '' }
const AREA_NAMES: Record<string, { label: string; about: string }> = {
  census: { label: 'Census', about: 'The notebook estate’s figures classified by chart type and mapped onto the react-graph-gallery taxonomy: what the gallery already has, and what it adds' },
  meeting: { label: 'Meetings', about: 'Figures, questions and follow-ups by date and topic.' },
}
const AREAS: InvestigationArea[] = AREA_TABS.flatMap((t) => areaPages(t).length ? [{
  tab: t, label: AREA_NAMES[t]?.label ?? SECTION_TABS.get(t)?.label ?? TABS.find((x) => x.key === t)?.label ?? t,
  about: AREA_NAMES[t]?.about ?? SECTION_TABS.get(t)?.title ?? tabTitle(t), pages: areaPages(t),
}] : [])
const NAV_GROUPS: NavGroup[] = [
  { label: 'Charts', items: ['correlation', 'distribution', 'evolution', 'ranking', 'partOfWhole', 'pmf', 'flow', 'builder', 'custom'].flatMap(tabItem) },
  { label: 'Sites', items: ['map', 'weather', 'aeronet'].flatMap(tabItem) },
  { label: 'Calibration', items: ['calibration', 'baseline', 'similarity', 'blanks'].flatMap(tabItem) },
].filter((g) => g.items.length)
/** The listed areas plus a curated public study entry. Instruments stays unlisted;
 * the study remains discoverable without listing the rest of that section. */
const HUB_AREAS: InvestigationArea[] = AREAS.flatMap(a => {
  if (!UNLISTED_TABS.has(a.tab)) return [a]
  if (a.tab !== 'aethalometer') return []
  const pages = a.pages.filter(p => p.key === 'addis-study')
  return pages.length ? [{ ...a, label: 'Addis study', pages,
    about: 'Published study context and the saved Jacros BC record: coverage, season calendars, hourly patterns and festival traces.' }] : []
})
const HUB_ITEM: NavItem[] = tabItem(HUB_TAB).map((i) => ({ ...i, label: 'All investigations', home: true }))
// The area picker stays the same on every page. Only a direct visit adds an unlisted area.
const investigationsGroup = (tab: string): NavGroup => {
  const areas = HUB_AREAS.some(a => a.tab === tab) ? HUB_AREAS
    : [...HUB_AREAS, ...AREAS.filter(a => a.tab === tab)]
  return { label: 'Investigations', areas: true, items: [...HUB_ITEM, ...areas.map(a => ({
    key: a.tab, tab: a.tab, label: a.label, title: a.about, page: a.pages[0].key,
  }))] }
}
/** the menu for the open tab: unlisted tabs (UNLISTED_TABS) only while one of them is open */
const navGroups = (tab: string, builderEnabled: boolean) => [...NAV_GROUPS, investigationsGroup(tab)]
  .map((g) => ({ ...g, items: g.items.filter((i) => i.tab === tab || !UNLISTED_TABS.has(i.tab) && (i.tab !== 'builder' || builderEnabled)) }))
  .filter((g) => g.items.length)
const AVAILABILITY_KEYS = AVAILABILITY_VIEWS.map((v) => v.key)

/** a row of a site without PMF, which the PMF filter passes through */
const OTHER_SITE = '__other_site'

/** what the ⌘K search offers: the tabs this build shows (lib/headerNav) */
const NAV_TABS = TABS.filter((t) => shared(t.key) && !UNLISTED_TABS.has(t.key)).map((t) => ({ key: t.key as string, label: t.label as string, title: 'title' in t ? t.title as string : undefined,
  pages: AREAS.find(a => a.tab === t.key)?.pages,
  // the Dashboard opens from its own header button (DashboardButton), and the search lists it with the charts
  group: t.key === 'dashboard' ? 'Charts' : NAV_GROUPS.find((g) => g.items.some((i) => i.tab === t.key))?.label ?? 'Investigations' }))
// Keep existing #tab=satoshi links working under the shared Meeting tab.
const tabFromParams = (p: URLSearchParams): TabKey =>
  p.get('tab') === 'satoshi' && shared('meeting') ? 'meeting' : isTab(p.get('tab')) ? p.get('tab') as TabKey : LANDING_TAB
/** the open page of a flagged section, with the Samples it is presented on (lib/samplePresets); null elsewhere */
const presetPage = (tab: string, page: string, meeting = '') => {
  // a meeting page with its own Samples (lib/gallerySamples MEETING_PRESETS: the HIPS pages)
  if (tab === 'meeting') { const preset = MEETING_PRESETS[meeting]; return preset ? { scope: `meeting/${meeting}`, preset } : null }
  const t = SECTION_TABS.get(tab)
  const key = t?.pages.some((p) => p.key === page) ? page : t ? defaultPage(t.pages) : ''
  const preset = t?.pages.find((p) => p.key === key)?.samples
  return preset ? { scope: `${tab}/${key}`, preset } : null
}
/** the open page of a topic area: the link's `xp` when it is one of the area's pages, else the area's first */
const experimentFromParams = (p: URLSearchParams): string => {
  const t = p.get('tab')
  if (!isTopicTab(t)) return ''
  const xp = p.get('xp') ?? ''
  return areaOfExperiment(xp) === t ? xp : defaultExperiment(t)
}
/** the page to show on a topic tab: the state's when it belongs to that area, else the area's first page */
const experimentFor = (tab: string, experiment: string) => (isTopicTab(tab) ? (areaOfExperiment(experiment) === tab ? experiment : defaultExperiment(tab)) : experiment)
const meetingFromParams = (p: URLSearchParams): MeetingKey =>
  p.get('tab') === 'satoshi' ? 'satoshi' : MEETINGS.find((m) => m.key === p.get('meeting'))?.key ?? 'followup'

/**
 * What each tab's underlying data can actually support. The PMF solution is
 * ETAD-only and carries no exclusion flags, so offering four site chips and a
 * 942-filter count there would just be wrong.
 */
/** the starting point for custom bins: northern-hemisphere quarters, renamed and repainted freely */
const DEFAULT_CUSTOM = [{ name: 'Winter', months: [12, 1, 2] }, { name: 'Spring', months: [3, 4, 5] }, { name: 'Summer', months: [6, 7, 8] }, { name: 'Autumn', months: [9, 10, 11] }]
/** cv=CODC:palmira,TWTA:outlook → { CODC: 'palmira', TWTA: 'outlook' } */
const parseVariants = (v: string | null): Record<string, string> =>
  Object.fromEntries((v ?? '').split(',').map((x) => x.split(':')).filter((x) => x.length === 2 && x[0] && x[1]))

/**
 * A site's own seasons, edited by the reader (the ✎ in a site's season section): code -> bins. In the
 * URL as sse={"ETAD":[["Bega",[10,11,12,1]],…]} and saved in this browser, so they come back
 * without the link; a link that carries its own wins.
 */
type SiteSeasons = Record<string, { name: string; months: number[] }[]>
const SITE_SEASONS_KEY = 'gallery.siteSeasons'
const parseSiteSeasons = (v: string | null): SiteSeasons | null => {
  try {
    const o = v ? JSON.parse(v) : null
    if (!o || typeof o !== 'object' || Array.isArray(o)) return null
    return Object.fromEntries(Object.entries(o).flatMap(([c, bins]) => { const b = parseCustomSeasons(JSON.stringify(bins)); return b ? [[c, b]] : [] }))
  } catch { return null }
}
const siteSeasonsParam = (v: SiteSeasons) => (Object.keys(v).length ? JSON.stringify(Object.fromEntries(Object.entries(v).map(([c, b]) => [c, JSON.parse(customSeasonsParam(b)!)]))) : null)
const readSavedSiteSeasons = (): SiteSeasons => { try { return parseSiteSeasons(localStorage.getItem(SITE_SEASONS_KEY)) ?? {} } catch { return {} } }
/** a site's dynamic seasons (lib/dynamicSeasons), in the link as dyn= and saved in this browser like sse */
const SITE_RULES_KEY = 'gallery.siteRules'
const readSavedSiteRules = (): SiteRules => { try { return parseSiteRules(localStorage.getItem(SITE_RULES_KEY)) ?? {} } catch { return {} } }
/** "Bega (Oct-Jan, dry)" -> "Bega": the editor adds the month range back from the months */
const bareSeasonName = (name: string) => name.replace(/\s*\([^)]*\)\s*$/, '') || name

/** FTIR EC under each spectral baseline: none is the SPARTAN product in filters.json */
type FtirBaseline = 'none' | 'spline' | 'vibes' | 'anchored' | 'epo'
const FTIR_VARIANT = { spline: 'EC (FTIR, spline)', vibes: 'EC (FTIR, VIBES)', anchored: 'EC (FTIR, VIBES anchored)', epo: 'EC (FTIR, EPO)' } as const
const FTIR_BASELINES: readonly string[] = ['spline', 'vibes', 'anchored', 'epo']
/** one filter's baseline fields, null where the export has no value */
const ftirVariants = (b: Record<string, number | undefined>) => Object.fromEntries((Object.keys(FTIR_VARIANT) as (keyof typeof FTIR_VARIANT)[]).map((k) => [FTIR_VARIANT[k], b[k] ?? null]))

/** a comma-separated id list from the URL (filters dropped or kept by hand) */
const idSet = (v: string | null): Set<string> | null => (v ? new Set(v.split(',').filter(Boolean)) : null)
/** `dropwhy` in the URL: a JSON object, filter id -> the reader's reason for excluding it by hand */
const parseWhy = (v: string | null): Record<string, string> => {
  try { const o = v ? JSON.parse(v) : null; return o && typeof o === 'object' && !Array.isArray(o) ? Object.fromEntries(Object.entries(o).filter(([, r]) => typeof r === 'string')) as Record<string, string> : {} } catch { return {} }
}

/** `ssites` in the URL: absent = the four focus sites, * = every SPARTAN site, - = none, else codes */
/** `mac` in the URL: a MAC for HIPS BC other than the export's (null: the export's) */
const parseMac = (v: string | null): number | null => { const n = Number(v); return v && Number.isFinite(n) && n > 0 ? n : null }
/** `hips` in the URL: the ceiling HIPS is linearised with (lib/viewFields, lib/hipsLinearise); absent: HIPS as measured */
const parseCeiling = (v: string | null): number | null => { const n = Number(v); return v && Number.isFinite(n) && n >= 1 && n <= 5 ? n : null }
/** `hipsat` in the URL: the sites that view covers (lib/hipsLinearise HIPS_SCOPES); absent: every site */

const parseSpartanSel = (v: string | null): string[] | 'all' | null =>
  v == null || v === '' ? null : v === '*' ? 'all' : v === '-' ? [] : v.split(',').filter(Boolean)

/** tabs whose charts can draw a whole network (Filters sidebar → network) */
const NETWORK_TABS = ['dashboard', 'builder', 'correlation', 'distribution', 'evolution', 'ranking', 'partOfWhole', 'map', 'weather', 'aeronet', 'aethalometer', 'research', 'flow'] as const
const FILTERS: SubsetCaps = { seasons: true, sites: true, excluded: true, dates: true, fields: 'single', datasetLabel: 'SPARTAN filters' }
const CAPS: Record<Exclude<TabKey, 'investigations' | 'custom' | 'availability' | 'census' | 'baseline' | 'similarity' | 'meeting' | 'blanks' | TopicTab | 'ml'>, SubsetCaps> = {
  correlation: { ...FILTERS, fields: 'pair', networks: true, fits: true },
  // each tile picks its own fields
  dashboard: { ...FILTERS, fields: 'none', networks: true, fits: true, mac: true },
  builder: { ...FILTERS, fields: 'none', networks: true },
  distribution: { ...FILTERS, networks: true },
  evolution: { ...FILTERS, networks: true },
  ranking: { ...FILTERS, networks: true },
  partOfWhole: { ...FILTERS, fields: 'none', networks: true },
  weather: { ...FILTERS, networks: true, fits: true },
  aeronet: { ...FILTERS, networks: true, fits: true },
  aethalometer: { ...FILTERS, networks: true, fits: true },
  research: { ...FILTERS, networks: true, fits: true },
  map: FILTERS,
  flow: { ...FILTERS, fields: 'none', networks: true },
  pmf: {
    fits: true,
    seasons: true,
    sites: false,
    excluded: false,
    dates: false,
    fields: 'none',
    datasetLabel: 'PMF filters',
    pmf: true,
    note: 'ETAD only · 2023 · no exclusion flags on the factor solution',
  },
  // the calibration tab's per-filter section scores Addis evaluation filters; only
  // the season filter means anything there, and only for those charts
  calibration: {
    fits: true,
    seasons: true,
    sites: false,
    excluded: false,
    dates: false,
    fields: 'none',
    mac: true,
    datasetLabel: 'Addis evaluation filters',
    pmf: true,
    note: 'Seasons apply to the per-filter section (crossplot, residuals, dated series), refitted on the chosen filters. The grid charts above are fitted on every season.',
  },
}

// Default pair matches the table in AGENTS.md ("Fabs/MAC vs FTIR EC", OLS
// 1.898 / Deming 2.379 at ETAD), so the app opens agreeing with the repo's
// published numbers.
const DEFAULT_X = 'HIPS BC'
const DEFAULT_Y = 'EC (FTIR)'
const DEFAULT_FIELD = 'EC (FTIR)'
/** the Dashboard's One site scope opens on Addis Ababa */
const DASH_SITE = 'ETAD'

/** rows of the picked sites in their site's colour (a network view's `paint`); other rows, and a
 * row already in its colour, are kept as they are (a row is wide, so a copy is not free) */
function paintRows(rows: FilterRow[], paint: ((site: string) => string | undefined) | undefined): FilterRow[] {
  if (!paint) return rows
  return rows.map((r) => { const c = paint(r.site); return c === undefined || r.color === c ? r : { ...r, color: c } })
}

/** the rain rule's seasons before a site's rain has loaded (or where it has none): its usual Addis months */
const RAIN_PLACEHOLDER: SeasonMeta[] = RAIN_SEASONS.map((s) => ({ name: s.name, color: s.color, months: [...s.months] }))
// a weather calendar before (or without) its weather: the names, no dated spans, so nothing is classified yet
const RAIN_PENDING: SeasonMeta[] = RAIN_SEASONS.map((s) => ({ name: s.name, color: s.color, months: [...s.months], spans: [] }))
// where a weather calendar cannot place a filter (no weather loaded, none in the record, or a long gap)
/** no excluded filters to mark (one array, so the charts' memos hold) */
const NO_ROWS: FilterRow[] = []
const NO_WEATHER_SEASON: SeasonMeta = { name: NO_WEATHER, color: '#9aa5b1', months: [], spans: [] }
const withNoWeather = (cal: SeasonMeta[]) => [...cal, NO_WEATHER_SEASON]


/**
 * How many rows measure `field`, counted once per rows array and field: App rebuilds the charts' meta on every
 * render (a pin, a hover that opens a record), and recounting every field over every row each time cost ~65 ms.
 */
const measuredCounts = new WeakMap<readonly FilterRow[], Map<string, number>>()
function measuredCount(rows: readonly FilterRow[], field: string): number {
  let counts = measuredCounts.get(rows)
  if (!counts) measuredCounts.set(rows, counts = new Map())
  let n = counts.get(field)
  if (n === undefined) {
    n = 0
    for (const r of rows) { const v = r[field]; if (typeof v === 'number' && Number.isFinite(v)) n++ }
    counts.set(field, n)
  }
  return n
}
/** the PMF view that holds each chart, for the chart search */
const PMF_CHART_VIEW: Record<string, PmfView> = { pmfquestions: 'questions', addisreplay: 'replication', networkpmf: 'network',
  fixedprofiles: 'fixed', fixedcoverage: 'fixed', fixedtransfer: 'fixed', sitepmf: 'fixed', woodsmoke: 'smoke', addismonths: 'smoke', smokeshapes: 'smoke',
  filterwall: 'filters', filtermap: 'filters', sootdays: 'filters', factorties: 'filters', smokenight: 'filters', smokerose: 'filters', smokemixer: 'filters',
  ingredients: 'reading', bandskill: 'reading', gypsum: 'reading' }
export default function App() {
  const builderEnabled = useChartBuilderEnabled()
  const navTabs = useMemo(() => NAV_TABS.filter(t => t.key !== 'builder' || builderEnabled), [builderEnabled])
  // a link that does not say which samples it wants opens on the page's own (lib/samplePresets)
  const init = useMemo(() => { const p = readParams(); reportMissingTab(p, 'the gallery opened its first page'); return withPreset(p, presetPage(tabFromParams(p), p.get('aep') ?? '', meetingFromParams(p))?.preset) }, [])
  const [tab, setTab] = useState<TabKey>(() => tabFromParams(init))
  const fixed = useFixedSession()
  // a link to #tab=pmf without a view is an old one to the archive. Coming from another tab with nothing chosen yet
  // opens the questions first (openTab)
  const [pmfView, changePmfView] = useSearchParam<PmfView>('pmf.view', 'archive', pmfViews)
  const pmfChosen = useRef(tab === 'pmf')
  const setPmfView = useCallback((v: PmfView) => { pmfChosen.current = true; changePmfView(v) }, [])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const show = (event: Event) => {
      const target = (event as CustomEvent<ChartTarget>).detail
      if (target.tab === 'pmf' && target.id) setPmfView(PMF_CHART_VIEW[target.id] ?? 'archive')
    }
    window.addEventListener(SHOW_CHART_EVENT, show)
    return () => window.removeEventListener(SHOW_CHART_EVENT, show)
  }, [setPmfView])
  const inspectProfile = () => document.querySelector('[data-chart-key="fixedprofiles"]')?.scrollIntoView({ block: 'center' })
  const projecting = tab === 'pmf' && pmfView !== 'archive'
  const chartTab = projecting || (NETWORK_TABS as readonly string[]).includes(tab)
  const [dashboardCalibration, setDashboardCalibration] = useState(false)
  const { data, error, calibrationLoading, calibrationError, retryCalibration } = useGalleryData(
    ['calibration', 'baseline'].includes(tab) ? true : tab === 'dashboard' && dashboardCalibration ? 'runs' : false)
  // spline / VIBES FTIR EC (gallery/data/export_baseline_ftir_ec.py): the Addis test set from the
  // frozen runs, every other SPARTAN PM2.5 filter with a spectrum from the network baselines; optional
  const baselines = useExport<{ rows: Record<string, { spline?: number; vibes?: number; anchored?: number; epo?: number }> }>('baseline_ftir_ec.json').data
  const focusRows = useMemo(() => {
    const rows = data?.filters.rows ?? []
    if (!baselines) return rows
    return rows.map((r) => {
      const b = baselines.rows[r.id]
      return b ? { ...r, ...ftirVariants(b) } : r
    })
  }, [data, baselines])

  // ---- state, seeded from the URL hash so a pasted link reopens the same view
  const [meeting, setMeeting] = useState<MeetingKey>(() => meetingFromParams(init))
  // the Custom sections page's section: an id of this browser, or a shared section's token (lib/sections)
  const [sec, setSec] = useState<string | null>(() => init.get('sec'))
  // the ⌘K search's way to a tab or meeting page (lib/headerNav)
  const [experiment, setExperiment] = useState<string>(() => experimentFromParams(init))
  // a flagged section's sub-page (URL `aep`; empty = its first page)
  const [sectionPage, setSectionPage] = useState<string>(() => init.get('aep') ?? '')
  // the Data availability view (pages/DataAvailabilityPage keeps it in the query; this is the same key, for the menu)
  const [availView, setAvailView] = useSearchParam<string>(AVAILABILITY_VIEW_PARAM, AVAILABILITY_KEYS[0], AVAILABILITY_KEYS)
  const setAvailRef = useRef(setAvailView)
  setAvailRef.current = setAvailView
  const openTab = useCallback((t: string, m?: string, x?: string) => {
    if (t === 'pmf' && !pmfChosen.current && !new URLSearchParams(window.location.search).has('pmf.view')) setPmfView('questions')
    if (isTab(t)) setTab(t)
    if (m) setMeeting(m)
    if (!x) return
    if (t === 'meeting') setMeeting(x)
    else if (SECTION_TABS.has(t)) setSectionPage(x)
    else if (t === 'availability') setAvailRef.current(x)
    else if (isTopicTab(t)) setExperiment(x)
  }, [])
  // the page the Dashboard button returns to: the last one open before the Dashboard (the landing tab for a link straight to it)
  const beforeDash = useRef<{ tab: string; sub?: string }>({ tab: LANDING_TAB })
  useEffect(() => {
    if (tab === 'dashboard') return
    const sub = tab === 'meeting' ? meeting : isTopicTab(tab) ? experimentFor(tab, experiment) : tab === 'availability' ? availView : SECTION_TABS.has(tab) ? sectionPage || undefined : undefined
    beforeDash.current = { tab, sub }
  }, [tab, meeting, experiment, availView, sectionPage])
  const toggleDash = useCallback(() => {
    if (tab !== 'dashboard') { openTab('dashboard'); return }
    const b = beforeDash.current
    openTab(b.tab, undefined, b.sub)
  }, [tab, openTab])
  // Mirrors get_clean_data: excluded samples are hidden by default but never
  // deleted, so you can always put them back and see what was removed. Or the
  // reader draws them as × left out of every statistic (lib/exclusionMode):
  // excl=1 includes them, excl=mark marks them (hand exclusions too)
  const [exclMode, setExclModeState] = useState<ExclMode>(() => parseExclMode(init.get('excl')))
  // the mode to go back to when one of the export's exclusions is left out again under include
  const exclOff = useRef<ExclMode>(exclMode === 'include' ? 'hide' : exclMode)
  const setExclMode = useCallback((m: ExclMode) => { if (m !== 'include') exclOff.current = m; setExclModeState(m) }, [])
  const includeExcluded = exclMode === 'include'
  // or only some of them, put back one at a time from the side panel (incl=ID,ID)
  const [inclIds, setInclIds] = useState<Set<string>>(() => idSet(init.get('incl')) ?? new Set())
  /** is a row in view as far as the export's exclusions go */
  const exclIn = useCallback((r: FilterRow) => exportIn(r, { mode: exclMode, inclIds }), [exclMode, inclIds])
  const [convention, setConvention] = useState<string | null>(init.get('cal'))
  // the reader's own month bins (calendar "custom"), shared by every site; in the URL as cs
  const [customSeasons, setCustomSeasons] = useState(() => parseCustomSeasons(init.get('cs')) ?? DEFAULT_CUSTOM)
  // the rain rule's settings (lib/rainSeasons), in the URL as rr=window,onset,heavy
  const [rainRule, setRainRule] = useState<RainRule>(() => parseRainRule(init.get('rr')) ?? DEFAULT_RAIN_RULE)
  // a site's alternative calendar where the sources disagree (CODC Bogotá / Palmira, Taiwan review / outlook); in the URL as cv=CODC:palmira,…
  const [calVariants, setCalVariants] = useState<Record<string, string>>(() => parseVariants(init.get('cv')))
  const [siteSeasons, setSiteSeasons] = useState<SiteSeasons>(() => parseSiteSeasons(init.get('sse')) ?? readSavedSiteSeasons())
  // saved in the link's own form, so one parser reads both
  useEffect(() => { try { localStorage.setItem(SITE_SEASONS_KEY, siteSeasonsParam(siteSeasons) ?? '{}') } catch { /* private window */ } }, [siteSeasons])
  const [siteRules, setSiteRules] = useState<SiteRules>(() => parseSiteRules(init.get('dyn')) ?? readSavedSiteRules())
  useEffect(() => { try { localStorage.setItem(SITE_RULES_KEY, siteRulesParam(siteRules) ?? '{}') } catch { /* private window */ } }, [siteRules])
  const [activeSeasons, setActiveSeasons] = useState<Set<string> | null>(listParam(init.get('seasons')))
  const [activeSites, setActiveSites] = useState<Set<string> | null>(listParam(init.get('sites')))
  // which filters the chart tabs draw (lib/networks): SPARTAN by default, starting on the four focus
  // sites; IMPROVE; or the focus-sites-only view, kept for links (net=focus)
  const [network, setNetwork] = useState<Network>(isNetwork(init.get('net')) ? init.get('net') as Network : 'spartan')
  // SPARTAN sites by code: null = the four focus sites (default), 'all', or an explicit list ([] = none)
  const [spartanSel, setSpartanSel] = useState<string[] | 'all' | null>(() => parseSpartanSel(init.get('ssites')))
  // IMPROVE sites load one file each, so they are an explicit pick (codes), never "all"
  const [improveSites, setImproveSites] = useState<string[]>(() => (init.get('isites') ?? '').split(',').filter(Boolean).slice(0, MAX_IMPROVE_SITES))
  // PMF source filter (PMF and calibration tabs): which grouping, and which groups are kept
  const [pmfScheme, setPmfScheme] = useState<PmfScheme>(init.get('pmfg') === 'class' ? 'Marine vs combustion' : 'Dominant source')
  const [activePmf, setActivePmf] = useState<Set<string> | null>(listParam(init.get('pmf')))
  // each filter dimension can be switched off: seasonality is on by default; PMF source is off,
  // and switching it on keeps only filters that have a PMF day
  // hand edits from a brush, on top of the dataset's exclusions: drop these filters, or keep only these
  const [dropIds, setDropIds] = useState<Set<string>>(() => idSet(init.get('drop')) ?? new Set())
  // the reasons written beside hand exclusions; they travel in the link (and a shared view) with the ids
  const [dropWhy, setDropWhy] = useState<Record<string, string>>(() => parseWhy(init.get('dropwhy')))
  const dropWhyParam = useMemo(() => { const kept = Object.entries(dropWhy).filter(([id, r]) => dropIds.has(id) && r.trim()); return kept.length ? JSON.stringify(Object.fromEntries(kept)) : null }, [dropWhy, dropIds])
  const [keepIds, setKeepIds] = useState<Set<string> | null>(() => idSet(init.get('keep')))
  // which spectral baseline FTIR EC is shown with (spline and VIBES where a filter has a native spectrum)
  const [ftirBaseline, setFtirBaseline] = useState<FtirBaseline>(() => FTIR_BASELINES.includes(init.get('fb') ?? '') ? init.get('fb') as FtirBaseline : 'none')
  const [seasonsOn, setSeasonsOn] = useState(init.get('seas') !== '0')
  const [pmfOn, setPmfOn] = useState(init.get('pmfon') === '1')
  // with the PMF filter on: also hide the sites (and days) without PMF, so only PMF filters remain
  const [pmfOnly, setPmfOnly] = useState(init.get('pmfonly') === '1')
  // hide filters whose black carbon is the reflectometer's (lib/ssrFilters): '' keeps them
  const [ssrHide, setSsrHide] = useState<SsrHide>(() => parseSsrHide(init.get('ssr')))
  // the focus sites' filters: every one the gallery has (default) or the original study table's only (lib/filterSet)
  const [filterSet, setFilterSet] = useState<FilterSet>(() => parseFilterSet(init.get('fset')))
  const [dateRange, setDateRange] = useState<DateRange | null>(
    init.get('from') && init.get('to') ? [init.get('from')!, init.get('to')!] : null
  )
  const [xField, setXField] = useState(init.get('x') ?? DEFAULT_X)
  const [yField, setYField] = useState(init.get('y') ?? DEFAULT_Y)
  const [field, setField] = useState(init.get('f') ?? DEFAULT_FIELD)
  // the Dashboard tab: scope, layout and each scope's tiles (lib/dashboard)
  const [dash, setDash] = useState<DashState>(() => parseDash(init))
  const [sampling, setSampling] = useSearchParam<SamplingGroup>('dashboard.sampling', 'All', SAMPLING_GROUPS)
  const [comparison, setComparison] = useSearchParam<Comparison>('dashboard.comparison', 'Available', COMPARISONS)
  // the reader's view of the measurements (lib/viewFields): own ratios, a MAC for HIPS BC, mass per filter
  const [ratios, setRatios] = useState<RatioDef[]>(() => parseRatios(init.get('ratios')))
  // the reader's groupings (lib/groupings): a measurement split into labelled bands, for panels or colour
  // kept in the URL (`grp`, shareable) and in this browser (localStorage), merged on load
  const [groupings, setGroupings] = useState<GroupingDef[]>(() => mergeGroupings(parseGroupings(init.get('grp')), readSavedGroupings()))
  useEffect(() => writeSavedGroupings(groupings), [groupings])
  const [mac, setMac] = useState<number | null>(() => parseMac(init.get('mac')))
  const [basis, setBasis] = useState<Basis>(init.get('basis') === 'mass' ? 'mass' : 'conc')
  const [hipsCeiling, setHipsCeiling] = useState<number | null>(() => parseCeiling(init.get('hips')))
  const [hipsScope, setHipsScope] = useState<HipsScope>(() => parseHipsScope(init.get('hipsat')))
  // under "Filters past a τ", the optical depth filters are linearised from (`hipscut`; the side panel's HipsControl sets it)
  const [hipsCutText, setHipsCutText] = useSearchParam<string>('hipscut', '')
  const hipsCut = parseHipsCut(hipsCutText)
  // the model that linearises (`hipsm`: our ceiling, or White's screen at α `hipsa`); the side panel's HipsControl sets both.
  // `hips` (the ceiling) still says whether the view is on, so a link from before the model choice opens as it did
  const [hipsModelKey] = useSearchParam<HipsModelKey>('hipsm', 'ceiling', HIPS_MODEL_KEYS)
  const [hipsAlphaText] = useSearchParam<string>('hipsa', '')
  const hipsModel = parseHipsModel(hipsModelKey), hipsAlpha = parseHipsAlpha(hipsAlphaText)
  // meeting pages: as presented (default) or following the gallery (lib/presentation); ?mview=exploring
  const [presentation, setPresentation] = useSearchParam<Presentation>('mview', 'presented', ['presented', 'exploring'])
  // one chart at a time (lib/singleView); the Dashboard presents its own way
  const [singleOn, setSingleOn] = useSingleViewPref()
  const [estimators, setEstimators] = useState<Estimator[]>(() => parseEstimators(init.get('fits')))
  const [showCI, setShowCI] = useState(init.get('ci') === '1')
  const [pinnedId, setPinnedId] = useState<string | null>(init.get('pin'))
  // axes policy shared by every crossplot on the correlation tab
  const [axes, setAxes] = useState<AxesOpts>({
    identity: init.get('eq') !== '0',
    mode: (AXES_MODES as readonly string[]).includes(init.get('ax') ?? '') ? (init.get('ax') as AxesMode) : DEFAULT_AXES.mode,
    log: init.get('log') === '1',
    panels: paxFromParam(init.get('pax')),
  })
  // the sample whose detail drawer is open; opening also pins
  const [openId, setOpenId] = useState<string | null>(null)
  // what the clicked chart knows about the open filter; a filter outside filters.json opens from this alone
  const [openRec, setOpenRec] = useState<FilterRecord | null>(null)
  // a filter a chart opens that the page's rows do not carry, looked up where it can be (lib/linkRecord): an IMPROVE
  // spectral sample or a SPARTAN filter of another site is a network row, whose site's rows stay while the drawer
  // steps through them; an Adama pilot filter is a pilot record. `linkSeq` drops a lookup that finishes after the
  // drawer was closed or another filter opened.
  const [recordLink, setRecordLink] = useState<{ recId: string; status: 'loading'; target: string } | { recId: string; status: 'missing'; reason: string; target: string }
    | { recId: string; status: 'linked'; linked: LinkedRows } | { recId: string; status: 'pilot'; record: PilotRecord } | null>(null)
  const linkSeq = useRef(0)
  // a bin of filters (a hex, a histogram bar) listed in the side panel
  const [group, setGroup] = useState<FilterGroup | null>(null)
  useEffect(() => setGroup(null), [tab])
  // hand edits from the charts' right-click menu and the side panel; the brush writes the same sets
  const dropFilters = useCallback((ids: Set<string>) => setDropIds((cur) => new Set([...cur, ...ids])), [])
  const keepFilters = useCallback((ids: Set<string>) => setKeepIds((cur) => (cur ? new Set([...ids].filter((id) => cur.has(id))) : new Set(ids))), [])
  // "review" panels list the current hand edits; ones put back stay listed (to undo) until the panel closes
  const shownGroup = useMemo<FilterGroup | null>(() => !group ? null
    : group.live === 'dropped' ? { ...group, ids: [...new Set([...group.ids, ...dropIds])] }
      : group.live === 'kept' ? { ...group, ids: [...new Set([...group.ids, ...(keepIds ?? [])])] } : group, [group, dropIds, keepIds])
  const restoreFilters = useCallback((ids: Set<string>) => setDropIds((cur) => new Set([...cur].filter((id) => !ids.has(id)))), [])
  const dismissSample = useCallback(() => {
    linkSeq.current++
    setPinnedId(null)
    setOpenId(null)
    setOpenRec(null)
    setRecordLink(null)
  }, [])
  const openSample = useCallback((id: string) => {
    // the linked site's rows stay, for the drawer's previous / next
    linkSeq.current++
    setPinnedId(id)
    setOpenId(id)
    setOpenRec(null)
  }, [])

  // x and y never show the same field: picking the other axis's field swaps the two
  const chooseX = useCallback((f: string) => { if (f === yField) setYField(xField); setXField(f) }, [xField, yField])
  const chooseY = useCallback((f: string) => { if (f === xField) setXField(yField); setYField(f) }, [xField, yField])
  // the Dashboard's scope picks the sites: one SPARTAN site, several (the four focus sites to
  // start), or every one; the header's site picker then edits that pick
  const setDashScope = useCallback((scope: Scope) => {
    setDash((d) => (d.scope === scope ? d : { ...d, scope, sheet: 0 }))
    if (scope !== 'sites' && !hasSpartan(network)) setNetwork('spartan')
    if (scope === 'network') setSpartanSel('all')
    if (scope === 'sites') setSpartanSel((sel) => (Array.isArray(sel) && sel.length > 1 ? sel : null))
    if (scope === 'site') setSpartanSel((sel) => (Array.isArray(sel) && sel.length >= 1 ? [sel[0]] : [DASH_SITE]))
  }, [network])
  const pickDashSite = useCallback((code: string) => setSpartanSel([code]), [])
  // a map bubble or a site card opens that site on its own
  const openDashSite = useCallback((code: string) => { setDashScope('site'); setSpartanSel([code]) }, [setDashScope])
  // a pick made in the Filters panel that no longer matches the scope moves it to Compare sites
  useEffect(() => {
    if (tab !== 'dashboard') return
    const one = Array.isArray(spartanSel) && spartanSel.length === 1 && hasSpartan(network)
    if ((dash.scope === 'site' && !one) || (dash.scope === 'network' && (spartanSel !== 'all' || !hasSpartan(network)))) setDash((d) => ({ ...d, scope: 'sites' }))
  }, [tab, dash.scope, spartanSel, network])
  // axis titles on the charts edit the same x / y / measurement as the sidebar (components/AxisFieldPopover)
  const setAxisField = useCallback((role: AxisRole, f: string) => (role === 'x' ? chooseX : role === 'y' ? chooseY : setField)(f), [chooseX, chooseY])
  const axisValues = useMemo(() => ({ x: xField, y: yField, field }), [xField, yField, field])

  // the Samples settings in the URL's form (lib/samplePresets SAMPLE_KEYS)
  const sampleValues = useMemo<Record<string, string | null | undefined>>(() => ({
    cal: convention,
    cs: convention === 'custom' ? customSeasonsParam(customSeasons) : null,
    rr: convention === 'rain_rule' && rainRuleParam(rainRule) !== rainRuleParam(DEFAULT_RAIN_RULE) ? rainRuleParam(rainRule) : null,
    cv: Object.keys(calVariants).length ? Object.entries(calVariants).map(([c, k]) => `${c}:${k}`).join(',') : null,
    seasons: listToParam(activeSeasons),
    sites: listToParam(activeSites),
    net: network !== 'spartan' ? network : null,
    ssites: spartanSel === null ? null : spartanSel === 'all' ? '*' : spartanSel.length ? spartanSel.join(',') : '-',
    isites: improveSites.length ? improveSites.join(',') : null,
    pmfg: pmfScheme === 'Marine vs combustion' ? 'class' : null,
    pmf: listToParam(activePmf),
    seas: seasonsOn ? null : '0',
    pmfon: pmfOn ? '1' : null,
    pmfonly: pmfOnly ? '1' : null,
    ssr: ssrHide || null,
    fset: filterSetParam(filterSet),
    from: dateRange?.[0],
    to: dateRange?.[1],
    excl: exclModeParam(exclMode),
    incl: !includeExcluded && inclIds.size ? [...inclIds].join(',') : null,
  }), [convention, customSeasons, rainRule, calVariants, activeSeasons, activeSites, network, spartanSel, improveSites, pmfScheme, activePmf, seasonsOn, pmfOn, pmfOnly, ssrHide, filterSet, dateRange, exclMode, includeExcluded, inclIds])
  const samplesNow = useMemo(() => samplesIn({ get: (k) => sampleValues[k] ?? null }), [sampleValues])
  const openPreset = useMemo(() => presetPage(tab, sectionPage, meeting), [tab, sectionPage, meeting])

  // set the Samples from a URL's keys (a link, a page's preset, a remembered set); hand exclusions stay as they are
  const applySamples = useCallback((p: URLSearchParams) => {
    setConvention(p.get('cal'))
    setCustomSeasons(parseCustomSeasons(p.get('cs')) ?? DEFAULT_CUSTOM)
    setRainRule(parseRainRule(p.get('rr')) ?? DEFAULT_RAIN_RULE)
    setCalVariants(parseVariants(p.get('cv')))
    setActiveSeasons(listParam(p.get('seasons')))
    setActiveSites(listParam(p.get('sites')))
    setNetwork(isNetwork(p.get('net')) ? p.get('net') as Network : 'spartan')
    setSpartanSel(parseSpartanSel(p.get('ssites')))
    setImproveSites((p.get('isites') ?? '').split(',').filter(Boolean).slice(0, MAX_IMPROVE_SITES))
    setPmfScheme(p.get('pmfg') === 'class' ? 'Marine vs combustion' : 'Dominant source')
    setActivePmf(listParam(p.get('pmf')))
    setSeasonsOn(p.get('seas') !== '0')
    setPmfOn(p.get('pmfon') === '1')
    setPmfOnly(p.get('pmfonly') === '1')
    setSsrHide(parseSsrHide(p.get('ssr')))
    setFilterSet(parseFilterSet(p.get('fset')))
    setDateRange(p.get('from') && p.get('to') ? [p.get('from')!, p.get('to')!] : null)
    setExclMode(parseExclMode(p.get('excl')))
    setInclIds(idSet(p.get('incl')) ?? new Set())
  }, [setExclMode])

  // Each page with a preset keeps its own Samples, and the rest of the gallery its own (lib/samplePresets): moving
  // between them keeps what was left and opens on what the page last had, or its preset. A link that spells out its
  // samples wins (hashchange below records them in `linkSamples`). A layout effect, so nothing paints between.
  const scope = openPreset?.scope ?? ''
  const shownScope = useRef(scope)
  const heldSamples = useRef(samplesNow)
  const pageSamples = useRef(new Map<string, SampleSet>())
  const linkSamples = useRef<{ scope: string; samples: SampleSet } | null>(null)
  useLayoutEffect(() => {
    if (shownScope.current !== scope) {
      pageSamples.current.set(shownScope.current, heldSamples.current)
      shownScope.current = scope
      const link = linkSamples.current?.scope === scope ? linkSamples.current.samples : null
      applySamples(sampleParams(samplesFor(scope, openPreset?.preset, pageSamples.current, link)))
    } else heldSamples.current = samplesNow
    linkSamples.current = null
  }, [scope, samplesNow, openPreset, applySamples])

  useEffect(() => {
    writeParams({
      tab,
      meeting: tab === 'meeting' && meeting !== 'followup' ? meeting : null,
      xp: isTopicTab(tab) && experimentFor(tab, experiment) !== defaultExperiment(tab) ? experimentFor(tab, experiment) : null,
      sec: tab === 'custom' ? sec : null,
      aep: SECTION_TABS.has(tab) && sectionPage && sectionPage !== defaultPage(SECTION_TABS.get(tab)!.pages) ? sectionPage : null,
      fits: estimatorParam(estimators),
      ci: showCI ? '1' : null,
      ...sampleValues,
      [NO_PRESET_KEY]: noPresetMark(samplesNow, openPreset?.preset),
      sse: siteSeasonsParam(siteSeasons),
      dyn: siteRulesParam(siteRules),
      drop: dropIds.size ? [...dropIds].join(',') : null,
      dropwhy: dropWhyParam,
      fb: ftirBaseline !== 'none' ? ftirBaseline : null,
      keep: keepIds ? [...keepIds].join(',') : null,
      x: xField !== DEFAULT_X ? xField : null,
      y: yField !== DEFAULT_Y ? yField : null,
      f: field !== DEFAULT_FIELD ? field : null,
      ...dashParams(dash),
      ratios: ratiosParam(ratios),
      grp: groupingsParam(groupings),
      mac: mac !== null ? String(mac) : null,
      basis: basis === 'mass' ? 'mass' : null,
      hips: hipsCeiling !== null ? String(hipsCeiling) : null,
      hipsat: hipsCeiling !== null && hipsScope !== 'all' ? hipsScope : null,
      pin: pinnedId,
      eq: axes.identity ? null : '0',
      ax: axes.mode !== DEFAULT_AXES.mode ? axes.mode : null,
      log: axes.log ? '1' : null,
      pax: PAX_PARAM[axes.panels ?? 'Shared'],
    })
  }, [tab, meeting, sec, experiment, sectionPage, estimators, showCI, sampleValues, samplesNow, openPreset, siteSeasons, siteRules, dropIds, dropWhyParam, keepIds, ftirBaseline, xField, yField, field, dash, ratios, groupings, mac, basis, hipsCeiling, hipsScope, pinnedId, axes])

  // A pasted link, the back button, or an edited hash should all apply —
  // not just the hash that was there on first load.
  useEffect(() => {
    const onHash = () => {
      const p = readParams()
      reportMissingTab(p, 'the page did not change')
      const page = presetPage(tabFromParams(p), p.get('aep') ?? '', meetingFromParams(p))
      linkSamples.current = linkSetsSamples(p) ? { scope: page?.scope ?? '', samples: samplesIn(p) } : null
      setEstimators(parseEstimators(p.get('fits')))
      setShowCI(p.get('ci') === '1')
      if (isTab(p.get('tab')) || p.get('tab') === 'satoshi') {
        setTab(tabFromParams(p))
        if (tabFromParams(p) === 'meeting') setMeeting(meetingFromParams(p))
        if (tabFromParams(p) === 'custom') setSec(p.get('sec'))
        if (isTopicTab(tabFromParams(p))) setExperiment(experimentFromParams(p))
        if (SECTION_TABS.has(tabFromParams(p))) setSectionPage(p.get('aep') ?? '')
      }
      setSiteSeasons(parseSiteSeasons(p.get('sse')) ?? readSavedSiteSeasons())
      setSiteRules(parseSiteRules(p.get('dyn')) ?? readSavedSiteRules())
      applySamples(p)
      setDropIds(idSet(p.get('drop')) ?? new Set())
      setDropWhy(parseWhy(p.get('dropwhy')))
      setFtirBaseline(FTIR_BASELINES.includes(p.get('fb') ?? '') ? p.get('fb') as FtirBaseline : 'none')
      setKeepIds(idSet(p.get('keep')))
      setXField(p.get('x') ?? DEFAULT_X)
      setYField(p.get('y') ?? DEFAULT_Y)
      setField(p.get('f') ?? DEFAULT_FIELD)
      setDash(parseDash(p))
      setRatios(parseRatios(p.get('ratios')))
      setGroupings((cur) => mergeGroupings(parseGroupings(p.get('grp')), cur))
      setMac(parseMac(p.get('mac')))
      setBasis(p.get('basis') === 'mass' ? 'mass' : 'conc')
      setHipsCeiling(parseCeiling(p.get('hips')))
      setHipsScope(parseHipsScope(p.get('hipsat')))
      setPinnedId(p.get('pin'))
      setAxes({
        identity: p.get('eq') !== '0',
        mode: (AXES_MODES as readonly string[]).includes(p.get('ax') ?? '') ? (p.get('ax') as AxesMode) : DEFAULT_AXES.mode,
        log: p.get('log') === '1',
        panels: paxFromParam(p.get('pax')),
      })
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [applySamples])

  // The network only applies on the chart tabs; everything else always shows the focus sites.
  const net: Network = chartTab ? network : 'focus'
  // the Samples for pages without the Samples panel (lib/gallerySamples): the meeting pages' network and sites
  const gallerySamples = useMemo(() => ({ network, setNetwork, spartanSites: spartanSel }), [network, spartanSel])
  const spartanSource = useSpartanSource()
  const netData = useNetworkData(net, improveSites, spartanSel ?? data?.meta.sites.map(s => s.code) ?? [], spartanSource.source, spartanSource.revision)
  // the chosen network's sites, rows and fields: independent of which sites are picked, so a site
  // pick does not rebuild (and re-join weather, PMF, units and seasons onto) every row
  const netBase = useMemo(() => {
    if (net === 'focus' || !data) return null
    const d = netData.data
    if (!d) return { sites: [] as SiteMeta[], focusCodes: [] as string[], spartanCodes: [] as string[], improveCodes: new Set<string>(), rows: [] as FilterRow[], fields: [] as string[], field_units: {} as Record<string, string>, field_groups: [] as { label: string; fields: string[] }[] }
    const sp = hasSpartan(net)
    // SPARTAN: the four focus sites keep their filters.json rows (HIPS, FTIR groups, exclusions,
    // local calendars) and their names and colours; the other sites bring the public ChemSpec rows
    const focus = sp ? new Map(data.meta.sites.map((x) => [x.code, x])) : new Map<string, SiteMeta>()
    const sites = d.sites.map((x) => { const f = focus.get(x.code); return f ? { ...x, name: f.name, color: f.color, timezone: f.timezone } : x })
    for (const f of focus.values()) if (!sites.some((x) => x.code === f.code)) sites.push(f)
    const spartanCodes = sites.filter((x) => !d.improveCodes.has(x.code)).map((x) => x.code)
    // the focus sites also get the public fields filters.json does not carry (public HIPS BC, the trace
    // elements, the rest of the ions), and missing measurements filled on the same physical ID.
    const pub = new Map(d.rows.filter((r) => focus.has(r.code)).map((r) => [r.id, r]))
    const loadedFocus = new Set(d.rows.filter(r => focus.has(r.code)).map(r => r.code))
    const focusIds = new Set(focusRows.map(r => r.id))
    const focusWithPub = focusRows.filter(r => loadedFocus.has(r.code))
      .map(r => {
        const extra = pub.get(r.id)
        return extra?.public_live_status && d.publicFields
          ? replacePublicFilter(supplementFilter(r, extra, d.fields), extra, d.publicFields)
          : supplementFilter(r, extra, d.fields)
      })
    const rows: FilterRow[] = [...(sp ? focusWithPub : []), ...d.rows.filter((r) => !focus.has(r.code) || !focusIds.has(r.id)).map(r => focus.has(r.code) ? { ...r, site: focus.get(r.code)!.name } : r)]
    const fields = sp ? [...new Set([...data.meta.fields, ...d.fields])] : d.fields
    const groups = sp ? mergeGroups(data.meta.field_groups, d.field_groups) : d.field_groups
    return { sites, focusCodes: [...focus.keys()], spartanCodes, improveCodes: d.improveCodes, rows, fields,
      field_units: sp ? { ...d.field_units, ...data.meta.field_units } : d.field_units, field_groups: groups }
  }, [net, data, focusRows, netData.data])
  // weather over each filter's sampling window (export_weather.py, lib/weather), for the sites
  // whose rows are in view: one small file per site, loaded as sites are picked
  const weatherCodes = useMemo(() => [...new Set((netBase ? netBase.rows : focusRows).map((r) => r.code))], [netBase, focusRows])
  const weather = useWeather(weatherCodes)
  // the sun photometer over the same windows (export_aeronet.py, lib/aeronet), loaded the same way
  const aeronet = useAeronet(weatherCodes)
  // and the compiled sections' own per-filter fields (the aethalometer); none in a build that omits them,
  // and an unlisted section's only on its own tab, so the other tabs' pickers don't show its group
  const instrumentFields = instruments.useFields(instruments.tabs.some((t) => UNLISTED_TABS.has(t.key)) && !instruments.tabs.some((t) => t.key === tab) ? [] : weatherCodes)
  // Keep the whole release loaded. Recency narrows the Network dashboard only, without
  // changing colours, throwing away the earlier history of a recent site or aging out a saved view.
  const inventory = useMemo(() => tab === 'dashboard' && dash.scope === 'network' && net === 'spartan' && spartanSel === 'all' && netBase
    ? samplingInventory(netBase.sites) : null, [tab, dash.scope, net, spartanSel, netBase])
  const samplingCodes = inventory?.groups[sampling]
  // the pick on top: the chosen sites, coloured in selection order (`paint` gives a row its site's colour)
  const netView = useMemo(() => {
    if (!netBase) return null
    const { sites, focusCodes, spartanCodes, rows, fields } = netBase
    const sp = hasSpartan(net), im = hasImprove(net)
    const chosenCodes = new Set([
      ...(sp ? (spartanSel === null ? focusCodes : spartanSel === 'all' ? spartanCodes : spartanSel) : []),
      ...(im ? improveSites : []),
    ])
    const focusColour = new Map((data?.meta.sites ?? []).map((x) => [x.code, x.color]))
    let i = 0
    const colour = new Map(sites.filter((x) => chosenCodes.has(x.code)).map((x) => [x.name, (sp && focusColour.get(x.code)) || networkColor(i++)]))
    const paint = (name: string) => colour.get(name)
    const all = sites.map((x) => ({ ...x, color: paint(x.name) ?? '#9aa5b1' }))
    if (samplingCodes) for (const code of chosenCodes) if (!samplingCodes.has(code)) chosenCodes.delete(code)
    const chosenNames = new Set(all.filter((x) => chosenCodes.has(x.code)).map((x) => x.name))
    // counts in the field pickers follow the exclusion toggle, like every chart (Addis on SPARTAN: 247, not 248; Published set: 189, not 190)
    const inChosen = rows.filter((r) => chosenNames.has(r.site) && exclIn(r))
    const coverage = Object.fromEntries(fields.map((f) => [f, inChosen.filter((r) => typeof r[f] === 'number').length]))
    return { ...netBase, all, chosen: all.filter((x) => chosenCodes.has(x.code)), chosenCodes, chosenNames, nSpartan: spartanCodes.length, paint, coverage }
  }, [netBase, net, data, improveSites, spartanSel, exclIn, samplingCodes])
  // the ChemSpec restatements of the FTIR carbon are never offered; a link naming one falls back
  const activeFields = [...(netView ? netView.fields : data?.meta.fields ?? []), ...(fixed.extra?.fields ?? [])].filter((f) => !HIDDEN_DUPLICATES.includes(f))
  // ratios whose two fields this view has: the presets, then the reader's own (lib/viewFields)
  const activeKey = activeFields.join('|')
  const ratioView = useMemo(() => {
    const has = new Set([...activeFields, ...(weather?.fields ?? []), ...(aeronet?.fields ?? []), ...(instrumentFields?.fields ?? []), ...pmfShareFields(data?.pmf ?? null)])
    const fits = (d: RatioDef) => has.has(d.num) && has.has(d.den)
    const presets = RATIO_PRESETS.filter(fits)
    const own = ratios.filter((d) => fits(d) && !presets.some((x) => ratioKey(x) === ratioKey(d)))
    return { presets, all: [...presets, ...own] }
  }, [activeKey, weather, aeronet, instrumentFields, ratios, data]) // eslint-disable-line react-hooks/exhaustive-deps
  const ratioFields = useMemo(() => ratioView.all.map(ratioKey), [ratioView])

  // Fields that vanished from the export, or that the chosen network does not measure,
  // fall back to that network's defaults instead of leaving a chart empty.
  useEffect(() => {
    if (!data || fixed.loading || (netView && !netView.fields.length)) return
    // weather and AERONET fields (lib/weather, lib/aeronet) load on their own, after this first check, so they are known by name
    // so are the HIPS loading fields, which the network rows are given (lib/viewFields withHipsLoading)
    const ok = (f: string) => activeFields.includes(f) || ratioFields.includes(f) || isPmfField(f) || /\((ERA5|station|AERONET|aethalometer)\)$/.test(f) || (!!netView && f in HIPS_LOADING_UNITS)
    const d = NETWORK_DEFAULTS[net]
    if (!ok(xField)) setXField(ok(d.x) ? d.x : activeFields[0])
    if (!ok(yField)) setYField(ok(d.y) ? d.y : activeFields[1] ?? activeFields[0])
    if (!ok(field)) setField(ok(d.field) ? d.field : activeFields[0])
  }, [data, netView, activeFields, ratioFields, net, xField, yField, field, fixed.loading])

  // Some SPARTAN sites never had HIPS: Kanpur, Ilorin and Singapore have SPARTAN's public HIPS BC but nothing in
  // HIPS batches 1–51, and the older mesh-Teflon sites (Buenos Aires, Dalhousie, Kelowna, Lethbridge, Hanoi …)
  // have only the smoke-stain reflectometer's BC (lib/fieldEquivalents cites SPARTAN's methods). When a newly
  // chosen site would drop out of an axis for that reason, the axis moves to the first documented stand-in a
  // chosen site has, instead of leaving that site's panels empty. Only when the choice of sites changes, and
  // not over a field the link named, so HIPS BC can still be picked by hand.
  const seenSites = useRef<string | null>(null)
  const linkNamedField = useRef(!!(init.get('x') || init.get('y') || init.get('f')))
  // the axes this moved to a stand-in, and to which: when no chosen site needs it any more they go back to
  // HIPS BC, so a pick of every site and then the focus sites again does not leave a stand-in behind
  const fellBack = useRef(new Map<'x' | 'y' | 'f', string>())
  useEffect(() => {
    if (!netView || !hasSpartan(net) || !netView.rows.length) return
    const key = [...netView.chosenCodes].sort().join(',')
    if (key === seenSites.current) return
    seenSites.current = key
    if (linkNamedField.current) { linkNamedField.current = false; return }
    const num = (r: FilterRow, f: string) => typeof r[f] === 'number'
    const lacking = netView.chosen.map((x) => netView.rows.filter((r) => r.site === x.name)).filter((own) => own.length && !own.some((r) => num(r, 'HIPS BC')))
    const target = lacking.length ? EQUIVALENTS['HIPS BC'].map((e) => e.field)
      .find((f) => netView.fields.includes(f) && lacking.some((own) => own.some((r) => num(r, f)))) : undefined
    const back = (axis: 'x' | 'y' | 'f', cur: string, set: (f: string) => void) => { if (fellBack.current.get(axis) === cur) set('HIPS BC') }
    if (!target) {
      back('x', xField, setXField); back('y', yField, setYField); back('f', field, setField)
      fellBack.current.clear()
      return
    }
    const move = (axis: 'x' | 'y' | 'f', cur: string, set: (f: string) => void) => {
      if (cur === 'HIPS BC' || fellBack.current.get(axis) === cur) { set(target); fellBack.current.set(axis, target) }
    }
    move('x', xField, setXField); move('y', yField, setYField); move('f', field, setField)
  }, [netView, net, xField, yField, field])

  const siteNames = useMemo(
    () => (netView ? (net === 'improve' ? netView.chosen : netView.all).map((s) => s.name) : data?.meta.sites.map((s) => s.name) ?? []),
    [data, netView, net])
  // old links named focus sites in `sites`; under SPARTAN that becomes a code pick
  useEffect(() => {
    if (!data || network !== 'spartan' || !activeSites || spartanSel !== null) return
    setSpartanSel(data.meta.sites.filter((x) => activeSites.has(x.name)).map((x) => x.code))
    setActiveSites(null)
  }, [data, network, activeSites, spartanSel])
  const pmfSiteName = data?.pmf?.site_name ?? 'Addis Ababa'
  // Season calendar. 'local' (the default) bins every filter by its own site's
  // calendar (docs/site-seasonality.md): Beijing's four seasons, Delhi's monsoon,
  // JPL's wet/dry windows, Addis's Bega/Belg/Kiremt. The shared Ethiopian month
  // bins stay available for like-month comparisons across sites.
  // every SPARTAN site and the two Santiago IMPROVE sites have their own calendar (siteSeasons.network.json)
  // pmf_paper: the PMF paper's four Addis seasons, split by date (lib/pmfPaper, lib/seasons seasonOfDate)
  const conventions = useMemo<Record<string, SeasonMeta[]>>(() => ({ ...(data?.meta.season_conventions ?? {}), pmf_paper: PAPER_CALENDAR, rain_rule: RAIN_PLACEHOLDER, quarters: MONTH_QUARTERS, custom: customSeasonMeta(customSeasons) }), [data, customSeasons])
  // local calendars are the default wherever every site in view has one; otherwise shared quarters
  const siteCode = useMemo(() => new Map((netView?.all ?? []).map((x) => [x.name, x.code])), [netView])
  const allLocal = net === 'focus' || (!!netView && netView.chosen.length > 0 && netView.chosen.every((x) => hasLocalCalendar(x.name, x.code)))
  const defaultConvention = allLocal ? 'local' : 'quarters'
  const activeConvention = convention ?? defaultConvention
  // the rain rule is per site too: every site's seasons come from its own rain, year by year
  const rainOn = activeConvention === 'rain_rule'
  const isLocal = activeConvention === 'local' || rainOn
  // The archive and calibration section are Addis-only. Fixed projections follow the site calendars.
  const addisOnlyTab = (tab === 'pmf' && !projecting) || tab === 'calibration'
  const qualify = !addisOnlyTab
  const calendarSites = useMemo(
    () => (addisOnlyTab ? [pmfSiteName] : netView ? netView.chosen.map((x) => x.name) : activeSites ? siteNames.filter((n) => activeSites.has(n)) : siteNames),
    [addisOnlyTab, pmfSiteName, activeSites, siteNames, netView]
  )
  const sharedSeasons = useMemo(
    () => conventions[isLocal ? data?.meta.season_convention ?? 'quarters' : activeConvention] ?? data?.meta.seasons ?? [],
    [data, conventions, isLocal, activeConvention]
  )
  const codeOfSite = useCallback((site: string) => siteCode.get(site) ?? data?.meta.sites.find((x) => x.name === site)?.code, [siteCode, data])
  const rainCals = useRainCalendars(rainOn ? calendarSites.map(codeOfSite).filter((c): c is string => !!c) : [], rainRule)
  const dynCals = useDynamicCalendars(siteRules)
  const calendarOf = useCallback(
    // sites without a local calendar fall back to the shared quarters, not the Ethiopian bins
    (site: string) => {
      if (rainOn) return withNoWeather(rainCals.cals.get(codeOfSite(site) ?? '') ?? RAIN_PENDING)
      if (!isLocal) return sharedSeasons
      const code = codeOfSite(site)
      // a site's weather rule, then its own month bins, win over its published calendar
      const rule = code ? siteRules[code] : undefined
      if (rule) return withNoWeather(dynCals.cals.get(code!) ?? dynamicPlaceholder(rule))
      const own = code ? siteSeasons[code] : undefined
      if (own) return customSeasonMeta(own)
      return localSeasonsFor(site, data?.meta, code, code ? calVariants[code] : undefined) ?? MONTH_QUARTERS
    },
    [isLocal, data, sharedSeasons, calVariants, rainOn, rainCals, codeOfSite, siteSeasons, siteRules, dynCals]
  )
  const seasons = useMemo(
    () => isLocal
      ? calendarSites.flatMap((site) => calendarOf(site).map((se) => ({ ...se, site, name: qualifySeason(site, se.name, qualify) })))
      : sharedSeasons,
    [isLocal, calendarSites, calendarOf, qualify, sharedSeasons]
  )

  // month -> season for one site under the *currently selected* calendar, so
  // switching calendar re-labels every chart rather than needing a re-export
  // a calendar with day boundaries goes by the sampling date (lib/seasons seasonOfDate)
  const seasonOf = useCallback((site: string, month: number | null | undefined, fallback: string, date?: string | null) => {
    if (!month && !date) return fallback
    const cal = calendarOf(site)
    const se = seasonOfDate(date, month, cal)
    // a weather calendar that cannot place the filter says so, rather than keeping the exported season
    const name = se?.name ?? (isDatedCalendar(cal) ? NO_WEATHER : null)
    return name ? (isLocal ? qualifySeason(site, name, qualify) : name) : fallback
  }, [calendarOf, isLocal, qualify])
  const seasonForFilter = useCallback((r: FilterRow) => seasonOf(r.site, r.month, r.season, r.date), [seasonOf])

  const inRange = useCallback(
    (r: { date: string }) => !dateRange || (r.date >= dateRange[0] && r.date <= dateRange[1]),
    [dateRange]
  )

  // the reader's view (lib/viewFields): MAC, mass per filter, ratios; the drawer keeps the exported values
  const exportMac = data?.meta.mac_value ?? 10
  // Rows after the exclusion toggle and calendar relabel — the brush draws these.
  const joinedRows = useMemo(() => {
    // network rows get the PM10 marks the study table's rows got on load (lib/nonPm25)
    const base = netBase ? markNonPm25(netBase.rows, data?.nonPm25) : focusRows
    // the network's rows get their spline / VIBES FTIR EC too (focus rows already carry theirs)
    const rows = !baselines ? base : base.map((r) => {
      const b = baselines.rows[r.id]
      return b && r[FTIR_VARIANT.spline] === undefined ? { ...r, ...ftirVariants(b) } : r
    })
    // the weather fields ride on every row, so every chart and picker can use them
    const withWeather = !weather ? rows : rows.map((r) => {
      const w = weather.rows[r.id]
      return w ? { ...r, ...Object.fromEntries(weather.fields.map((f, i) => [f, w[i]])) } : r
    })
    // and the AERONET column over the same window
    const withAeronet = !aeronet ? withWeather : withWeather.map((r) => {
      const a = aeronet.rows[r.id]
      return a ? { ...r, ...Object.fromEntries(aeronet.fields.map((f, i) => [f, a[i]])) } : r
    })
    // so do the PMF source shares and dominant source, at the site the PMF solution covers (lib/pmfGroups)
    const withSections = !instrumentFields ? withAeronet : withAeronet.map(r => {
      const values = instrumentFields.rows[r.id]
      return values ? { ...r, ...Object.fromEntries(instrumentFields.fields.map((f, i) => [f, values[i]])) } : r
    })
    const withSources = withPmf(withSections, data?.pmf ?? null, pmfScheme)
    // the network rows carry the sampled volume, so each filter gets its HIPS optical depth and expected under-read
    return netBase ? withHipsLoading(withSources, exportMac) : withSources
  }, [netBase, focusRows, weather, aeronet, instrumentFields, data, pmfScheme, baselines, exportMac])
  // The PMF panels and their downloads read the worker result directly. Only expand it
  // into thousands of wide network rows for other charts, drawers and dependent ratios.
  const fixedFields = projecting && !openId && !openRec && !shownGroup &&
    !ratioView.all.some(d => fixed.extra?.fields.includes(d.num) || fixed.extra?.fields.includes(d.den))
    ? null : fixed.extra
  // A change of PMF weighting or flags must not repeat the network, weather and HIPS joins.
  const rawSourceRows = useMemo(() => !fixedFields ? joinedRows : joinedRows.map(r => {
    const values = fixedFields.rows[baseFilterId(r.id)]
    if (!values) return r
    const row = { ...r }
    fixedFields.fields.forEach((f, i) => { row[f] = values[i] })
    return row
  }), [joinedRows, fixedFields])
  // HIPS linearised (lib/hipsLinearise) needs each filter's sampled volume, which the network rows carry and the
  // bundled focus rows do not, so it applies on the network tabs; the other tabs stay as measured and say so
  const hipsOn = hipsCeiling !== null && net !== 'focus'
  // how dark each loaded site's filters are (the export's exclusions left out, as in the 11 Nov screen), and the
  // sites the view's scope covers: every site, those where the bend is expected, or those where it is seen
  const hipsExposure = useMemo(() => siteExposure(netBase ? rawSourceRows.filter((r) => !r.excluded && r.code).map((r) => ({ code: r.code as string, tau: r[HIPS_TAU] as number })) : []), [netBase, rawSourceRows])
  const hipsSites = useMemo(() => (hipsOn ? scopeSites(hipsScope, hipsExposure) : null), [hipsOn, hipsScope, hipsExposure])
  const viewOpts = useMemo(() => ({
    mac: mac ?? exportMac, exportMac, basis, ratios: ratioView.all, hipsCeiling: hipsOn ? hipsCeiling : null, hipsModel, hipsAlpha, hipsScope: hipsOn ? hipsScope : 'all' as const, hipsSites, hipsCut,
    units: { ...(netBase ? netBase.field_units : data?.meta.field_units ?? {}), ...(weather?.field_units ?? {}), ...(aeronet?.field_units ?? {}), ...(instrumentFields?.field_units ?? {}), ...(fixedFields?.field_units ?? {}), [FTIR_VARIANT.spline]: 'ug/m3', [FTIR_VARIANT.vibes]: 'ug/m3', [FTIR_VARIANT.anchored]: 'ug/m3', [FTIR_VARIANT.epo]: 'ug/m3' },
  }), [mac, exportMac, basis, hipsOn, hipsCeiling, hipsModel, hipsAlpha, hipsScope, hipsSites, hipsCut, ratioView, netBase, data, weather, aeronet, instrumentFields, fixedFields])
  const plainSourceRows = useMemo(() => viewRows(rawSourceRows, viewOpts), [rawSourceRows, viewOpts])
  const hipsIds = useMemo(() => hipsOn ? hipsScopeIds(rawSourceRows, viewOpts) : undefined, [hipsOn, rawSourceRows, viewOpts])
  // Hold MAC and mass basis constant for the before/after readout. Scrubbing τ changes
  // the contributing IDs and their corrections, never this uncorrected reference.
  const measuredBC = useMemo(() => {
    if (!inventory || !hipsOn || !netBase) return
    const byId = new Map<string, number>()
    for (const r of viewRows(rawSourceRows, { mac: mac ?? exportMac, exportMac, basis, units: netBase.field_units, ratios: [] })) {
      const bc = r[HIPS_BC]
      if (typeof bc === 'number' && Number.isFinite(bc)) byId.set(r.id, bc)
    }
    return byId
  }, [inventory, hipsOn, netBase, rawSourceRows, mac, exportMac, basis])
  const ecField = ftirBaseline === 'none' ? FTIR_EC : FTIR_VARIANT[ftirBaseline]
  // Match the displayed measurements before the dashboard's date, site and exclusion filters.
  // Keep the full source for the record drawer and for deciding which methods each site offers.
  const compare = !inventory ? 'Available' : comparison === 'Linearised only' && !hipsOn ? 'Matched' : comparison
  const comparisonRows = useMemo(() => compare === 'Available' ? plainSourceRows
    : matchedFilters(plainSourceRows, ecField, compare === 'Linearised only' ? hipsIds : undefined),
  [plainSourceRows, compare, ecField, hipsIds])
  // the site colours go on last, so a site pick repaints the rows without rebuilding them; the
  // lookups, counts and drawers (colours from meta.sites) take the rows unpainted
  const paint = netView?.paint
  const sourceRows = plainSourceRows
  // one or more of the export's exclusions in or out of view; all of them in is the same as excl=1
  const includeIds = useCallback((ids: string[], on: boolean) => {
    const all = (netView ? sourceRows : rawSourceRows).filter((r) => r.excluded).map((r) => r.id)
    const cur = new Set(includeExcluded ? all : inclIds)
    for (const id of ids) { if (on) cur.add(id); else cur.delete(id) }
    const allIn = all.length > 0 && all.every((id) => cur.has(id))
    setExclMode(allIn ? 'include' : includeExcluded ? exclOff.current : exclMode)
    setInclIds(allIn ? new Set() : cur)
  }, [netView, sourceRows, rawSourceRows, includeExcluded, exclMode, setExclMode, inclIds])
  const dashboardReferenceRows = useMemo(() => comparisonRows.map(r => ({ ...r, season: seasonForFilter(r) })), [comparisonRows, seasonForFilter])
  const paintedSourceRows = useMemo(() => (tab === 'meeting' || tab === 'calibration' || tab === 'dashboard' ? paintRows(sourceRows, paint) : sourceRows), [tab, sourceRows, paint])
  // a meeting page as presented: the reader's ratios, but MAC as exported and µg/m³
  const presentOpts = useMemo(() => ({ ...viewOpts, mac: exportMac, basis: 'conc' as const, hipsCeiling: null, hipsScope: 'all' as const, hipsSites: null }), [viewOpts, exportMac])
  const presentRows = useMemo(() => (tab === 'meeting' && presentation === 'presented' ? paintRows(viewRows(rawSourceRows, presentOpts), paint) : paintedSourceRows),
    [tab, presentation, rawSourceRows, presentOpts, paintedSourceRows, paint])
  const sourceById = useMemo(() => new Map(sourceRows.map((r) => [r.id, r])), [sourceRows])
  const plainBaseRows = useMemo(() => {
    if (!data) return []
    return comparisonRows
      .filter(exclIn)
      .map((r) => {
        const s = seasonForFilter(r)
        return s !== r.season ? { ...r, season: s } : r
      })
  }, [data, comparisonRows, exclIn, seasonForFilter])
  const baseRows = useMemo(() => paintRows(plainBaseRows, paint), [plainBaseRows, paint])
  // how many filters in view carry each ratio, for the pickers' counts and the dialog
  const inViewRows = useMemo(() => (netView ? baseRows.filter((r) => netView.chosenNames.has(r.site)) : baseRows), [baseRows, netView])
  const ratioCoverage = useMemo(() => Object.fromEntries(ratioFields.map((f) => [f, inViewRows.filter((r) => typeof r[f] === 'number').length])), [ratioFields, inViewRows])
  const countRatio = useCallback((d: RatioDef) =>
    inViewRows.filter((r) => typeof r[d.num] === 'number' && typeof r[d.den] === 'number' && r[d.den] !== 0).length, [inViewRows])
  const addRatio = useCallback((d: RatioDef) => setRatios((cur) => (cur.some((x) => ratioKey(x) === ratioKey(d)) || RATIO_PRESETS.some((x) => ratioKey(x) === ratioKey(d)) ? cur : [...cur, d])), [])
  const removeRatio = useCallback((f: string) => setRatios((cur) => cur.filter((x) => ratioKey(x) !== f)), [])
  const saveGrouping = useCallback((d: GroupingDef) => setGroupings((cur) => cur.some((x) => x.id === d.id) ? cur.map((x) => (x.id === d.id ? d : x)) : [...cur, d]), [])
  const removeGrouping = useCallback((id: string) => setGroupings((cur) => cur.filter((x) => x.id !== id)), [])

  // The season selection, kept only for seasons that exist under the current
  // calendar and sites; a selection that no longer names any season means "all".
  const seasonSel = useMemo(() => {
    if (!seasonsOn || !activeSeasons) return null
    const names = new Set(seasons.map((se) => se.name))
    const kept = new Set([...activeSeasons].filter((n) => names.has(n)))
    return kept.size === 0 || kept.size === names.size ? null : kept
  }, [seasonsOn, activeSeasons, seasons])

  // PMF groups under the chosen scheme; the calibration tab also offers "No PMF day",
  // since most Addis evaluation filters fall outside the 2023 PMF run
  const pmfGroupList = useMemo(() => pmfGroups(data?.pmf ?? null, pmfScheme, false), [data, pmfScheme])
  const pmfSel = useMemo(() => {
    if (!activePmf) return null
    const names = new Set(pmfGroupList.map((g) => g.name))
    const kept = new Set([...activePmf].filter((n) => names.has(n)))
    return kept.size === 0 || kept.size === names.size ? null : kept
  }, [activePmf, pmfGroupList])
  // the groups a row must fall in while the PMF filter is on (every source when none is narrowed);
  // "No PMF day" is never among them, so switching the filter on keeps only PMF-dated filters
  const pmfKeep = useMemo(
    () => (pmfOn ? pmfSel ?? new Set(pmfGroupList.map((g) => g.name)) : null),
    [pmfOn, pmfSel, pmfGroupList]
  )
  // on the chart tabs the PMF filter narrows only the PMF site's filters (by their dominant source);
  // other sites pass through untouched
  const pmfSite = data?.pmf?.site ?? null
  const chartPmf = chartTab && !!pmfKeep
  const inChartPmf = useCallback((r: FilterRow) => !chartPmf || (r.code !== pmfSite ? !pmfOnly : pmfKeep!.has(String(r[PMF_SOURCE] ?? NO_PMF))),
    [chartPmf, pmfSite, pmfKeep, pmfOnly])
  // Missing corrections do not change which method a site used, or make an SSR filter SSR-only.
  const lostHips = useMemo(() => hipsOn ? new Map(rawSourceRows
    .filter((r, i) => hasHips(r) && !hasHips(plainSourceRows[i])).map(r => [r.id, r])) : null, [hipsOn, rawSourceRows, plainSourceRows])
  const asSampled = useCallback((r: FilterRow) => lostHips?.get(r.id) ?? r, [lostHips])
  const inSsrOnly = useMemo(() => keepUnderSsr(ssrHide), [ssrHide])
  // Samples → filter set (lib/filterSet): the original study table's ids and the focus sites' codes
  const publishedIds = useMemo(() => new Set((data?.filters.rows ?? []).map((r) => r.id)), [data])
  const focusSiteCodes = useMemo(() => new Set((data?.meta.sites ?? []).map((s) => s.code)), [data])
  const isOutsidePublished = useCallback((id: string | null | undefined) => filterSet === 'pub' && outsidePublished(id, focusSiteCodes, publishedIds),
    [filterSet, focusSiteCodes, publishedIds])
  // the row filters share one predicate with the SSR switch, so every list below follows both
  const inSsr = useCallback((r: FilterRow) => inSsrOnly(asSampled(r)) && !isOutsidePublished(r.id), [inSsrOnly, isOutsidePublished, asSampled])
  // a site with PMF is among the picked ones: the chart tabs then offer the PMF section
  const pmfSiteInView = useMemo(() => !!pmfSite && baseRows.some((r) => r.code === pmfSite && (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site))),
    [pmfSite, baseRows, netView, activeSites])

  // the picked sites' SSR filters: the Samples panel offers to hide them only while there are any
  const ssrInView = useMemo(() => ssrCounts(baseRows.filter((r) => (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site))).map(asSampled)),
    [baseRows, netView, activeSites, asSampled])

  // the picked focus sites' filters under each filter set (Samples → filter set offers the switch while there are any)
  const focusInView = useMemo(() => {
    const inView = baseRows.filter((r) => focusSiteCodes.has(r.code) && (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site)))
    return { all: inView.length, pub: inView.filter((r) => publishedIds.has(r.id)).length }
  }, [baseRows, focusSiteCodes, publishedIds, netView, activeSites])

  // what the date brush draws: every filter except the date cut, so its range follows the picked sites
  const brushRows = useMemo(
    () => baseRows
      .filter((r) => !seasonSel || seasonSel.has(r.season))
      .filter((r) => (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site)))
      .filter(inChartPmf)
      .filter(inSsr)
      .filter((r) => !dropIds.has(r.id) && (!keepIds || keepIds.has(r.id))),
    [baseRows, seasonSel, activeSites, netView, dropIds, keepIds, inChartPmf, inSsr]
  )
  const rows = useMemo(
    () =>
      baseRows
        .filter(inRange)
        .filter((r) => !seasonSel || seasonSel.has(r.season))
        .filter((r) => (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site)))
        .filter(inChartPmf)
        .filter(inSsr)
        .filter((r) => !dropIds.has(r.id) && (!keepIds || keepIds.has(r.id))),
    [baseRows, inRange, seasonSel, activeSites, netView, dropIds, keepIds, inChartPmf, inSsr]
  )

  // the picked sites' filters before any of the cuts above, and those cuts one at a time in words
  // (charts/correlation/FilterAttrition): passing them all leaves exactly `rows`
  const beforeCuts = useMemo(() => tab !== 'correlation' ? NO_ROWS : paintRows(comparisonRows
    .filter((r) => (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site)))
    .map((r) => { const s = seasonForFilter(r); return s !== r.season ? { ...r, season: s } : r }), paint),
  [tab, comparisonRows, netView, activeSites, seasonForFilter, paint])
  const attritionCuts = useMemo<AttritionCut<FilterRow>[]>(() => [
    { key: 'dates', label: 'in the date range', keep: inRange },
    { key: 'seasons', label: 'in the picked seasons', keep: (r) => !seasonSel || seasonSel.has(r.season) },
    { key: 'pmf', label: 'in the PMF pick', keep: inChartPmf },
    { key: 'set', label: 'in the filter set and SSR pick', keep: inSsr },
    { key: 'export', label: 'not excluded in the export', keep: exclIn },
    { key: 'hand', label: 'not excluded by hand', keep: (r) => !dropIds.has(r.id) },
    { key: 'keep', label: 'among the filters kept', keep: (r) => !keepIds || keepIds.has(r.id) },
  ], [inRange, seasonSel, inChartPmf, inSsr, exclIn, dropIds, keepIds])

  // HIPS linearised: of the filters in view with HIPS, how many got a linearised value, how many sit at a site outside
  // the scope and stay as measured, and how many dropped out (no sampled volume, or past the ceiling); then the
  // sites in view on either side of the scope, darkest first
  const hipsView = useMemo<HipsViewState | undefined>(() => {
    if (!hipsOn) return undefined
    const sites = (netView?.chosen ?? []).flatMap((x) => { const e = hipsExposure.get(x.code); return e ? [{ name: x.name, underRead: e.underRead, on: !hipsSites || hipsSites.has(x.code), reading: siteReading(x.code)?.reading }] : [] })
      .sort((a, b) => b.underRead - a.underRead)
    return { scope: hipsScope, cut: hipsCut, model: hipsModel, ...hipsCounts(rawSourceRows, rows, viewOpts, hipsIds), sites }
  }, [hipsOn, hipsModel, hipsScope, hipsSites, hipsCut, hipsExposure, rawSourceRows, rows, viewOpts, hipsIds, netView])

  // Filters → excluded: Mark (lib/exclusionMode, lib/markedRows): the excluded filters the view would otherwise show
  // (same dates, seasons, sites, PMF and keep), for the point charts to draw as × beside `rows`, never in them
  const exclState = useMemo(() => ({ mode: exclMode, inclIds, dropIds, dropWhy }), [exclMode, inclIds, dropIds, dropWhy])
  const markedRows = useMemo(() => {
    if (exclMode !== 'mark' || !data) return NO_ROWS
    const out = comparisonRows.filter((r) => !exclIn(r) || dropIds.has(r.id)).map((r) => {
      const s = seasonForFilter(r)
      return s !== r.season ? { ...r, season: s } : r
    })
    return paintRows(out, paint)
      .filter(inRange)
      .filter((r) => !seasonSel || seasonSel.has(r.season))
      .filter((r) => (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site)))
      .filter(inChartPmf)
      .filter(inSsr)
      .filter((r) => !keepIds || keepIds.has(r.id))
  }, [exclMode, data, comparisonRows, exclIn, dropIds, seasonForFilter, paint, inRange, seasonSel, netView, activeSites, inChartPmf, inSsr, keepIds])
  // where a filter with no gallery row (a page's newer filters) sits under the Samples filters: the site pick, the
  // date range, the calendar and season chips, and the PMF pick (it has no PMF day, so it leaves the PMF site's view)
  const placeFilter = useCallback((site: string, code: string, date: string, month: number) => {
    if (!inRange({ date })) return null
    if (!(netView ? netView.chosenCodes.has(code) || netView.chosenNames.has(site) : !activeSites || activeSites.has(site))) return null
    if (chartPmf && (code === pmfSite || pmfOnly)) return null
    const season = seasonOf(site, month, '', date)
    return season && (!seasonSel || seasonSel.has(season)) ? season : null
  }, [inRange, netView, activeSites, chartPmf, pmfSite, pmfOnly, seasonOf, seasonSel])
  const knownFilter = useCallback((id: string) => sourceById.has(id) || sourceById.has(baseFilterId(id)), [sourceById])
  const markReason = useCallback((id: string) => {
    if (isOutsidePublished(id)) return OUTSIDE_PUBLISHED
    const r = sourceById.get(id) ?? sourceById.get(baseFilterId(id))
    if (r) return exclusionReason(r, exclState)
    // a PM10 filter with no gallery row (an export's own ids): out like ETAD-0248 (Include puts it back)
    const pm = nonPm25Reason(id, data?.nonPm25)
    if (pm) return exclusionReason({ id: baseFilterId(id), excluded: true, exclusion_reason: pm }, exclState)
    return exclusionReason({ id }, exclState) ?? exclusionReason({ id: baseFilterId(id) }, exclState)
  }, [sourceById, exclState, isOutsidePublished, data])
  // pages that draw a fixed export's own filters (the HIPS linearise table) keep those markReason leaves in
  const keepFilter = useCallback((id: string) => markReason(id) === null, [markReason])
  const samplesContext = useMemo(() => ({ ...gallerySamples, filterSet, keepFilter }), [gallerySamples, filterSet, keepFilter])

  // every filter of the sites in view, before the date, season and exclusion filters: what a site measured at
  // all, so the dashboard can tell a field the site never measured from one this view's filters leave out
  const measuredRows = useMemo(() => (tab !== 'dashboard' ? [] : paintedSourceRows.filter((r) => (netView ? netView.chosenNames.has(r.site) : !activeSites || activeSites.has(r.site))).map(asSampled)),
    [tab, paintedSourceRows, netView, activeSites, asSampled])

  // the Weather tab's site table can narrow the Filters panel's pick to one site (and put it back)
  const setSpartanPick = useCallback((codes: string[]) => setSpartanSel(codes), [])

  // PMF rows get the same calendar + season treatment as the filter rows, so
  // one season selection means the same thing on every tab.
  const pmfByDate = useMemo(() => pmfKeyByDate(data?.pmf ?? null), [data])
  const pmfLabelOfDate = useCallback(
    (d: string | null | undefined) => pmfLabel(data?.pmf ?? null, d ? pmfByDate.get(d.slice(0, 10)) : null, pmfScheme),
    [data, pmfByDate, pmfScheme]
  )

  const pmfRows = useMemo(() => {
    const src = data?.pmf?.rows ?? []
    return src
      .map((r) => ({ ...r, season: seasonOf(pmfSiteName, r.month, r.season, r.date) }))
      .filter((r) => !seasonSel || seasonSel.has(r.season))
      .filter((r) => !pmfKeep || pmfKeep.has(pmfLabel(data?.pmf ?? null, r.dominant_source, pmfScheme)))
  }, [data, seasonOf, pmfSiteName, seasonSel, pmfKeep, pmfScheme])

  const pinned: FilterRow | null = useMemo(
    () => {
      const raw = pinnedId && data ? sourceRows.find((r) => r.id === pinnedId) ?? data.filters.rows.find((r) => r.id === pinnedId) : null
      return raw ? { ...raw, season: seasonForFilter(raw) } : null
    },
    [pinnedId, data, sourceRows, seasonForFilter]
  )
  // filter ids the gallery knows, so calibration charts can open the drawer for Addis points
  const knownIds = useMemo(() => new Set([...(data?.filters.rows ?? []), ...sourceRows].map((r) => r.id)), [data, sourceRows])
  // sampling dates of the Addis evaluation filters the calibration runs score (the same set for every preset)
  const addisEvalDates = useMemo(
    () => data?.calibrationRuns?.runs.find((r) => r.target === 'addis')?.eval.date ?? [],
    [data]
  )
  const openRecord = useCallback((rec: FilterRecord) => {
    const id = baseFilterId(rec.id)
    const ticket = ++linkSeq.current
    setPinnedId(id)
    setOpenRec(rec)
    if (knownIds.has(id)) { setOpenId(id); setRecordLink(null); return }
    setOpenId(null)
    // until the lookup answers (and when it finds nothing) the drawer shows what the chart knows; what it finds
    // takes that drawer's place without sliding in again (`enter` below)
    const target = lookupTarget(id)
    if (!target) { setRecordLink(null); return }
    setRecordLink({ recId: id, status: 'loading', target })
    linkRecord(id).then((res) => {
      if (ticket !== linkSeq.current) return
      if (res.state === 'missing') { setRecordLink({ recId: id, status: 'missing', reason: res.reason, target }); return }
      if (res.state === 'pilot') { setRecordLink({ recId: id, status: 'pilot', record: res.record }); return }
      setRecordLink({ recId: id, status: 'linked', linked: res.linked })
      setOpenId(res.linked.rowId)
    }, (e: unknown) => {
      if (ticket === linkSeq.current) setRecordLink({ recId: id, status: 'missing', target, reason: `it could not be read (${e instanceof Error ? e.message : String(e)})` })
    })
  }, [knownIds])
  const linked = recordLink?.status === 'linked' ? recordLink.linked : null
  // the linked site's rows under the gallery's calendar, as the drawer's reference and its previous / next
  const linkedRows = useMemo(() => linked?.rows.map((r) => ({ ...r, season: seasonForFilter(r) })) ?? null, [linked, seasonForFilter])
  // where the open filter came from: the charts' rows, else the linked site's (only when the view does not carry it)
  const { openRow, openLinked } = useMemo(() => {
    const raw = openId && data ? rawSourceRows.find((r) => r.id === openId) ?? data.filters.rows.find((r) => r.id === openId) : null
    if (raw) return { openRow: { ...raw, season: seasonForFilter(raw) } as FilterRow, openLinked: false }
    const fromLink = openId ? linkedRows?.find((r) => r.id === openId) ?? null : null
    return { openRow: fromLink, openLinked: !!fromLink }
  }, [openId, data, rawSourceRows, seasonForFilter, linkedRows])

  // the charts' meta is rebuilt below on every render; shared with the last one, its unchanged
  // parts keep their identity and the charts' memos hold (lib/stable)
  const stable = useShared()
  if (error) {
    return (
      <Shell>
        <p style={{ color: 'var(--danger)', fontSize: 14 }}>
          Could not load the exported data: {error}
          <br />
          Run <code>python gallery/data/export_data.py</code> from the repo root, then reload.
        </p>
      </Shell>
    )
  }
  if (!data) return <Shell><p style={{ color: 'var(--ink-muted)' }}>Loading…</p></Shell>

  const { filters, meta: rawMeta, census, pmf } = data
  // Charts read meta.seasons for colours and ordering; hand them the active
  // calendar so the legends match what the subset bar says is in force.
  let meta = { ...rawMeta, season_conventions: conventions, seasons, season_convention: activeConvention,
    season_site: isLocal && calendarSites.length === 1 ? calendarSites[0] : undefined,
    // a network view hands the charts its own sites (the chosen ones), fields and units
    ...(netView ? { sites: netView.chosen, fields: netView.fields, field_units: netView.field_units, field_groups: netView.field_groups, coverage: netView.coverage } : {}) }
  // the ChemSpec carbon restates EC / OC (FTIR): keep the values in the rows, out of every picker
  meta.fields = meta.fields.filter((f) => !HIDDEN_DUPLICATES.includes(f))
  meta.field_groups = (meta.field_groups ?? []).map((g) => ({ ...g, fields: g.fields.filter((f) => !HIDDEN_DUPLICATES.includes(f)) })).filter((g) => g.fields.length)
  // each filter's HIPS loading (lib/viewFields withHipsLoading) joins the pickers where the rows carry a sampled volume
  const loadingPresent = netView ? Object.keys(HIPS_LOADING_UNITS).filter((f) => sourceRows.some((r) => typeof r[f] === 'number')) : []
  if (loadingPresent.length) {
    meta.fields = [...meta.fields, ...loadingPresent.filter((f) => !meta.fields.includes(f))]
    meta.field_units = { ...meta.field_units, ...HIPS_LOADING_UNITS }
    meta.field_groups = [...(meta.field_groups ?? []).filter((g) => g.label !== HIPS_LOADING_GROUP), { label: HIPS_LOADING_GROUP, fields: loadingPresent }]
  }
  // the weather fields join the pickers as their own group, after the measured ones
  if (weather) {
    const present = weather.fields.filter((f) => sourceRows.some((r) => typeof r[f] === 'number'))
    meta.fields = [...meta.fields, ...present.filter((f) => !meta.fields.includes(f))]
    meta.field_units = { ...meta.field_units, ...weather.field_units }
    meta.field_groups = [...(meta.field_groups ?? []).filter((g) => g.label !== WEATHER_GROUP), ...(present.length ? [{ label: WEATHER_GROUP, fields: present }] : [])]
  }
  // so do the AERONET fields, as a group of their own
  if (aeronet) {
    const present = aeronet.fields.filter((f) => sourceRows.some((r) => typeof r[f] === 'number'))
    meta.fields = [...meta.fields, ...present.filter((f) => !meta.fields.includes(f))]
    meta.field_units = { ...meta.field_units, ...aeronet.field_units }
    meta.field_groups = [...(meta.field_groups ?? []).filter((g) => g.label !== AERONET_GROUP), ...(present.length ? [{ label: AERONET_GROUP, fields: present }] : [])]
  }
  // and each compiled section's fields
  for (const extra of [instrumentFields, fixedFields]) {
    if (!extra) continue
    const present = extra.fields.filter((f) => sourceRows.some((r) => typeof r[f] === 'number'))
    meta.fields = [...meta.fields, ...present.filter((f) => !meta.fields.includes(f))]
    meta.field_units = { ...meta.field_units, ...extra.field_units }
    meta.field_groups = [...(meta.field_groups ?? []).filter((g) => g.label !== extra.group), ...(present.length ? [{ label: extra.group, fields: present }] : [])]
  }
  // the PMF source shares join the pickers as their own group where a site in view has PMF (lib/pmfGroups)
  const pmfPresent = pmfShareFields(pmf ?? null).filter((f) => sourceRows.some((r) => typeof r[f] === 'number'))
  if (pmfPresent.length) {
    meta.fields = [...meta.fields, ...pmfPresent.filter((f) => !meta.fields.includes(f))]
    meta.field_units = { ...meta.field_units, ...Object.fromEntries(pmfPresent.map((f) => [f, 'share'])) }
    meta.field_groups = [...(meta.field_groups ?? []).filter((g) => g.label !== PMF_GROUP), { label: PMF_GROUP, fields: pmfPresent }]
    meta.pmf_groups = pmfGroups(pmf ?? null, pmfScheme, true)
    meta.pmf_sources = (pmf?.sources ?? []).map((x) => ({ name: x.label, color: x.color }))
  }
  // the baseline variants are drawn but never offered in the pickers
  meta.field_units = { ...meta.field_units, [FTIR_VARIANT.spline]: 'ug/m3', [FTIR_VARIANT.vibes]: 'ug/m3', [FTIR_VARIANT.anchored]: 'ug/m3', [FTIR_VARIANT.epo]: 'ug/m3' }
  // the drawer compares a filter with exported reference populations, so it keeps the exported units
  const drawerMeta = stable('drawerMeta', { ...meta })
  // a linked filter is read against its own network: its sites, measurements and units
  const linkedMeta = linked ? stable('linkedMeta', { ...drawerMeta, sites: linked.sites, fields: linked.fields,
    field_units: { ...drawerMeta.field_units, ...linked.field_units }, field_groups: linked.field_groups }) : null
  // the reader's view (lib/viewFields): ratios join the pickers; µg/m³ becomes µg/filter in mass mode
  meta.fields = [...meta.fields, ...ratioFields.filter((f) => !meta.fields.includes(f))]
  meta.field_groups = [...meta.field_groups.filter((g) => g.label !== RATIO_GROUP), ...(ratioFields.length ? [{ label: RATIO_GROUP, fields: ratioFields }] : [])]
  meta.field_units = viewUnits({ ...viewOpts, units: meta.field_units })
  meta.coverage = { ...meta.coverage, ...ratioCoverage, ...Object.fromEntries(meta.fields.map(f => [f, measuredCount(rows, f)])) }
  meta.mac_value = viewOpts.mac
  meta.basis = basis
  meta.hips_ceiling = hipsOn ? hipsCeiling : null
  meta.hips_model = hipsOn ? hipsModel : null
  meta.hips_alpha = hipsOn && hipsModel === 'alpha' ? hipsAlpha : null
  meta = stable('meta', meta)
  const presentMeta = presentation === 'presented'
    ? stable('presentMeta', { ...meta, field_units: viewUnits({ ...presentOpts, units: drawerMeta.field_units }), mac_value: exportMac, basis: 'conc' as const, hips_ceiling: null, hips_model: null, hips_alpha: null })
    : meta
  const eff = (f: string) => f === FTIR_EC ? ecField : f
  const xEff = eff(xField), yEff = eff(yField), fieldEff = eff(field)

  const area = AREAS.find(a => a.tab === tab)
  const pageKey = tab === 'meeting' ? meeting : tab === 'availability' ? availView
    : isTopicTab(tab) ? experimentFor(tab, experiment) : sectionPage
  const current = area?.pages.find(p => p.key === pageKey) ?? area?.pages[0]
  const visit = (target: string, page?: string) => {
    openTab(target, undefined, page)
    window.scrollTo(0, 0)
  }
  const pickPmfSites = (codes: string[]) => { setNetwork('spartan'); setActiveSites(null); setSpartanSel(codes) }
  const titleParts = [current ? current.topic ?? current.label : null, current?.group, area?.label ?? TABS.find((t) => t.key === tab)?.label]
  const nav = (
    <nav className="nav" aria-label="Pages">
      <NavMenu groups={navGroups(tab, builderEnabled)} tab={tab} onPick={i => visit(i.tab, i.tab === tab && area ? current?.key : i.page)} />
    </nav>
  )
  const areaNav = area && current && <AreaHeader key={tab} area={area} current={current} onPage={key => visit(tab, key)} />

  // the Dashboard's header draws the common filters from the same state and actions (components/dashboard/DashHeader)
  let dashFilters: DashFilters | null = null
  const subset = (() => {
    if (tab === HUB_TAB || tab === 'custom' || tab === 'availability' || tab === 'census' || tab === 'baseline' || tab === 'similarity' || tab === 'meeting' || tab === 'blanks' || isTopicTab(tab) || tab === 'ml') return null
    const tabCaps = projecting ? CAPS.partOfWhole : CAPS[tab]
    const baseCaps = net === 'focus' ? tabCaps : { ...tabCaps, datasetLabel: net === 'improve' ? 'IMPROVE samples' : net === 'both' ? 'SPARTAN filters + IMPROVE samples' : 'SPARTAN filters', excluded: sourceRows.some((r) => r.excluded) }
    // the chart tabs offer the PMF section while a site with PMF is picked
    const caps = chartTab && pmfSiteInView ? { ...baseCaps, pmf: true } : baseCaps
    const pmfMode = tab === 'pmf' && !projecting
    const calMode = tab === 'calibration'
    // Counts are computed *before* the dimension's own filter is applied,
    // so a chip always shows what selecting it would give you.
    const pool: { season: string; site: string; pmf: string }[] = pmfMode
      ? (data.pmf?.rows ?? []).map((r) => ({ season: seasonOf(pmfSiteName, r.month, r.season, r.date), site: pmfSiteName, pmf: pmfLabel(data.pmf, r.dominant_source, pmfScheme) }))
      : calMode
        ? addisEvalDates.map((d) => ({ season: seasonOf(pmfSiteName, d ? Number(d.slice(5, 7)) : null, 'undated', d), site: pmfSiteName, pmf: pmfLabelOfDate(d) }))
        // hand exclusions count like any other filter, so the chips add up to what the charts draw
        : baseRows.filter(inRange).filter((r) => !dropIds.has(r.id) && (!keepIds || keepIds.has(r.id)))
          .map((r) => ({ season: r.season, site: r.site, pmf: r.code === pmfSite ? String(r[PMF_SOURCE] ?? NO_PMF) : OTHER_SITE }))
    const usePmf = pmfMode || calMode || (chartTab && pmfSiteInView)
    const inSeason = (r: { season: string }) => !seasonSel || seasonSel.has(r.season)
    const inPmf = (r: { pmf: string }) => !usePmf || !pmfKeep || (r.pmf === OTHER_SITE ? !pmfOnly : pmfKeep.has(r.pmf))
    // each dimension's chips count what selecting them would give under the *other* filters
    const seasonPool = pool.filter(inPmf)
    const sitePool = seasonPool.filter(inSeason)
    const pmfCounts: Record<string, number> = Object.fromEntries(pmfGroupList.map((g) => [g.name, 0]))
    for (const r of pool.filter(inSeason)) if (r.pmf in pmfCounts) pmfCounts[r.pmf] += 1

    const seasonCounts: Record<string, number> = {}
    for (const s of seasons) seasonCounts[s.name] = 0
    // count only the picked sites (a network view keeps every site's rows for the site list)
    const pickedSite = (site: string) => (netView ? netView.chosenNames.has(site) : !activeSites || activeSites.has(site))
    for (const r of seasonPool.filter((r) => pmfMode || calMode || pickedSite(r.site))) {
      if (r.season in seasonCounts) seasonCounts[r.season] += 1
    }
    const siteCounts: Record<string, number> = {}
    for (const n of siteNames) siteCounts[n] = 0
    for (const r of sitePool) if (r.site in siteCounts) siteCounts[r.site] += 1
    // the map and list picker: focus and SPARTAN sites are keyed by name, IMPROVE (loaded per site) by code
    const siteItems: SiteItem[] = net === 'focus'
      ? rawMeta.sites.map((x) => ({ key: x.name, label: x.name, aka: siteAka(x.name), sub: x.location, lat: x.lat, lon: x.lon, color: x.color, n: siteCounts[x.name] ?? 0, selected: !activeSites || activeSites.has(x.name) }))
      : (netView?.all ?? []).map((x) => {
        const on = netView!.chosenCodes.has(x.code)
        // a site in SPARTAN's index with no filters in the public release (Dhaka's CODC, Baltimore's USBA): listed,
        // greyed and last, rather than offered as if picking it would draw something
        const none = x.n_filters === 0 && !netView!.improveCodes.has(x.code)
        return { key: x.code, label: x.name, aka: siteAka(x.code, x.name), country: netView!.improveCodes.has(x.code) ? undefined : siteCountry(x.name, x.location), group: netView!.improveCodes.has(x.code) ? 'IMPROVE' : 'SPARTAN', sub: none ? `${x.code} · no public filters` : net === 'improve' ? x.location : x.code, lat: x.lat, lon: x.lon,
          color: on ? x.color : '#9aa5b1', n: net === 'improve' && !on ? x.n_filters : siteCounts[x.name] ?? 0, selected: on, disabled: none && !on }
      })

    const state: SubsetState = {
      pagePreset: openPreset && { label: openPreset.preset.label, at: sameSamples(samplesNow, openPreset.preset.samples) && !dropIds.size && !keepIds },
      // the Calibration tab linearises its saved runs itself, from each evaluation filter's Fabs and sampled volume
      basis, mac: viewOpts.mac, exportMac, hipsCeiling: hipsOn || tab === 'calibration' ? hipsCeiling : null, hipsView,
      hipsScope: tab === 'calibration' ? hipsScope : undefined,
      hipsNote: tab === 'calibration' ? 'The saved configurations follow it: the crossplot, the blind-half check and the cross-site transfer are fitted again on each filter\'s linearised HIPS. The grid keeps one fitted line per configuration and stays as measured.' : undefined,
      pmfNote: chartTab && pmfSiteInView ? (pmfOnly ? `Only ${pmf?.site_name ?? 'the PMF site'}'s filters with a PMF day (${pmf?.n ?? 0} days) are drawn; sites without PMF are hidden.` : `Narrows ${pmf?.site_name ?? 'the PMF site'}'s filters only (${pmf?.n ?? 0} PMF days); other sites are unaffected.`) + ' Each source\'s share is also a measurement (PMF sources), and the scatterplot can colour by PMF source (Colour → Value).' : undefined,
      pmfOnly,
      withVolume: basis === 'mass' ? [inViewRows.filter((r) => typeof r[VOLUME] === 'number').length, inViewRows.length] : undefined,
      convention: activeConvention,
      defaultConvention,
      seasons,
      activeSeasons: seasonSel ?? new Set(seasons.map((s) => s.name)),
      seasonCounts,
      sites: siteNames,
      activeSites: activeSites ?? new Set(siteNames),
      siteCounts,
      includeExcluded,
      exclMode,
      // the export's exclusions currently put back in view, all of them or picked one by one
      includedIds: (netView ? sourceRows : rawSourceRows).filter((r) => r.excluded && exclIn(r)).map((r) => r.id),
      // counted from the same rows the list under it shows (the export's count misses rows the app marks itself)
      nExcluded: (netView ? sourceRows : rawSourceRows).filter((r) => r.excluded).length,
      dateRange,
      xField,
      yField,
      field,
      axes,
      pinned,
      pinnedInSubset: !!pinned && rows.some((r) => r.id === pinned.id),
      shown: pmfMode ? pmfRows.length : calMode ? pool.filter(inSeason).filter(inPmf).length : rows.length,
      total: pmfMode ? (data.pmf?.n ?? 0) : calMode ? pool.length : netView ? sourceRows.length : filters.n,
      pmfScheme,
      pmfGroups: pmfGroupList,
      activePmf: pmfSel ?? new Set(pmfGroupList.map((g) => g.name)),
      seasonsOn,
      pmfOn,
      pmfCounts,
      ssr: ssrInView.any > 0 ? { mode: ssrHide, ...ssrInView } : undefined,
      filterSet: focusInView.all > 0 ? { mode: filterSet, ...focusInView } : undefined,
      network: net,
      chosenNetwork: network,
      dropped: dropIds.size,
      droppedList: [...dropIds].map((id) => {
        const r = sourceById.get(id)
        return { id, label: r ? `${r.site} · ${r.date}` : 'not in the current network', reason: dropWhy[id] ?? '' }
      }),
      // the repo's own exclusions (the export's `excluded` rows), with the reason it recorded
      excludedList: (netView ? sourceRows : rawSourceRows).filter((r) => r.excluded)
        .map((r) => ({ id: r.id, label: `${r.site} · ${r.date}`, reason: String(r.exclusion_reason ?? '') })),
      ftirBaseline,
      showFtirBaseline: [xField, yField, field].includes('EC (FTIR)'),
      kept: keepIds?.size ?? null,
      keptIds: keepIds ? [...keepIds] : [],
      networkLoading: netData.loading,
      networkError: netData.error,
      siteItems,
      siteLimitNote: net === 'improve' ? `${improveSites.length} of ${MAX_IMPROVE_SITES} IMPROVE sites`
        : net === 'both' && netView ? `${netView.chosen.length - improveSites.length} SPARTAN · ${improveSites.length}/${MAX_IMPROVE_SITES} IMPROVE` : undefined,
      // Addis's two Ethiopian calendars are its own switch and custom bins are each site's ✎, so the
      // picker leaves them out unless a link chose one
      calendarOptions: ['local', ...Object.keys(conventions)].filter((k) => !['dry_feb', 'belg_feb', 'custom', 'rain_rule'].includes(k) || k === activeConvention),
      customSeasons,
      rainRule,
      // sites in view whose sources disagree, with the calendar each is binned by
      calendarVariants: isLocal && !rainOn ? calendarSites.flatMap((site) => {
        const code = codeOfSite(site)
        const options = calendarVariants(site, code)
        return options && code && !siteSeasons[code] && !siteRules[code] ? [{ site, code, options, value: calVariants[code] ?? options[0].key }] : []
      }) : [],
      // every site's seasons, editable under the per-site calendar: the reader's, or its published ones to start from
      siteCalendars: isLocal && !rainOn ? calendarSites.flatMap((site) => {
        const code = codeOfSite(site)
        if (!code) return []
        const own = siteSeasons[code]
        const base = localSeasonsFor(site, data?.meta, code, calVariants[code]) ?? MONTH_QUARTERS
        // the references hold for the published calendar only, not the reader's own bins or rules
        const published = !own && !siteRules[code]
        const sources = published ? seasonSources(code, calVariants[code]) : []
        const weather = !siteRules[code] || dynCals.cals.has(code) ? undefined : dynCals.failed.has(code) ? 'unavailable' as const : 'loading' as const
        return [{ site, code, edited: !!own, rule: siteRules[code], weather, sources, note: published ? calendarNote(code) : undefined, seasons: own ?? base.map((se) => ({ name: bareSeasonName(se.name), months: se.months })) }]
      }) : [],
      sitesAtDefault: net === 'spartan' ? spartanSel === null : net === 'improve' ? improveSites.length > 0 : net === 'both' ? spartanSel === null && improveSites.length === 0 : !activeSites,
      allSitesSelected: hasSpartan(net) ? !!netView && netView.chosen.length - (net === 'both' ? improveSites.length : 0) === netView.nSpartan : !activeSites,
    }
    const actions: SubsetActions = {
      onBasis: setBasis,
      onPmfOnly: setPmfOnly,
      onSsr: setSsrHide,
      onFilterSet: setFilterSet,
      onMac: setMac,
      onHips: setHipsCeiling,
      onHipsScope: setHipsScope,
      onConvention: (v) => {
        setConvention(v)
        setActiveSeasons(null)
      },
      onToggleSeason: (name) => {
        const cur = new Set(seasonSel ?? seasons.map((s) => s.name))
        if (cur.has(name)) cur.delete(name)
        else cur.add(name)
        setActiveSeasons(cur.size === 0 || cur.size === seasons.length ? null : cur)
      },
      onToggleSeasons: (names) => {
        const cur = new Set(seasonSel ?? seasons.map((s) => s.name))
        const allOn = names.every((n) => cur.has(n))
        for (const n of names) if (allOn) cur.delete(n); else cur.add(n)
        setActiveSeasons(cur.size === 0 || cur.size === seasons.length ? null : cur)
      },
      onAllSeasons: () => setActiveSeasons(null),
      onPmfScheme: (v) => { setPmfScheme(v); setActivePmf(null) },
      onTogglePmf: (name) => {
        const cur = new Set(pmfSel ?? pmfGroupList.map((g) => g.name))
        if (cur.has(name)) cur.delete(name)
        else cur.add(name)
        setActivePmf(cur.size === 0 || cur.size === pmfGroupList.length ? null : cur)
      },
      onAllPmf: () => setActivePmf(null),
      onSeasonsOn: (v) => { setSeasonsOn(v); if (!v) setActiveSeasons(null) },
      onPmfOn: (v) => { setPmfOn(v); if (!v) setActivePmf(null) },
      // the sidebar ticks the box itself (SitePicker); the charts follow as a transition, which a
      // newer click interrupts, so clicking through sites stays responsive. Updates are functional
      // because a click can land while the previous pick is still rendering
      onToggleSite: (key) => startTransition(() => {
        // a site belongs to one network: IMPROVE codes load per site, SPARTAN codes go in spartanSel
        if (hasImprove(net) && netView?.improveCodes.has(key)) {
          setImproveSites((cur) => cur.includes(key) ? cur.filter((c) => c !== key) : cur.length >= MAX_IMPROVE_SITES ? cur : [...cur, key])
          return
        }
        if (hasSpartan(net) && netView) {
          const spAll = netView.all.filter((x) => !netView.improveCodes.has(x.code)).map((x) => x.code)
          const focusCodes = data?.meta.sites.map((x) => x.code) ?? []
          setSpartanSel((sel) => {
            const cur = new Set(sel === null ? focusCodes : sel === 'all' ? samplingCodes ?? spAll : sel)
            if (cur.has(key)) cur.delete(key)
            else cur.add(key)
            return cur.size === spAll.length ? 'all' : [...cur]
          })
          return
        }
        if (hasSpartan(net)) return
        setActiveSites((sel) => {
          const cur = new Set<string>(sel ?? siteNames)
          if (cur.has(key)) cur.delete(key)
          else cur.add(key)
          return cur.size === 0 || cur.size === siteNames.length ? null : cur
        })
      }),
      onAllSites: () => startTransition(() => {
        if (inventory) setSampling('All')
        if (hasSpartan(net)) setSpartanSel('all')
        else setActiveSites(null)
      }),
      // "Deselect all" empties the pick: the charts show nothing until sites are chosen again
      onClearSites: () => startTransition(() => {
        if (hasImprove(net)) setImproveSites([])
        if (hasSpartan(net)) setSpartanSel([])
        if (net === 'focus') setActiveSites(null)
      }),
      onFocusSites: () => startTransition(() => setSpartanSel(null)),
      onFtirBaseline: setFtirBaseline,
      onCustomSeasons: (v) => { setCustomSeasons(v); setActiveSeasons(null) },
      onRainRule: (v) => { setRainRule(v); setActiveSeasons(null) },
      // the default calendar is left out of the link
      onSiteRule: (code, rule) => {
        setSiteRules((cur) => { const next = { ...cur }; if (rule) next[code] = rule; else delete next[code]; return next })
        setActiveSeasons(null)
      },
      onSiteSeasons: (code, bins) => {
        setSiteSeasons((cur) => { const next = { ...cur }; if (bins) next[code] = bins; else delete next[code]; return next })
        setActiveSeasons(null)
      },
      onCalendarVariant: (code, key, isDefault) => {
        setCalVariants((cur) => { const next = { ...cur }; if (isDefault) delete next[code]; else next[code] = key; return next })
        setActiveSeasons(null)
      },
      onDropIds: dropFilters,
      // keeping again narrows the kept set to filters in both brushes
      onKeepIds: keepFilters,
      onRestoreIds: restoreFilters,
      onClearDrop: () => setDropIds(new Set()),
      onDropReason: (id: string, reason: string) => setDropWhy((cur) => ({ ...cur, [id]: reason })),
      onClearKeep: () => setKeepIds(null),
      onNetwork: (n) => {
        // turning a network on or off keeps the other network's pick
        if (!hasSpartan(n)) setSpartanSel(null)
        if (!hasImprove(n)) setImproveSites([])
        setNetwork(n)
        // each network opens on its own natural pair (focus: HIPS BC vs FTIR EC; IMPROVE: HIPS BC vs TOR EC)
        setXField(NETWORK_DEFAULTS[n].x)
        setYField(NETWORK_DEFAULTS[n].y)
        setField(NETWORK_DEFAULTS[n].field)
        setActiveSites(null)
        setActiveSeasons(null)
        setConvention(null)
        setPinnedId(null)
      },
      onIncludeExcluded: (v) => { setExclMode(v ? 'include' : exclOff.current); setInclIds(new Set()) },
      onExclMode: (m) => { setExclMode(m); if (m === 'include') setInclIds(new Set()) },
      onIncludeIds: includeIds,
      onDateRange: setDateRange,
      onXField: chooseX,
      onYField: chooseY,
      onField: setField,
      onAxes: setAxes,
      onUnpin: dismissSample,
      onOpenPinned: () => pinnedId && setOpenId(pinnedId),
      onReset: () => {
        if (inventory) setComparison('Available')
        setActiveSeasons(null)
        setActiveSites(null)
        setSpartanSel(null)
        setDropIds(new Set())
        setKeepIds(null)
        if (net === 'improve') setImproveSites([])
        setActivePmf(null)
        setSeasonsOn(true)
        setPmfOn(false)
        setSsrHide('')
        setFilterSet('all')
        setDateRange(null)
        setExclMode('hide')
        setInclIds(new Set())
        setConvention(null)
        // a page with a preset resets to it
        if (openPreset) applySamples(sampleParams(openPreset.preset.samples))
      },
    }
    if (tab === 'dashboard') dashFilters = { state, actions, brushRows, setHipsCutText, compare, setComparison, measuredBC,
      sampling: inventory && { ...inventory, value: sampling, set: setSampling } }
    return <SubsetBar meta={meta} caps={caps} brushRows={brushRows} state={state} actions={actions} />
  })()

  return (
    <SpartanDataProvider value={{ active: hasSpartan(net), codes: netView?.chosen.filter(s => !netView.improveCodes.has(s.code)).map(s => s.code) ?? [],
      loading: netData.loading, error: netData.error, sites: netData.data?.publicStatus ?? [] }}>
    <HeaderNavProvider tabs={navTabs} meetings={MEETINGS} open={openTab}>
    <ExperimentProvider studies={studies} tab={tab} page={current?.key}
      record={INVESTIGATION_HISTORY?.records.length === 1 ? INVESTIGATION_HISTORY.records[0] : undefined}>
    <RegressionProvider methods={estimators} setMethods={setEstimators} showCI={showCI} setShowCI={setShowCI}>
    <PrefsProvider>
    <SingleViewProvider on={singleOn} setOn={setSingleOn} available={tab !== 'dashboard' && tab !== 'builder'} page={`${tab}/${current?.key ?? ''}`}>
    {/* Panel axes for every multi-panel crossplot (lib/panelAxes): shared by the charts that actually draw panels */}
    <PanelAxesProvider value={axes.panels ?? 'Shared'} onChange={(panels) => setAxes((a) => ({ ...a, panels }))}>
    <ExportSitesProvider seasons={meta.seasons} sites={[...new Map([...rawMeta.sites, ...meta.sites].map(s => [s.code, s])).values()]}>
    <PageTitle parts={titleParts} />
    {isEmbedChart() && <EmbedExportBridge />}
    <FixedPmfContext.Provider value={fixed}>
    <HighlightProvider pinnedId={pinnedId} setPinned={setPinnedId} openSample={openSample} openRecord={openRecord} onDismiss={dismissSample}>
    {/* hand edits hold on every tab: each chart that draws a filter leaves the excluded ones out */}
    <PageSidebarProvider>
    {/* "Define a ratio…" in every field picker (components/RatioDialog) */}
    <RatiosProvider meta={meta} presets={ratioView.presets} custom={ratios} onAdd={addRatio} onRemove={removeRatio} count={countRatio}>
    {/* "New grouping…" in the charts that split or colour by a grouping (components/GroupingDialog) */}
    <GroupingsProvider meta={meta} rows={rows} list={groupings} onSave={saveGrouping} onRemove={removeGrouping}>
    {/* the MAC every chart reads (lib/mac useMac): the reader's, or the export's on a meeting page as presented */}
    <MacProvider mac={tab === 'meeting' && presentation === 'presented' ? exportMac : viewOpts.mac} exportMac={exportMac} lambda10={data?.calibration?.deming_lambda_mac10 ?? LAMBDA_10}>
    {/* the HIPS view for pages that draw HIPS from their own exports, and which Plot settings the open page reads (lib/plotUse) */}
    <PlotUseProvider hips={{ ceiling: tab === 'meeting' && presentation === 'presented' ? null : hipsCeiling, model: hipsModel, alpha: hipsAlpha, scope: hipsScope, cut: hipsCut }}>
    <FilterEditsProvider enabled dropped={dropIds} kept={keepIds}
      onDrop={dropFilters} onKeep={keepFilters} onRestore={restoreFilters} group={group} onGroup={setGroup}>
    {/* Filters → excluded: Mark — the excluded filters in view, drawn as × by the point charts, counted by none */}
    <MarkedRowsProvider mode={exclMode} rows={markedRows} reasonOf={markReason} known={knownFilter} place={placeFilter}>
      {openRow && (
        <SampleDrawer
          row={openRow}
          seasonOf={seasonOf}
          allRows={openLinked && linkedRows ? linkedRows : rawSourceRows.some((r) => r.id === openRow.id) ? rawSourceRows : filters.rows}
          meta={openLinked && linkedMeta ? linkedMeta : drawerMeta}
          studyRows={filters.rows}
          xField={xField}
          yField={yField}
          focusField={field}
          // a linked filter stays pinned under the id its chart knows (improve:<FilterId>)
          pinned={pinnedId === openRow.id || (!!linked && linked.rowId === openRow.id && pinnedId === linked.recId)}
          enter={!openLinked}
          onPin={(id) => id === null ? dismissSample() : setPinnedId(id)}
          onOpen={openSample}
          onFixedPmf={fixed.run?.byId.has(baseFilterId(openRow.id)) ? () => {
            dismissSample()
            setPinnedId(baseFilterId(openRow.id))
            setPmfView('fixed')
            visit('pmf')
          } : undefined}
          onClose={dismissSample}
          context={openRec}
          // whether the charts draw this filter, and the one action that flips it; a linked IMPROVE filter has none:
          // the page that opened it draws it under its improve: id, which a hand exclusion of the row would not reach
          exclusion={openLinked && linked?.network === 'IMPROVE' ? undefined : (() => {
            const id = openRow.id
            if (openRow.excluded) return exclIn(openRow)
              ? { state: 'export-in' as const, toggle: () => includeIds([id], false) }
              : { state: 'export-out' as const, toggle: () => includeIds([id], true) }
            return dropIds.has(id)
              ? { state: 'hand' as const, toggle: () => restoreFilters(new Set([id])) }
              : { state: 'in' as const, toggle: () => dropFilters(new Set([id])) }
          })()}
        />
      )}
      {!openRow && openRec && recordLink?.status === 'pilot' && recordLink.recId === baseFilterId(openRec.id)
        ? <PilotDrawer record={recordLink.record} context={openRec} onClose={dismissSample} enter={false} />
        : !openRow && openRec && <RecordDrawer rec={openRec} onClose={dismissSample}
          lookup={recordLink && recordLink.recId === baseFilterId(openRec.id) && (recordLink.status === 'loading' || recordLink.status === 'missing') ? recordLink : null} />}
      {!openRow && !openRec && shownGroup && <GroupDrawer group={shownGroup} byId={sourceById} meta={meta}
        fields={tab === 'correlation' ? [xField, yField] : [field]} onClose={() => setGroup(null)} />}
      {/* the address is set in the click, not after an await: a window opened later counts as a popup and is blocked */}
      {isEmbed() && !isEmbedChart() && <a className="embed-open" href="#" target="_blank" rel="noopener" onClick={(e) => { e.currentTarget.href = viewHref(currentView()) }}>Open in the gallery ↗</a>}
      {chartTab && <BrushBar onKeep={keepFilters} onDrop={dropFilters} />}
      <GallerySamplesProvider value={samplesContext}>
      <Shell nav={nav} areaNav={areaNav} dash={tab === 'dashboard'} onDash={toggleDash} editsBadge={!subset}>
        {/* tabs without the Filters panel: a sidebar for the page's own controls, with the fits where the page fits */}
        {subset ?? ((tab === 'baseline' || tab === 'blanks' || tab === 'meeting' || isTopicTab(tab) || tab === 'similarity' || tab === 'ml')
          && <PageSidebar fits={tab === 'baseline' || meeting === 'followup' && tab === 'meeting'}
            filterSet={tab === 'similarity' || tab === 'blanks' ? undefined : {
              value: filterSet, onChange: setFilterSet,
              note: tab === 'meeting' && presentation === 'presented' ? 'As presented keeps each figure\'s exported filters; switch the meeting figures to Exploring to apply this.' : undefined,
            }}
            label={tab === 'similarity' ? 'Target' : undefined}
            // the tabs whose charts read HIPS BC get the MAC on a Plot tab, as the Samples-panel tabs do
            mac={tab === 'ml' || isTopicTab(tab) || tab === 'meeting' ? {
              value: viewOpts.mac, exportMac, onMac: setMac,
              note: tab === 'meeting' && presentation === 'presented' ? `As presented draws the export's MAC (${exportMac}); switch the meeting figures to Exploring to use this one.` : undefined,
              hipsCeiling, onHips: setHipsCeiling, hipsScope, onHipsScope: setHipsScope,
            } : undefined} />)}
        {netData.error && chartTab && <div className="network-data-error" role="alert"><strong>The selected network data could not be loaded.</strong> {netData.error}
          <button className="btn" type="button" onClick={() => setNetwork('focus')}>Open bundled focus sites</button></div>}
        <LinkProblem />
        {current?.title && <ExplainOnly><p className="area-description">{current.title}</p></ExplainOnly>}
        {tab === 'custom' && <SectionPage sec={sec} setSec={setSec} isTab={isOpenable} />}
        {tab === HUB_TAB && <InvestigationsPage studyCount={studies.length} areas={HUB_AREAS} history={INVESTIGATION_HISTORY} questionRecords={research.questionRecords} canOpen={isOpenable} onOpen={(t, p) => visit(t, p ?? AREAS.find((a) => a.tab === t)?.pages[0]?.key)} />}
        {tab === 'availability' && <DataAvailabilityPage />}
        {tab === 'builder' && <ChartBuilderPage rows={rows} meta={meta} enabled={builderEnabled} />}
        {tab === 'census' && <CensusPage census={census} />}
        {tab === 'similarity' && <SimilarityPage />}
        {tab === 'meeting' && <PresentationProvider mode={presentation} set={setPresentation}>
          <SampleControls><Row label="Meeting figures">
            <PresentationSwitch ignored={dropIds.size + (keepIds ? 1 : 0)} viewChanged={viewOpts.mac !== exportMac || basis !== 'conc'} />
          </Row></SampleControls>
          {meeting === 'followup' ? <MeetingFollowupPage galleryRows={filters.rows} galleryMeta={data.meta} viewRows={presentRows} viewMeta={presentMeta} />
            : meeting === 'satoshi' ? <SatoshiFollowupPage />
            : meeting === 'hips-linearise' ? <HipsLinearisePage />
            : meeting === 'hips-parts' ? <HipsPartsPage />
            : meeting === 'hips-story' ? <HipsStoryPage />
            : meeting === 'hips-checks' ? <HipsChecksPage />
            : meeting === 'hips-warren' ? <HipsWarrenPage />
            : <MeetingSpecPage key={meeting} spec={SPEC_MEETINGS.find((m) => m.id === meeting) ?? SPEC_MEETINGS[0]} />}
        </PresentationProvider>}
        {tab === 'blanks' && <BlanksPage />}
        {isTopicTab(tab) && <ExperimentalPage experiment={experimentFor(tab, experiment)} />}
        {tab === 'baseline' && (calibrationLoading ? <p>Loading calibration data…</p> : <BaselineComparisonPage mac={viewOpts.mac} demingLambda={demingLambda(viewOpts.mac, data.calibration?.deming_lambda_mac10 ?? LAMBDA_10)} />)}
        {tab === 'calibration' && (calibrationLoading ? <p>Loading calibration data…</p> : <CalibrationPage calib={data.calibration} runs={data.calibrationRuns} hips={{ ceiling: hipsCeiling, model: hipsModel, alpha: hipsAlpha, scope: hipsScope, cut: hipsCut }} meta={drawerMeta} galleryRows={paintedSourceRows} sourceRows={rawSourceRows} galleryMeta={meta} knownIds={knownIds} seasonSel={seasonSel} pmfSel={pmfKeep} pmfLabelOfDate={pmfLabelOfDate} />)}
        {tab === 'dashboard' && <DashboardPage dash={dash} setDash={setDash} filters={dashFilters} onScope={setDashScope} onPickSite={pickDashSite} display={<DisplayToggles />}
          data={{ rows, measured: measuredRows, referenceRows: dashboardReferenceRows, meta, axes,
            compareSites: dashFilters?.sampling ? (codes) => { setDashScope('sites'); setSpartanSel(codes) } : undefined,
            provenance: { generated: data.filters.generated, source: data.filters.source, mac: viewOpts.mac, basis, baseline: ftirBaseline, calendar: convention, estimators, sourceMode: spartanSource.source, network: net, publicSources: netData.data?.publicStatus ?? [] },
            calibrationLoading, calibrationError, retryCalibration, requireCalibration: () => setDashboardCalibration(true), pmf: pmf ?? null, pmfRows, eff, defaults: { x: xField, y: yField, field }, openSite: openDashSite, pmfLabelOfDate,
            calibration: data.calibrationRuns ? { runs: data.calibrationRuns, lambda10: data.calibration?.deming_lambda_mac10 ?? LAMBDA_10, knownIds, galleryRows: paintedSourceRows, sourceRows: rawSourceRows, galleryMeta: meta, meta: drawerMeta } : null }} />}
        <AxisFieldsProvider meta={meta} value={axisValues} set={setAxisField}>
        {tab === 'correlation' && (
          <>
            <Scatterplot rows={rows} meta={meta} xField={xEff} yField={yEff} axes={axes} />
            <DensityHexbin rows={rows} meta={meta} xField={xEff} yField={yEff} axes={axes} />
            <ConnectedScatter rows={rows} meta={meta} xField={xEff} yField={yEff} axes={axes} />
            <SplitFit rows={rows} meta={meta} xField={xEff} yField={yEff} />
            <Correlogram rows={rows} meta={meta} />
            <SpeciesGraph rows={rows} meta={meta} />
            <AvailabilityHeatmap rows={rows} meta={meta} xField={xEff} yField={yEff} />
            <FilterAttrition rows={beforeCuts} cuts={attritionCuts} meta={meta} xField={xEff} yField={yEff} />
          </>
        )}
        {tab === 'distribution' && (
          <>
            <DistributionPanel rows={rows} meta={meta} field={fieldEff} />
            <Histogram rows={rows} meta={meta} field={fieldEff} />
            <Ridgeline rows={rows} meta={meta} field={fieldEff} />
          </>
        )}
        {tab === 'evolution' && (
          <>
            <Timeseries rows={rows} meta={meta} field={fieldEff} />
            <MonthlyBand rows={rows} meta={meta} field={fieldEff} />
            <SeasonalClock rows={rows} meta={meta} field={fieldEff} />
            <MonthlyHeatmap rows={rows} meta={meta} field={fieldEff} />
          </>
        )}
        {tab === 'ranking' && (
          <>
            <CorrelationRanking rows={rows} meta={meta} target={fieldEff} />
            <NetworkRankPlacement rows={rows} meta={meta} field={fieldEff} improveCodes={netView?.improveCodes} />
            <SiteRank rows={rows} meta={meta} field={fieldEff} />
            <Barplot rows={rows} meta={meta} field={fieldEff} />
            <SiteRadar rows={rows} meta={meta} />
            <ParallelCoordinates rows={rows} meta={meta} />
          </>
        )}
        {tab === 'partOfWhole' && <><CompositionTreemap rows={rows} meta={meta} /><FunctionalGroups rows={rows} meta={meta} /></>}
        {tab === 'weather' && <WeatherPage rows={rows}
          meta={meta} field={fieldEff} xField={xEff} yField={yEff} axes={axes} setField={setField} pmfLabelOfDate={pmfLabelOfDate} />}
        {SECTION_TABS.has(tab) && (() => {
          const T = SECTION_TABS.get(tab)!
          return <T.Page rows={rows} meta={meta} field={fieldEff} xField={xEff} yField={yEff} axes={axes} setField={setField}
            picked={netView?.chosenCodes ?? new Set()} onPick={hasSpartan(net) ? setSpartanPick : undefined}
            page={T.pages.some((p) => p.key === sectionPage) ? sectionPage : defaultPage(T.pages)} onPage={setSectionPage} />
        })()}
        {tab === 'aeronet' && <AeronetPage rows={rows} picked={netView?.chosenCodes ?? new Set()} onPick={hasSpartan(net) ? setSpartanPick : undefined}
          meta={meta} field={fieldEff} axes={axes} setField={setField} />}
        </AxisFieldsProvider>
        {tab === 'map' && <SiteBubbleMap rows={rows} meta={meta} field={fieldEff} />}
        {tab === 'map' && <SpartanCompositionMap />}
        {tab === 'flow' && <MethodSankey rows={rows} meta={meta} />}
        {tab === 'pmf' && <PmfBar view={pmfView} onView={setPmfView} />}
        {projecting && <PmfAreaContext.Provider value>
          {pmfView === 'questions' && <PmfQuestions onFilter={id => {
            if (!rows.some(r => r.id === id)) pickPmfSites([id.slice(0, 4)])
            setPinnedId(id)
          }} />}
          {pmfView === 'network' && <NetworkPmf meta={meta} />}
          {pmfView === 'replication' && <AddisReplay />}
          {pmfView === 'filters' && <><FilterWall /><FilterMap /><SootDays /><FactorTies /><SmokeNight /><SmokeRose /><SmokeMixer /></>}
          {pmfView === 'reading' && <><Ingredients /><BandSkill /><Gypsum /></>}
          {pmfView === 'smoke' && <><WoodSmoke /><AddisMonths /><SmokeShapes /></>}
          {pmfView === 'fixed' && <>
            <FixedProfiles rows={rows} meta={meta} loading={netData.loading} onSites={pickPmfSites}
              onChart={(target, field) => {
                if (target === 'correlation') { setXField('HIPS BC'); setYField(field) }
                else setField(field)
                visit(target)
              }} />
            {fixed.run && <>
              <h2 className="pmf-section">Across sites</h2>
              <FixedCoverage rows={rows} onInspect={inspectProfile} />
              <FixedTransfer rows={rows} meta={meta} onAll={() => pickPmfSites(fixed.codes)} onInspect={inspectProfile} />
              <SitePmf rows={rows} meta={meta} onAll={() => pickPmfSites(fixed.codes)}
                onPlot={field => { setXField('Addis residual (paired)'); setYField(field); visit('correlation') }} />
            </>}
          </>}
        </PmfAreaContext.Provider>}
        {tab === 'pmf' && !projecting &&
          (pmf ? (
            // the stack (its View 'by season' is the former Source apportionment by season), then coverage and dominance
            <><SourceStack pmf={pmf} rows={pmfRows} fieldRows={sourceRows} meta={meta} /><PmfDiagnostics pmf={pmf} rows={pmfRows} fieldRows={sourceRows} meta={meta} /></>
          ) : (
            <p style={{ fontSize: 13, color: 'var(--ink-muted)' }}>
              No PMF solution exported. Run <code>python gallery/data/export_data.py</code> with the ETAD factor CSVs present.
            </p>
          ))}
      </Shell>
      </GallerySamplesProvider>
    </MarkedRowsProvider>
    </FilterEditsProvider>
    </PlotUseProvider>
    </MacProvider>
    </GroupingsProvider>
    </RatiosProvider>
    </PageSidebarProvider>
    </HighlightProvider>
    </FixedPmfContext.Provider>
    </ExportSitesProvider>
    </PanelAxesProvider>
    </SingleViewProvider>
    </PrefsProvider>
    </RegressionProvider>
    </ExperimentProvider>
    </HeaderNavProvider>
    </SpartanDataProvider>
  )
}

/** `editsBadge`: show the hand edits in the header, for tabs without the Filters panel that lists them */
/** `dash`: the Dashboard, full width, its options in the header (pages/DashboardPage portals them into #dash-bar) */
/** `onDash`: the header's Dashboard button, which opens it and, clicked again, returns to the page before */
function Shell({ children, nav, areaNav, editsBadge = false, dash = false, onDash }: { children: React.ReactNode; nav?: React.ReactNode; areaNav?: React.ReactNode; editsBadge?: boolean; dash?: boolean; onDash?: () => void }) {
  // every tab shares one width (styles.css .container), so the header and the cards line up and nothing
  // shifts between tabs; the long research tabs keep room for their table-of-contents column
  const container = dash ? 'container dash' : 'container'
  // the sticky header's height, for what sticks under it (a chart's options column, styles.css --header-h)
  const headerH = useHeaderHeight()
  useEffect(() => { document.documentElement.style.setProperty('--header-h', `${headerH}px`) }, [headerH])
  return (
    <>
      <header className="app-header" data-tv="hide">
        <div className={container}>
          <div className="app-title-row">
            <h1 className="app-title">Air Gallery</h1>
            {editsBadge && <HandEditsBadge />}
            {nav ?? <span className="nav" />}
            {dash && <div id="dash-bar" className="dash-bar-slot" />}
            <HeaderTools dash={dash} onDash={onDash} />
          </div>
          {areaNav}
        </div>
      </header>
      <div className={container} data-single-root><SingleFit>{children}</SingleFit></div>
    </>
  )
}

/** Explain toggle (absent in public builds, see lib/prefs) and the Views menu (presets, saved views, share and embed).
 *  `dash`: the Dashboard is the open tab */
function HeaderTools({ dash = false, onDash }: { dash?: boolean; onDash?: () => void }) {
  return (
    <span className="header-tools">
      <span className="header-display"><DisplayToggles /></span>
      {onDash && <DashboardButton open={dash} onToggle={onDash} />}
      <CommandPaletteButton />
      <UndoToast />
      {/* on a phone these two fold into the ⋯ menu, with the display toggles */}
      <span className="header-wide"><GlossaryButton /><SectionsMenu /><ViewsMenu /></span>
      <HeaderMore display={<DisplayToggles />} />
    </span>
  )
}

/** Opens the Dashboard (it is not in the Charts menu); lit while it is open, and a second click returns to the page before.
 *  Absent from builds without it. */
function DashboardButton({ open, onToggle }: { open: boolean; onToggle: () => void }) {
  const nav = useHeaderNav()
  if (!nav?.tabs.some((t) => t.key === 'dashboard')) return null
  return <button type="button" className={`btn quiet icon-btn${open ? ' on' : ''}`} aria-label="Dashboard" aria-pressed={open} onClick={onToggle}
    title={open ? 'Dashboard (open): click to go back to the page you were on' : 'Dashboard: your own page of gallery charts, add, arrange and size tiles'}>
    <DashboardIcon />
  </button>
}

/** Readable text, Explain, the sections list: in the header, or in its ⋯ menu on a phone (components/HeaderMore) */
function DisplayToggles() {
  return (
    <>
      <DisplayControls />
      <SingleViewToggle icon={<SingleChartIcon />} />
      <TocToggle />
    </>
  )
}

/** Show or hide the "On this tab" contents sidebar (components/PageToc), on tabs that have one. */
function TocToggle() {
  const nav = useHeaderNav()
  if (!nav?.tocPresent) return null
  return <button type="button" className={`btn quiet icon-btn${nav.tocShown ? ' on' : ''}`} aria-pressed={nav.tocShown} aria-label="Sections on this tab"
    onClick={() => nav.setTocShown(!nav.tocShown)}
    title={nav.tocShown ? 'Hide the list of sections and give charts the full width' : 'Show the list of sections on this tab'}>
    <SidebarIcon />
  </button>
}

/**
 * The sidebar of a tab without the Filters panel: the page's own controls (lib/pageSidebar), and the fits where it draws them.
 * `label` names it for what it holds (the Similarity tab's is its Target); the page's tab note (SidebarControls `tabNote`)
 * sits under the name on the edge tab.
 */
function PageSidebar({ fits, label, mac, filterSet }: {
  fits: boolean; label?: string
  /** Samples → filter set (lib/filterSet), the same switch the Samples panel has; the page's own exports decide what it can change */
  filterSet?: { value: FilterSet; onChange: (v: FilterSet) => void; note?: string }
  /** the gallery's MAC and HIPS view: given, the sidebar has a Plot tab beside the page's own controls, with the fits and
   * whichever of the two the open page reads (lib/plotUse); none of them, no Plot tab */
  mac?: { value: number; exportMac: number; onMac: (mac: number | null) => void; note?: string
    /** HIPS as measured or linearised (lib/viewFields); a page reads it with lib/plotUse useHipsView */
    hipsCeiling?: number | null; onHips?: (ceiling: number | null) => void; hipsScope?: HipsScope; onHipsScope?: (scope: HipsScope) => void }
}) {
  const note = usePageSidebarNote()
  const { explain } = usePrefs()
  // the MAC and HIPS rows only where the open page reads them (lib/plotUse), and a Plot tab only with something on it
  const used = usePlotUsed()
  const macRow = !!mac && used.mac
  const hipsRow = !!mac?.onHips && used.hips
  const pageTab = usePageTab()
  return (
    <SideDock tabs={{
      filters: !!filterSet && { label: 'Samples', hint: 'Choose the filter set for this page' },
      plot: (macRow || hipsRow || fits) && {
        label: 'Plot', hint: 'Show plot options', note: hipsRow && mac?.hipsCeiling != null && 'HIPS lin.',
      },
      page: !!pageTab && { label: label ?? pageTab, hint: 'Show options for this page', note },
    }}>
      {view => <>
        {view === 'filters' && <SamplesTabSlot />}
        {filterSet && view === 'filters' && <Row label="filter set">
          <Segmented value={filterSet.value} options={FILTER_SETS} optionLabel={(m) => FILTER_SET_LABEL[m]} onChange={filterSet.onChange}
            title="The focus sites' filters: every one the gallery has (the default), or only the original study table's (Addis 189), the set the published comparisons used. A page drawn from a fixed export can only show the filters that export has." />
          {filterSet.note && <span className="method-note" style={{ display: 'block' }}>{filterSet.note}</span>}
        </Row>}
        {fits && view === 'plot' && <RegressionControls />}
        {macRow && view === 'plot' && <Row label="MAC">
          <MacControl mac={mac!.value} exportMac={mac!.exportMac} onMac={mac!.onMac} />
          {mac!.note && <span className="method-note" style={{ display: 'block' }}>{mac!.note}</span>}
          {explain && <span className="row-note">MAC scales the slope of a fit against HIPS BC; the intercept barely moves (exactly unchanged for OLS)</span>}
        </Row>}
        {hipsRow && view === 'plot' && <Row label="HIPS">
          <HipsControl ceiling={mac!.hipsCeiling} onHips={mac!.onHips!} scope={mac!.hipsScope} onScope={mac!.onHipsScope} />
          {mac!.hipsCeiling != null && <span className="method-note" style={{ display: 'block' }}>Only this page's charts that draw HIPS from filters with a sampled volume follow it; each says so in its subtitle.</span>}
          {explain && <span className="row-note">{HIPS_EXPLAIN}</span>}
        </Row>}
      </>}
    </SideDock>
  )
}

/** Why the link the page opened on could not be followed: without this the reader only sees the wrong page. */
function LinkProblem() {
  const [text, setText] = useState(linkProblem)
  useEffect(() => {
    const show = () => setText(linkProblem)
    window.addEventListener(LINK_PROBLEM_EVENT, show)
    return () => window.removeEventListener(LINK_PROBLEM_EVENT, show)
  }, [])
  if (!text) return null
  return <div className="network-data-error" role="alert"><strong>{text}</strong> <button className="btn" type="button" onClick={() => { clearLinkProblem(); setText(null) }}>Dismiss</button></div>
}

/** While a brush is active, a bar at the bottom offers to keep only the brushed filters or exclude them (both go in the link). */
function BrushBar({ onKeep, onDrop }: { onKeep: (ids: Set<string>) => void; onDrop: (ids: Set<string>) => void }) {
  const hl = useHighlightActions()
  if (!hl.selected) return null
  const ids = hl.selected
  return (
    <div className="brush-bar" data-tv="hide" role="region" aria-label="Brushed filters">
      <strong>{ids.size} brushed · All charts</strong>
      <button type="button" className="btn" onClick={() => { onKeep(ids); hl.setSelected(null) }} title="Filter every chart to these filters">Keep only these</button>
      <button type="button" className="btn" onClick={() => { onDrop(ids); hl.setSelected(null) }} title="Remove these filters from every chart; the Filters panel can put them back">Exclude these</button>
      <button type="button" className="btn quiet x-btn" onClick={() => hl.setSelected(null)} aria-label="Clear the brush"><XIcon /></button>
    </div>
  )
}
