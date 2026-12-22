import { Figure } from '@/components/Figure'
import { useExport } from '@/lib/data'
import { FixedSetNote } from '@/lib/markedRows'
import type { Table } from '@/lib/table'
import { fmt, pct } from '@/lib/format'
import type { SectionPageProps } from '../../types'
import { PageIntro, Waiting } from './spectralCommon'
import { SidebarControls } from '@/lib/pageSidebar'
import { CasePick, EXPORTER, REPORT, useArchived, useCase, usePythonPmf } from './pythonPmf/data'
import { Contributions, Floor, Profiles, RankScreen, Residuals } from './pythonPmf/Fits'
import { Archived, HeldOut, Inventory, Measurements, Sensitivity } from './pythonPmf/Checks'

/**
 * Python PMF (Oct 2026): an independent uncertainty-weighted PMF of the Addis (ETAD) and Bishoftu (ETBI) FTIR spectra,
 * delivered as a package of code, inputs and saved results (gallery/data/export_python_pmf.py reads its CSV/JSON/NPZ,
 * never its code). The fits are the package's; the checks against held-out OM, the archived KF solution and the
 * gallery's measurements are recomputed here on the filters that count (common/pythonPmf.ts, node-tested against the
 * package's saved values) and follow Samples, each filter placed by its site and date (the fits do not: they were made
 * on every modelled filter). Factors are "Factor 1…5" only: the report forbids source names.
 */
export function PythonPmf({ rows, meta }: SectionPageProps) {
  const { data, error } = usePythonPmf()
  const archived = useArchived()
  const [c, setCase] = useCase(data)
  const [ce] = useCase(data, true)
  if (!data || !c) return <Waiting error={error} what="the Python PMF export" exporter={EXPORTER} />
  const p = data.heldout_pooled
  const primary = data.cases.find((x) => x.key === 'etad246_huber')!
  return <>
    <SidebarControls title="PMF case" charts={['ppmf-profiles', 'ppmf-contributions', 'ppmf-residuals', 'ppmf-archived', 'ppmf-measurements']}><CasePick data={data} value={c} onChange={setCase} /></SidebarControls>
    <PageIntro id="ppmf-intro" title="Python PMF (Oct 2026) — an independent PMF of the Addis and Bishoftu spectra" data={data}
      notebooks={`the python_pmf package (30 Oct 2026): ${REPORT}, its saved results under results/ and analysis/`}>
      <p>An independent Python implementation of uncertainty-weighted PMF (ordinary and Huber robust losses, nonnegative G and H, signed X), run on
        the corrected spectra of {data.cases.find((x) => x.key === 'etad246_huber')?.n} ETAD filters (the original 102 as a comparison subset) and{' '}
        {data.cases.find((x) => x.key === 'etbi53_huber')?.n} ETBI filters, fitted separately: {data.package.fits} completed fits, {data.package.converged_fits} meeting
        the local convergence criteria. It is <strong>not EPA PMF5/ME-2</strong> (no numerical parity is established) and its factors are{' '}
        <strong>not validated named sources or source mass</strong>: they are Factor 1…5 throughout, with the closest archived KF factor given only as descriptive context.
        Five factors is the predeclared comparison with the historical run, not a selected source count.</p>
      <p>Headline numbers: when profile learning and mass calibration both exclude each held-out date block, the model predicts lab FTIR OM for 158 filters with RMSE{' '}
        <strong>{fmt(p.RMSE_ug_m3, 3)}</strong>, MAE <strong>{fmt(p.MAE_ug_m3, 3)}</strong> µg/m³ and pooled R² <strong>{fmt(p.R_squared, 3)}</strong> (same-method consistency, not source validation).
        The primary ETAD 246 robust fit reaches a scaled RMSE of {fmt(primary.rmse, 2)} with {pct(primary.frac_gt3, 1)} of residuals outside ±3U, and negative inputs alone
        force at least {fmt(primary.negative_rmse_lower_bound, 2)}: a baseline and weighting problem more factors cannot fix.</p>
      <p>What each chart answers: <strong>1</strong> what the five profiles look like and how much the bootstrap moves them; <strong>2</strong> how each factor varies filter by filter
        over time; <strong>3</strong> whether any factor count stands out; <strong>4</strong> why the misfit has a floor and where in the spectrum it sits; <strong>5</strong> how well
        the factors predict held-out total OM; <strong>6</strong> how each new factor tracks the archived KF factor it resembles; <strong>7</strong> how the factors correlate with
        the gallery's HIPS BC, FTIR EC/OC/OM and PM₂.₅ of the same filters; <strong>8</strong> whether the factors survive changes of loss, blank treatment, baseline and cohort;
        <strong> 9</strong> which filters the PMF holds, and where that disagrees with the gallery's exclusions. Charts 2, 5, 6 and 7 follow Samples (sites, dates, seasons), Filters → excluded and your hand
        exclusions (their statistics are recomputed on the filters in view that count, and equal the package's when every filter counts), and chart 9 lists the filters in view; charts 1, 3, 4 and 8 are the package's saved fits.
        One case picker in Page options (cohort × loss/preparation) drives charts 1, 2, 4, 6 and 7; chart 6 is Addis only, since the archived solution is. Chart 7b uses its own controls and the saved full Addis robust fit.</p>
    </PageIntro>
    <Profiles data={data} c={c} />
    <Contributions data={data} c={c} rows={rows} meta={meta} />
    <RankScreen data={data} />
    <Floor data={data} />
    <Residuals data={data} c={c} />
    <HeldOut data={data} />
    <Archived data={data} c={ce} archived={archived} />
    <Measurements data={data} c={c} rows={rows} meta={meta} />
    <SeasonalComparison />
    <Sensitivity data={data} />
    <Inventory data={data} rows={rows} meta={meta} />
  </>
}

function SeasonalComparison() {
  const { data, error } = useExport<{ schema_version: number; links: Table }>(
    'research/python_pmf/seasonal_carbon.json',
    (d) => d.schema_version === 1 && d.links ? null : 'Unexpected seasonal carbon export',
  )
  if (!data) return <Waiting error={error} what="the seasonal comparison" exporter="gallery/data/export_meeting_20261211_carbon.py --spectral" />
  return <Figure kind="heatmap" id="ppmf-seasonal-carbon" data={data.links}
    title="7b. Which Addis factors track carbon fractions after accounting for the weather?"
    subtitle="The same robust fit on 246 Addis filters supplies all amplitudes. We matched 245 by filter ID and date, including 102 in the historical PMF and 143 additional filters."
    row="label" column="outcome" value="rho" valueLabel="Rank correlation" cell={[80, 30]}
    variants={[{ key: 'sensitivity', label: 'Estimate', choices: [
      { value: 'point', label: 'All months' },
      { value: 'min', label: 'Lowest after dropping a month', patch: { value: 'lo' } },
      { value: 'max', label: 'Highest after dropping a month', patch: { value: 'hi' } },
    ] }]}
    choose={[{ column: 'cohort', label: 'Filters' }, { column: 'mode', label: 'Compare', default: 'Month and year plus weather' }]}
    noteAlways note="This chart uses fixed cohorts and ignores the case and Samples controls. TC is FTIR EC + OC. Each share divides by PM₂.₅. Compare TC share with OC / EC. The low and high estimates omit one calendar month at a time and show sensitivity. Within season and year removes each season’s mean rank in each October–September cycle. Month and year uses each calendar month instead. Plus weather also adjusts for ERA5 humidity, rain, mixing height, temperature and wind. Factors are spectral amplitudes with no verified source names. All groups contributed to the fit. Both products use FTIR spectra."
    aside={<FixedSetNote what="the saved Addis robust fit and its matched cohorts" />}
    provenance="The etad246_huber fit, SPARTAN filter measurements and ERA5 sampling windows. Rebuild with uv run aeth gallery rebuild --only research-seasonal-carbon." />
}
