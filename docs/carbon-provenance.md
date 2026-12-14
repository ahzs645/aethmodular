# Carbon measurement provenance

Moved from the root AGENTS.md on 2026-12-14, unchanged. It applies to every
figure, table, deck, notebook and gallery page that reports EC, OC, BC or HIPS.

## Do not infer TOR from ChemSpec

The four focus sites in `unified_filter_dataset.pkl` (CHTS/Beijing,
INDH/Delhi, USPA/JPL, ETAD/Addis Ababa) have **no thermal-optical EC or OC
reference on their SPARTAN filters**. SPARTAN public ChemSpec `EC PM2.5` and
`OC PM2.5` are FTIR-derived products (method codes 217/218), not TOR/TOT.
`ChemSpec_EC_PM2.5` and `ChemSpec_OC_PM2.5` are public, two-decimal reports
of the same FTIR-derived products as the in-house `EC_ftir` and `OC_ftir`.
In the gallery export, 494 physical filters have both EC feeds; their median
absolute difference is
about 0.003 µg/m³. Their near-perfect correlation is a duplicate-product
check, **not independent method agreement or validation**. Do not label a
ChemSpec carbon column “TOR,” fit `EC_ftir` against `ChemSpec_EC_PM2.5` as a
validation, or count the two feeds as separate observations.

`HIPS_Fabs` is a separate optical readout on matched SPARTAN filters, reported
in Mm⁻¹. `HIPS_Fabs / MAC_VALUE` is an optical BC conversion, not another
independent carbon measurement; the matched public BC product generally uses
MAC 10. A HIPS-vs-FTIR crossplot is a transfer/optical-agreement diagnostic;
it cannot establish
EC accuracy without an outside EC reference. Check public BC method codes
before assuming every network BC row came directly from HIPS: some are
HIPS–SSR curve estimates.

**TOR belongs to a different population here.** IMPROVE supplies the
thermal-optical EC used to train and test FTIR calibrations. A held-out
IMPROVE TOR score measures source-domain performance, not accuracy at Addis
or the other SPARTAN sites. The separate five-filter Adama AMOD quartz TOR
campaign is not part of these four SPARTAN site cohorts or the gallery's
filter counts. Site and season chips in the gallery count physical SPARTAN
filters after exclusions, regardless of which measurement fields are present;
check non-null field coverage and matching FilterIds before reporting pairs.
The gallery bins seasons by each filter's own site calendar by default
(Beijing four seasons, Delhi IMD monsoon bins, JPL wet/dry windows, Addis
Bega/Belg/Kiremt; see docs/site-seasonality.md), with site-qualified labels
such as "Beijing · Winter (Dec–Feb)". The Ethiopian `dry_feb`/`belg_feb` month
bins remain as a shared option for like-month comparison across sites. Do not
call those shared bins local Beijing, Delhi, or JPL seasons.
Whether any of these SPARTAN filters were included in the upstream FTIR
calibration training set remains unresolved; the duplicate ChemSpec column
cannot answer that question.

For method-code evidence see `research/spartan_ec_2026_06_16/README.md` and
`_build_01_carbon_methods_audit.py`; for the duplicate-column audit see
`docs/open-items.md` and `research/ftir_ec_phase3/ftir_25_intercept_invariant.md`.
The current claim limits are in `docs/current-research-summary.md`.
