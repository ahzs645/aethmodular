## Data

**IMPROVE.** We use {{improve_n}} filters from {{improve_sites}} sites, 2005 to 2025, with HIPS absorption and thermal/optical reflectance (TOR) EC by the IMPROVE_A protocol [@Chow2007].

**CSN.** CSN draws about a tenth of IMPROVE's air per unit of filter area through the same HIPS method, so its filters stay light while IMPROVE's darken in the same air. We pair {{csn_pairs}} days at four cities where the networks are collocated (Birmingham, Fresno, Phoenix and Seattle), August 2020 to December 2025.

**SPARTAN.** We use the public PTFE filter record: HIPS absorption (Fabs), sampled volume, PM2.5 mass, FTIR EC and ions [@Snider2015; @Snider2016]. Addis Ababa contributes {{addis_n}} filters with absorption, volume and FTIR EC.

**Aethalometers.** AethLabs MA350 instruments, part of the ground monitoring for MAIA [@Diner2018], ran beside the SPARTAN samplers in Addis Ababa ({{addis_aeth_n}} paired filters) and Delhi ({{delhi_aeth_n}}). We use the 880 nm channel.

**Flame soot.** Jeronimo et al. [-@Jeronimo2020] published {{soot_n}} laboratory flame-soot filters collected side by side on PTFE, read by HIPS, and on quartz, read by TOR.

## Quantities

The variable throughout is the HIPS optical depth,

[[asset:eq-tau]]

where $F_{\mathrm{abs}}$ is the reported absorption, $V$ the sampled volume and $A$ = 3.53 cm² the deposit area. We work in $\tau$ because it is what the instrument measures. The same bend appears in $F_{\mathrm{abs}}$, but at about 24 Mm⁻¹ in IMPROVE and 110 Mm⁻¹ in Addis Ababa, because it is set by what is on the filter and not by the concentration in air.

We compare $\tau$ with the optical depth $L$ a filter would have if every µg of EC were read as it is on a light filter,

[[asset:eq-load]]

where $M$ is the EC on the filter and $a$ = {{a}} µg⁻¹, equivalent to a MAC of {{mac0}} m² g⁻¹.

## The loading curve

We describe the loss with one curve,

[[asset:eq-curve]]

which has a slope of 1 on light filters and approaches a ceiling $\tau_\infty$ on dark ones. It follows from a deposit made of randomly placed clumps with exponentially distributed optical depths (Supplement S1). The physics is the sieve effect of @Duysens1956, and the same algebra appears for X-ray absorption in clumped stellar winds [@Sundqvist2012]. In this picture $\tau_\infty$ is the mean number of clumps along a line of sight, so a low ceiling means an uneven deposit.

## Fitting

Measurement error can create or hide a bend, depending on how filters are grouped. IMPROVE filters are therefore grouped by the TOR EC of the *previous* sample at the same site, so that errors in neither measurement on a filter decide its group. Grouping by HIPS itself hides the bend. Curves are fitted to the logarithm of $\tau$, and intervals are 90 %. IMPROVE intervals come from resampling whole sites. Crossplots of FTIR EC against HIPS BC use Deming regression with an error-variance ratio of 2.96. For each SPARTAN site we also fit the exponent $b$ in HIPS ∝ EC^b^, where 1 is proportional.
