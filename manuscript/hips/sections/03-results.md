## HIPS bends on heavily loaded filters

On light IMPROVE filters $\tau$ rises in proportion to TOR EC. On heavier filters it falls progressively below that line ([#fig-improve]). The bend is visible across all {{improve_n}} filters and not only in the group medians. The fitted ceiling is {{tau_inf}} [{{tau_inf_ci}}]. Apparent absorption per gram of EC falls from {{mac0}} m² g⁻¹ on the lightest filters to {{mac_dark}} m² g⁻¹ in the heaviest group.

[[asset:fig-improve]]

TOR EC could in principle be the measurement that bends. Two comparisons argue against it. The first replaces TOR with CSN ([#fig-csn]). The CSN filter is light, so its absorption gives the optical depth the IMPROVE filter should have reached that day. IMPROVE follows CSN to $\tau$ of about 0.4 and then falls away, with a ceiling of {{csn_tau_inf}} [{{csn_tau_inf_ci}}]. TOR is used here only to sort the days. The ceiling does depend on that sorting: ordering the days by the previous filter's EC gives 1.48 [1.36, 1.81].

[[asset:fig-csn]]

The second comparison uses the aethalometers at two SPARTAN sites ([#fig-aethalometer]). HIPS bends against them in Addis Ababa ($\tau_\infty$ {{addis_aeth_tau_inf}} [1.80, 1.99]) and in Delhi ({{delhi_aeth_tau_inf}} [1.43, 2.24]). The aethalometers themselves are close to proportional to FTIR EC, with log-log slopes of 1.10 in Addis Ababa and 1.00 in Delhi. The simplest reading of all three comparisons is that HIPS is the measurement that bends.

[[asset:fig-aethalometer]]

## Where the loss starts

[#tab-onset] gives the optical depth at which HIPS has lost a given share of its signal relative to light filters, without assuming a curve. Absorption per µg of EC is flat to $\tau$ of about 0.2. Five per cent is lost by $\tau$ 0.26 to 0.39 and 10 % by 0.31 to 0.40. At 0.45 the loss is 14 to 21 %, and the fitted curve gives {{lost_at_cut}} %.

[[asset:tab-onset]]

We use $\tau$ 0.45 as the cut, meaning the point where about a fifth of the signal is lost. It is not the point where the loss begins. Filters past it have compromised Fabs.

The cut separates the networks sharply. Past it lie 7 % of rural IMPROVE filters, 65 % of urban IMPROVE filters, 62 % of Delhi filters and {{addis_past}} % of Addis Ababa filters. The median filter is past the cut at {{sites_past}} of {{spartan_sites}} SPARTAN sites, led by {{darkest}} ([#fig-sites]). At the Addis Ababa median of {{addis_tau}}, the IMPROVE curve implies that HIPS reads {{addis_under}} % low.

[[asset:fig-sites]]

## The instrument is not the limit

A ceiling could mean that HIPS cannot measure darker filters. The flame-soot filters show that it can ([#fig-soot]). On soot $\tau$ is close to a straight line from {{soot_min}} to {{soot_max}}, beyond the ceiling fitted to IMPROVE. The implied MAC is {{soot_mac_light}} m² g⁻¹ on the lightest filter and {{soot_mac_dark}} m² g⁻¹ on the darkest. Fitting the loading curve gives a ceiling near 28, with a bootstrap 5th percentile of 18. The ceiling is therefore a property of the ambient deposit.

[[asset:fig-soot]]

The test has limits. It has {{soot_n}} filters from one burner. The PTFE and quartz filters were collected side by side and are not the same filter. Each was loaded in seconds, while SPARTAN deposits build up over days.

## The ceiling depends on the deposit

If the ceiling belongs to the deposit, it should change with composition. Sulfate, as the ammonium sulfate share of PM2.5 (4.125 times XRF sulfur), is the one measure that separates the ceilings in both networks ([#tab-sulfate]). The IMPROVE fifth with the least sulfate has a ceiling of 1.77, and the other four range from 3.2 to 7.1. Within the lowest fifth the bend is confined to July to October, the wildfire season.

[[asset:tab-sulfate]]

SPARTAN shows the same ordering between sites ([#fig-sulfate]). For each site we take the measured exponent $b$ less the exponent the IMPROVE curve predicts for the same filters. A negative value means the site bends more than IMPROVE does. Across the {{sulfate_sites}} sites with a well-measured exponent the difference rises with sulfate share (Spearman $\rho$ {{sulfate_rho}}), and still does without the three lowest-sulfate sites ({{sulfate_rho_without}}).

[[asset:fig-sulfate]]

This is a relation between groups and not a correction for single filters. Within Addis Ababa, sulfate share does not predict the bend from filter to filter ($\rho$ −0.16).

## Correcting single filters

Inverting the curve gives the optical depth a filter would have had without the loss,

[[asset:eq-inverse]]

In Addis Ababa, FTIR EC against HIPS BC is {{addis_before}} as reported and {{addis_after}} after each filter is corrected ([#fig-correction]). The large negative intercept, which had looked like a constant offset between the methods, disappears without being forced. The slope that remains corresponds to a MAC of {{addis_mac}} m² g⁻¹ [14, 30] instead of 10.

[[asset:fig-correction]]

For routine use, applying the full factor only past the cut would leave a step of 1.25 there. We apply only the excess (the factor divided by 1.25), so light filters are unchanged and there is no step. At 23 SPARTAN sites this rule moves 11 exponents closer to 1 and 3 further away ([#tab-rules]).
