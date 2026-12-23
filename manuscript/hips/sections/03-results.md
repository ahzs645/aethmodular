## HIPS bends on heavily loaded filters

On light IMPROVE filters $\tau$ rises in proportion to TOR EC. On heavier filters it falls progressively below that line ([#fig-improve]). The bend is visible across all {{improve_n}} filters and not only in the group medians. The fitted ceiling is {{tau_inf}} [{{tau_inf_ci}}]. Apparent absorption per gram of EC falls from {{mac0}} m² g⁻¹ on the lightest filters to {{mac_dark}} m² g⁻¹ in the heaviest group.

[[asset:fig-improve]]

TOR EC could in principle be the measurement that bends. [[option:aethalometer/comparisons]]Replacing TOR with CSN argues against it ([#fig-csn]).[[/option]] The CSN filter is light, so its absorption gives the optical depth the IMPROVE filter should have reached that day. IMPROVE follows CSN to $\tau$ of about 0.4 and then falls away, with a ceiling of {{csn_tau_inf}} [{{csn_tau_inf_ci}}]. TOR is used here only to sort the days. The ceiling does depend on that sorting: ordering the days by the previous filter's EC gives 1.48 [1.36, 1.81]. [[option:aethalometer/result]]The simplest reading of the TOR and CSN comparisons is that HIPS is the measurement that bends at IMPROVE, and the flame-soot test below is consistent with it.[[/option]]

[[asset:fig-csn]]

[[option:aethalometer/figure]]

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

[[option:sulfate/result]]

## Correcting single filters

Inverting the curve gives the optical depth a filter would have had without the loss,

[[asset:eq-inverse]]

In Addis Ababa, FTIR EC against HIPS BC is {{addis_before}} as reported and {{addis_after}} after each filter is corrected ([#fig-correction]). An earlier part of this record gives the same pattern with a smaller slope and intercept, 1.8x − 3.9 [@Anwar2025]. The large negative intercept, which had looked like a constant offset between the methods, disappears without being forced. The slope that remains corresponds to a MAC of {{addis_mac}} m² g⁻¹ instead of 10, and to between {{addis_mac_low}} and {{addis_mac_high}} m² g⁻¹ over the interval of the ceiling. The fit does not depend on the latest filters, on which SPARTAN FTIR EC may read low: without the {{addis_latest_n}} sampled from August 2025 on it is {{addis_without_latest}}.

[[asset:fig-correction]]

For routine use, applying the full factor only past the cut would leave a step of 1.25 there. We apply only the excess (the factor divided by 1.25), so light filters are unchanged and there is no step. At 23 SPARTAN sites this rule moves 11 exponents closer to 1 and 3 further away ([#tab-rules]).
