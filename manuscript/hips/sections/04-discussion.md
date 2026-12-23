## What the ceiling represents

HIPS averages transmitted light over the beam. If the deposit is uneven, more light passes through its thin parts than its mean loading would suggest, and the reported optical depth is low. The error grows as the thick parts darken. This is the flattening described by Duysens [-@Duysens1956], and it explains why the ceiling can be absent on laboratory soot and present on ambient deposits.

The sulfate result suggests what makes a deposit uneven. One possibility is that sulfate-rich particles take up water and spread over the membrane, while dry particles from fresh combustion build clumps. We have not tested this, and the soot filters are a warning against a simple version of it, since they contain no sulfate and do not bend.

## Relation to screen pixelation

White et al. [-@White2025] describe a related loss on IMPROVE filters, caused by the pattern of the sampler screen. The two are the same physical effect with different patterns. At low loading, their contrast parameter $\alpha$ of 10 behaves like a ceiling of 2.96, and our {{tau_inf}} like an $\alpha$ of 15.4. IMPROVE's darkest filters may carry both losses. SPARTAN filters also show a faint grid, with lines covering about 15 to 23 % of the deposit in the photograph published by Oxford et al. [-@Oxford2026]. That is too little to produce the bend in Addis Ababa, where a two-zone model needs about half the deposit to be thin.

## Which ceiling applies to SPARTAN

We use one ceiling, {{tau_inf}}, with 1.9 to 2.6 as the sensitivity range ([#fig-ceiling], [#tab-ceiling]). It is the value at which the curve fits the medians of the {{improve_groups}} IMPROVE groups with the lowest error.

[[asset:fig-ceiling]]

Several estimates support it. Grouping by the sample two back, three back or next gives {{ceiling_neighbours}}, and {{ceiling_edges_n}} choices of group edges give {{ceiling_edges}}, with a median of {{ceiling_edges_median}}. CSN, where TOR only sorts the days, gives {{csn_tau_inf}} [{{csn_tau_inf_ci}}] with a constant between the networks and {{csn_tied}} [{{csn_tied_ci}}], above the range, without one. The Addis Ababa aethalometer gives {{addis_aeth_tau_inf}} [{{addis_aeth_ci}}], at most {{aeth_at_most}} once errors in the aethalometer are allowed for, and {{aeth_offset}} [{{aeth_offset_ci}}] with an offset. In Addis Ababa the intercept of FTIR EC against corrected HIPS BC reaches zero at a ceiling of {{zero_ceiling}} [{{zero_ceiling_ci}}] ({{zero_n}} filters with published FTIR EC), although {{tau_inf}} was fitted to IMPROVE and not to Addis Ababa. At 1.9 the fit is {{zero_low}} and at 2.6 it is {{zero_high}}.

Other estimates disagree. Grouping by a filter's own EC gives {{ceiling_own}}, because error in TOR then helps to choose the group and exaggerates the bend. Grouping by its own HIPS reading gives no ceiling, because error in HIPS hides the bend. Fitting within sites gives {{ceiling_within}}, and single filters with errors in both axes give {{ceiling_eiv}}. The years 2005 to 2014 give {{ceiling_early}} and 2015 to 2025 give {{ceiling_late}}. November to June gives {{ceiling_cool}} and July to October {{ceiling_fire}}. CSN gives 1.48 when the days are sorted by the previous filter. An exponential curve fits the IMPROVE medians as well, with a ceiling of {{ceiling_exponential}}, which is below the darkest Addis Ababa filters. The Addis Ababa intercept is not a fully independent test either. It depends on FTIR EC, and the ceiling, the season and the intercept cannot be told apart there: a slope for each season moves the ceiling to {{zero_season}} [{{zero_season_ci}}]. The darkest IMPROVE group has a median $\tau$ of {{darkest_group}}, and {{addis_beyond}} % of the Addis Ababa filters lie beyond it.

We therefore take {{tau_inf}} as a reasonable central value and not as a constant for every site. The Addis Ababa aethalometer's {{addis_aeth_tau_inf}} is close to IMPROVE's lowest-sulfate fifth, and sites with more sulfate may need little correction. A lower ceiling also raises the MAC inferred for Addis Ababa to between 20 and 30 m² g⁻¹, which is high for black carbon. This is the main reason the correction should be read as qualitative.

The ceiling and the cut are different things. The ceiling is fitted: it is the $\tau$ that the curve approaches. The cut is chosen: it is the loss we are willing to accept. With a ceiling of {{tau_inf}} the curve has lost 0.45 / {{tau_inf}}, or {{lost_at_cut}} %, at the cut, and {{lost_at_cut_low}} to {{lost_at_cut_high}} % over the sensitivity range. The loss measured there without any curve is 14 to 21 % ([#tab-onset]). The loss itself begins well before the cut.

## Limitations

- No SPARTAN filter has thermal EC. The site exponents rest on FTIR EC, which is calibrated to TOR, so a composition-dependent error in FTIR EC could imitate the site pattern.
- Addis Ababa has no light filters. The lowest optical depth there is {{addis_tau_min}}, so its slope on light filters is extrapolated.
- Delhi contributes only {{delhi_aeth_n}} filters paired with the aethalometer.
- The aethalometers carry a loading correction of their own. The bend in HIPS remains with or without it, but the fitted ceiling moves between 1.69 and 1.90.
- On IMPROVE smoke filters, HIPS reading low cannot be fully separated from TOR reading high through charring.
- SPARTAN documents give the deposit area as both 3.1 and 3.53 cm². This changes Fabs and every MAC by 14 %, but not $\tau$ or the cut.

An aethalometer beside a dark, sulfate-rich site such as Johannesburg or Pretoria would be the most direct test of the sulfate relation, which predicts little or no bend there.
