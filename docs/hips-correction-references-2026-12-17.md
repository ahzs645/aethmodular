# Where the HIPS loading curve comes from

## Suggested wording for the talk

We fit a two-parameter hyperbola to the IMPROVE measurements. The curve starts out
proportional to EC mass and flattens at higher loadings. White et al. (2025) showed
how uneven deposits can reduce the apparent absorption of IMPROVE filters. A model
of randomly distributed absorbing clumps gives the same mathematical form as our
fit under additional assumptions. We invert the fitted curve to estimate the optical
depth that the low-loading trend would predict.

## What to cite

| Claim | Reference and scope |
|---|---|
| Why uneven loading matters for HIPS | [White et al. (2025), sections 3.3–3.4 and Eq. 18](https://www.tandfonline.com/doi/full/10.1080/10962247.2024.2442634). The screen supporting the IMPROVE filter produces regions with different deposits. The authors model two zones and combine their transmitted light. Their equation differs from the hyperbola. |
| Where the same mathematical dependence appears | [Owocki and Cohen (2006), Eq. 6 and Fig. 1](https://astro.swarthmore.edu/~cohen/papers/owocki_cohen_2006_ApJ_648_565.pdf#page=3) express the ratio of effective to uniform opacity as $1/(1+\tau_c)$. [Sundqvist et al. (2012), Eqs. 8, 11–12](https://academic.oup.com/mnras/article/420/2/1553/984813) derive this dependence for exponentially distributed clump optical depths. [Sundqvist et al. (2014), Eqs. 1–4](https://www.aanda.org/articles/aa/pdf/2014/08/aa23570-14.pdf#page=2) give a concise derivation. The application is stellar winds. The transferable part is the radiative-transfer calculation. |
| Why clumping can flatten an absorption response more generally | [Duysens (1956)](https://pubmed.ncbi.nlm.nih.gov/13304065/) treats suspensions. [Bustamante and Maestre (1988)](https://pmc.ncbi.nlm.nih.gov/articles/PMC282482/) examine how the distribution of absorbers affects the flattening. Cite these for the underlying optical principle. |
| Why a familiar filter correction has a similar denominator | [Drinovec et al. (2015), Eqs. 5–7](https://amt.copernicus.org/articles/8/1965/2015/amt-8-1965-2015.pdf#page=5) correct an Aethalometer concentration inferred from the rate of attenuation change. The slide corrects cumulative optical depth. The fitted parameters have different meanings. |

## How to get the two equations on the slide

Use the slide's notation. Let $L$ be TOR EC mass in µg per filter and let
$x=aL$ be the dimensionless optical depth predicted by the low-loading line.
In the opacity calculation above, assume a fixed path length and fixed clump
geometry as loading changes. Set the mean optical depth per clump to $x/p$,
where $p$ is the mean number of clumps a ray encounters. The ratio of effective
to uniform optical depth becomes

$$
\frac{\tau}{x}=\frac{1}{1+x/p}.
$$

One way to see the assumptions explicitly is to let the number of clumps on
a ray be Poisson with mean $p$. Give each clump an independent exponential
optical depth $D$ with mean $x/p$. Its mean transmission is
$m=E[\exp(-D)]=1/(1+x/p)$. Given $n$ clumps, mean transmission is $m^n$.
Averaging over the count gives $T=\exp[p(m-1)]$. Consequently

$$
\tau=-\ln T=p(1-m)=\frac{x}{1+x/p}.
$$

Identifying $p$ with $\tau_\infty$ in this model and solving for $x$ gives

$$
\tau=\frac{aL}{1+aL/\tau_\infty},
\qquad
\tau'=x=\frac{\tau}{1-\tau/\tau_\infty}, \qquad 0\le\tau<\tau_\infty.
$$

The inverse follows by algebra. No second fit or FTIR measurement enters it.
The assumed clump distribution matters. For instance, equal optical depths
per clump instead give $\tau=p(1-\exp(-x/p))$. A bending curve by itself
cannot identify the deposit geometry or prove that the ceiling transfers
between samplers.

## What the project actually did

- The [3 November workflow](../research/ftir_hips_chem/workflows/run_intercept_fixes_20261103.py#L624)
  already tested the hyperbola against alternative response curves using
  aethalometer-derived loading. Commit **2b23d1fd** contains that test.
- The [10 November IMPROVE fit](../research/ftir_hips_chem/workflows/run_addis_reference_closure_20261110.py#L158)
  estimated both parameters together using log residuals across 17 group medians.
  The [model and inverse](../research/ftir_hips_chem/scripts/reference_closure.py#L119)
  and [saved estimates](../gallery/app/public/data/hips_linearise/linearise.json)
  give $a=0.0372$ µg⁻¹ and $\tau_\infty=2.26$ (90% site-bootstrap interval 1.82–2.70).
  The largest group median was $\tau=0.9433$. The ceiling is an extrapolation.
- The [24 November comparison](notes/hips-warren-model-2026-11-24.md) documents the
  clump interpretation. The [4 December outline](notes/hips-paper-outline-2026-12-04.md)
  connects it to Duysens. The [5 December notes](notes/hips-next-steps-2026-12-05.md#writing)
  leave the original inspiration unresolved. The literature above supplies
  supporting precedents without establishing which paper inspired the first fit.
- The [review threshold of 0.45](notes/hips-cut-sensitivity-2026-12-04.md) is a
  separate QC choice. For SPARTAN, preserve measured HIPS and label any
  adjustment as a trial estimate. The fit cannot establish local EC accuracy.
