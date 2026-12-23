The loading curve is built in three steps, each from published work.

**A uniform deposit follows Beer-Lambert.** If every part of the beam crossed the same deposit, the transmitted fraction would be $e^{-L}$ and $\tau$ would equal $L$. Filter absorption methods rest on this, from the integrating plate [@Lin1973] to the plate and sphere on Teflon filters that became HIPS [@Campbell1995].

**An uneven deposit reads low.** HIPS measures transmission averaged over the beam. Because $e^{-x}$ is convex, the average over an uneven deposit is at least the value for its mean, so $\tau$ is at most $L$. This is the sieve effect of @Duysens1956, treated statistically by Bustamante and Maestre [-@Bustamante1988].

**A model for the unevenness.** The deposit is taken as clumps that land at random. The number along a line of sight is Poisson with mean $p$, as in clumpy interstellar dust [@Natta1984] and plant canopies [@Nilson1971]. Each clump has an exponentially distributed optical depth of mean $L/p$, so the mean over the deposit stays $L$. One such clump transmits $1/(1 + L/p)$ on average, and the Poisson average is

[[asset:eq-poisson]]

Taking the negative logarithm gives [#eq-curve] with $\tau_\infty$ equal to $p$. A simulation of 400,000 random lines of sight reproduces it to within 0.3 % for $L$ from 0.2 to 5. The variance of the local optical depth over $L$² is 2/$\tau_\infty$, so a lower ceiling means a less even deposit.

The same hyperbola appears in stellar-wind work as the inverse bridging law [@Owocki2006; @Sundqvist2012]. Other assumptions about the clumps give the other loading forms in use ([#tab-shapes]).

[[asset:tab-shapes]]
