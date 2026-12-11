# Calibrating SAGE's SNR against Omicron's

Status, 11 December 2026: Omicron measured with 300 glitches per class; the theory and the fits come first, then the
Results. The sgnax run on the v2.4 frames is pending. To run it, see [README.md](README.md).

## The question

SAGE takes its SNR distributions from Gravity Spy, whose SNRs are Omicron's, but uses them as optimal SNRs. Are the
two the same?

## What we expect

We follow the notation of the Omicron paper (Robinet et al. 2020, SoftwareX 12, 100620, Section 2):

- $x^\text{wh}(t)$ is the whitened data. For pure noise its power spectral density is 2 at every frequency.
- A tile is a time $\tau$, a frequency $\phi$ and a quality factor $Q$. Its coefficient is the Q-transform
  (their Eq. 1)
  $$X^\text{wh}(\tau,\phi,Q) = \int x^\text{wh}(t)  w(t-\tau,\phi,Q)  e^{-2i\pi\phi t}  dt ,$$
  with a window $w$ of duration $\sigma_t = Q/(\sqrt{8} \pi\phi)$. The paper calls $w$ Gaussian. gwpy's
  Q-transform and the Q-pipeline that Omicron's tiling follows (Chatterji 2005) use a bisquare window in frequency
  instead, and so does `tile_ratio.py`; the two shapes differ a little.
- The SNR of a tile (their Eq. 2) is $\hat\rho = \sqrt{|X^\text{wh}|^2 - 2}$, and 0 if $|X^\text{wh}|^2 < 2$. A trigger
  takes the $\hat\rho$ of its loudest tile.

Our own symbols: $h$ is the whitened glitch, $\rho$ its optimal SNR (what SAGE sets), and $X_h$ the coefficient of
the glitch alone. In this normalisation the noise's coefficient is $X_n = n_1 + i n_2$, with $n_1$ and $n_2$
independent and of variance 1 (so $\langle|X_n|^2\rangle = 2$, which Eq. 2 subtracts). The real and imaginary parts of
$w e^{-2i\pi\phi t}$ are then two orthogonal templates of unit norm, and $|X_h|$ is the length of the projection of
$h$ on their plane. On average over the noise, $\hat\rho^2 = |X_h|^2$ in each tile, so for a loud glitch, whose
loudest tile is the one that best matches it,

$$\hat\rho = r \rho, \qquad r = \max_{\tau, \phi, Q} \frac{|X_h(\tau,\phi,Q)|}{\rho} \le 1 .$$

- **The bound** is Bessel's inequality: a projection can't be longer than the vector.
- **$r$ depends on the glitch's shape, not on its SNR.** It is 1 only for a glitch identical to a tile.
- **For a sine-Gaussian, $r \ge \sqrt{0.8} = 0.89$:** Omicron's tile spacing (`mismatch-max = 0.2`) allows a loss of up to
  20% of the energy, if the glitch's $Q$ and frequency are in its range.
- **With noise it is approximate:** noise changes each tile's $\hat\rho$, and Omicron keeps the loudest, so faint
  glitches come out louder ("The fits, step by step", step 4).

**Why noise gives 2, and what Eq. 2 does with it.** The 2 is the mean of $|X^\text{wh}|^2$, not an SNR. Write the
coefficient as its two quadratures,

$$X^\text{wh} = \int x^\text{wh}(t)  w(t-\tau)\cos(2\pi\phi t)  dt - i\int x^\text{wh}(t)  w(t-\tau)\sin(2\pi\phi t)  dt
= n_1 + i n_2 .$$

The cosine and sine windows are two templates. They are orthogonal, because over the window's many cycles their
product averages to 0, and they have the same norm. Omicron normalises the window so that whitened Gaussian noise gives
each projection unit variance (the paper's "PSD 2" is this in the frequency domain). So $n_1$ and $n_2$ are independent
Gaussians of mean 0 and variance 1, and

$$\langle|X^\text{wh}|^2\rangle = \langle n_1^2\rangle + \langle n_2^2\rangle = 2 ,$$

a $\chi^2$ with 2 degrees of freedom, one per quadrature. With a glitch, $X^\text{wh} = X_h + n_1 + i n_2$ and the cross
terms average to 0, so $\langle|X^\text{wh}|^2\rangle = |X_h|^2 + 2$. Subtracting 2 then gives an unbiased estimate of
$|X_h|^2$. This is the matched filter's $\langle(s,h)^2\rangle = \rho^2 + 1$ for one real template, with two
quadratures here.

*Unbiased* means right on average: a quantity $\hat\theta$ computed from noisy data estimates $\theta$ without bias if
its mean over noise realisations is $\theta$, $\langle\hat\theta\rangle = \theta$; the bias is
$\langle\hat\theta\rangle - \theta$. $|X^\text{wh}|^2$ alone has bias $+2$, and $|X^\text{wh}|^2 - 2$ has none. Two caveats:
$\hat\rho$ itself is not unbiased, because the mean of a square root is below the square root of the mean
($\langle\hat\rho\rangle < \sqrt{\langle\hat\rho^2\rangle}$, Jensen's inequality); and the cut at 0 adds a small positive
bias where $|X_h|^2$ is near 2 (below).

For noise alone, a $\chi^2$ with 2 degrees of freedom is an exponential of mean 2: $P(|X^\text{wh}|^2 > x) = e^{-x/2}$.
Then:

- **Most tiles give $\hat\rho = 0$:** $|X^\text{wh}|^2 < 2$ with probability $1 - e^{-1} = 0.63$.
- **The −2 is exact only for loud glitches:** with the cut at 0, noise alone gives $\langle\hat\rho^2\rangle = 2e^{-1} = 0.74$, not 0.
- **A noise trigger is rare in one tile but common per second:** $\hat\rho \ge 5$ needs $|X^\text{wh}|^2 \ge 27$, with
  probability $e^{-13.5} = 1.4\times10^{-6}$. Omicron tests millions of tiles per second of data, hence the 0.33 noise
  triggers per second of step 5.

## What we did

| | |
|---|---|
| Glitches | 8 classes of `sage_analytic_glitches_dense.yaml`, 300 each (2400), optimal SNR log-uniform in 5–200 |
| Noise | Gaussian, with L1's O3 spectrum (LIGO-T2000012), frames of 1024 s at 16384 Hz, an injection every 16 s |
| Omicron | L1's production settings (`omicron_production.ini`), SNR threshold 5 |
| Matching | the loudest trigger within half the class's duration of the glitch (at least 0.25 s) |

Omicron made 15 553 triggers. A first look with 10 glitches per class (865 triggers) agreed with what follows.

## The fits, step by step

What `match_triggers.py` computes for one class, with glitches $i = 1, \dots, N$. `fit_steps.py` draws the steps
for each class. The figure shows them on a **simulated** toy class whose true ratio is $r = 0.8$ at every SNR: Omicron's
estimator (Eq. 2) on 12 noisy tiles per glitch, the threshold, and noise triggers (details in the script). So we know
what the fits should give. To draw the real classes, run it on `matched.csv` (README, step 6).

![The fit's steps on a simulated class](../../docs/_static/omicron_snr/fit_steps_simulated.png)

**1. One ratio per glitch.** Glitch $i$ is injected at optimal SNR $\rho_i$. If Omicron finds it (step 5), it
reports $\hat\rho_i$, and we keep

$$q_i = \frac{\hat\rho_i}{\rho_i} .$$

Panel 1 shows $\hat\rho_i$ against $\rho_i$. Without noise, every point would lie on the line $\hat\rho = r\rho$.

**2. Medians per bin.** The glitches are grouped by $\rho_i$ into the bins 5–8, 8–12, 12–20, 20–40, 40–80 and
80–200. In each bin we take the median of the $q_i$ and its 16th and 84th percentiles; for a Gaussian these are
$\mu\pm\sigma$ (panel 2, blue). We use the median, not the mean, because a few glitches are matched to a noise trigger
(step 5) and get any $q_i$: adding such outliers moves the median little, and the mean as much as they like.

**3. The class's $r$.** Above $\rho = 12$ the medians don't change with $\rho$, as expected for $r$ fixed by the
shape. So $r$ is the plain mean of the four medians $m_k$ of the bins from 12 to 200,

$$r = \frac{1}{4}\sum_{k=1}^{4} m_k ,$$

the black line of panels 1 and 2. In the toy it gives back 0.80. It is the bold column of the Results table and the input of
`fit_corrections.py`.

**4. The power law.** As a second description we fit $\hat\rho = a \rho^{ b}$ to all found glitches. Taking logs,
$y_i = \ln\hat\rho_i$ and $x_i = \ln\rho_i$, it is the straight line $y = \ln a + b x$, and least squares minimises

$$S(a, b) = \sum_i \left(y_i - \ln a - b x_i\right)^2 .$$

Setting $\partial S/\partial \ln a = 0$ and $\partial S/\partial b = 0$ gives

$$b = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2}, \qquad \ln a = \bar y - b \bar x ,$$

with $\bar x$ and $\bar y$ the means (`np.polyfit(x, y, 1)`). Dividing by $\rho$, the ratio the law predicts is

$$q(\rho) = a \rho^{ b-1} ,$$

the orange curve. It is constant only if $b = 1$, and then $a = r$. In the toy the fit gives $a = 0.90$ and $b = 0.97$,
although the true ratio is 0.80 at every SNR. If $b < 1$ the predicted ratio keeps falling: In the real data (Results), GaussianBlip's
$1.01 \rho^{-0.09}$ gives $1.01 \times 200^{-0.09} = 0.63$ at $\rho = 200$, where the median is 0.89. That is why
we use $r$.

**Why $b < 1$: the faint glitches we find are the ones noise lifted.** In one tile, noise doesn't raise $\hat\rho$
on average. With $X^\text{wh} = X_h + n_1 + i n_2$,

$$\langle |X^\text{wh}|^2 \rangle = |X_h|^2 + 2 \quad\Rightarrow\quad \langle \hat\rho^2 \rangle = |X_h|^2 ,$$

exact except where Eq. 2 sets $\hat\rho$ to 0, that is when $|X^\text{wh}|^2 < 2$. Three selections lift the faint
glitches instead:

- **The loudest tile:** Omicron keeps the loudest of the tiles that see the glitch, each with its own noise. On
  average, the maximum of several noisy values is above the largest of their means.
- **The threshold:** only triggers with $\hat\rho \ge 5$ exist. At $\rho = 6$ and $r = 0.8$, $r\rho = 4.8$, so a
  glitch is found only if noise pushed it up. The ones found have $q > r$ (about 0.9 in the toy's first bin), and the
  others are missing (panel 3).
- **Noise triggers:** a noise trigger louder than the glitch takes its place (step 5).

For loud glitches all three are small, because noise moves $\hat\rho$ by about 1 out of $r\rho$. So only the faint
points are lifted, and the straight line through all of them in log-log tilts: $b < 1$ and $a > r$ (compare the
power-law and $r$ columns in Results).

**5. Matching and the noise column.** A glitch at time $t_i$ is matched to the loudest trigger within $\pm\Delta t$
of it, with $\Delta t$ half the class's duration (at least 0.25 s). Noise triggers arrive at random, about
$\lambda = 0.33$ per second (15 553 in about 46 000 s). For a Poisson process the chance of none in a window of length
$2\Delta t$ is $e^{-2\lambda\Delta t}$, so a window holds a noise trigger with probability

$$p_\text{noise} = 1 - e^{-2\lambda\Delta t} = 1 - e^{-0.33 \times 0.5} = 0.15 \quad (\Delta t = 0.25 \text{s}) .$$

`match_triggers.py` measures it directly, with the same search at the empty times halfway between injections: that
is the noise column.

## Results

Each glitch $i$ that Omicron found gives a ratio $q_i = \hat\rho_i/\rho_i$. The columns are:

- **5–8 to 80–200:** bins of the optimal SNR $\rho$. Each cell is the median of $q_i$ over the glitches found in that
  bin.
- **$r$ (12–200):** the mean of the four medians from 12 to 200, the class's ratio.
- **Power law:** the least-squares straight line through all found glitches in log-log, $\hat\rho = a\rho^b$, written
  $a x^b$ with $x = \rho$.
- **Found:** the share of injected glitches with a trigger in their window.
- **Noise:** the share of windows with nothing injected that still hold a trigger, so how often a match is noise.

How each one is computed: "The fits, step by step", above.

| Class | 5–8 | 8–12 | 12–20 | 20–40 | 40–80 | 80–200 | $r$ (12–200) | Power law | Found | Noise |
|---|---|---|---|---|---|---|---|---|---|---|
| SineGaussian | 1.01 | 0.96 | 0.96 | 0.95 | 0.95 | 0.95 | **0.95** | $0.99 x^{0.99}$ | 0.77 | 0.30 |
| Tomte | 1.01 | 0.94 | 0.92 | 0.92 | 0.92 | 0.92 | **0.92** | $0.99 x^{0.98}$ | 0.77 | 0.25 |
| Ringdown | 0.93 | 0.89 | 0.89 | 0.87 | 0.88 | 0.88 | **0.88** | $0.93 x^{0.99}$ | 0.76 | 0.27 |
| GaussianBlip | 0.96 | 0.81 | 0.89 | 0.91 | 0.83 | 0.89 | **0.88** | $1.01 x^{0.91}$ | 0.73 | 0.25 |
| KoiFish | 1.00 | 0.86 | 0.86 | 0.86 | 0.84 | 0.86 | **0.86** | $0.95 x^{0.97}$ | 0.73 | 0.15 |
| Blip | 0.87 | 0.79 | 0.80 | 0.79 | 0.84 | 0.80 | **0.81** | $0.84 x^{0.99}$ | 0.75 | 0.15 |
| ScatteredLight | 0.85 | 0.67 | 0.64 | 0.64 | 0.66 | 0.62 | **0.64** | $0.80 x^{0.95}$ | 0.76 | 0.56 |
| WhiteNoiseBurst | 0.71 | 0.59 | 0.55 | 0.50 | 0.50 | 0.48 | **0.51** | $0.75 x^{0.91}$ | 0.71 | 0.25 |

- **$r$ is a constant of each class**, as expected: above SNR 12 the medians vary by at most a few hundredths
  (`plot_fits.py`).
- **Use $r$, not the power law.** The fit includes every found glitch, also the faint ones that noise pushes up, and
  glitches matched to a noise trigger instead. Where $b$ is 0.91 it bends away from the medians: for GaussianBlip it
  gives 0.63 at SNR 200, where the median is 0.89.
- **The bound holds.** No median exceeds 1 above SNR 8. SineGaussian, which is a tile, gives 0.95, above the 0.89 that
  Omicron's tile spacing guarantees.
- **The faintest bin is biased upwards**, by noise (Limitations 3): 0.71–1.01 at SNR 5–8.
- **Complex glitches lose most.** Arches (0.64) and noise bursts (0.51) spread over many tiles, and Omicron reports only
  the loudest. WhiteNoiseBurst still falls slowly with SNR (0.55 → 0.48).
- **The noise column is understood.** 15 553 triggers in about 46 frames is 0.33 per second, so a ±0.25 s window catches
  one by chance with probability $1-e^{-0.33\times0.5}=0.15$: Blip's and KoiFish's 0.15. The other classes have wider
  windows (half their duration), up to ScatteredLight's 0.56.

## What it means

The correction is $\rho = \hat\rho/r$: Gravity Spy's SNRs should be multiplied by 1.05
(SineGaussian) to 1.23 (Blip), 1.56 (ScatteredLight) and 2.0 (WhiteNoiseBurst) before SAGE uses them as optimal SNRs.
An arch listed at SNR 12 should be simulated at 19; SAGE now uses 12. So SAGE's glitches are probably too faint, mostly ScatteredLight and
WhiteNoiseBurst. These are also trencadis's worst classes, so it may do better on real ones (untested).

## sgnax, Omicron's successor

Omicron is not expected to run past IR1, so we calibrate its successor too. sgnax (git.ligo.org/detchar/sgn-dq/sgnax),
a rewrite of SNAX on SGN, makes Q-transform triggers with `sgnax-qtransform`. This is what its code does, in the
notation above (file names relative to `src/sgnax/`):

- **The same tiles.** The window is bisquare with bandwidth $\Delta f = \phi\sqrt{11}/Q$ (`transforms/qtransform.py`).
  Tiles are spaced by the Q-pipeline's metric: a step $2\sqrt{\mu/3}$ for a maximum mismatch $\mu$ (`metric.py`).
- **The same estimator.** The coefficients are normalised so that whitened Gaussian noise gives
  $\langle|X^\text{wh}|^2\rangle = 2$, and the SNR is $\hat\rho = \sqrt{|X^\text{wh}|^2 - 2}$, set to 0 below 2: Omicron's
  Eq. 2. One difference: each tile's $|X^\text{wh}|^2$ is divided by the noise variance measured in its own stretch of
  the chunk (`local_variance`). In stationary Gaussian noise this is 1 on average, so it changes $\hat\rho$ only by
  noise.
- **The same reported tile.** Tiles closer in time than `cluster-dt` (0.1 s) form a cluster, which reports its
  loudest tile (`transforms/trigger_clusterer.py`). Omicron also reports the loudest tile.
- **Its own whitening.** sgnax estimates the PSD from the data as it streams, so its first tens of seconds are whitened
  with a PSD that is still converging. Omicron estimates its own PSD per segment.

So everything in "What we expect" holds for sgnax too, with the same tiles: $\hat\rho = r\rho$ for a loud glitch, with
the same bound $r \le 1$ and the same $r$ as Omicron, as long as both reach the same best tile. A difference between the two
would come from the tile grid (the $Q$ and frequency ranges), from whitening, or from clustering. It would not come from the
estimator.

**The run.** Both pipelines run on the same eucaif v2.4 frames: v2's classes plus SineGaussian
(`sage_v2_calibration.yaml`), measured O3 noise cut at 10 Hz, and threshold 5 for both. For sgnax that is below its
default of 5.5, so the two are compared at the same threshold. sgnax uses 10–8192 Hz, $Q$ 3.3166–150, mismatch 0.2 and
cluster-dt 0.1 s (`run_sgnax.sh`). The matching and the fits are the ones above (`match_triggers.py` reads both
formats). `recovery.py` draws, per class, the sgnax paper's Figs. 4–5: recovered versus injected SNR, frequency,
found and missed, and the errors in SNR, frequency and time.

**Results:** pending, after the run at Livingston (README, "The calibration of eucaif v2.4").

## Limitations

1. **A quarter of the injections are missed in every class** (found 0.71–0.77), even though only 24% have an optimal
   SNR below 12. The share is the same for classes Omicron sees well and badly, and the classes are interleaved in
   every frame. So whole frames, or the ends of Omicron's segments, may be missing triggers. To check: the share found
   per frame and per SNR bin (`matched.csv`).
2. **Found also counts noise:** a missed glitch can be matched to a noise trigger, mostly for ScatteredLight, whose
   window is the widest. Omicron searches up to 8192 Hz; we will keep 10–1000 Hz.
3. **Faint glitches bias $r$ upwards:** near the threshold we only see those that noise helped. That is why $r$ is
   taken from SNR 12–200.
4. **Simulated shapes and Gaussian noise:** real glitches of a class may have another $r$.

## Next

The model of these ratios, the corrections and how SAGE applies them: `sage/data/noise/OMICRON_SNR.md`.

1. Find the missing quarter (Limitations 1).
2. Run the check of the corrections (`OMICRON_SNR.md`, Section 7).
3. Compare duration, bandwidth, $Q$ and frequencies too, for gengli 2.
4. Apply it to SAGE's populations, drawing $r$ from each class's measured values. Not during trencadis's phase 1: it
   would change the data between models.
5. Measure $r$ with sgnax on the v2.4 frames and compare it with Omicron's, class by class ("sgnax, Omicron's
   successor").
6. After the Gaussian v2.4 results: inject SAGE glitches into clean O3 L1 strain, to test Omicron's and sgnax's PSD
   estimates and the real background ($r$ itself should not change).

## Appendix: Omicron, sgnax and SAGE's Q-transform

The three compute the same tiles and serve two purposes: Omicron and sgnax detect glitches and measure their SNR;
SAGE's Q-transform makes the inputs of machine-learning models.

**What they share.** A tile $(\tau, \phi, Q)$ has a bisquare window in frequency of bandwidth $\Delta f = \phi\sqrt{11}/Q$,
and its coefficient $X$ is the inverse FFT of the whitened data's spectrum times that window; in noise,
$X = n_1 + i n_2$. Tiles are spaced so that neighbours lose at most a fraction $\mu$ of energy ($\mu = 0.2$): a metric
step of $2\sqrt{\mu/3}$ in $\ln Q$, $\ln f$ and time. The code: Omicron's C++, sgnax's `metric.py` and
`transforms/qtransform.py`, and `sage/dsp/qtransform.py`, which reproduces gwpy's `q_transform`. Up to its
normalisation, a tile is the same number in all three.

**Where they differ: the normalisation.**

- **Omicron and sgnax** scale $X$ so that noise gives $\langle|X|^2\rangle = 2$ exactly. Then $\hat\rho = \sqrt{|X|^2 - 2}$ is an
  SNR ("Why noise gives 2").
- **SAGE (gwpy)** divides each tile's $|X|^2$ by the median $|X|^2$ of its frequency row, $E = |X|^2/\text{median}$. In
  noise $|X|^2$ is exponential with mean 2, whose median is $2\ln 2 = 1.39$, so $E$ has median 1 and mean
  $1/\ln 2 = 1.44$. $E$ is not an SNR. Where the row's median is set by noise,
  $$\hat\rho^2 \approx 2\ln 2 \cdot E - 2 ;$$
  a long or loud glitch raises its row's median and breaks this (e.g. ScatteredLight).

**The rest:**

| | Omicron | sgnax | SAGE |
|---|---|---|---|
| Purpose | triggers, offline | triggers, streaming (successor) | images and tiles for ML |
| Code | C++, per segment | Python/torch on SGN | torch, batched; equals gwpy to ~1e-6 |
| Whitening | its own PSD per segment | PSD estimated as it streams (warm-up) | FIR with a known ASD, ends cropped |
| Value per tile | $\hat\rho = \sqrt{\|X\|^2 - 2}$ | the same, with a local-variance correction | $E = \|X\|^2/$row median |
| $Q$, frequency (our runs) | production ini | 3.32–150, 10–8192 Hz | 4–64, 10–1000 Hz (v2) |
| Selection | $\hat\rho \ge 5$ | $\hat\rho \ge 5$ (default 5.5) | none: every tile |
| Output | loudest tile per cluster | loudest tile per 0.1 s cluster | the Q-plane with the loudest tile, spline-interpolated to 256×256 |
| Phase | reported | reported | lost in the image; kept in the complex tiles at $Q$ = 5.7 and 45.3 (`tiles_q`), which can be inverted |

**What it means here.**

1. **$r$ carries over between Omicron and sgnax:** same estimator, so a difference points to whitening or tiling.
2. **SAGE's images are not on the SNR scale:** a glitch's brightest pixel is a median-normalised energy, and the
   spline can overshoot or smooth the peak tile. The calibration's $r$ applies to the SNR SAGE injects, not to pixel
   values.
3. **The $Q$ ranges differ:** sgnax starts at $Q = \sqrt{11} = 3.32$, the smallest $Q$ for which the bisquare window fits
   ($Q' = Q/\sqrt{11} = 1$); SAGE starts at 4, so very short glitches (blips, WhiteNoiseBurst) match its tiles a
   little less well.
