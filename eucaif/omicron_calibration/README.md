# Calibrating SAGE's glitch SNR against Omicron and sgnax

**Status, 16 December 2026.**

- **Done:** the theory and the ideal-tile model; one Omicron run on Gaussian noise (300 glitches per class); the
  corrections it gives, in SAGE as the opt-in `omicron_ratio`; the model's predictions for eucaif v2.4's classes;
  run 2, eucaif v2.4 with Omicron and sgnax on the same frames (14 classes × 1000, Section 6.6), and the Gaussian
  model of the spread around $\bar k$ (Section 6.7).
- **Running:** run 3, the check of the correction: the same glitches injected at target / $\bar k$ (Section 9.1).
- **To do:** the same calibration in real detector noise.

**In short.** A glitch catalogue's SNR is Omicron's, the SNR of its loudest tile, $\hat\rho$. SAGE injects glitches
at an optimal SNR $\rho$. Each glitch has a ratio $k = \hat\rho/\rho$, and each class a mean ratio $\bar k \le 1$, fixed
by the glitch's shape (Section 5): for a loud glitch $\hat\rho \approx \bar k\rho$. Measured
with Omicron on SAGE's glitches, $\bar k$ goes from 0.95 (sine-Gaussian) to 0.81 (Blip), 0.64 (scattered-light arch) and
0.51 (white-noise burst). Taking a catalogue's SNRs as optimal SNRs, as SAGE and GWForge do, makes simulated glitches
5–50% fainter than the real glitches behind the same numbers.

## 1. Why this matters

**Where SAGE's glitch SNRs come from.** SAGE's glitch populations take their rates and SNR distributions from Gravity
Spy (O3a), and Gravity Spy's SNR is Omicron's. SAGE, like GWForge, draws a glitch's SNR from that distribution and
injects it as an *optimal* SNR, the SNR a perfect matched filter would give. Omicron reports less (Section 3). So
the same number means a louder glitch in the catalogue than in the simulation, and how much louder depends on the
class.

**Why it matters for mock data challenges (MDCs).** An MDC injects simulated signals, and here glitches, into
detector-like data, to test analyses whose answer we know. Its glitches are only useful if they are as loud, class
by class, as the real ones the analyses will meet. Too faint, and every test is easier than reality:

- **Searches:** fewer and fainter glitches in the background, so the false-alarm rates measured on the MDC are too
  optimistic.
- **Glitch subtraction** (trencadis, DeepExtractor): residuals measured on faint glitches understate what is left of
  loud real ones. ScatteredLight and WhiteNoiseBurst, the classes with the lowest $\bar k$, are those that trencadis
  extracts worst.
- **Classifiers and generative models** (gengli, Gravity Spy-like) trained on simulations would see another loudness
  distribution than the one they are applied to.
- **Comparing with a catalogue:** a simulated population can only be compared with Gravity Spy's on Omicron's scale.

The fix is a number per class (or per glitch): inject at $\rho = \hat\rho/\bar k$, with $\hat\rho$ drawn from the
catalogue (Section 7).

**Evidence from real glitches.** Two independent fits to real O3 glitches give an optimal-like SNR to compare with
Gravity Spy's (`sage/data/noise/ANALYTIC_GLITCHES.md`):

- **Antiglitch** matched-filters each glitch with its fitted model. For 3874 glitches, Gravity Spy's SNR over
  Antiglitch's (both above 12) has median 0.78 for Blip, 0.85 for Blip_Low_Frequency, 0.86 for Koi_Fish and 0.92 for
  Tomte: close to the $\bar k$ we measure on SAGE's glitches (Blip 0.81, KoiFish 0.86, Tomte 0.92).
- **ArchEnemy** matched-filters scattered-light arches. Gravity Spy's SNR over ArchEnemy's is 0.96 for single arches
  and 0.85 for several harmonics added in quadrature: upper bounds on $\bar k$, since ArchEnemy misses what lies outside its
  templates.

**Why sgnax too.** Omicron is not expected to run past IR1. Its successor, sgnax, computes the same tiles and the same
SNR (Section 8). Calibrating both on the same frames tells whether a catalogue made with sgnax will be on the same
scale, glitch by glitch.

## 2. The data

This section describes run 2, the calibration of eucaif v2.4 (data tag `eucaif-dataset-v2.4`). Omicron and sgnax
analyse the same frames, so the two pipelines can be compared glitch by glitch. EuCAIF v2 is SAGE's benchmark dataset.
It is made of 4 s windows of H1 and L1 noise, half of which contain a BBH signal, and its glitches follow the rates and
SNR distributions of Gravity Spy's O3a catalogue. Version 2.4 colours the noise with the measured O3 spectra and cuts
every glitch below 10 Hz (`eucaif/v2/README.md`). Run 3 (Section 9.1) injects exactly the same glitches, and only
their SNRs are different.

### 2.1 How we inject

The frames are made by `make_injections.py`, which adds the glitches with `GlitchPopulation.apply`, the same code
that builds v2.4. The steps are the following.

1. **The noise.** The noise is stationary and Gaussian, and its one-sided power spectral density is L1's measured O3
   spectrum, $S_n(f) = \mathrm{ASD}(f)^2$ (LIGO-T2000012, `aligo_O3actual_L1.txt`). SAGE interpolates the ASD in
   log and sets it to zero below 10 Hz, as for v2's noise. The data are sampled at $f_s$ = 16384 Hz, Omicron's
   production rate, and written in frames of 1024 s separated by 64 s without data. The noise of each frame is drawn
   independently, with the seed `seed × 100003 + frame`. This way no frame boundary falls inside continuous data,
   which matters because pyomicron analyses each frame as its own segment.
2. **The injection times.** A glitch is injected every 16 s, from 96 s to 928 s into each frame, which gives 53
   slots per frame. The 14 classes are interleaved (Blip, Tomte, ..., ScatteredLightT3, then Blip again), so every
   frame holds all classes and a problem in one frame cannot bias a single class. The 16 s spacing keeps neighbouring
   glitches apart, and the 96 s margins keep them away from the frame's ends, where Omicron's analysis is padded.
   A chunk of 50 glitches per class (700 glitches) fills 14 frames, and chunk $i$ starts at GPS time
   $1.4\times10^9 + i\times10^6$.
3. **The shape.** Each class has a generator (Section 2.2) that draws a strain shape $h(t)$ in an array of the
   class's duration $D$, with the glitch centred at $t_c = D/2$. The array is multiplied by a Tukey window with
   $\alpha$ = 0.1 so that it starts and ends at zero, and it is placed so that $t_c$ falls on the injection time. The
   amplitude of $h$ is irrelevant at this stage, because the next step fixes it.
4. **The band limit and the SNR.** Let $\tilde h(f)$ be the Fourier transform of the shape. Every frequency below
   $f_\text{low}$ = 10 Hz is removed with a sharp cut, as v2.4 does with `glitch_f_low`. The optimal SNR of what
   remains is

   $$\rho_0^2 = 4\int_{f_\text{low}}^{f_s/2} \frac{|\tilde h(f)|^2}{S_n(f)}\, df ,$$

   which is the SNR a filter matched exactly to this glitch would give in this noise. The shape is then scaled by
   $\rho/\rho_0$, with $\rho$ the SNR drawn in step 5, so the strain added to the noise is

   $$h_\text{inj}(t) = \frac{\rho}{\rho_0}\,\mathcal F^{-1}\left[\tilde h(f)\,\Theta(f - f_\text{low})\right](t) ,$$

   where $\Theta$ is the Heaviside step function. Only the part of the glitch above 10 Hz is injected, and the SNR
   counts only that part, which is also the band Omicron searches. This is the meaning of $\rho$ everywhere in these
   notes.
5. **The SNRs.** The SNR is drawn log-uniformly between 5 and 200, that is $\ln\rho \sim U(\ln 5, \ln 200)$, so
   that its density is $p(\rho) \propto 1/\rho$ and every factor of SNR holds the same number of glitches. This
   replaces the class's own distribution from Gravity Spy (the power law `snr_index`, and KoiFish's range 20–1000),
   because a calibration needs every SNR to be equally well covered. In run 3 the drawn number is instead the target
   Omicron SNR $T$, and the glitch is injected at $\rho = T/\bar k$, with $\bar k$ the class's ratio measured in run 2.
6. **The records.** `injections.csv` stores, for every glitch, its GPS time, its class, $\rho$ and all the parameters
   drawn for its shape. The frames themselves are not kept, because the seeds and the SAGE commit reproduce them
   exactly (Section 12.3).

### 2.2 What we inject: one shape per class

In every equation below, $t$ is the time measured from the glitch's centre, so $t = 0$ is the injection time. We
write $U(a, b)$ for a uniform distribution and $\log U(a, b)$ for a log-uniform one. The shapes are implemented in
`sage/data/noise/analytic_glitches.py`, and the ranges are those of `sage_v2_calibration.yaml`. For Ringdown and
SineGaussian, the decay time is given by the quality factor $Q$ through $\tau = Q/(\sqrt2\,\pi f_0)$, McGAN's
convention.

The list holds all 14 classes. The eight in plain text are v2.4's benchmark classes, made exactly as in the dataset,
and `tests/test_eucaif_v2.py` checks that they are still identical to v2's. The six in *italics* exist only for the
calibration. Five of these are ScatteredLight with a fixed number of arches. v2.4's ScatteredLight mixes one to four
harmonics and trains of one to three arches, so its $\bar k$ is an average over these configurations. Measuring each
configuration on its own tells us how $\bar k$ falls as the energy is shared between arches (Section 4.1), which is what
we need to build a calibrated scattered-light class for the SAGE benchmark.

- **Blip** (Antiglitch model, array of $D$ = 0.5 s). Antiglitch defines the glitch in frequency, as a Gaussian bump
  in $\ln f$ centred on the central frequency $f_0$. The parameter $b$ (`gbw`) is an inverse bandwidth: a larger $b$
  gives a narrower spectrum and therefore a longer glitch. In time the shape is

  $$h(t) \propto \int_0^\infty \exp\left[-\frac{b}{2}\ln^2\left(\frac{f}{f_0}\right)\right] \cos(2\pi f t + \varphi)\, df ,$$

  with $f_0 \sim \log U(12, 260)$ Hz and $b \sim \log U(0.29, 4.2)$. The phase $\varphi$ is 0 or $\pi$, which only
  chooses the sign of the glitch.
- **Tomte** (Antiglitch model, $D$ = 1 s). Tomte has the same shape as Blip, but it sits lower in frequency and has
  a narrower spectrum, so it lasts longer: $f_0 \sim \log U(12, 26)$ Hz and $b \sim \log U(1.4, 7.0)$. Its phase is
  always $\varphi = \pi$.
- **BlipLowFrequency** (Antiglitch model, $D$ = 0.5 s). It also has the Blip shape, with
  $f_0 \sim \log U(12, 48)$ Hz, $b \sim \log U(0.61, 6.4)$ and $\varphi$ equal to 0 or $\pi$.
- **KoiFish** (Antiglitch model, $D$ = 0.5 s). It has the Blip shape as well, with $f_0 \sim \log U(10, 168)$ Hz
  and $b \sim \log U(0.31, 7.5)$. Its phase is drawn uniformly, $\varphi \sim U(0, 2\pi)$.
- **Ringdown** (McGAN model, $D$ = 1 s). A ringdown is a sinusoid that starts at $t = 0$ and decays exponentially:

  $$h(t) = \Theta(t)\, e^{-t/\tau} \sin(2\pi f_0 t + \varphi) ,$$

  with $f_0 \sim U(70, 250)$ Hz, $Q \sim U(9, 20)$ and $\varphi \sim U(0, 2\pi)$.
- **WhiteNoiseBurst** (McGAN model, $D$ = 1 s). A burst is Gaussian white noise $n(t)$, filtered by a band-pass
  Butterworth filter $B$ of 5th order between 70 and 250 Hz, and multiplied by a Gaussian envelope:

  $$h(t) = e^{-t^2/\tau}\,(B * n)(t) ,$$

  with $\tau \sim U(10^{-4}, 10^{-2})$ s². In McGAN's convention $\tau$ has units of s², so the envelope's standard
  deviation is $\sqrt{\tau/2}$, between 7 and 71 ms. Each burst is a different realisation of the noise.
- **GaussianBlip** (McGAN model, $D$ = 1 s). It is a single Gaussian pulse,

  $$h(t) = e^{-t^2/\tau^2} ,$$

  with $\tau \sim U(0.01, 0.032)$ s. Its spectrum, $\propto e^{-(\pi f\tau)^2}$, is centred on 0 Hz, so a long pulse
  has almost no energy above 10 Hz. After the cut, it would be scaled up into a ringing line just above 10 Hz rather
  than a blip. For this reason the upper bound of $\tau$ is capped at $1/(\pi f_\text{low})$ = 32 ms, where the
  spectrum at 10 Hz has fallen to $1/e$ of its peak, instead of McGAN's 50 ms.
- ***SineGaussian*** (McGAN model, $D$ = 1 s). It is a sinusoid under a Gaussian envelope,

  $$h(t) = e^{-t^2/\tau^2} \sin(2\pi f_0 t + \varphi) ,$$

  with $f_0 \sim U(70, 250)$ Hz, $Q \sim U(3, 20)$ and $\varphi \sim U(0, 2\pi)$. It is the reference class, because
  its shape is close to one of Omicron's tiles, so it measures how far even the best case is from $\kappa = 1$.
- **ScatteredLight** (ArchEnemy model, $D$ = 3.6 s). Light scattered off a surface that moves back and forth acquires
  a phase that is itself a sine of time. Over half a period $T$ of the motion, the instantaneous frequency of the
  resulting signal is $f(t) = f_f\cos(\pi t/T)$ for $-T/2 \le t \le T/2$. It rises from zero to the fringe frequency
  $f_f$ and falls back, which draws the arch seen in a Q-scan. Light scattered $k$ times picks up $k$ times the
  phase and draws a harmonic arch at $k f_f$. The shape is

  $$h(t) = w(t) \sum_{k=1}^{K} a^{k-1} \sin\left[2kTf_f \sin\left(\frac{\pi t}{T}\right) + \varphi_k\right] ,$$

  where $w$ is a Tukey window with $\alpha$ = 0.2 over each arch. The parameters are $f_f \sim U(12, 60)$ Hz,
  $T \sim U(1.8, 3.5)$ s and $\varphi_k \sim U(0, 2\pi)$, and each harmonic's strain is $a$ = 0.6 times the
  previous one. The number of harmonics $K$ is 1, 2, 3 or 4, with probabilities 0.4, 0.3, 0.2 and 0.1. A train of
  $M$ arches is the same phase continued over $M$ half periods, so its arches follow one another every $T$. $M$ is
  1, 2 or 3, with probabilities 0.71, 0.17 and 0.12, as measured by ArchEnemy in O3b. One arch of the train, chosen
  at random, is centred at $t = 0$, and the train is cut at the edges of the 3.6 s array, as Gravity Spy's window
  would cut it.
- ***ScatteredLightArch*** ($D$ = 3.6 s). It is a single arch, the ScatteredLight shape with $K = 1$ and $M = 1$:

  $$h(t) = w(t)\sin\left[2Tf_f \sin\left(\frac{\pi t}{T}\right) + \varphi\right] .$$

- ***ScatteredLightH2*** ($D$ = 3.6 s). It is an arch together with its second harmonic ($K = 2$, $M = 1$):

  $$h(t) = w(t)\left(\sin\left[2Tf_f \sin\left(\frac{\pi t}{T}\right) + \varphi_1\right] + 0.6\,\sin\left[4Tf_f \sin\left(\frac{\pi t}{T}\right) + \varphi_2\right]\right) .$$

- ***ScatteredLightH3*** ($D$ = 3.6 s). It has three harmonics ($K = 3$, $M = 1$), whose strains are weighted by 1,
  0.6 and 0.36.
- ***ScatteredLightT2*** ($D$ = 7.1 s). It is a train of two arches ($K = 1$, $M = 2$): the phase
  $2Tf_f\sin(\pi t/T)$ continues over $2T$, and the Tukey taper is applied only at the two ends of the train. The
  whole train fits in the array and is centred at $t = 0$, so the injection time falls between the two arches.
- ***ScatteredLightT3*** ($D$ = 10.6 s). It is a train of three arches ($K = 1$, $M = 3$), centred on the middle arch.

The figure below shows one frame of these data, made by the run's own code (`make_injections.py`) with one glitch
of each class. The only difference from the run is that every glitch is injected at $\rho = 30$, so that each shape
is clearly visible; in the run the SNRs are log-uniform between 5 and 200.

![One frame of the calibration data](../../docs/_static/omicron_snr/data_example.png)

*The top panel shows the whole 256 s frame as whitened strain, with the class of each injection written above it,
one every 16 s. The strain is whitened as the pipelines do it, with the ASD estimated from the frame itself. Most
glitches are hardly visible in the time series, even at $\rho = 30$, because their energy is spread over many
cycles. Only the short ones (the Antiglitch classes and Ringdown) stand out as spikes. The panels below show the Q-transform around each
injection (gwpy, $Q$ from 4 to 64, energy normalised by its median), over the class's duration. In this draw the
ScatteredLight glitch happens to be a single arch. The H2 and H3 panels show the harmonics at $2f_f$ and $3f_f$,
which are louder than the strain ratio of 0.6 suggests, because the detector is more sensitive at those
frequencies. The T2 panel shows that the injection time falls between the two arches of the train.
`plot_data_example.py` makes the figure, and its docstring gives the commands.*

**Run 1** (Section 6.1) was the first test. It used Omicron alone, on 8 classes of the earlier glitch-frame
population (`eucaif/glitch_frames/sage_analytic_glitches_dense.yaml`, SAGE commit `5e78c54`), with 300 glitches per
class. Its noise and injection were the same as above, except that the glitches were not cut at 10 Hz.

## 3. What Omicron measures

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

$$\hat\rho = \kappa \rho, \qquad \kappa = \max_{\tau, \phi, Q} \frac{|X_h(\tau,\phi,Q)|}{\rho} \le 1 .$$

- **The bound** is Bessel's inequality: a projection can't be longer than the vector.
- **$\kappa$ depends on the glitch's shape, not on its SNR.** It is 1 only for a glitch identical to a tile.
- **For a sine-Gaussian, $\kappa \ge \sqrt{0.8} = 0.89$:** Omicron's tile spacing (`mismatch-max = 0.2`) allows a loss of up to
  20% of the energy, if the glitch's $Q$ and frequency are in its range.
- **Omicron only sees what is above 10 Hz** (`frequency-range = 10 8192`). An optimal SNR that also counts energy
  below 10 Hz lowers $\kappa$ further (GaussianBlip, Section 6.2).
- **With noise it is approximate:** noise changes each tile's $\hat\rho$, and Omicron keeps the loudest, so faint
  glitches come out louder (Section 5, step 4).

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
  triggers per second of Section 5, step 5.

## 4. The model: $\kappa$ of one ideal tile

`eucaif/omicron_calibration/tile_ratio.py` computes, for each simulated glitch, the largest $|X_h|/\rho$ any tile
can reach. It assumes no noise and tiles placed anywhere (not on Omicron's grid).

**The whitened glitch.** SAGE makes the glitch $\tilde g(f)$ in strain, keeps only frequencies above $f_\text{low}$
if asked (`apply(..., f_low=...)`), and scales it so that its optimal SNR is

$$\rho^2 = 4\int_{f_\text{low}}^{\infty} \frac{|\tilde g(f)|^2}{S_n(f)}  df ,$$

with $S_n$ the one-sided noise power spectral density. Whitening divides by $\sqrt{S_n}$: in the units where the
whitened noise has unit variance per sample, the whitened glitch $h[n]$, $n = 0, \dots, N-1$, has
$\lVert h\rVert^2 = \sum_n h[n]^2 = \rho^2$. As $\kappa$ is a ratio we set $\rho = 1$: $h$ has unit norm.

**One tile, in the frequency domain.** Let $H_k$ be the discrete Fourier transform of $h$ at frequency
$f_k = k f_s/N$. A tile of frequency $\phi$, quality factor $Q$ and time $\tau$ is the complex series $g$ whose
transform is

$$G_k = W(f_k)  e^{-2\pi i f_k \tau}  \text{for } f_k > 0, \qquad G_k = 0  \text{otherwise},$$

with the bisquare window $W(f) = (1-((f-\phi)/\Delta f)^2)^2$ for $|f-\phi| < \Delta f = \phi\sqrt{11}/Q$, and 0
outside. Its real and imaginary parts, $g = u + i v$, are the two quadratures.

**Why $u$ and $v$ are orthogonal and of equal norm.** Parseval's theorem for the DFT is
$\sum_n a[n]  b^*[n] = \frac{1}{N}\sum_k A_k B_k^*$. The transform of $g^*$ is $G^*_{-k}$, so
$\sum_n g[n]^2 = \frac{1}{N}\sum_k G_k G_{-k}$, which is 0 because $G$ has no negative frequencies. Expanding,
$\sum_n g^2 = \lVert u\rVert^2 - \lVert v\rVert^2 + 2i\langle u, v\rangle = 0$: the two quadratures have the same norm
and are orthogonal. Each has half the norm of $g$:

$$\lVert u\rVert^2 = \lVert v\rVert^2 = \tfrac{1}{2}\lVert g\rVert^2 = \frac{1}{2N}\sum_k W(f_k)^2 .$$

**The tile's coefficient.** With $u$ and $v$ scaled to unit norm, the glitch's coefficient is
$|X_h|^2 = \langle h, u\rangle^2 + \langle h, v\rangle^2 = |\langle h, g\rangle|^2 / \lVert u\rVert^2$, and Parseval
again gives

$$|X_h(\tau,\phi,Q)| = \sqrt{\frac{2}{N\sum_k W(f_k)^2}} \Big|\sum_{k} W(f_k)  H_k  e^{2\pi i f_k \tau}\Big| .$$

The sum over $k$ is an inverse FFT, so one FFT gives every $\tau$ on the sample grid at once. In this normalisation
the noise's coefficient has unit variance in each quadrature, as in Omicron's Eq. 2 (Section 3).

**The scan.** $Q$ takes 24 log-spaced values in 3.32–150 (Omicron's `q-range`), $\phi$ goes from 10 Hz in steps of
1% until the window reaches Nyquist, and $\tau$ takes every sample. Then

$$\kappa_\text{model} = \max_{\tau, \phi, Q} |X_h(\tau,\phi,Q)| \le 1 .$$

- **Exact:** the bound (Bessel), and $\kappa_\text{model} = 1$ for a glitch identical to a tile.
- **An upper bound of Omicron's $\kappa$:** the scan is much finer than Omicron's tiles (Section 3), so
  Omicron's $\kappa$ lies between $\sqrt{0.8} \kappa_\text{model} = 0.89 \kappa_\text{model}$ and $\kappa_\text{model}$.
- **Not modelled:** noise, Omicron's own spectrum estimate and its clustering of tiles into triggers.
- **Checks:** a series that is itself a tile gives 1.0000; white noise of unit norm gives 0.04.

Each glitch is computed twice, with the same random parameters: without a low-frequency cut, as the calibration run
made them, and with $f_\text{low} = 10$ Hz, as SAGE's datasets do (`glitch_f_low: 10`).

### 4.1 Sets of arches

Scattered light often makes several arches at once: harmonics stacked in frequency, or trains one period apart in
time. Split a glitch into $M$ parts $h = \sum_j h_j$ that fall in separate tiles, with optimal SNRs $\rho_j$.

- **Assumption:** the parts barely overlap in time or frequency, so they are orthogonal and $\rho^2 = \sum_j \rho_j^2$.
- **Omicron reports one tile,** which can match at most one part, with that part's own single-arch ratio $\kappa_1$.

Then

$$\kappa = \frac{\hat\rho}{\rho} \approx \kappa_1 \frac{\max_j \rho_j}{\sqrt{\sum_j \rho_j^2}} .$$

For a train of $M$ equal arches this is $\kappa_1/\sqrt M$. For harmonics whose SNRs are $s_h$ times the lowest one's it is
$\kappa_1/\sqrt{1 + s_2^2 + s_3^2 + \dots}$. So one $\bar k$ per class describes a mix of single arches and sets poorly; a
correction can instead use each glitch's `n_harmonics`, `harmonic_ratio` and `n_train`, which SAGE stores. Run 2
measures $\kappa$ for one arch, 2 and 3 harmonics, and trains of 2 and 3, to test this with Omicron itself (Section 6.5).

## 5. The measurement and the fits, step by step

| | |
|---|---|
| Glitches | 8 classes of `sage_analytic_glitches_dense.yaml`, 300 each (2400), optimal SNR log-uniform in 5–200 |
| Noise | Gaussian, with L1's O3 spectrum (LIGO-T2000012), frames of 1024 s at 16384 Hz, an injection every 16 s |
| Omicron | L1's production settings (`omicron_production.ini`), SNR threshold 5 |
| Matching | the loudest trigger within half the class's duration of the glitch (at least 0.25 s) |

Omicron made 15 553 triggers. A first look with 10 glitches per class (865 triggers) agreed with what follows.

What `match_triggers.py` computes for one class, with glitches $i = 1, \dots, N$. `fit_steps.py` draws the steps
for each class. The figure shows them on a **simulated** toy class in which every glitch has $\kappa = 0.8$, so $\bar k = 0.8$ at every SNR: Omicron's
estimator (Eq. 2) on 12 noisy tiles per glitch, the threshold, and noise triggers (details in the script). So we know
what the fits should give. To draw the real classes, run it on `matched.csv` (Section 12, step 6).

![The fit's steps on a simulated class](../../docs/_static/omicron_snr/fit_steps_simulated.png)

**1. One ratio per glitch.** Glitch $i$ is injected at optimal SNR $\rho_i$. If Omicron finds it (step 5), it
reports $\hat\rho_i$, and we keep

$$k_i = \frac{\hat\rho_i}{\rho_i} .$$

We call $k_i$ the glitch's ratio, and $\bar k$ (step 3) the class's ratio, the one number per class that the
correction uses.

Panel 1 shows $\hat\rho_i$ against $\rho_i$. Without noise, every point would lie on the line $\hat\rho = \bar k\rho$.

**2. Medians per bin.** The glitches are grouped by $\rho_i$ into the bins 5–8, 8–12, 12–20, 20–40, 40–80 and
80–200. In each bin we take the median of the $k_i$ and its 16th and 84th percentiles; for a Gaussian these are
$\mu\pm\sigma$ (panel 2, blue). We use the median, not the mean, because a few glitches are matched to a noise trigger
(step 5) and get any $k_i$: adding such outliers moves the median little, and the mean as much as they like.

**3. The class's $\bar k$.** Above $\rho = 12$ the medians don't change with $\rho$, as expected for $\bar k$ fixed by the
shape. So $\bar k$ is the plain mean of the four medians $m_b$ of the bins from 12 to 200,

$$\bar k = \frac{1}{4}\sum_{b=1}^{4} m_b ,$$

where $b$ numbers the bins. This is a choice: $\bar k$ is not the plain mean of the $k_i$ above 12. A median is
barely moved by a neighbouring injection's trigger, and each bin weighs the same whatever its number of glitches.

the black line of panels 1 and 2. In the toy it gives back 0.80. It is the bold column of the Results table and the input of
`fit_corrections.py`.

**4. The power law.** As a second description we fit $\hat\rho = a \rho^{ b}$ to all found glitches. Taking logs,
$y_i = \ln\hat\rho_i$ and $x_i = \ln\rho_i$, it is the straight line $y = \ln a + b x$, and least squares minimises

$$S(a, b) = \sum_i \left(y_i - \ln a - b x_i\right)^2 .$$

Setting $\partial S/\partial \ln a = 0$ and $\partial S/\partial b = 0$ gives

$$b = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2}, \qquad \ln a = \bar y - b \bar x ,$$

with $\bar x$ and $\bar y$ the means (`np.polyfit(x, y, 1)`). Dividing by $\rho$, the ratio the law predicts is

$$k(\rho) = a \rho^{ b-1} ,$$

the orange curve. It is constant only if $b = 1$, and then $a = \bar k$. In the toy the fit gives $a = 0.90$ and $b = 0.97$,
although the true ratio is 0.80 at every SNR. If $b < 1$ the predicted ratio keeps falling: In the real data (Section 6.1), GaussianBlip's
$1.01 \rho^{-0.09}$ gives $1.01 \times 200^{-0.09} = 0.63$ at $\rho = 200$, where the median is 0.89. That is why
we use $\bar k$.

**Why $b < 1$: the faint glitches we find are the ones noise lifted.** In one tile, noise doesn't raise $\hat\rho$
on average. With $X^\text{wh} = X_h + n_1 + i n_2$,

$$\langle |X^\text{wh}|^2 \rangle = |X_h|^2 + 2 \quad\Rightarrow\quad \langle \hat\rho^2 \rangle = |X_h|^2 ,$$

exact except where Eq. 2 sets $\hat\rho$ to 0, that is when $|X^\text{wh}|^2 < 2$. Three selections lift the faint
glitches instead:

- **The loudest tile:** Omicron keeps the loudest of the tiles that see the glitch, each with its own noise. On
  average, the maximum of several noisy values is above the largest of their means.
- **The threshold:** only triggers with $\hat\rho \ge 5$ exist. At $\rho = 6$ and $\bar k = 0.8$, $\bar k\rho = 4.8$, so a
  glitch is found only if noise pushed it up. The ones found have $k > \bar k$ (about 0.9 in the toy's first bin), and the
  others are missing (panel 3).
- **Noise triggers:** a noise trigger louder than the glitch takes its place (step 5).

For loud glitches all three are small, because noise moves $\hat\rho$ by about 1 out of $\bar k\rho$. So only the faint
points are lifted, and the straight line through all of them in log-log tilts: $b < 1$ and $a > \bar k$ (compare the
power-law and $\bar k$ columns in Section 6.1).

**5. Matching and the noise column.** A glitch at time $t_i$ is matched to the loudest trigger within $\pm\Delta t$
of it, with $\Delta t$ half the class's duration (at least 0.25 s). Noise triggers arrive at random, about
$\lambda = 0.33$ per second (15 553 in about 46 000 s). For a Poisson process the chance of none in a window of length
$2\Delta t$ is $e^{-2\lambda\Delta t}$, so a window holds a noise trigger with probability

$$p_\text{noise} = 1 - e^{-2\lambda\Delta t} = 1 - e^{-0.33 \times 0.5} = 0.15 \quad (\Delta t = 0.25 \text{s}) .$$

`match_triggers.py` measures it directly, with the same search at the empty times halfway between injections: that
is the noise column.

## 6. Preliminary results

### 6.1 Run 1: Omicron on Gaussian noise

Each glitch $i$ that Omicron found gives a ratio $k_i = \hat\rho_i/\rho_i$. The columns are:

- **5–8 to 80–200:** bins of the optimal SNR $\rho$. Each cell is the median of $k_i$ over the glitches found in that
  bin.
- **$\bar k$ (12–200):** the mean of the four medians from 12 to 200, the class's ratio.
- **Power law:** the least-squares straight line through all found glitches in log-log, $\hat\rho = a\rho^b$, written
  $a x^b$ with $x = \rho$.
- **Found:** the share of injected glitches with a trigger in their window.
- **Noise:** the share of windows with nothing injected that still hold a trigger, so how often a match is noise.

How each one is computed: Section 5.

| Class | 5–8 | 8–12 | 12–20 | 20–40 | 40–80 | 80–200 | $\bar k$ (12–200) | Power law | Found | Noise |
|---|---|---|---|---|---|---|---|---|---|---|
| SineGaussian | 1.01 | 0.96 | 0.96 | 0.95 | 0.95 | 0.95 | **0.95** | $0.99 x^{0.99}$ | 0.77 | 0.30 |
| Tomte | 1.01 | 0.94 | 0.92 | 0.92 | 0.92 | 0.92 | **0.92** | $0.99 x^{0.98}$ | 0.77 | 0.25 |
| Ringdown | 0.93 | 0.89 | 0.89 | 0.87 | 0.88 | 0.88 | **0.88** | $0.93 x^{0.99}$ | 0.76 | 0.27 |
| GaussianBlip | 0.96 | 0.81 | 0.89 | 0.91 | 0.83 | 0.89 | **0.88** | $1.01 x^{0.91}$ | 0.73 | 0.25 |
| KoiFish | 1.00 | 0.86 | 0.86 | 0.86 | 0.84 | 0.86 | **0.86** | $0.95 x^{0.97}$ | 0.73 | 0.15 |
| Blip | 0.87 | 0.79 | 0.80 | 0.79 | 0.84 | 0.80 | **0.81** | $0.84 x^{0.99}$ | 0.75 | 0.15 |
| ScatteredLight | 0.85 | 0.67 | 0.64 | 0.64 | 0.66 | 0.62 | **0.64** | $0.80 x^{0.95}$ | 0.76 | 0.56 |
| WhiteNoiseBurst | 0.71 | 0.59 | 0.55 | 0.50 | 0.50 | 0.48 | **0.51** | $0.75 x^{0.91}$ | 0.71 | 0.25 |

- **$\bar k$ is a constant of each class**, as expected: above SNR 12 the medians vary by at most a few hundredths
  (`plot_fits.py`).
- **Use $\bar k$, not the power law.** The fit includes every found glitch, also the faint ones that noise pushes up, and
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

![Omicron SNR / optimal SNR per class](../../docs/_static/omicron_snr/fits_300.png)

*Grey: each glitch found. Blue: median per SNR bin, with its 16–84% range. Black: $\bar k$, the mean of the medians
above SNR 12. Orange: the least-squares power law. Below SNR 12 (shaded), noise pushes the ratio up, because near
the threshold Omicron only finds the glitches that noise made louder.*

### 6.2 The model against the measurement

![measured k-bar against predicted kappa](../../docs/_static/omicron_snr/model_vs_measured.png)

With $\eta$ as defined in Section 7.1:

| Class | Measured $\bar k$ | Predicted $\kappa$, no cut | $\eta$ | Predicted $\kappa$, above 10 Hz |
|---|---|---|---|---|
| SineGaussian | 0.95 | 1.00 | 0.96 | 1.00 |
| Tomte | 0.92 | 0.97 | 0.95 | 0.97 |
| Ringdown | 0.88 | 0.90 | 0.98 | 0.90 |
| GaussianBlip | 0.88 | 0.97 | 0.91 | 0.98 |
| KoiFish | 0.86 | 0.93 | 0.92 | 0.93 |
| Blip | 0.81 | 0.91 | 0.89 | 0.91 |
| ScatteredLight | 0.64 | 0.64 | 1.01 | 0.64 |
| WhiteNoiseBurst | 0.51 | 0.50 | 1.02 | 0.50 |

- **The order of the classes is the model's.** Glitches whose energy spreads over many tiles lose most, because
  Omicron reports only the loudest tile.
- **$\eta$ lies between 0.89 and 1.02,** as expected (Sections 3–4). Short broadband glitches lose 8–11% to the tile
  spacing. Extended ones lose nothing, probably because noise also lifts the loudest of their many tiles.
- **GaussianBlip's two groups come from energy below 10 Hz.** It is a positive pulse $e^{-(t/\tau)^2}$ with
  $\tau$ = 10–50 ms, whose spectrum is centred on 0 Hz. The calibration run set the SNR without a low-frequency
  cut, so the SNR also counts energy below 10 Hz, which no tile sees. Up to $\tau \approx$ 30 ms that energy is
  small and $\kappa$ is 0.98. Beyond it, $\kappa$ drops to 0.4 at 50 ms (grey points below). Above 10 Hz, as SAGE's
  datasets inject glitches (`glitch_f_low: 10`), $\kappa$ stays at 0.91–0.99.
- **WhiteNoiseBurst's spread comes from $\tau$.** A longer burst spreads over more tiles, so $\kappa$ falls from about
  0.6 to 0.44. Each burst is a different noise realisation, which adds about ±0.1 of scatter.

![kappa against tau](../../docs/_static/omicron_snr/ratio_vs_parameter.png)

### 6.3 What it means

The correction is $\rho = \hat\rho/\bar k$: Gravity Spy's SNRs should be multiplied by 1.05
(SineGaussian) to 1.23 (Blip), 1.56 (ScatteredLight) and 2.0 (WhiteNoiseBurst) before SAGE uses them as optimal SNRs.
An arch listed at SNR 12 should be simulated at 19; SAGE now uses 12. So SAGE's glitches are probably too faint, mostly ScatteredLight and
WhiteNoiseBurst. These are also trencadis's worst classes, so it may do better on real ones (untested).

### 6.4 eucaif v2.4: the model's predictions

The ideal-tile model (Section 4) on v2.4's classes plus SineGaussian, with L1's and H1's O3 noise, glitches cut at
10 Hz, 60 per class (`corrections_v24/tile_ratio_L1.csv`, `tile_ratio_H1.csv`). Median $\kappa_\text{model}$:

| Class | L1 | H1 | Run 1, measured (other population, no cut) |
|---|---|---|---|
| SineGaussian | 1.00 | 1.00 | 0.95 |
| GaussianBlip | 0.99 | 0.94 | 0.88 |
| Tomte | 0.97 | 0.95 | 0.92 |
| BlipLowFrequency | 0.95 | 0.95 | |
| KoiFish | 0.93 | 0.93 | 0.86 |
| Blip | 0.91 | 0.92 | 0.81 |
| Ringdown | 0.90 | 0.90 | 0.88 |
| ScatteredLight (one arch, before v2.4) | 0.82 | 0.84 | 0.64 |
| WhiteNoiseBurst | 0.50 | 0.50 | 0.51 |

- **These are upper bounds.** Run 1 found Omicron at $\eta$ = 0.89–1.02 of the model (Section 6.2), so Omicron's $\bar k$
  for v2.4 should be about $0.9 \times$ these numbers for the short classes, and close to them for the extended ones.
- **The two detectors agree** to 0.05: $\bar k$ depends on the noise only through the whitening.
- **ScatteredLight is the old single arch** (fringe frequency 18.5–38 Hz), above run 1's 0.64, whose arches reached
  80 Hz and had no cut. v2.4's ScatteredLight, with harmonics and trains, is not in this table: run 2 measures it.

### 6.5 Sets of arches: the model

The ideal-tile model on the calibration's arch classes as they were before v2.4 (fringe frequency 18.5–38 Hz,
`harmonic_ratio` 0.2), L1's O3 noise, cut at 10 Hz, 60 per class (`sage/data/noise/ANALYTIC_GLITCHES.md`, section
4.5):

| Class | Arches | $\kappa_\text{model}$ median (16–84%) | Section 4.1 from $\kappa_1 = 0.82$ |
|---|---|---|---|
| one arch | 1 | 0.82 (0.76–0.93) | (0.82) |
| 2 harmonics | 2 | 0.65 (0.59–0.69) | $0.82/\sqrt{1 + 0.8^2} = 0.64$ |
| 3 harmonics | 3 | 0.65 (0.58–0.68) | $0.82/\sqrt{1 + 0.8^2 + 0.24^2} = 0.62$ |
| train of 2 | 2 | 0.58 (0.54–0.65) | $0.82/\sqrt 2 = 0.58$ |
| train of 3 | 3 | 0.47 (0.44–0.53) | $0.82/\sqrt 3 = 0.47$ |
| ArchEnemy's mix | 1–4 | 0.78 (0.56–0.90) | |

The simple model of Section 4.1 explains every class to within 0.03. Run 2 repeats this with v2.4's arches
(12–60 Hz, `harmonic_ratio` 0.6) and with Omicron and sgnax instead of the model.

### 6.6 Run 2: eucaif v2.4 with Omicron and sgnax

Run 2 injects v2.4's 14 classes, 1000 glitches each with $\rho$ log-uniform in 5–200, into L1's O3 Gaussian noise,
cut at 10 Hz as v2.4 makes them, and runs Omicron and sgnax on the same frames (Section 12.3). $\bar k$ is computed as
in Section 5 (the mean of the bin medians from $\rho = 12$), for each pipeline; "model" is the ideal tile of
Section 6.4 (L1) and $\eta$ = Omicron's $\bar k$ / model.

| Class | Omicron $\bar k$ | sgnax $\bar k$ | Model | $\eta$ | Run 1 | Found, Omicron / sgnax (of 1000) |
|---|---|---|---|---|---|---|
| SineGaussian | **0.96** | 0.94 | 1.00 | 0.96 | 0.95 | 991 / 990 |
| GaussianBlip | **0.94** | 0.90 | 0.99 | 0.95 | 0.88 | 974 / 989 |
| Tomte | **0.89** | 0.87 | 0.97 | 0.92 | 0.92 | 977 / 979 |
| Ringdown | **0.87** | 0.87 | 0.90 | 0.97 | 0.88 | 972 / 974 |
| BlipLowFrequency | **0.86** | 0.84 | 0.95 | 0.91 | | 975 / 974 |
| KoiFish | **0.85** | 0.84 | 0.93 | 0.91 | 0.86 | 970 / 966 |
| Blip | **0.81** | 0.79 | 0.91 | 0.89 | 0.81 | 967 / 964 |
| ScatteredLightArch (one arch) | **0.69** | 0.67 | | | | 954 / 989 |
| ScatteredLightT2 (train of 2) | **0.51** | 0.49 | | | | 995 / 995 |
| ScatteredLight (v2.4's mix) | **0.51** | 0.49 | | | 0.64 (old arch) | 959 / 972 |
| WhiteNoiseBurst | **0.50** | 0.49 | 0.50 | 0.99 | 0.51 | 920 / 916 |
| ScatteredLightH2 (2 harmonics) | **0.47** | 0.45 | | | | 951 / 973 |
| ScatteredLightT3 (train of 3) | **0.42** | 0.42 | | | | 999 / 1000 |
| ScatteredLightH3 (3 harmonics) | **0.40** | 0.39 | | | | 959 / 969 |

![Run 2, one row per class](../../docs/_static/omicron_snr/run2_snr.png)

*One row per class. Left: the Q-scan of an example of the class at $\rho = 30$ in white noise. Middle: the recovered
SNR $\hat\rho$ against the injected $\rho$, each found glitch (Omicron blue, sgnax orange), each pipeline's
$\hat\rho = \bar k\rho$ (dotted), the bound $\hat\rho = \rho$ (dashed), the band $\rho\pm\sqrt\rho$ of the sgnax paper
(dotted black) and the threshold. Right: every injection in the plane of $\rho$ and the class's main parameter
(duration $\tau$, central frequency $f_0$ or fringe frequency), as the sgnax paper's Fig. 4c: dots found, triangles
missed (down Omicron, up sgnax). `plot_snr.py`.*

- **The short classes behave as run 1 said.** $\eta$ = 0.89–0.97, the same band as run 1 (0.89–1.02), and the same
  $\bar k$ class by class (Blip 0.81, SineGaussian 0.95–0.96, Ringdown 0.87–0.88). GaussianBlip went from 0.88 to 0.94, as
  Section 6.2 predicted once its energy below 10 Hz is cut.
- **sgnax reads 1–5 % below Omicron, on the same trigger.** Glitch by glitch, on the glitches both find above
  $\rho = 12$, the median of $\hat\rho_\text{sgnax}/\hat\rho_\text{Omicron}$ is 0.95 (GaussianBlip) to 1.01, and for the
  short classes the two triggers are at the same time (within 50 ms) for every glitch. For the arches they are at the
  same time for only 67–87 %: in a train or a long arch several tiles are about as loud, and the two pipelines pick
  different ones, with the same $\bar k$.
- **v2.4's ScatteredLight is at 0.51**, not the old single arch's 0.64: with Gravity Spy's SNRs, SAGE's ScatteredLight
  is made about 2 times too faint, as WhiteNoiseBurst. The other classes are 1.05–1.24 times too faint.
- **Trains follow Section 4.1.** Against one arch (0.69): T2 0.74 ($1/\sqrt2 = 0.71$), T3 0.61 ($1/\sqrt3 = 0.58$), each a
  little above, as the loudest of several noisy tiles is.
- **Harmonics lose more than trains** (H2 0.68, H3 0.58 of one arch), unlike the model of Section 6.5, made with the old
  arches (`harmonic_ratio` 0.2, 18.5–38 Hz) and not v2.4's (0.6, 12–60 Hz). The loudest tile sits on the harmonic in
  28 % (ScatteredLight), 55 % (H2) and 40 % (H3) of the glitches, so the energy is split between the arches.
- **Omicron misses some loud glitches that sgnax finds.** 86 injections with $\rho > 20$, all found by sgnax, mostly
  long ones (ScatteredLightArch 28, GaussianBlip 18 with the longest $\tau$, ScatteredLight 18, H2 11, H3 8). All
  86 sit at six times in the frames: 240, 480 and 720 s, and 64 s after each, where 8–12 % of the injections are
  missed. Omicron analyses 124 s chunks every 120 s (overlap 4 s), each in two 64 s segments, so these are the
  chunks' starts and the first segments' ends; injections every 16 s meet them every 240 s. A glitch longer than the
  overlap that straddles such a boundary seems to be lost (not yet checked on Omicron's own trigger times). $\bar k$, from
  the glitches found, is not affected; in real data, where glitches fall at random times, this is of order 1 % of
  the long glitches.

### 6.7 The spread around $\bar k$: a Gaussian model

$\bar k$ is a mean of medians; using it as a correction also needs how far one glitch's $\hat\rho$ can be from $\bar k\rho$.

**The model.** Glitch $i$ has $k_i = \hat\rho_i/\rho_i$ (Section 5). Its loudest tile catches a share $\kappa_i$ of it,
which depends on its shape (an arch's height, a burst's realisation), and the noise adds $n_i$ with unit variance
per quadrature (Section 3), so for $\rho_i \gg 1$

$$\hat\rho_i = \kappa_i\rho_i + n_i, \quad n_i \sim N(0, 1) \qquad\Rightarrow\qquad k_i = \kappa_i + \frac{n_i}{\rho_i} .$$

Assume $\kappa_i \sim N(\bar k, s_\kappa^2)$ within a class: $s_\kappa$ is the class's intrinsic spread. The two terms are independent,
so their variances add:

$$k_i \mid \rho_i \sim N\!\left(\bar k,\; s_\kappa^2 + \frac{1}{\rho_i^2}\right) .$$

The noise term dominates for faint glitches, $s_\kappa$ for loud ones: the spread of $k$ falls as $1/\rho$ down to a floor.
This is also why the band $\rho\pm\sqrt\rho$ of the sgnax paper is not a $1\sigma$ band of noise: in $\hat\rho$ the noise
is $\pm1$ at every $\rho$, and what grows with $\rho$ is $s_\kappa\rho$.

**The fit** (`fit_ratio.py`). $\bar k$ is fixed at the class's $\bar k$ above, the number the correction uses; only $s_\kappa$ is
fitted, by maximum likelihood,

$$\hat s_\kappa = \arg\max_{s_\kappa} \sum_i \ln \phi\!\left(k_i;\; \bar k,\; s_\kappa^2 + \rho_i^{-2}\right),$$

with $\phi(\cdot\,; \mu, \sigma^2)$ the normal density, on the found glitches with $\rho_i \ge 12$ (below, the
threshold keeps only those noise lifted: Section 5) and $k_i \le 1.5$ (above, the trigger is a neighbouring
injection's: 75 of ScatteredLightT2's and 64 of T3's with Omicron).

**The tests.** If the model holds, the standardised residuals

$$z_i = \frac{k_i - \bar k}{\sqrt{\hat s_\kappa^2 + \rho_i^{-2}}}$$

are $N(0, 1)$. Their standard deviation tests the width; their shape is tested with Shapiro–Wilk and
Anderson–Darling, which both fit their own mean and scale, so they test the shape only. Shapiro–Wilk's statistic
$W$ compares the ordered $z_i$ with the values a Gaussian sample would have (1 for a perfect Gaussian); we quote its
$p$-value, the probability of a $W$ this low if $z$ were Gaussian, because $W$ alone has no scale (0.98 is a clear
rejection for 900 glitches, not for 30): $p < 0.05$ rejects. Anderson–Darling's $A^2$ weighs the tails more, and
rejects at 5 % above 0.78.

| Class | $s_\kappa$ | $s_\kappa/\bar k$ | std of $z$ | Shapiro–Wilk $p$, Omicron | $A^2$, Omicron | Shapiro–Wilk $p$, sgnax | $A^2$, sgnax |
|---|---|---|---|---|---|---|---|
| SineGaussian | 0.022 | 0.023 | 0.99 | 0.62 | 0.26 | 0.25 | 0.34 |
| GaussianBlip | 0.028 | 0.030 | 0.98 | 0.47 | 0.24 | 0.005 | 1.38 |
| Tomte | 0.031 | 0.035 | 0.99 | 0.98 | 0.22 | 5×10⁻⁴ | 1.27 |
| Ringdown | 0.018 | 0.021 | 0.97 | 0.77 | 0.27 | 0.42 | 0.32 |
| BlipLowFrequency | 0.048 | 0.056 | 0.98 | 5×10⁻⁵ | 2.52 | 0.03 | 0.92 |
| KoiFish | 0.081 | 0.095 | 0.99 | 7×10⁻¹² | 9.22 | 8×10⁻¹⁰ | 7.14 |
| Blip | 0.070 | 0.086 | 0.99 | 10⁻⁸ | 4.37 | 6×10⁻⁸ | 4.11 |
| ScatteredLightArch | 0.129 | 0.187 | 1.00 | 10⁻¹¹ | 3.32 | 2×10⁻¹¹ | 8.69 |
| ScatteredLightT2 | 0.150 | 0.293 | 0.99 | 10⁻³² | 33.3 | 10⁻⁹ | 6.50 |
| ScatteredLight | 0.173 | 0.341 | 0.98 | 3×10⁻¹⁶ | 14.7 | 10⁻¹⁸ | 17.5 |
| WhiteNoiseBurst | 0.093 | 0.187 | 0.98 | 10⁻¹⁷ | 11.6 | 8×10⁻¹⁸ | 12.0 |
| ScatteredLightH2 | 0.135 | 0.286 | 0.96 | 6×10⁻¹⁸ | 20.2 | 10⁻¹⁸ | 19.6 |
| ScatteredLightT3 | 0.123 | 0.290 | 0.99 | 10⁻³⁵ | 34.5 | 7×10⁻¹⁰ | 6.38 |
| ScatteredLightH3 | 0.069 | 0.173 | 0.98 | 10⁻¹⁵ | 8.37 | 3×10⁻¹⁵ | 9.28 |

($s_\kappa$, $s_\kappa/\bar k$ and the standard deviation of $z$ are Omicron's; sgnax's are within 0.01 of them except for T2 and T3,
0.088 and 0.074, without the neighbours' triggers.)

![Violins of z per class](../../docs/_static/omicron_snr/run2_ratio_fit.png)

*The standardised residuals $z$ of each class as split violins, Omicron left (blue) and sgnax right (orange). In
each half, a dot marks the mean of $z$ and a vertical line its central 95 % (from the 2.5th to the 97.5th
percentile), both in the pipeline's colour. For $N(0, 1)$ the mean is 0 (dashed) and the central 95 % lies within
$\pm1.96$, close to the dotted lines at $\pm2$. So a class whose line stays between the dotted lines has 95 % of
its glitches within two predicted standard deviations, as the model says. The line is not the 95 % confidence
interval of the mean, $\pm1.96/\sqrt n \approx \pm0.07$ for $n \approx 750$, which would hide behind the dot. $z$ is
clipped at $\pm5$ for the plot: the thin tails that reach it (Omicron's arches, T3, H3 and WhiteNoiseBurst) are
mostly the triggers of neighbouring injections. The Shapiro–Wilk $p$ of each class is in the table above.*

- **The width is right for every class:** $z$ has standard deviation 0.96–1.00, so $s_\kappa^2 + \rho^{-2}$ is the variance
  of $k$, also where the shape is not Gaussian. For the compact classes the measured spread per bin follows
  $\sqrt{s_\kappa^2 + \rho^{-2}}$, from about 0.07 at $\rho = 15$ to the floor $s_\kappa$ at 200, so the noise term is
  confirmed with $\sigma = 1$ and nothing fitted.
- **The compact classes are Gaussian:** SineGaussian and Ringdown pass both tests with both pipelines, GaussianBlip
  and Tomte with Omicron. Their $s_\kappa/\bar k$ is 2–4 %: after the correction one glitch's $\hat\rho$ is within a few per
  cent of the target.
- **The blips have heavier tails** (KoiFish, Blip: $p < 10^{-7}$): a Gaussian of the right width, but more glitches
  beyond $2\sigma$, likely the ones whose peak falls between tiles.
- **The arches and WhiteNoiseBurst are skewed to high $k$** ($p < 10^{-10}$: the 95 % line reaches further up than
  down, for ScatteredLight from $-1.1$ to $+2.2$, and the mean sits above the median): most glitches spread over many
  tiles,
  a few put more in one. For them the honest spread is the measured 5th–95th percentiles, in `ratio_fit.json`
  (ScatteredLight 0.33–0.87). Omicron's T2 and T3 fail most because neighbours' triggers below $k = 1.5$ remain.

## 7. The correction

### 7.1 From the model and the measurement to the correction

`eucaif/omicron_calibration/fit_corrections.py`, for each class $c$ with simulated glitches $i$:

1. **Measured $\bar k$.** $\bar k_{\text{meas},c}$ is the mean of the median ratios $\hat\rho/\rho$ in the SNR bins from 12 to
   200 (Section 5, step 3).
2. **Efficiency.** How much of the ideal tile Omicron achieves, for the same glitches (no cut):
   $$\eta_c = \frac{\bar k_{\text{meas},c}}{\operatorname{median}_i  \kappa_{\text{model},i}^{ \text{no cut}}} .$$
   Expected between 0.89 and 1 (Section 4); noise can push it slightly above 1 for extended glitches.
3. **Correction for glitches above 10 Hz,** which the calibration run did not measure:
   $$\bar k_c = \min\big(1, \eta_c \cdot \operatorname{median}_i  \kappa_{\text{model},i}^{ 10 \text{Hz}}\big) .$$
   The minimum keeps the bound. **Assumption (untested until Section 9.1):** $\eta_c$ does not change with the cut,
   that is, Omicron's tiles lose the same share of the ideal tile with and without the energy below 10 Hz.
4. **A table where $\bar k$ depends on a parameter** $p$ (GaussianBlip and WhiteNoiseBurst, $p = \tau$). The range of $p$
   is cut into 8 log-spaced bins $B_j$; each bin with at least 3 glitches gives a point
   $$p_j = \exp\big(\operatorname{median}_{i\in B_j} \ln p_i\big), \qquad
   \bar k_j = \min\big(1, \eta_c \cdot \operatorname{median}_{i\in B_j} \kappa_{\text{model},i}^{ 10 \text{Hz}}\big) .$$
   Log-spaced, not equal-count, bins, because $\tau$ is drawn uniformly and equal-count bins would leave its short end
   out.
5. **In SAGE** (Section 7.2), a glitch with parameter $p$ between $p_j$ and $p_{j+1}$ gets
   $$\bar k(p) = \bar k_j + (\bar k_{j+1}-\bar k_j) \frac{\ln p - \ln p_j}{\ln p_{j+1} - \ln p_j} ,$$
   and $\bar k_1$ or $\bar k_J$ beyond the ends. Its SNR drawn from `snr_range` is Omicron's, $\hat\rho$, and it is injected at
   the optimal SNR $\rho = \hat\rho / \bar k$.

Run 1's corrections:

From Section 7.1, with the measured $\bar k$ and the model above:

| Class | `omicron_ratio` | Optimal SNR / Omicron SNR |
|---|---|---|
| SineGaussian | 0.952 | 1.05 |
| Tomte | 0.92 | 1.09 |
| Ringdown | 0.88 | 1.14 |
| KoiFish | 0.855 | 1.17 |
| Blip | 0.807 | 1.24 |
| GaussianBlip | 0.896 → 0.828 for $\tau$ 12 → 45 ms | 1.12–1.21 |
| ScatteredLight | 0.64 | 1.56 |
| WhiteNoiseBurst | 0.619 → 0.485 for $\tau$ 1.9 → 7.7 ×10⁻³ s² | 1.6–2.1 |

### 7.2 The correction in SAGE

`GlitchPopulation` (`glitch_population.py`) reads an optional `omicron_ratio` for each class.
- With it, the class's `snr_range` and `snr_index` describe Omicron's SNR, as Gravity Spy's do. Each glitch is
  injected at the optimal SNR $\hat\rho/\bar k$.
- `params` carries both SNRs: `snr` (optimal, the one injected) and `snr_omicron`.
- Without the key nothing changes, so existing configs and datasets are untouched.

`omicron_ratio` ($\bar k$) is either a number or a table against one of the class's parameters. The table is interpolated linearly in
log(parameter) and held constant beyond its ends:

```yaml
omicron_ratio: 0.952
omicron_ratio: {parameter: tau, points: [[0.001859, 0.619], [0.002346, 0.596], [0.004717, 0.498], [0.007654, 0.485]]}
```

These ratios assume the glitch is band-limited above 10 Hz before its SNR is set: `apply(..., f_low=10)`, or
`glitch_f_low: 10` in the dataset configs. All classes with their ratios are in
`eucaif/omicron_calibration/sage_dense_omicron.yaml`.

## 8. sgnax, Omicron's successor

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

So everything in Section 3 holds for sgnax too, with the same tiles: $\hat\rho = \bar k\rho$ for a loud glitch, with
the same bound $\bar k \le 1$ and the same $\bar k$ as Omicron, as long as both reach the same best tile. A difference between the two
would come from the tile grid (the $Q$ and frequency ranges), from whitening, or from clustering. It would not come from the
estimator.

**The run.** Both pipelines run on the same eucaif v2.4 frames: v2's classes plus SineGaussian
(`sage_v2_calibration.yaml`, Section 2), measured O3 noise cut at 10 Hz, and threshold 5 for both. For sgnax that is below its
default of 5.5, so the two are compared at the same threshold. sgnax uses 10–8192 Hz, $Q$ 3.3166–150, mismatch 0.2 and
cluster-dt 0.1 s (`run_sgnax.sh`). The matching and the fits are the ones above (`match_triggers.py` reads both
formats). `recovery.py` draws, per class, the sgnax paper's Figs. 4–5: recovered versus injected SNR, frequency,
found and missed, and the errors in SNR, frequency and time.

**Results:** pending (run 2, Section 6.6).

## 9. Checks to run

### 9.1 The corrections: run 3

Inject each glitch at a *target Omicron SNR* $T$ (log-uniform on 5–200, as Gravity Spy's SNRs would be), at the
optimal SNR $\rho = T/\bar k$ with $\bar k$ from run 2 (Omicron), and compare what Omicron and sgnax find with $T$. With
Section 6.7's model, $\hat\rho = \kappa_i \rho + n = (\kappa_i/\bar k)\,T + n$, so

$$\frac{\hat\rho}{T} \sim N\!\left(1,\; \left(\frac{s_\kappa}{\bar k}\right)^2 + \frac{1}{T^2}\right) :$$

if the correction is right, the median of $\hat\rho/T$ is 1 above $T \approx 12$ in every class, and its spread is
$s_\kappa/\bar k$ (2–4 % for the compact classes, 9 % for the blips, 17–34 % for the arches and WhiteNoiseBurst) plus the
noise term. For the classes that are not Gaussian the median is still 1, and the spread is the 5th–95th percentiles
of run 2 divided by $\bar k$. sgnax's medians should come out at its $\bar k$/Omicron's, 0.95–1.0.

Run 3 uses run 2's seeds and GPS times, so the noise and the glitches' shapes are the same: only their SNRs change,
which compares the two runs glitch by glitch. The corrected population is `sage_v2_calibration_corrected.yaml`
(`fit_ratio.py`: run 2's config with each class's `omicron_ratio`); with `target`, `launch_all.sh` injects with
`make_injections.py --omicron-target` and matches with `match_triggers.py --reference omicron_snr_target`
(Section 12.4).

**Why the spread widens.** The correction multiplies every glitch of a class by the same number, $1/\bar k$, so it
can move the centre of the class but not narrow it. Before the correction (run 2) the glitch is injected at
$\rho = T$, and

$$\frac{\hat\rho}{T} = \kappa_i + \frac{n}{T}, \qquad \text{centre } \bar k, \quad \text{intrinsic width } s_\kappa .$$

After it (run 3) the glitch is injected at $\rho = T/\bar k$, and

$$\frac{\hat\rho}{T} = \frac{\kappa_i}{\bar k} + \frac{n}{T}, \qquad \text{centre } 1, \quad
\text{intrinsic width } \frac{s_\kappa}{\bar k} .$$

The intrinsic part is divided by $\bar k$: the ratio axis is stretched by $1/\bar k$, which moves $\bar k$ to 1 and
multiplies the distances between glitches by the same factor. The relative width, width over centre, is
$s_\kappa/\bar k$ in both cases, so the correction adds no scatter: it shows the scatter that was already there in
units of the target. The noise term stays $n/T$, as the noise adds a fixed SNR whatever the injection. For Blip
($\bar k = 0.81$) the stretch is small; for the arches ($\bar k \approx 0.5$) it doubles the width:

![The correction as a stretch](../../docs/_static/omicron_snr/correction_stretch.png)

*The model's normal curves with Omicron's run-2 $\bar k$ and $s_\kappa$, the noise term left out (`plot_stretch.py`).
Grey: before, centred at $\bar k$ with width $s_\kappa$. Blue: after, centred at 1 with width $s_\kappa/\bar k$. The
relative width (9 % for Blip, 34 % for ScatteredLight) is the same.*

To reduce the scatter itself, a glitch would need its own correction $k_i$, predicted from its parameters (for an
arch, its frequency and duration), not the class's $\bar k$; that is untested.

**Results** (run 3, same glitches and noise as run 2):

![Before and after the correction](../../docs/_static/omicron_snr/run3_before_after.png)

*$\hat\rho/T$ per class for $T \ge 12$, the same glitches before (grey, run 2) and after (colour, run 3) the
correction; Omicron left, sgnax right. Dot: the mean; vertical line: the central 95 %; dashed: the target
$\hat\rho = T$. ScatteredLightT3's tail of neighbours' triggers runs above 2.1 (`check_correction.py`).*

- **Omicron recovers the target SNR.** The means of $\hat\rho/T$ sit at 1: the standardised residuals $z$ (Section
  6.7, with centre 1 and width $\sqrt{(s_\kappa/\bar k)^2 + 1/T^2}$) have means between $-0.4$ and $+0.2$ and standard
  deviations 0.93–1.16, and 93–99 % of the glitches have $|z| < 2$. The medians are 0.98–1.00 for the other
  classes, 0.95–0.97 for ScatteredLight, H2 and H3, and 0.91–0.94 for T2 and T3. Why the arches' medians stay a few
  per cent below their means is not yet checked.
- **sgnax** comes out at its own $\bar k$ over Omicron's, 0.95–0.99, as expected (medians 0.91–0.99). Its $z$ is
  wider than $N(0, 1)$ for GaussianBlip (81 % within $|z| < 2$, mean $-0.77$) and Tomte (84 %, mean $-0.74$).
- The arches' violins are about twice as wide after the correction, as derived above. More loud scattered-light
  glitches are missed in run 3 than in run 2; a guess, untested, is that the louder arches are split into triggers
  that peak outside the matching window.
- Because the noise is the same as in run 2, this tests the correction, not its uncertainty: the real test is
  Section 9.2.

### 9.2 In real noise (code ready, not yet run)

Runs 1 and 2 use Gaussian noise with a known spectrum, where Omicron's spectrum estimate is right on average. So $\bar k$
there measures only the tiles. In real noise three more things enter: Omicron's spectrum estimate drifts from the
one SAGE uses to set $\rho$; other glitches and lines can be matched instead of the injection; and near threshold
the efficiency changes. As Gravity Spy's SNRs come from real noise, the $\bar k$ that converts them strictly is the
real-noise one.

The plan: inject SAGE's glitches into clean O3 L1 strain (science segments, CAT1 vetoes applied, no loud Omicron
trigger within a few seconds), set $\rho$ with a local Welch PSD and also with T2000012, and estimate chance matches
with time slides (the same matching with injection times shifted by about 8 s). About 300 per class for
ScatteredLight and its arch classes, Blip and SineGaussian, after run 2. Expected (untested): $\bar k$ close to the
Gaussian value for loud glitches, with more scatter and an upward bias below SNR 15.

**How it runs (run 4).** Run 3 in real noise: the corrected population in target mode, 14 classes × 1000, so it
compares glitch class by glitch class with run 3. `select_gaps.py` takes the clean gaps of gwpy-experiments' dq_data
v3 (O3a and O3b L1, p > 0.05; a class's glitch must fit its gap with 0.5 s to spare, the longest classes served
first) and splits them into 20 chunks. Each glitch goes at the centre of its gap, 152 s into 224 s of real
`L1:GDS-CALIB_STRAIN` (`L1_HOFT_C00`): the middle of the third 64 s segment for both Omicron (which analyses the first
184 s, one chunk) and sgnax (the whole frame; runs 4 and 5 used 124 s frames, where sgnax never analysed the glitch's
segment). Its SNR is set against the median Welch ASD (4 s, 50 %) of those 184 s (`make_injections.py --gaps`). A clean gap has no production trigger, so chance matches
are measured directly: Omicron on the original strain at the same times (`omicron_control.ini`,
`run_omicron.py --cache --segments`), the control that `match_triggers.py --control` reads. The DAG
(`launch_real.sh`, `real.sub`, `real_node.sh`) runs on the IGWN pool at CIT, everything by file transfer: since run 6
one CHUNK job per 200 glitches (frames in SAGE's image, Omicron in `igwn-py311-20261013`, sgnax in its image, batch by
batch, the images unpacked in the job as it has no /dev/fuse), then one MATCH per set; runs 4 and 5 had three nodes
per chunk, each waiting ~37 min in the queue. Frames in `/scratch`, results in `~/GANs/omicron_calibration/<run>`. A limitation by
construction: clean gaps are quieter than average, so this tests the spectrum estimate in real noise, not confusion
with an overlapping real glitch.
The same runs on O4 and on H1 and V1: `select_gaps.py --run O3|O4 --ifo H1|L1|V1` prepares one set per run and
detector, each on v3's strain (H1 and L1: `GDS-CALIB_STRAIN` from C00 in O3, `GDS-CALIB_STRAIN_CLEAN_AR` from `_AR`
only in O4; V1: `Hrec_hoft_16384Hz` from `V1Online`, float32 converted to float64; no V1 in O4a), and
`launch_real.sh` puts every set into one flat DAG, one MATCH per set. Every detector gets the same Omicron settings
(`omicron_production.ini`, with the set's channels: `launch_real.sh` writes `omicron_injected.ini` and
`omicron_control.ini`), so between sets only the background noise changes: a choice, rather than Virgo's own
production settings. Rates play no part: each class gets a fixed number of glitches.
sgnax image `sgnax:main` built 11 Dec 2026: sgnax 0.4.1.dev36+g5f3e25d7a, sgn-ligo 0.7.0, sgn-ts 0.14.2, sgn 0.12.2.

## 10. Limitations

1. **A quarter of the injections were missed in every class** of run 1 (found 0.71–0.77), even though only 24% have
   an optimal SNR below 12. The share is the same for classes Omicron sees well and badly, and the classes are
   interleaved in every frame. So whole frames, or the ends of Omicron's segments, may lack triggers. To check: the
   share found per frame and per SNR bin (`matched.csv`). $\bar k$, measured on the glitches found, is not affected.
2. **Found also counts noise:** a missed glitch can be matched to a noise trigger, mostly for ScatteredLight, whose
   window is the widest. Omicron searches up to 8192 Hz; we will keep 10–1000 Hz.
3. **Faint glitches bias $\bar k$ upwards:** near the threshold we only see those that noise helped. That is why $\bar k$ is
   taken from SNR 12–200.
4. **Only medians were used for the corrections.** `corrections/calibration_300.json` was rebuilt from the printed
   table; the full `calibration.json` and `matched.csv` are at Livingston, under `~/GANs/`.
5. **WhiteNoiseBurst's table starts at $\tau$ = 1.9×10⁻³ s²** (its `tau` is in s²; the envelope's width is
   $\sqrt{\tau/2}$). $\tau$ is drawn uniformly, so few bursts are shorter. Below that the table holds 0.62, where the
   model gives up to 0.9: those glitches are made too loud, but they are rare.
6. **Simulated shapes and Gaussian noise:** real glitches of a class may have another $\bar k$, and Omicron's spectrum
   estimate in real data adds more (Section 9.2).
7. **Omicron misses some long glitches at its chunks' boundaries** (Section 6.6), about 9 % of the injections at
   six times per frame in run 2, all found by sgnax. Untested: Omicron's triggers around those times.
8. **One detector and one spectrum per measurement** (L1, O3). $\bar k$ depends on the spectrum through the whitening, most
   for glitches with low-frequency energy; the model gives H1 within 0.05 of L1 (Section 6.4).
9. **O3's real strain is not reliable at 10–16 Hz.** We use `GDS-CALIB_STRAIN`, the production triggers' channel, which
   keeps the calibration lines. The 4 s windows that set the target SNR (Section 9.2) smear these lines, so the noise
   there is only 0.45 (L1) and 0.55 (H1) of the estimate, and a glitch entirely in this band is 2.2 (L1) and 1.7 (H1)
   times louder than its target says. From 16 to 24 Hz the factor is 1.03 (L1) and 1.22 (H1), and above 24 Hz at most
   1.07. sgnax's 16 s windows resolve the lines, so below 24 Hz its SNRs exceed Omicron's, mostly in O3 H1
   (`sanity_checks/sgnax_psd.py`, `sgnax_tail.py`). The corrections, measured in Gaussian noise, are not affected.

## 11. Next

1. Run 3's results: the check of the correction with v2.4's classes (Section 9.1), against Section 6.7's prediction.
2. Find run 1's missing quarter (Limitations 1), and Omicron's misses at its chunks' boundaries (Limitations 7).
3. The model for v2.4's arches (`tile_ratio.py --config sage_v2_calibration.yaml`), for $\eta$ and the harmonics.
4. Corrections for v2.4 (`omicron_ratio`, opt-in, release v2.5), per glitch for ScatteredLight if Section 4.1 holds.
   Not during trencadis's phase 1: it would change the data between models.
5. Real noise (Section 9.2).
6. Compare duration, bandwidth, $Q$ and frequencies too, for gengli 2.
7. Efficiency: one Omicron call per batch (`omicron segments.txt parameters.txt`, per-frame fallback on failure) instead of one per frame, whose ~6 s start-up is ~20 % of a CHUNK job; check the triggers match first.

## 12. Running it

### 12.1 Noise spectrum

The calibration and check runs, and `tile_ratio.py`, use **L1's O3 amplitude spectral density** (ASD), LIGO-T2000012,
`aligo_O3actual_L1.txt` (downloaded below):

- two columns, frequency (Hz) and ASD (strain/√Hz), from 10 to 5000 Hz every 0.25 Hz (19 961 points); at 10 Hz the
  ASD is 3.6×10⁻²⁰, and it falls to 2.0×10⁻²⁰ by 10.25 Hz (the seismic wall);
- `make_injections.py --asd` passes it to SAGE as a `(frequencies, values)` pair. SAGE interpolates it log-linearly
  onto the frame's grid and **holds it constant beyond its ends** (`white_noise._interp_log`): below 10 Hz at its 10 Hz
  value, above 5000 Hz at its 5000 Hz value. It is not zeroed below 10 Hz, because SAGE uses a spectrum the user
  supplies as given;
- the same ASD colours the noise, sets each glitch's optimal SNR ($\rho^2 = 4\int |\tilde g|^2/S_n df$) and whitens
  the glitches in `tile_ratio.py`.

So below 10 Hz the noise is as low as at 10 Hz, much lower than a real detector's. A glitch's energy there counts in
$\rho$ unless `--f-low 10` removes it first. That is the origin of GaussianBlip's low group
(Section 6.2).

**Not the same spectrum as SAGE's datasets:** `sage_analytic_glitches_dense.yaml` (and `sage_dense_omicron.yaml`) use
the analytic `aLIGOZeroDetHighPower`, which SAGE zeroes below 10 Hz, together with `glitch_f_low: 10`. The run
overrides it with `--asd`. Since $\bar k$ depends on the spectrum through the whitening, the corrections hold for L1's O3
spectrum (Limitations 7).

### 12.2 Run 1 and the corrections

On `ldas-grid` (Livingston: the CIT jobs stayed on hold), with SAGE's `eucaif` branch in `~/sage`:

```
mkdir -p ~/GANs/omicron_calibration/logs
curl -fL -o ~/GANs/omicron_calibration/aligo_O3actual_L1.txt https://dcc.ligo.org/public/0165/T2000012/001/aligo_O3actual_L1.txt
cd ~/sage/eucaif/omicron_calibration

# 1. simulated frames (start with per_class=10, then 300 in a new folder)
condor_submit run=$HOME/GANs/omicron_calibration per_class=10 make_injections.sub

# 2. Omicron: prepares the DAG and prints the command that submits it
bash launch_omicron.sh ~/GANs/omicron_calibration

# 3. match the triggers (igwn environment)
bash -c 'source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh; conda activate igwn; cd ~/sage; R=~/GANs/omicron_calibration; python eucaif/omicron_calibration/match_triggers.py --config eucaif/glitch_frames/sage_analytic_glitches_dense.yaml $R/injections/injections.csv "$R/omicron/triggers/*/*.h5" --out-dir $R/results'
```

Then, on any machine with SAGE (`corrections/` keeps the inputs and outputs of the last fit):

```
# 4. kappa predicted by one ideal tile, with and without the 10 Hz cut (~1 h on a laptop for 60 per class)
python eucaif/omicron_calibration/tile_ratio.py --config eucaif/glitch_frames/sage_analytic_glitches_dense.yaml --asd aligo_O3actual_L1.txt --per-class 60 --out tile_ratio.csv
# 5. each class's omicron_ratio (into sage_dense_omicron.yaml) and the figures of Section 6
python eucaif/omicron_calibration/fit_corrections.py tile_ratio.csv results/calibration.json --out-dir corrections
# 6. the fits, step by step, one figure per class (Section 5); --simulate 0.8 instead draws a toy class
python eucaif/omicron_calibration/fit_steps.py --matched results/matched.csv --out-dir results/fit_steps
```

The check of the corrections: Section 9.1.

### 12.3 Run 2: eucaif v2.4 with Omicron and sgnax

v2.4's own glitches (`sage_v2_calibration.yaml`: v2's population plus SineGaussian, the reference class, and five
classes of sets of scattered-light arches, `../../sage/data/noise/ANALYTIC_GLITCHES.md`) on L1's O3 noise, cut at
10 Hz before the SNR is set, as v2.4 makes them. Because the cut is the data's, Omicron measures $\bar k$
directly. sgnax, the successor of SNAX, analyses the same frames; its Q-transform search has Omicron's tiles and SNR
definition, so the two can be compared glitch by glitch. On `ldas-grid`, after `cd ~/sage && git pull`:

```
mkdir -p ~/GANs/omicron_v24/logs && cp ~/GANs/omicron_calibration/aligo_O3actual_L1.txt ~/GANs/omicron_v24/
cd ~/sage/eucaif/omicron_calibration

# 1. frames: 14 classes x 1000 (about 220 frames of 1024 s, 3-4 h)
condor_submit run=$HOME/GANs/omicron_v24 per_class=1000 disk=40GB config=eucaif/omicron_calibration/sage_v2_calibration.yaml "options=--f-low 10" make_injections.sub

# 2a. Omicron
bash launch_omicron.sh ~/GANs/omicron_v24

# 2b. sgnax: once, the image; then one frame to try, then all
apptainer build ~/sgnax.sif docker://containers.ligo.org/detchar/sgn-dq/sgnax:main
bash launch_sgnax.sh ~/GANs/omicron_v24

# 3. match each (igwn environment); then plot_fits.py, fit_steps.py and recovery.py on each results folder
bash -c 'source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh; conda activate igwn; cd ~/sage; R=~/GANs/omicron_v24; C=eucaif/omicron_calibration/sage_v2_calibration.yaml; python eucaif/omicron_calibration/match_triggers.py --config $C $R/injections/injections.csv "$R/omicron/triggers/*/*.h5" --out-dir $R/results_omicron && python eucaif/omicron_calibration/match_triggers.py --config $C $R/injections/injections.csv "$R/sgnax/triggers/*.h5" --out-dir $R/results_sgnax'
```

All of it in one DAG, split into chunks that run in parallel, from `~/sage`:
`bash eucaif/omicron_calibration/launch_all.sh ~/GANs/omicron_v24 1000 20` (20 chunks of 50 per class); follow it with
`condor_q -dag`. Each chunk is one job (`run_chunk.sub`) that does everything on the execute node's disk: the frames
(`make_injections.py`, SAGE's image), Omicron (`run_omicron.py`, igwn environment), sgnax (`run_sgnax.sh`, its image),
and `pack_triggers.py`, one file per pipeline. Only `chunk_<i>/` comes back: `injections.csv`, `segments.txt`, Omicron's
`parameters.txt` and the two packed trigger files, about 0.6 MB, where the frames and the raw trigger files of the
earlier DAG (sub-DAGs, packing on the submit host) filled about 2 GB per chunk of the home folder.

`run_omicron.py` runs Omicron as `omicron-process` (pyomicron) does, without its DAG: pyomicron's own parameter file
from `omicron_production.ini`, and the same calls, `omicron <start> <end> <parameters> strict`, on the same pieces of
each frame (1400000000-1400000604 and 1400000600-1400001024 for chunk 0's first frame, as in pyomicron's DAG). Omicron
writes HDF5 only. A test chunk (50 per class, 14 frames) took 13-20 min: frames, then Omicron 851 s and sgnax 378 s,
with a peak of 4.9 GB of memory and 1.7 GB of disk.

Reproducibility: the frames are not kept. Chunk $i$ is `make_injections.py --per-class <per class / chunks> --f-low 10
--seed i --gps-start 1400000000 + i x 1000000`, with the noise of frame $k$ seeded by `seed x 100003 + k`, so the same
SAGE commit and image (sage_cpu.sif) remake it; `run_info.txt` in the run folder records the commit and every chunk's
seed and GPS start, and `injections.csv` every glitch's parameters.

```mermaid
flowchart TD
    L["launch_all.sh: checks, run_info.txt, writes and submits dag/calibration.dag"] --> C0 & C1 & CN
    subgraph N0["chunk_0: one job on an execute node (run_chunk.sub, seed 0)"]
        C0["make_injections.py: 14 classes x 50, 14 frames"] --> O0["run_omicron.py: Omicron"] --> S0["run_sgnax.sh: sgnax, frame by frame"] --> P0["pack_triggers.py<br/>returns chunk_0/: injections.csv, omicron_triggers.h5, sgnax_triggers.h5"]
    end
    C1["chunk_1 (seed 1)"]
    CN["... chunk_19 (seed 19)"]
    P0 & C1 & CN --> M["match: POST match.sh<br/>merges the chunks' injections.csv, match_triggers.py per pipeline<br/>out: results_omicron, results_sgnax"]
```

Injection recovery as in the sgnax paper's Figs. 4-5 (SNR, frequency, found and missed, time residual), one figure
per class: `python eucaif/omicron_calibration/recovery.py $R/results_sgnax/matched.csv --pipeline sgnax
--out-dir $R/results_sgnax/recovery` (and `--pipeline Omicron` on `results_omicron`).
The two overlaid in the same panels, one figure per class: `python eucaif/omicron_calibration/recovery.py
$R/results_omicron/matched.csv $R/results_sgnax/matched.csv --pipeline Omicron sgnax --out-dir $R/results_compare`.

Then the corrections, measured with the cut: `fit_corrections.py tile_ratio.csv results_omicron/calibration.json
--calibration-f-low 10 --f-low 10 --out-dir corrections_v24`, with `tile_ratio.py --config sage_v2_calibration.yaml
--asd eucaif/v2/asd/aligo_O3actual_L1.txt --f-low 10`.

Section 6.6's figure and Section 6.7's fit, from the two `matched.csv` (on a laptop, with SAGE and gwpy; the fit also
writes the corrected population):

```
PYTHONPATH=.:eucaif/omicron_calibration python eucaif/omicron_calibration/plot_snr.py \
    $R/results_omicron/matched.csv $R/results_sgnax/matched.csv --pipeline Omicron sgnax --dpi 120 \
    --out docs/_static/omicron_snr/run2_snr.png
python eucaif/omicron_calibration/fit_ratio.py $R/results_omicron/matched.csv $R/results_sgnax/matched.csv \
    --pipeline Omicron sgnax --out-dir $R/results_fit \
    --corrected-config eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml
```

### 12.4 Run 3: the check of the correction

The same DAG as run 2 with the corrected population and `target` (Section 9.1), from `~/sage` at Livingston:

```
mkdir -p ~/GANs/omicron_v24_corrected && cp ~/GANs/omicron_v24/aligo_O3actual_L1.txt ~/GANs/omicron_v24_corrected/
bash eucaif/omicron_calibration/launch_all.sh ~/GANs/omicron_v24_corrected 1000 20 \
    eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml target
```

`results_omicron` and `results_sgnax` then hold $\hat\rho/T$ in place of $\hat\rho/\rho$ (the `optimal_snr` columns of
`matched.csv` are the targets; the true optimal SNRs are in `true_optimal_snr`). The figures of Section 9.1, from
the SAGE root with run 2's and run 3's results in `$R2` and `$R3`:

```
python eucaif/omicron_calibration/check_correction.py $R3/results_omicron/matched.csv \
    $R3/results_sgnax/matched.csv --pipeline Omicron sgnax --run2-fit $R2/results_fit/ratio_fit.json \
    --run2-matched $R2/results_omicron/matched.csv $R2/results_sgnax/matched.csv --out-dir $R3/results_check
cp $R3/results_check/before_after.png docs/_static/omicron_snr/run3_before_after.png
python eucaif/omicron_calibration/plot_stretch.py $R2/results_fit/ratio_fit.json \
    --out docs/_static/omicron_snr/correction_stretch.png
```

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
  SNR (Section 3, "Why noise gives 2").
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

1. **$\bar k$ carries over between Omicron and sgnax:** same estimator, so a difference points to whitening or tiling.
2. **SAGE's images are not on the SNR scale:** a glitch's brightest pixel is a median-normalised energy, and the
   spline can overshoot or smooth the peak tile. The calibration's $\bar k$ applies to the SNR SAGE injects, not to pixel
   values.
3. **The $Q$ ranges differ:** sgnax starts at $Q = \sqrt{11} = 3.32$, the smallest $Q$ for which the bisquare window fits
   ($Q' = Q/\sqrt{11} = 1$); SAGE starts at 4, so very short glitches (blips, WhiteNoiseBurst) match its tiles a
   little less well.
