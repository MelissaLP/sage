# SAGE's analytic glitches

The shapes in `analytic_glitches.py`: what each one is, where it comes from, and how its parameters were chosen.
The code's docstring lists the differences from each source in detail; this note gives the physics and the
measurements behind them. The scattered-light arches (Section 4) get the most detail, because SAGE extends them.

## 1. Conventions

- **Strain, not whitened.** Every shape $h(t)$ is a glitch in the strain, as its source defines it. `GlitchInjector`
  (with `representation="strain"`, which `GlitchPopulation` sets) whitens it with the detector's ASD and scales it to
  the requested SNR.
- **The SNR is the optimal SNR,**
  $$\rho^2 = 4\int_{f_\text{low}}^{\infty} \frac{|\tilde h(f)|^2}{S(f)} df ,$$
  with $S(f)$ the one-sided PSD of the noise and $f_\text{low}$ the cut (10 Hz in eucaif v2.4). This is not the SNR
  that Omicron or Gravity Spy report: see `eucaif/omicron_calibration/README.md`.
- **Phase.** The phase $\phi$ multiplies a sine, so $\phi = \pi/2$ makes a glitch symmetric about its centre $t_0$.
- **Ranges.** A parameter given as `(low, high)` is drawn uniformly per glitch; a single number is fixed.

## 2. McGAN's bursts

From McGinn et al. 2021 [1], code `cGAN/GAN_training_data.py` (MIT):

| Shape | $h(t)$ | Defaults |
|---|---|---|
| `sine_gaussian` | $e^{-(t-t_0)^2/\tau^2} \sin(2\pi f_0 (t-t_0) + \phi)$, with $\tau = Q/(\sqrt2 \pi f_0)$ | $f_0$ 70–250 Hz, $Q$ 3–20 |
| `ringdown` | $e^{-(t-t_0)/\tau} \sin(2\pi f_0 (t-t_0) + \phi)$ for $t > t_0$ | $f_0$ 70–250 Hz, $Q$ 9–20 |
| `white_noise_burst` | $e^{-(t-t_0)^2/\tau}$ times white noise band-passed to 70–250 Hz | $\tau$ 1e-4 to 1e-2 s² |
| `gaussian_blip` | $e^{-(t-t_0)^2/\tau^2}$ | $\tau$ 0.01–0.05 s |

The Gaussian blip's spectrum is $\sqrt\pi \tau e^{-(\pi f \tau)^2}$, which has most of its energy below 10 Hz once
$\tau$ is above about 30 ms. With `f_low`, $\tau$ is capped at $1/(\pi f_\text{low})$ (32 ms at 10 Hz) so that it stays
a blip after the cut (docstring of `gaussian_blip`).

## 3. Antiglitch

From Antiglitch, Bondarescu, Lundgren and Macas 2023 [2] (code `antiglitch/model.py`, MIT). Short glitches (Blip, Tomte,
Koi_Fish, Blip_Low_Frequency) are a Gaussian bump in log frequency, with a complex amplitude and a time shift,

$$\tilde h(f) = A e^{i\psi} \exp\left(-\frac{g}{2}(\ln f - \ln f_0)^2\right) e^{-2\pi i f t_0} ,$$

where $f_0$ is the bump's centre in strain and $g$ (`gbw`) its inverse width: the bump's standard deviation in
$\ln f$ is $1/\sqrt g$. SAGE's ranges per class are the 5th–95th percentiles of Antiglitch's fits to O3 glitches
(`data/all_PE_v3.json`, table in the docstring).

**Antiglitch's SNR is an optimal SNR.** Antiglitch measures each glitch's SNR by matched filtering the whitened data
with its fitted model. If the model is the glitch, the matched filter's mean square is $\rho^2 + 2$ (two quadratures),
so this estimates $\rho$, the quantity SAGE injects. Gravity Spy's SNR is Omicron's, $\hat\rho \approx r\rho$ with
$r < 1$ (`eucaif/omicron_calibration/README.md`). For the 3874 glitches Antiglitch fitted, the median of Gravity Spy's SNR over Antiglitch's
(both above 12) is 0.78 for Blip, 0.85 for Blip_Low_Frequency, 0.86 for Koi_Fish and 0.92 for Tomte, close to the $r$
measured with Omicron on SAGE's glitches (`eucaif/omicron_calibration/README.md`).

## 4. Scattered light: slow (ArchEnemy) and fast (Soni et al.)

### 4.1 The physics of one arch

Light that leaves the main beam, hits a moving surface and returns adds a phase proportional to the extra path. If
the surface moves as $x(t) = x_0 \sin(2\pi f_m t)$, the round trip adds $2x(t)$ to the path, so the phase is

$$\Phi(t) = \frac{4\pi}{\lambda} x(t) = \frac{4\pi x_0}{\lambda}\sin(2\pi f_m t) ,$$

with $\lambda$ the laser's wavelength. The returning light beats with the main beam as $\sin(\Phi(t) + \phi)$. Its
instantaneous frequency is the time derivative of the phase over $2\pi$,

$$f(t) = \frac{1}{2\pi}\frac{d\Phi}{dt} = \frac{4\pi x_0 f_m}{\lambda}\cos(2\pi f_m t) = f_f \cos(2\pi f_m t),
\qquad f_f = \frac{4\pi x_0 f_m}{\lambda} .$$

$|f(t)|$ rises from 0 to the fringe frequency $f_f$ and falls back to 0 every half period of the motion,
$T = 1/(2 f_m)$. In a Q-scan this is an arch of duration $T$ and height $f_f$. Writing $f_\text{rep} = f_m = 1/(2T)$
gives ArchEnemy's template (Tolley et al. 2023 [3]; code `archenemy/search/artefact_template.py`):

$$h(t) = A \sin\left(\frac{f_f}{f_\text{rep}}\sin(2\pi f_\text{rep} t) + \phi\right), \qquad |t| \le T/2 ,$$

tapered with a Tukey window ($\alpha = 0.2$). In v2, $f_f$ is 18.5–38 Hz (Gravity Spy's O3a peak frequencies [4]) and
$T$ 1.8–3.5 s.

**Udall and Davis [5]: the same arch, a different setup.** Their single arch (their Eq. 4) is ArchEnemy's template,
with $f_\text{harm}$ for $f_f$ and $f_\text{mod}$ for $f_\text{rep}$, and the same Tukey taper; it appeared on arXiv two
months before ArchEnemy. What differs is what they do with it:

| | ArchEnemy [3] | Udall and Davis [5] |
|---|---|---|
| Goal | find and subtract scattering automatically | model a few scattering glitches in full |
| Model | one arch per template; harmonics found one at a time, each its own trigger | $N$ harmonics fitted jointly (section 4.2), one $f_\text{mod}$ and centre |
| Method | matched filter over a template bank in $(f_f, T)$; the loudest arch first, then its harmonics | Bayesian: Gaussian likelihood in frequency, nested sampling (Bilby with dynesty), 20 min to 13 h per glitch |
| Priors or bank | bank over $f_f$ and $T$ | uniform, centred on values read by eye from a spectrogram |
| Data | all of O3b, H1 and L1 (1306–2749 rows per detector) | one O2 event and one under GW191109 (both L1), four injections |
| SNR | matched-filter SNR per arch (section 4.4) | none |

Their likelihood is $\ln L = -\frac12\sum_k \left[|h_k(\theta) - d_k|^2/\sigma_k^2 + \ln(2\pi\sigma_k^2)\right]$, with $k$ a
frequency bin and $\sigma_k$ the noise's ASD there. For Gaussian noise, maximising it over amplitude and phase is
matched filtering, so the two share the statistic; ArchEnemy maximises over a bank, Udall and Davis sample a posterior
over many more parameters. Without an SNR or a Gravity Spy match, Udall and Davis give no check of Omicron's $r$; their
use here is the joint harmonic model (section 4.2) and the arch count (section 4.3).

### 4.2 Sets of arches: harmonics and trains

Real scattered light is rarely one arch. The same phase $\Phi(t) = (4\pi/\lambda) x(t)$, with
$x(t) = x_0\sin(2\pi f_m t)$, gives two ways to get more: copies of the arch stacked in frequency (harmonics) or
repeated in time (trains).

**Harmonics: more bounces, arches stacked in frequency.** If the light bounces $k$ times between the test mass and
the moving surface before it rejoins the beam, the extra path is $k$ times longer and the phase is $k\Phi(t)$. Its
frequency is

$$f_k(t) = \frac{1}{2\pi}\frac{d(k\Phi)}{dt} = k f_f \cos(2\pi f_m t) :$$

the same time dependence, so the same centre and the same width $T$, but $k$ times taller. In a Q-scan, arches nest
at the same time at heights $f_f, 2f_f, 3f_f, \dots$. Each extra bounce loses light (a reflectivity factor), so the
strain amplitude falls with $k$.

**Trains: the surface keeps moving, arches repeat in time.** With one bounce, $|f(t)| = f_f|\cos(2\pi f_m t)|$ drops
to 0 each time the surface turns around, twice per oscillation, so a new arch starts every half period
$T = 1/(2 f_m)$. As long as the motion lasts, the arches follow each other: same height $f_f$, same width $T$, one
after another. A train of $M$ arches is the same equation run over $M T$, with continuous phase.

In a Q-scan (top row: the equation, $f_k(t)$ of each arch; bottom row: the Q-transform of what
`scattered_light_arch` makes with the same parameters, unwhitened, with a harmonic amplitude ratio of 0.6 so that
every harmonic shows; `docs/make_arch_sets_figure.py`):

![Harmonics stack arches in frequency at the same time; a train repeats them in time, one every T](../../../docs/_static/analytic_glitches/arch_sets.png)

| | Harmonics | Train |
|---|---|---|
| Cause | light scattered $k$ times | the surface keeps oscillating |
| Arrangement | stacked in frequency, at the same time | one after another in time |
| Height | $k f_f$ | $f_f$, the same for all |
| Width | $T$, the same for all | $T$ each, $M T$ in all |
| Amplitude | weaker for higher $k$ | the same for each arch |
| In SAGE | `n_harmonics`, `harmonic_ratio` | `n_train` |

Real glitches often have both: a train of arches, each with harmonics above it.

SAGE (opt-in, default one arch): `n_harmonics` stacks arches at $k f_f$ for $k = 1, \dots, N$, each with its own
random phase and strain amplitude `harmonic_ratio` times the previous one; `n_train` runs the phase over $M$ arches,
tapered only at the train's ends. Both take a fixed number or probabilities $[P(1), P(2), \dots]$ drawn per glitch.
With `partial_train`, a train may be longer than the window: one of its arches, drawn uniformly, is centred and the rest
runs past the window's ends, as in a short Q-scan of a long train (real $T$ is 2–4.7 s, so a train of two is already
4–9 s). Where arches join, their frequency falls to 0, below the detector's band, so a 4 s window centred on one arch
shows only the low ends of its neighbours.

**Udall and Davis's model [5]** is our harmonics, more general. In their notation ($f_\text{harm}$ for our $f_f$,
$f_\text{mod}$ for our $f_m$, so $T = 1/(2f_\text{mod})$), arch $k = 0, \dots, N$ is
$A_k \sin[(f_{\text{harm},k}/f_{\text{mod},k}) \sin(2\pi f_{\text{mod},k}(t - t_{c,k})) + \phi_k]$ with
$f_{\text{harm},k} = f_{\text{harm},0} + k f_\text{diff} + \delta f_{\text{harm},k}$, and $f_\text{mod}$ and $t_c$
shared by all arches (they set $\delta f_\text{mod} = \delta t_c = 0$), tapered by a Tukey window with
$\alpha = 0.2$, as in SAGE. Ours is the case $f_\text{diff} = f_{\text{harm},0}$, $\delta f_\text{harm} = 0$, with
amplitudes falling geometrically; theirs are free (log-uniform priors). A spacing $f_\text{diff}$ different from the
lowest arch fits a lowest visible arch that is not the first harmonic, as ArchEnemy's 3/2 frequency ratio suggests
(section 4.3). Their model has no trains: their "arches" are harmonics. In their O2 event all 8 modelled arches are
inconsistent with zero, against 6 visible in the spectrogram.

A lowest visible arch that is harmonic $m$ needs no new parameter: it is SAGE's stack with the fundamental $f_f$ low
enough for the whitening to hide harmonics $1, \dots, m-1$ (section 4.6). Note: their free $f_\text{diff}$, offsets
$\delta f_{\text{harm},k}$ and amplitudes absorb imperfect real arches, not physics; adopt them later to simulate
messy real data.

### 4.3 How many: ArchEnemy's O3b events

**The data.** ArchEnemy [3] searched O3b without injections; its results are `paper_results/subtracted_glitches/
{H1,L1}_NO_INJ.txt`, 2749 rows at H1 and 1306 at L1. Each row is one detected arch: its fringe frequency $f_f$,
period $T$, matched-filter SNR $\rho$ and central time $t_c$. ArchEnemy's search first finds the loudest arch of a
stretch of data, then looks for harmonics at the same time (within $\pm 0.05$ s, with $T$ within $\pm 10\%$),
clustering its triggers in fringe frequency with a 4 Hz window. Each harmonic it finds is written as its own row, at
(almost) the same $t_c$.

**What we count.** Two groupings of the rows, sorted by time:

- **Event:** rows whose times are within 0.1 s of the previous row (ArchEnemy's own $\pm 0.05$ s window). The rows of
  one event are arches at the same time and different $f_f$: the harmonics of one scattering. $N_h$ is the number of
  rows in the event.
- **Train:** consecutive events whose gap is less than $1.5 T$, so arches that follow each other about one period
  apart. $N_t$ is the number of events in the train.

The table gives, for each detector, the share of events with $N_h = 1, 2, 3, \dots$ harmonics, and the share of
trains with $N_t = 1, 2, 3, \dots$ arches (1951 events at H1, 1015 at L1). Each row sums to 1. For example, 0.16 under
"2" for H1 means that 16% of H1's scattering events have two arches stacked in frequency.

| Share with this many arches | 1 | 2 | 3 | 4 or more |
|---|---|---|---|---|
| Harmonics per event ($N_h$), H1 | 0.73 | 0.16 | 0.07 | 0.03 |
| Harmonics per event ($N_h$), L1 | 0.79 | 0.14 | 0.05 | 0.01 |
| Arches per train ($N_t$), H1 | 0.76 | 0.16 | 0.05 | 0.03 |
| Arches per train ($N_t$), L1 | 0.66 | 0.19 | 0.07 | 0.08 |

Counting both together, about 60% of ArchEnemy's scattering glitches are a single arch (a train of one event with
one row: 62% at H1 out of 1426 trains, 60% at L1 out of 603), and about 40% are sets of arches. The two counts are
not independent: drawn independently, the shares above would give 0.76 x 0.71 = 54% single arches, so glitches with
harmonics also tend to come in trains. (v2.4's `ScatteredLight` draws them independently.)

Within the events of more than one arch, with the rows sorted by $f_f$:

- **Frequency ratios.** The median ratio of a harmonic's fringe frequency to the event's lowest is 1.5 = 3/2: the
  lowest arch ArchEnemy found is often the second harmonic, the first being below its band (20 Hz) or its SNR limit
  (8). Ratios of 1.1–1.2 are probably one arch split between neighbouring templates, not harmonics.
- **SNR ratios.** A harmonic's SNR is 0.8 times the lowest arch's (median; 5th–95th percentiles 0.3–1.7).
- **Trains.** Gaps between consecutive events peak near $T$: 16% (H1) and 25% (L1) are within $0.8$–$1.2 T$.

These are ArchEnemy's detections, so they undercount: harmonics and arches below its SNR limit, or outside its
template bank, are missing. Udall and Davis's O2 event has at least 8 harmonics [5], beyond the 4+ bin above.

**From SNR ratio to strain ratio.** Whitened, a harmonic gains SNR where the detector is more sensitive. With L1's
O3 noise and v2's arches, at equal strain amplitude $\rho(2f_f)/\rho(f_f)$ is 3.8 (median, 16–84%: 2.8–8.2) and
$\rho(3f_f)/\rho(2f_f)$ is 1.5. So `harmonic_ratio = 0.2` (the default) gives SNR ratios of about 0.8 and 0.3.

The calibration's former `ScatteredLightSet` class drew harmonics with $[0.76, 0.15, 0.06, 0.03]$ and trains with
$[0.71, 0.17, 0.12]$ (H1 and L1 averaged, trains capped at 3). These numbers are an approximation (section 4.6).

### 4.4 ArchEnemy's SNR and Gravity Spy's

**What is compared.** For the same real glitch, ArchEnemy's SNR $\rho_\text{AE}$ (a matched filter against one arch,
normalised with the PSD, 15 Hz cut) and Gravity Spy's SNR $\hat\rho$ (Omicron's, `README.md` in
`eucaif/omicron_calibration`). If $\rho_\text{AE}$ were the optimal SNR $\rho$, their ratio
$q = \hat\rho/\rho_\text{AE}$ would be Omicron's $r$ for real scattered light.

**How they are paired.** For each ArchEnemy event (Section 4.3), the loudest Gravity Spy `Scattered_Light` trigger of
the same detector within $\pm T/2$ of its time (`data_o3b_high_confidence.csv`; median time offset 0.05 s, one trigger
per event typically). The event's $\rho_\text{AE}$ is either its loudest arch or, since harmonics in separate
frequency bands are nearly orthogonal, all its arches added in quadrature, $\rho_\text{AE} = \sqrt{\sum_k \rho_k^2}$.

**The table** gives the median of $q$ over the paired events with $12 \le \rho_\text{AE} < 200$ (the range used for
$r$ everywhere), and how many events that is:

| Events, and the $\rho_\text{AE}$ used | median $q = \hat\rho/\rho_\text{AE}$ | events |
|---|---|---|
| all, loudest arch only | 1.01 | 854 |
| all, harmonics in quadrature | 0.90 | 998 |
| one arch ($N_h = 1$) | 0.96 | 440 |
| several harmonics ($N_h \ge 2$), in quadrature | 0.85 | 558 |

The sum in quadrature assumes orthogonal harmonics, true where they are in separate frequency bands. With it, the
ratio drops below 1, as Omicron's bound requires; with one arch, ArchEnemy misses the harmonics' energy. Because
ArchEnemy still misses what is below its limit or unlike its template, its SNR is a lower bound on the optimal SNR,
and these ratios are upper bounds on Omicron's $r$ for real scattered light. So SNRs taken from ArchEnemy would make
SAGE's arches too faint, not too bright.

### 4.5 What sets of arches do to Omicron's ratio

The ideal-tile model of `eucaif/omicron_calibration/README.md` (Section 4) on the calibration's classes, L1's O3 noise, cut at 10 Hz, 60
glitches each:

**Why sets lower $r$.** Omicron reports the SNR of its loudest tile, $\hat\rho \approx \rho_\text{tile}$. Split a glitch
into $M$ parts that fall in separate tiles (separate in time for a train, in frequency for harmonics), with optimal
SNRs $\rho_j$. If they barely overlap they are orthogonal, so $\rho^2 = \sum_j \rho_j^2$, and Omicron sees at most the
loudest part, with its own single-arch ratio $r_1$:

$$r = \frac{\hat\rho}{\rho} \approx r_1 \frac{\max_j \rho_j}{\sqrt{\sum_j \rho_j^2}} .$$

For a train of $M$ equal arches this is $r_1/\sqrt M$. For harmonics with SNR ratios $s_k = \rho_k/\rho_1$ to the
lowest (about 0.8 and then 0.3 of that with `harmonic_ratio = 0.2` in L1's O3 noise, section 4.3), it is
$r_1/\sqrt{1 + s_2^2 + s_3^2 + \dots}$.

**Results** (`tile_ratio.py`, L1's O3 ASD, cut at 10 Hz, 60 glitches per class; `sage_v2_calibration.yaml`):

| Class | Arches | $r$ median (16–84%) | Expected from $r_1 = 0.82$ |
|---|---|---|---|
| ScatteredLight | 1 | 0.82 (0.76–0.93) | (0.82) |
| ScatteredLightH2 | 2 harmonics | 0.65 (0.59–0.69) | $0.82/\sqrt{1 + 0.8^2} = 0.64$ |
| ScatteredLightH3 | 3 harmonics | 0.65 (0.58–0.68) | $0.82/\sqrt{1 + 0.8^2 + 0.24^2} = 0.62$ |
| ScatteredLightT2 | train of 2 | 0.58 (0.54–0.65) | $0.82/\sqrt 2 = 0.58$ |
| ScatteredLightT3 | train of 3 | 0.47 (0.44–0.53) | $0.82/\sqrt 3 = 0.47$ |
| ScatteredLightSet | ArchEnemy's mix | 0.78 (0.56–0.90) | |

The simple model explains every class to within 0.03: Omicron's SNR for a set of arches is, to a good approximation,
its loudest arch's. With ArchEnemy's mix (section 4.3), the median falls only from 0.82 to 0.78, as most glitches are
one arch, but the spread widens (0.56–0.90), so one $r$ per class describes sets poorly; a correction should use each
glitch's $n_\text{harmonics}$, harmonic SNRs and $n_\text{train}$, which SAGE stores. These numbers are for v2's
calibration classes, not for gengli's full stacks (section 4.6), and are from the ideal-tile model, not Omicron itself.

*This table predates v2.4 (18.5–37.8 Hz, `harmonic_ratio` 0.2); the calibration now runs v2.4's ScatteredLight and `ScatteredLightArch`.*

### 4.6 Technical note: physics and ArchEnemy, mixed by design

SAGE's scattered light (with gengli's data from 11 December 2026) takes its **form** from the physics of section 4.2
and its **numbers** from ArchEnemy's O3b detections (section 4.3). The two describe different things, so the numbers
are an approximation.

![Before: one arch at 20-80 Hz. After: the stack from the fundamental, with partial trains](../../../docs/_static/analytic_glitches/before_after.png)

*gengli's ScatteredLight before and after 11 December 2026 (simulated, no noise; `docs/make_before_after_figure.py`).*

**The form.** Light scattered $k$ times has phase $k\Phi(t)$, so a glitch is the stack

$$h(t) = \sum_{k=1}^{N} a_k \sin\left(k \frac{f_f}{f_m}\sin(2\pi f_m t) + \phi_k\right), \qquad a_k = A\,\rho_h^{k-1},$$

with $f_f$ the **fundamental's** fringe frequency, $N$ the number of harmonics, $\rho_h$ the strain ratio per extra
bounce (`harmonic_ratio`) and independent phases $\phi_k$. Nothing removes the fundamental: when it is low, the
detector does. The whitened SNR of one arch falls steeply below about 20 Hz (design ASD, $T = 2.6$ s: relative to
30 Hz, 0.44 at 20 Hz, 0.13 at 12 Hz, 0.04 at 10 Hz, 0.0003 at 8 Hz). Whether the fundamental is hidden then depends
on the noise and the band, not on a parameter. In O3, with ArchEnemy's 20 Hz band, it often is: ArchEnemy's frequency
ratios of 3/2 and 4/3 (section 4.3) say its lowest arch is often harmonic 2 or 3. With the design ASD cut at 10 Hz
(gengli), it is not: in 600 simulated stacks (the settings of point 5) the fundamental has at least a quarter of the
loudest arch's SNR in all of them, and the visible spacing is $2\times$. In gengli the fundamental starts at 12 Hz:
below that a lone arch keeps under half its power above the 10 Hz cut (none at 8 Hz), and rescaling it to the drawn
SNR leaves a flat sliver at the cut with an absurd strain. The whitening high-pass and the glitch cut must be the same
(10 Hz in gengli, as in EUCAIF v2.4): with a 15 Hz high-pass and a 10 Hz cut, the SNR counts power that is then
removed.

**The numbers, and why they are approximate.**

1. **ArchEnemy counts visible arches, SAGE draws physical ones.** Its $N_h$ (section 4.3) counts arches above its
   20 Hz band and SNR limit of 8, found one at a time with a single-arch template. SAGE's $N$ counts harmonics from
   the fundamental, some of them hidden. The two agree only where nothing is hidden, so SAGE's probabilities for $N$
   are set higher than ArchEnemy's for $N_h$, by judgment, not by a fit.
2. **The strain ratio is calibrated on one spacing.** $\rho_h$ is set so that neighbouring visible harmonics have
   ArchEnemy's median SNR ratio of 0.8 (section 4.3). The whitened SNR gain from one harmonic to the next depends on
   their spacing: with the design ASD and $f_f$ 20–80 Hz, $\rho(2f)/\rho(f) = 1.52$, $\rho(3f/2)/\rho(f) = 1.34$ and
   $\rho(4f/3)/\rho(f) = 1.26$, so 0.8 needs $\rho_h$ = 0.53, 0.59 or 0.64. gengli uses 0.6, for the 3/2 spacing
   ArchEnemy sees most; where the spacing is $2\times$ (gengli's stacks) this gives about 0.9. One $\rho_h$ for
   all $k$ is itself a simplification (each bounce loses its own fraction).
3. **Different detectors and noise.** ArchEnemy's numbers are O3b H1 and L1; gengli's data use the design ASD, more
   sensitive below 20 Hz, so more of each stack shows there than in O3b.
4. **ArchEnemy undercounts.** Below its SNR limit, or unlike its template, it finds nothing; Udall and Davis's O2
   event has at least 8 harmonics [5].
5. **The fundamental's range is a choice.** With $f_f$ uniform in 12–60 Hz, $N$ drawn with $[0.4, 0.3, 0.2, 0.1]$,
   $\rho_h = 0.6$ and $T$ 1.8–3.5 s, the lowest visible arch has median 37 Hz (5–95%: 14–58 Hz; ArchEnemy's lowest,
   in O3 above 20 Hz: 30 Hz) and the visible count is 1, 2, 3, 4 in 44, 27, 18, 10% (ArchEnemy's events: 73–79% one).
   Neither distribution is fitted.

**What this mixes, on purpose.** The physics fixes what cannot vary (integer harmonics, one $T$ and centre per
stack, trains with continuous phase); ArchEnemy sets what the physics leaves free (how many, how loud, how often),
measured in a different parametrisation. The alternative, matching ArchEnemy's visible statistics exactly (the
`lowest_harmonic` model tried on 11 December), leaves out arches that a real Q-scan would show (a 60 Hz arch drawn as
harmonic 2 hides a visible 30 Hz fundamental). The test of both is real data: the same statistics measured on O3
Q-scans with SAGE's injections, or on gengli's samples against Gravity Spy's.

### 4.7 Fast scattering: two motions (Soni et al.)

Fast scattering is the same physics as Section 4.1 with a faster surface: its arches last about 0.2 s instead of
seconds. It was 27 % of Livingston's glitches in O3. `fast_scattering` is the model of Soni et al. [6] (their Section 4).

**The model.** The surface has two motions at once: a fast one, $v_1(t)$, at $f_m = 2$ Hz, from human activity near the
site, and the slow microseism, $v_2(t)$, at $f_s = 0.15$ Hz, from the ocean. Their Eq. 5 takes the phase noise of the sum
$a_1 v_1(t) + a_2 v_2(t)$, where $a_1$ and $a_2$ set the size of each motion. As in Section 4.1, the frequency of the glitch
is twice the surface's speed over the wavelength. With sinusoidal motions it is

$$f(t) = |F(t)|, \qquad F(t) = \frac{2}{\lambda}\left[a_1 v_1(t) + a_2 v_2(t)\right]
= A_1\cos(2\pi f_m t) + A_2\cos(2\pi f_s t + \chi) ,$$

with $A_1$ and $A_2$ the peak fringe frequencies of the two motions, in Hz, and $\chi$ the microseism's phase. The phase is
$2\pi$ times the integral of $F$, so the glitch is

$$h(t) = A\sin\left(\frac{A_1}{f_m}\sin(2\pi f_m t) + \frac{A_2}{f_s}\sin(2\pi f_s t + \chi) + \phi\right) .$$

**The two types.** Let $r = A_2/A_1$, the inverse of the paper's $a_1/a_2$. During one cycle of the fast motion the
microseism hardly changes, so $F$ goes from $A_1 + A_2$ to $-A_1 + A_2$ (for $\cos(2\pi f_s t + \chi) = 1$), and the two arches of a cycle
have heights $A_1(1 + r)$ and $A_1|1 - r|$.

- **4 Hz:** for a small $r$ the two arches are nearly equal, and one comes every $1/(2f_m) = 0.25$ s. The paper's example has $r = 1/2$.
- **2 Hz:** as $r$ grows the second arch falls to frequencies where the detector is not sensitive, and for $r \ge 1$ it is
  gone: one arch every $1/f_m = 0.5$ s. The paper's example has $r = 2$. The change from one type to the other is gradual.

After O3 the fast motion was at 1.6 Hz, which gives the 3.3 Hz type (`motion_frequency`). With $r = 0$ the model is
`scattered_light_arch`'s train of arches with $T = 1/(2f_m)$.

**What is ours.** The paper models a continuous noise and gives no distribution of parameters. Four things are our choices:
the parameter drawn is $f_f = A_1 + A_2$, the highest frequency the two motions reach together; $r$ is uniform in 0–2,
which covers the paper's two examples; $\chi$ is uniform; and a glitch is a train of `n_arches` half cycles, tapered at its ends.

**Against real glitches.** Around the confident Fast_Scattering glitches of two 4096 s files of L1, the 20–60 Hz energy repeats
every 0.23 s on 21 November 2019 (162 glitches) and every 0.50 s on 21 February 2020 (336), the paper's examples of a 4 Hz
and a 2 Hz day. Half of the glitches have 2 to 4 arches above 6 times the median energy. Their middle arch is often the
tallest, which a constant $A_1$ does not reproduce.

## 5. Not analytic

gengli's GAN blips are in `gengli_glitches.py`; DeepExtractor's reconstructions of real glitches are in
`glitch_bank.py` (`sage/data/noise/README.md`).

## References

1. J. McGinn et al., "Generalised gravitational wave burst generation with generative adversarial networks", Class. Quantum Grav. 38, 155005 (2021), doi:10.1088/1361-6382/ac09cc. Code:
   https://github.com/jmcginn/McGANn (MIT).
2. R. Bondarescu, A. Lundgren and R. Macas, "Antiglitch: a quasi-physical model for removing short glitches from LIGO
   and Virgo data", arXiv:2309.06594 (2023). Code: https://github.com/andrew-lundgren/antiglitch (MIT).
3. A. E. Tolley, G. S. Cabourn Davies, I. W. Harry and A. P. Lundgren, "ArchEnemy: removing scattered-light glitches
   from gravitational wave data", Class. Quantum Grav. 40, 165005 (2023), doi:10.1088/1361-6382/ace22f,
   arXiv:2301.10491. Code and O3b results: https://github.com/ArthurTolley/ArchEnemy (GPL-3.0; SAGE copies no code).
4. J. Glanzer et al., "Data quality up to the third observing run of Advanced LIGO: Gravity Spy glitch
   classifications", Class. Quantum Grav. 40, 065004 (2023), doi:10.1088/1361-6382/acb633; tables on Zenodo,
   doi:10.5281/zenodo.5649212 (CC BY 4.0).
5. R. Udall and D. Davis, "Bayesian modeling of scattered light in the LIGO interferometers", Appl. Phys. Lett. 122,
   094103 (2023), doi:10.1063/5.0136896, arXiv:2211.15867.
6. S. Soni, J. Glanzer, A. Effler, V. Frolov, G. González, A. Pele and R. Schofield, "Modeling and reduction of high
   frequency scatter noise at LIGO Livingston", Class. Quantum Grav. 41, 135015 (2024), doi:10.1088/1361-6382/ad494a,
   arXiv:2311.05730.
