#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Filename        : analytic_glitches.py
Description     : Every analytic glitch shape in torch: McGAN's bursts, Antiglitch and scattered light, slow and fast.

GitHub Repository: NULL

Documentation:

    All generators share one interface: they take ranges as ``(low, high)`` (drawn uniformly
    per glitch), a single number (fixed) or a tensor of n per-glitch values, a
    ``torch.Generator`` for reproducibility, and return (n, duration * sample_rate), plus the
    drawn parameters with ``return_params=True``. ``ANALYTIC_GLITCHES`` lists them by name
    (the names ``GlitchPopulation`` configs use as ``generator``). The phase ``phi`` multiplies
    a sine: phi = pi / 2 is a glitch symmetric about t0.

    All shapes are glitches in the *strain* (before whitening), as their sources define them:
    Antiglitch fits ``invasd * model`` to whitened data, ArchEnemy whitens its arch template by
    sqrt(PSD), and McGAN's bursts are strain waveforms. Whitened, their power moves to where the
    detector is most sensitive (an Antiglitch Blip with f0 = 12 Hz peaks near 60 Hz). They are meant
    for ``GlitchInjector`` with ``representation="strain"``, which sets their amplitude by SNR
    (``GlitchPopulation`` does this for them):

        glitch = sine_gaussian(B * D, sample_rate=2048).view(B, D, -1)
        inject = GlitchInjector(2048, f_low=20.0, representation="strain")
        strain = inject(strain, glitch, asd, snr, t_inj=t_inj)

    ``GlitchInjector`` centres the glitch *array* at ``t_inj``; the glitch itself sits at t0
    inside it, so pass ``t0=duration / 2`` to put it exactly at ``t_inj``.

    gengli's GAN blips are not analytic: they are in ``gengli_glitches``.

    1. McGAN's bursts
    -----------------

    Source: https://github.com/jmcginn/McGANn, ``cGAN/GAN_training_data.py`` at commit
    28b335d (MIT licence). Cite:

        J. McGinn et al., "Generalised gravitational wave burst generation with generative
        adversarial networks", Class. Quantum Grav. 38, 155005 (2021),
        doi:10.1088/1361-6382/ac09cc.

    Four burst-like shapes, with McGAN's parameter ranges as defaults (McGAN draws 1 s at
    1024 Hz, centred at t0 in [0.4, 0.6] s):

    - ``sine_gaussian``     A exp(-(t - t0)^2 / tau^2) sin(2 pi f0 (t - t0) + phi),
                            f0 in [70, 250] Hz, Q in [3, 20], tau = Q / (sqrt(2) pi f0)
    - ``ringdown``          A exp(-(t - t0) / tau) sin(2 pi f0 (t - t0) + phi) for t > t0,
                            f0 in [70, 250] Hz, Q in [9, 20]
    - ``white_noise_burst`` exp(-(t - t0)^2 / tau) times white noise band-passed to
                            [70, 250] Hz (5th-order Butterworth), tau in [1e-4, 1e-2] s^2
                            (McGAN divides by tau, not tau^2: widths of 0.01 to 0.1 s)
    - ``gaussian_blip``     exp(-(t - t0)^2 / tau^2), tau in [0.01, 0.05] s; with ``f_low``, tau is
                            capped at 1 / (pi f_low) so that it stays a blip (see the function)

    McGAN's BBH inspiral class is a signal, not a glitch, and is not ported.

    Differences from McGAN:

    - Any sample rate and duration. McGAN's time grid is ``linspace(0, 1, sample_rate)``
      (spacing 1 / (sample_rate - 1)); here it is ``arange(n) / sample_rate``. McGAN's white
      noise burst only works at 1024 Hz (it draws 1024 noise samples).
    - One phase per glitch; McGAN draws one phase per call, shared by the whole batch.
    - Every shape is scaled to a peak |h| of 1. McGAN divides by max(h) (not max |h|) and
      leaves the Gaussian blip unscaled (its peak is 1 anyway). Irrelevant with
      ``GlitchInjector``, which rescales to the requested SNR.
    - The white noise burst's band-pass is applied as the Butterworth filters' frequency
      response (the same gain and phase as McGAN's ``lfilter`` calls), circularly, so there
      is no start-up transient.

    2. Antiglitch (``antiglitch_glitch``)
    -------------------------------------

    Ported from the Antiglitch repository by Andrew Lundgren,
    https://github.com/andrew-lundgren/antiglitch, ``antiglitch/model.py`` (``fsignal`` and
    ``fglitch_from_sample``) at commit de319c4 (MIT licence). Model paper: arXiv:2309.06594.
    The parameter ranges in the table below come from the same repository, ``data/all_PE_v3.json``.

    Antiglitch fits short glitches (Gravity Spy Blip, Tomte, Koi_Fish, Blip_Low_Frequency,
    Extremely_Loud) with a frequency-domain shape: a Gaussian bump in log frequency, with a
    complex amplitude and a time shift,

        h(f) = A exp(i psi) exp(-gbw / 2 (ln f - ln f0)^2) exp(-2 pi i f t0)

    f0 is the centre of the bump in *strain* (before whitening; the whitened peak sits higher,
    where the detector is most sensitive) and gbw its inverse width: the bump's standard
    deviation in ln f is 1 / sqrt(gbw). The defaults are Antiglitch's priors (``new_model``):
    f0 in [10, 600] Hz, gbw in [0.25, 8]. Its fits to O3 glitches (``data/all_PE_v3.json``,
    5th-95th percentiles):

        class                f0 (Hz)     gbw
        Blip                 12 - 260    0.29 - 4.2
        Blip_Low_Frequency   12 - 48     0.61 - 6.4
        Koi_Fish             10 - 168    0.31 - 7.5
        Tomte                12 - 26     1.4 - 7.0

    Differences from Antiglitch:

    - Any sample rate and duration (Antiglitch: 1/8 s at 8192 Hz, 513 frequencies).
    - The phase ``phi`` follows the sine convention above, so it works with
      ``GlitchPopulation``'s ``phases``. Antiglitch's real amplitude (psi = 0) is phi = pi / 2;
      in general psi = phi - pi / 2.
    - The glitch is placed at ``t0`` from the start of the array (Antiglitch: from its centre).
    - Peak |h| of 1, like the other shapes; the SNR sets the amplitude.

    The shape is built in the frequency domain, so it wraps around the array: a narrow bump
    (large gbw) at low f0 rings for long, so give it a long enough ``duration``.

    3. Scattered light: slow (``scattered_light_arch``) and fast (``fast_scattering``)
    ----------------------------------------------------------------------------------

    Slow scattering, ``scattered_light_arch``.

    Model: A. E. Tolley et al., "ArchEnemy: Removing scattered-light glitches from
    gravitational wave data", Class. Quantum Grav. 40, 165005 (2023), doi:10.1088/1361-6382/ace22f,
    arXiv:2301.10491; reference code at
    https://github.com/ArthurTolley/ArchEnemy, ``archenemy/search/artefact_template.py``.

    Written from the paper's equation below; it copies no ArchEnemy code (GPL-3.0).

    One arch of fringe frequency f_f and time period T, for t in [-T/2, T/2):

        h(t) = sin((f_f / f_rep) sin(2 pi f_rep t) + phi),    f_rep = 1 / (2 T)

    Its instantaneous frequency is f_f cos(pi t / T): it rises from 0 to f_f at the centre
    and falls back to 0, the arch seen in Q-scans. As in ArchEnemy, each arch is tapered with
    a Tukey window (alpha = 0.2) over its own samples, and the defaults are the ranges of
    ArchEnemy's template bank example: f_f in [20, 80] Hz, T in [1.8, 5.5] s (at 2048 Hz).

    Arches last seconds: use a strain window longer than the longest T (plus what the whitening
    discards at the edges), or the arch is cut.

    Sets of arches (opt-in; the default is one arch). Real scattered light comes in sets: light
    scattered k times picks up k times the phase, so harmonics stack at k f_f with the same T and
    centre (``n_harmonics``, amplitude ratio ``harmonic_ratio``), and each half period of the surface's
    motion makes another arch, so the phase runs on, continuous, into a train one T apart (``n_train``).
    In ArchEnemy's O3b results about 60 % of glitches are one arch (73-79 % of events have no harmonic,
    66-76 % of trains one arch); ANALYTIC_GLITCHES.md (next to this file) has the statistics and the physics.

    Differences from ArchEnemy's code: batched, any sample rate, one random phase per arch,
    and the arch placed at ``t0`` inside an array of ``duration`` seconds (ArchEnemy's padding
    step does not run as written). Unit amplitude, not peak-normalised: the SNR sets it.

    Fast scattering, ``fast_scattering``.

    Model: S. Soni et al., "Modeling and reduction of high frequency scatter noise at LIGO Livingston",
    Class. Quantum Grav. 41, 135015 (2024), doi:10.1088/1361-6382/ad494a, arXiv:2311.05730, Section 4 (their
    Eq. 5). The scattering surface has two motions: a fast one at f_m = 2 Hz
    (human activity, amplified by a baffle's resonance) and the slow microseism at f_s = 0.15 Hz. The fringe
    frequency is the sum of the two velocities, in Hz,

        F(t) = A_1 cos(2 pi f_m t) + A_2 cos(2 pi f_s t + chi),    f(t) = |F(t)|,

    and the glitch is h(t) = sin(2 pi int F dt + phi). With r = A_2 / A_1 small, f(t) has two equal arches per
    cycle: 4 Hz fast scattering. As r grows one arch rises and the other falls, and past r = 1 (if the microseism
    is at its fastest) only one is left: 2 Hz fast scattering. Ours, not theirs: f_f = A_1 + A_2 is the parameter
    drawn, chi is uniform, and the train has a finite number of arches with tapered ends.
"""

import math

import numpy as np
import scipy.signal
import torch
from torch import Tensor


def _uniform(bounds, n: int, generator, dtype) -> Tensor:
    """n draws from U(low, high) for ``bounds = (low, high)``; a single number is fixed; a tensor
    of n values is used as given (per-glitch values, e.g. drawn by a population)."""
    if isinstance(bounds, Tensor):
        if bounds.numel() != n:
            raise ValueError(f"Expected {n} per-glitch values, got {bounds.numel()}")
        return bounds.reshape(n).to(dtype)
    if isinstance(bounds, (int, float)):
        return torch.full((n,), float(bounds), dtype=dtype)
    low, high = bounds
    return low + (high - low) * torch.rand(n, generator=generator, dtype=dtype)


def _time(n_glitch: int, sample_rate: float, duration: float, device, dtype) -> Tensor:
    n = int(round(duration * sample_rate))
    return (torch.arange(n, device=device, dtype=dtype) / sample_rate).expand(n_glitch, n)


def _peak_normalise(h: Tensor) -> Tensor:
    peak = h.abs().amax(dim=-1, keepdim=True)
    return h / peak.clamp_min(torch.finfo(h.dtype).tiny)


def quality_factor_to_tau(q, f0):
    """McGAN's ``quality_factor_conversion``: tau = Q / (sqrt(2) pi f0)."""
    return q / (math.sqrt(2) * math.pi * f0)


def _finish(h, params, dtype, device, return_params):
    h = _peak_normalise(h).to(dtype)
    if return_params:
        return h, {k: v.to(device) for k, v in params.items()}
    return h


# -- McGAN's bursts --------------------------------------------------------------------------

def sine_gaussian(n: int, sample_rate: float, duration: float = 1.0, f0=(70.0, 250.0),
                  q=(3.0, 20.0), t0=(0.4, 0.6), phi=(0.0, 2 * math.pi), generator: torch.Generator = None,
                  dtype=torch.float32, device=None, return_params: bool = False):
    """``n`` sine-Gaussians (McGAN's ``sinegaussian``), shape (n, duration * sample_rate)."""
    work = torch.float64
    f0, q, t0 = (_uniform(b, n, generator, work) for b in (f0, q, t0))
    phi = _uniform(phi, n, generator, work)
    tau = quality_factor_to_tau(q, f0)
    t = _time(n, sample_rate, duration, device, work)
    f0_, t0_, tau_, phi_ = (p.to(device).unsqueeze(-1) for p in (f0, t0, tau, phi))
    h = torch.exp(-((t - t0_) / tau_) ** 2) * torch.sin(2 * math.pi * f0_ * (t - t0_) + phi_)
    return _finish(h, dict(f0=f0, q=q, tau=tau, t0=t0, phi=phi), dtype, device, return_params)


def ringdown(n: int, sample_rate: float, duration: float = 1.0, f0=(70.0, 250.0),
             q=(9.0, 20.0), t0=(0.4, 0.6), phi=(0.0, 2 * math.pi), generator: torch.Generator = None,
             dtype=torch.float32, device=None, return_params: bool = False):
    """``n`` damped sinusoids starting at t0 (McGAN's ``ringdown``)."""
    work = torch.float64
    f0, q, t0 = (_uniform(b, n, generator, work) for b in (f0, q, t0))
    phi = _uniform(phi, n, generator, work)
    tau = quality_factor_to_tau(q, f0)
    t = _time(n, sample_rate, duration, device, work)
    f0_, t0_, tau_, phi_ = (p.to(device).unsqueeze(-1) for p in (f0, t0, tau, phi))
    dt = t - t0_
    h = torch.where(dt > 0, torch.exp(-dt / tau_) * torch.sin(2 * math.pi * f0_ * dt + phi_),
                    torch.zeros_like(dt))
    return _finish(h, dict(f0=f0, q=q, tau=tau, t0=t0, phi=phi), dtype, device, return_params)


def _bandpass_response(n: int, sample_rate: float, band, order: int) -> Tensor:
    """Frequency response of McGAN's ``butter_filter``: low-pass at band[1], then high-pass at band[0]."""
    f = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    low = scipy.signal.butter(order, band[1], btype="low", fs=sample_rate, output="sos")
    high = scipy.signal.butter(order, band[0], btype="high", fs=sample_rate, output="sos")
    _, h_low = scipy.signal.sosfreqz(low, worN=f, fs=sample_rate)
    _, h_high = scipy.signal.sosfreqz(high, worN=f, fs=sample_rate)
    return torch.from_numpy(h_low * h_high)


def white_noise_burst(n: int, sample_rate: float, duration: float = 1.0, tau=(1e-4, 1e-2),
                      t0=(0.4, 0.6), band=(70.0, 250.0), order: int = 5,
                      generator: torch.Generator = None, dtype=torch.float32, device=None,
                      return_params: bool = False):
    """``n`` band-passed white noise bursts (McGAN's ``whitenoiseburst``).

    The envelope is McGAN's exp(-(t - t0)^2 / tau): ``tau`` is in s^2, the Gaussian width
    is sqrt(tau / 2).
    """
    work = torch.float64
    tau, t0 = (_uniform(b, n, generator, work) for b in (tau, t0))
    t = _time(n, sample_rate, duration, device, work)
    noise = torch.randn(n, t.shape[-1], generator=generator, dtype=work)
    response = _bandpass_response(t.shape[-1], sample_rate, band, order)
    noise = torch.fft.irfft(torch.fft.rfft(noise, dim=-1) * response, n=t.shape[-1], dim=-1)
    t0_, tau_ = (p.to(device).unsqueeze(-1) for p in (t0, tau))
    h = torch.exp(-(t - t0_) ** 2 / tau_) * noise.to(device)
    return _finish(h, dict(tau=tau, t0=t0), dtype, device, return_params)


def _cap_tau(tau, f_low: float):
    """``tau`` (a range, a number or per-glitch values) with its upper bound at 1 / (pi f_low) (gaussian_blip)."""
    cap = 1.0 / (math.pi * f_low)
    if isinstance(tau, Tensor):
        if (tau > cap).any():
            raise ValueError(f"gaussian_blip: tau up to {float(tau.max()):.4g} s, above 1 / (pi f_low) = {cap:.4g} s")
        return tau
    if isinstance(tau, (int, float)):
        if tau > cap:
            raise ValueError(f"gaussian_blip: tau = {tau:.4g} s is above 1 / (pi f_low) = {cap:.4g} s")
        return tau
    low, high = tau
    if low >= cap:
        raise ValueError(f"gaussian_blip: tau range {tau} starts above 1 / (pi f_low) = {cap:.4g} s")
    return (low, min(high, cap))


def gaussian_blip(n: int, sample_rate: float, duration: float = 1.0, tau=(0.01, 0.05),
                  t0=(0.4, 0.6), f_low: float = None, generator: torch.Generator = None, dtype=torch.float32,
                  device=None, return_params: bool = False):
    """``n`` Gaussian pulses exp(-(t - t0)^2 / tau^2) (McGAN's ``gaussianblip``).

    Note on ``f_low`` (Hz), the lowest frequency the dataset keeps (``glitch_f_low``): the pulse's spectrum is
    |g(f)| = sqrt(pi) tau exp(-(pi f tau)^2), centred on 0 Hz, and the share of its energy above f_low is
    erfc(sqrt(2) pi tau f_low). McGAN draws tau in [0.01, 0.05] s for bare shapes, with no detector band. Cut at
    f_low = 10 Hz, a 50 ms pulse keeps 0.2 % of its energy; scaled back to its SNR, what is left is a ringing line
    just above f_low lasting most of a second, no longer a blip (the cut is a step in frequency). With ``f_low``,
    the upper bound of tau is therefore capped at 1 / (pi f_low), where |g(f_low)| has fallen to 1/e of its peak:
    32 ms at 10 Hz, 21 ms at 15 Hz. Without it (default) nothing changes. Per-glitch values of tau above the cap
    raise.
    """
    if f_low is not None:
        tau = _cap_tau(tau, f_low)
    work = torch.float64
    tau, t0 = (_uniform(b, n, generator, work) for b in (tau, t0))
    t = _time(n, sample_rate, duration, device, work)
    t0_, tau_ = (p.to(device).unsqueeze(-1) for p in (t0, tau))
    h = torch.exp(-((t - t0_) / tau_) ** 2)
    return _finish(h, dict(tau=tau, t0=t0), dtype, device, return_params)


# -- Antiglitch ------------------------------------------------------------------------------

def antiglitch_glitch(n: int, sample_rate: float, duration: float = 1.0, f0=(10.0, 600.0),
                      gbw=(0.25, 8.0), t0=(0.4, 0.6), phi=(0.0, 2 * math.pi),
                      generator: torch.Generator = None, dtype=torch.float32, device=None,
                      return_params: bool = False):
    """``n`` Antiglitch glitches (log-normal bump in frequency), shape (n, duration * sample_rate)."""
    work = torch.float64
    f0, gbw, t0 = (_uniform(b, n, generator, work) for b in (f0, gbw, t0))
    phi = _uniform(phi, n, generator, work)
    n_out = int(round(duration * sample_rate))
    f = torch.fft.rfftfreq(n_out, d=1.0 / sample_rate, dtype=work, device=device)
    f0_, gbw_, t0_, phi_ = (p.to(device).unsqueeze(-1) for p in (f0, gbw, t0, phi))
    log_f = torch.log(f.clamp_min(f[1]))                    # f = 0 is set to 0 below
    bump = torch.exp(-0.5 * gbw_ * (log_f - torch.log(f0_)) ** 2)
    bump = torch.where(f > 0, bump, torch.zeros_like(bump))
    # irfft(S exp(i theta)) ~ sum S cos(2 pi f t + theta): theta = phi - pi / 2 gives sin(... + phi)
    h = torch.fft.irfft(bump * torch.exp(1j * (phi_ - math.pi / 2 - 2 * math.pi * f * t0_)), n=n_out, dim=-1)
    return _finish(h, dict(f0=f0, gbw=gbw, t0=t0, phi=phi), dtype, device, return_params)


# -- ArchEnemy scattered-light arches --------------------------------------------------------

def _upper(bounds) -> float:
    return float(bounds) if isinstance(bounds, (int, float)) else float(bounds[1])


def _count(spec, n: int, generator) -> Tensor:
    """n counts >= 1: a fixed integer, or drawn from probabilities [P(1), P(2), ...] (normalised here)."""
    if isinstance(spec, (int, np.integer)):
        if spec < 1:
            raise ValueError(f"A count must be at least 1, got {spec}")
        return torch.full((n,), int(spec), dtype=torch.long)
    weights = torch.as_tensor([float(w) for w in spec], dtype=torch.float64)
    return torch.multinomial(weights / weights.sum(), n, replacement=True, generator=generator) + 1


def _tukey(k: Tensor, n_arch: Tensor, alpha: Tensor, work) -> Tensor:
    """scipy.signal.windows.tukey(n_arch, alpha) on each row's samples k = 0 .. n_arch - 1 (alpha per row)."""
    x = k.to(work) / (n_arch - 1).to(work)
    a = alpha.clamp(max=1.0)
    rise = 0.5 * (1 + torch.cos(math.pi * (-1 + 2.0 * x / a)))
    fall = 0.5 * (1 + torch.cos(math.pi * (-2.0 / a + 1 + 2.0 * x / a)))
    width = torch.floor(a * (n_arch - 1) / 2.0)
    return torch.where(k <= width, rise, torch.where(k >= n_arch - 1 - width, fall, torch.ones_like(x)))


def _arch_train(f_f: Tensor, period: Tensor, centre: Tensor, phi: Tensor, train: Tensor, sample_rate: float,
                n_out: int, taper_alpha: float, device, partial: bool = False) -> Tensor:
    """One train of ``train`` arches per row, centred at ``centre``, float64, shape (n, n_out).

    The phase (f_f / f_rep) sin(2 pi f_rep t) runs on, continuous, over train * T: each half period of
    the surface's motion is one arch. The Tukey taper covers only the train's ends, with the length it
    has on one arch (alpha / train). With ``partial``, the train may run past the array's ends (cut there).
    """
    work = torch.float64
    span = train.to(work) * period
    # each train on its own samples, as numpy.arange(-T/2, train T - T/2, 1/fs)
    n_arch = torch.ceil(span * sample_rate).long()
    start = torch.round((centre - span / 2) * sample_rate).long()
    if not partial and ((start < 0).any() or (start + n_arch > n_out).any()):
        raise ValueError(f"Arches (T up to {float(period.max()):.2f} s) don't fit in {n_out / sample_rate} s "
                         f"around t0; increase duration or narrow t0 (a train needs n_train * T)")
    k = torch.arange(n_out, device=device).unsqueeze(0) - start.to(device).unsqueeze(-1)
    n_arch_ = n_arch.to(device).unsqueeze(-1)
    inside = (k >= 0) & (k < n_arch_)
    period_, f_f_, phi_ = (p.to(device).unsqueeze(-1) for p in (period, f_f, phi))
    t = -period_ / 2 + k.to(work) / sample_rate
    f_rep = 1.0 / (2.0 * period_)
    h = torch.sin(f_f_ / f_rep * torch.sin(2 * math.pi * f_rep * t) + phi_)
    if taper_alpha > 0:
        alpha = (taper_alpha / train.to(work)).to(device).unsqueeze(-1)
        h = h * _tukey(k, n_arch_, alpha, work)
    return torch.where(inside, h, torch.zeros_like(h))


def scattered_light_arch(n: int, sample_rate: float, duration: float = None,
                         fringe_frequency=(20.0, 80.0), timeperiod=(1.8, 5.5), t0=None,
                         taper_alpha: float = 0.2, n_harmonics=1, harmonic_ratio=0.2, n_train=1,
                         partial_train: bool = False, generator: torch.Generator = None, dtype=torch.float32,
                         device=None, return_params: bool = False):
    """``n`` scattered-light glitches, shape (n, duration * sample_rate): one arch each by default, or
    sets of arches (harmonics stacked in frequency, trains in time; see the module docstring).

    Parameters
    ----------
    n : int
        Number of glitches.
    sample_rate : float
        In Hz.
    duration : float, optional
        Length of the output, in seconds. Default: the longest ``timeperiod`` times the largest train.
    fringe_frequency, timeperiod : (low, high) or float
        Peak frequency f_f (Hz) of the lowest arch and duration T (s) of each arch, drawn uniformly
        per glitch (a single number is fixed).
    t0 : (low, high) or float, optional
        Centre of each glitch (of its train), in seconds from the start. Default: ``duration / 2``.
    taper_alpha : float
        Tukey taper over each arch (ArchEnemy: 0.2). 0 for none.
    n_harmonics : int or list of float
        Arches stacked at k f_f, k = 1 .. n_harmonics, with the same T and centre: a fixed number, or
        probabilities [P(1), P(2), ...] to draw it per glitch. Default 1 (one arch).
    harmonic_ratio : (low, high) or float
        Strain amplitude of harmonic k over harmonic k - 1, drawn per glitch (each harmonic has its own
        random phase). Whitened, a harmonic gains SNR where the detector is more sensitive: with L1's O3
        noise and v2's arches (f_f 18.5-38 Hz), SNR(2 f_f) / SNR(f_f) is 3.8 times the strain ratio and
        SNR(3 f_f) / SNR(2 f_f) 1.5 times, so the default 0.2 gives about 0.8 and 0.3, as in
        ArchEnemy's O3b events (median 0.8).
    n_train : int or list of float
        Arches in a train, one every T, centred on t0: the arch's phase runs on, continuous, for
        n_train half periods of the surface's motion. Fixed, or probabilities as ``n_harmonics``.
        Default 1.
    partial_train : bool
        Let trains run past the array's ends: one arch of the train, drawn uniformly, is centred at t0 and
        the rest is cut where the array ends, as in a short window on a long train (a real 4 s Q-scan).
        Default False: the whole train must fit in ``duration``.
    generator : torch.Generator, optional
        For reproducible draws.
    return_params : bool
        Also return the drawn ``fringe_frequency``, ``timeperiod``, ``t0``, ``phi`` (the lowest
        arch's), ``n_harmonics``, ``harmonic_ratio``, ``n_train`` and ``train_centre`` (the centre of the
        whole train: t0 unless ``partial_train``).
    """
    work = torch.float64
    harmonics, train = _count(n_harmonics, n, generator), _count(n_train, n, generator)
    if duration is None:
        duration = _upper(timeperiod) * (1 if partial_train else int(train.max()))
    t0 = duration / 2 if t0 is None else t0
    f_f, period, t0 = (_uniform(b, n, generator, work) for b in (fringe_frequency, timeperiod, t0))
    n_out = int(round(duration * sample_rate))
    h = torch.zeros(n, n_out, dtype=work, device=device)
    # drawn only for sets of harmonics, so that one arch per glitch keeps its random stream
    ratio = _uniform(harmonic_ratio, n, generator, work) if int(harmonics.max()) > 1 else torch.ones(n, dtype=work)
    train_centre = t0
    if partial_train and int(train.max()) > 1:          # drawn only for trains, as the harmonic ratio
        # a window centred on one arch of the train (as Gravity Spy's, on Omicron's loudest tile): arch j of the
        # train, drawn uniformly, sits at t0, and the train runs on past the array's ends where it is longer
        j = torch.floor(torch.rand(n, generator=generator, dtype=work) * train.to(work))
        train_centre = t0 + ((train.to(work) - 1) / 2 - j) * period
    phi_first = None
    for k in range(1, int(harmonics.max()) + 1):
        # scattered k times: k times the phase, so fringe k f_f with the same T and centre
        phi = _uniform((0.0, 2 * math.pi), n, generator, work)
        phi_first = phi if phi_first is None else phi_first
        weight = torch.where(k <= harmonics, ratio ** (k - 1), torch.zeros_like(ratio))
        arch = _arch_train(k * f_f, period, train_centre, phi, train, sample_rate, n_out, taper_alpha, device,
                           partial=partial_train)
        h = h + weight.to(device).unsqueeze(-1) * arch
    h = h.to(dtype)
    if return_params:
        params = dict(fringe_frequency=f_f, timeperiod=period, t0=t0, phi=phi_first, n_harmonics=harmonics,
                      harmonic_ratio=ratio, n_train=train, train_centre=train_centre)
        return h, {key: v.to(device) for key, v in params.items()}
    return h


def fast_scattering(n: int, sample_rate: float, duration: float = None, fringe_frequency=(20.0, 60.0),
                    motion_frequency=2.0, microseism_ratio=(0.0, 2.0), microseism_frequency: float = 0.15,
                    n_arches=8, t0=None, taper_alpha: float = 0.2, phi=(0.0, 2 * math.pi),
                    generator: torch.Generator = None, dtype=torch.float32, device=None,
                    return_params: bool = False):
    """``n`` fast-scattering glitches, shape (n, duration * sample_rate): trains of short arches from a surface
    with two motions (Soni et al. 2024, arXiv:2311.05730, Section 4; see the module docstring).

    Parameters
    ----------
    n : int
        Number of glitches.
    sample_rate : float
        In Hz.
    duration : float, optional
        Length of the output, in seconds. Default: the longest train.
    fringe_frequency : (low, high) or float
        The highest fringe frequency f_f = A_1 + A_2 the two motions can reach together, in Hz.
    motion_frequency : (low, high) or float
        Frequency f_m of the fast motion, in Hz: 2 Hz in O3, 1.6 Hz in the data after it.
    microseism_ratio : (low, high) or float
        r = A_2 / A_1, the slow motion's velocity over the fast one's. Below about 1/2 the arches are nearly
        equal and repeat at 2 f_m; near 2 one arch per cycle is left, and they repeat at f_m.
    microseism_frequency : float
        Frequency f_s of the slow motion, in Hz.
    n_arches : int or list of float
        Length of the train in half periods of the fast motion, 1 / (2 f_m) each: a fixed number, or
        probabilities [P(1), P(2), ...] to draw it per glitch. With a large r, every second arch is low.
    t0 : (low, high) or float, optional
        Centre of each train, in seconds from the start. Default: ``duration / 2``.
    taper_alpha : float
        Tukey taper of the train's ends, as a fraction of one arch. 0 for none.
    phi : (low, high) or float
        Phase of the scattered light, in rad.
    generator : torch.Generator, optional
        For reproducible draws.
    return_params : bool
        Also return the drawn ``fringe_frequency``, ``motion_frequency``, ``microseism_ratio``,
        ``microseism_phase``, ``n_arches``, ``t0`` and ``phi``.
    """
    work = torch.float64
    arches = _count(n_arches, n, generator)
    if duration is None:
        slowest = motion_frequency if isinstance(motion_frequency, (int, float)) else float(min(motion_frequency))
        duration = int(arches.max()) / (2 * slowest)
    t0 = duration / 2 if t0 is None else t0
    f_f, f_m, ratio = (_uniform(b, n, generator, work) for b in (fringe_frequency, motion_frequency, microseism_ratio))
    t0, phi = (_uniform(b, n, generator, work) for b in (t0, phi))
    # the microseism's phase is not known: it decides how fast the surface drifts during the train
    slow_phase = _uniform((0.0, 2 * math.pi), n, generator, work)
    n_out = int(round(duration * sample_rate))
    half_period = 1 / (2 * f_m)
    span = arches.to(work) * half_period
    n_train = torch.ceil(span * sample_rate).long()
    start = torch.round((t0 - span / 2) * sample_rate).long()
    if (start < 0).any() or (start + n_train > n_out).any():
        raise ValueError(f"Trains (up to {float(span.max()):.2f} s) don't fit in {n_out / sample_rate} s around t0; "
                         "increase duration or lower n_arches")
    k = torch.arange(n_out).unsqueeze(0) - start.unsqueeze(-1)
    inside = (k >= 0) & (k < n_train.unsqueeze(-1))
    # t = 0 at the top of the first arch, so that the train starts and ends where the fast motion turns around
    t = k.to(work) / sample_rate - half_period.unsqueeze(-1) / 2
    fast = f_f / (1 + ratio)                        # A_1, Hz
    slow = f_f * ratio / (1 + ratio)                # A_2, Hz
    # the phase is 2 pi times the integral of the fringe frequency A_1 cos(2 pi f_m t) + A_2 cos(2 pi f_s t + slow_phase)
    phase = (fast / f_m).unsqueeze(-1) * torch.sin(2 * math.pi * f_m.unsqueeze(-1) * t)
    phase = phase + (slow / microseism_frequency).unsqueeze(-1) * torch.sin(
        2 * math.pi * microseism_frequency * t + slow_phase.unsqueeze(-1))
    h = torch.sin(phase + phi.unsqueeze(-1))
    if taper_alpha > 0:
        h = h * _tukey(k, n_train.unsqueeze(-1), (taper_alpha / arches.to(work)).unsqueeze(-1), work)
    h = torch.where(inside, h, torch.zeros_like(h)).to(dtype=dtype, device=device)
    if return_params:
        params = dict(fringe_frequency=f_f, motion_frequency=f_m, microseism_ratio=ratio, microseism_phase=slow_phase,
                      n_arches=arches, t0=t0, phi=phi)
        return h, {key: v.to(device) for key, v in params.items()}
    return h


ANALYTIC_GLITCHES = {
    "sine_gaussian": sine_gaussian,
    "ringdown": ringdown,
    "white_noise_burst": white_noise_burst,
    "gaussian_blip": gaussian_blip,
    "antiglitch_glitch": antiglitch_glitch,
    "scattered_light_arch": scattered_light_arch,
    "fast_scattering": fast_scattering,
}


def analytic_glitch(kind: str, n: int, sample_rate: float, **kwargs):
    """``n`` glitches of one of ``ANALYTIC_GLITCHES`` (keyword arguments as that generator's)."""
    if kind not in ANALYTIC_GLITCHES:
        raise ValueError(f"Unknown glitch kind {kind!r}; choose from {sorted(ANALYTIC_GLITCHES)}")
    return ANALYTIC_GLITCHES[kind](n, sample_rate, **kwargs)
