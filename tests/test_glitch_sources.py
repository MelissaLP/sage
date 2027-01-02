"""Tests for the glitch sources fed to GlitchInjector.

- sage.data.noise.glitch_bank: the DeepExtractor glitch bank, on a tiny fake bank written in
  the same format (no 2.3 GB download); the download itself against a stub huggingface_hub.
- sage.data.noise.analytic_glitches: the port of McGAN's analytic shapes, against McGAN's
  formulas evaluated with the same parameters.
  Also in that module: ArchEnemy's arch model, against the paper's equation on ArchEnemy's time
  grid, and Antiglitch's glitch model, against its ``fglitch_from_sample`` on its own grid
  (1/8 s at 8192 Hz).
"""

import collections
import math
import sys
import types

import numpy as np
import pytest
import scipy.signal
import torch

from sage.data.noise import glitch_bank
from sage.data.noise.analytic_glitches import (
    ANALYTIC_GLITCHES,
    analytic_glitch,
    antiglitch_glitch,
    gaussian_blip,
    ringdown,
    fast_scattering,
    scattered_light_arch,
    sine_gaussian,
    white_noise_burst,
)
from sage.data.noise.glitch_bank import DeepExtractorGlitchBank, FILES
from sage.data.noise.glitch_noise import GlitchInjector, glitch_snr

CLASSES = ["Blip", "Fast_Scattering", "Koi_Fish", "Low_Frequency_Burst", "Scattered_Light",
           "Tomte", "Whistle"]
L = 256


def _write_bank(path, per_class=6, n_unique=4, seed=0):
    """A bank like the real one: per class, ``n_unique`` glitches bootstrapped to ``per_class``."""
    rng = np.random.default_rng(seed)
    samples, labels = [], []
    for c in range(len(CLASSES)):
        unique = rng.normal(size=(n_unique, L))
        samples.append(unique[np.r_[np.arange(n_unique), rng.integers(n_unique, size=per_class - n_unique)]])
        labels += [c] * per_class
    np.save(path / FILES["samples"], np.concatenate(samples))
    np.save(path / FILES["labels"], np.eye(len(CLASSES))[labels])
    np.save(path / FILES["label_order"], np.array(CLASSES))
    return np.concatenate(samples), np.array(labels)


# -- DeepExtractor glitch bank ---------------------------------------------------------------

def test_bank_loads_and_deduplicates(tmp_path):
    samples, labels = _write_bank(tmp_path)
    bank = DeepExtractorGlitchBank(data_dir=tmp_path, download=False)
    assert bank.classes == tuple(CLASSES)
    assert len(bank) == 4 * len(CLASSES)
    assert len(np.unique(samples[bank.indices], axis=0)) == len(bank)
    np.testing.assert_array_equal(bank.labels, labels)
    full = DeepExtractorGlitchBank(data_dir=tmp_path, download=False, deduplicate=False)
    assert len(full) == len(samples)


def test_bank_get_sample_and_split(tmp_path):
    samples, _ = _write_bank(tmp_path)
    bank = DeepExtractorGlitchBank(data_dir=tmp_path, download=False)
    rows = np.array([5, 0, 17])
    np.testing.assert_allclose(bank.get(rows, dtype=torch.float64).numpy(), samples[rows])
    assert bank.get(rows, sample_rate=bank.sample_rate / 2).shape == (3, L // 2)

    g = torch.Generator().manual_seed(1)
    glitches, lab = bank.sample(50, classes=["Koi_Fish", 6], generator=g)
    assert glitches.shape == (50, L) and glitches.dtype == torch.float32
    assert set(lab.tolist()) <= {2, 6}

    train, test = bank.split(0.5, seed=0)
    assert len(np.intersect1d(train, test)) == 0
    assert len(train) + len(test) == len(bank)
    # no glitch on both sides, even though the bank repeats glitches
    rows_train = {samples[i].tobytes() for i in train}
    assert not any(samples[i].tobytes() in rows_train for i in test)
    _, lab = bank.sample(20, indices=test, classes="Blip")
    assert (lab == 0).all()


def test_bank_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        DeepExtractorGlitchBank(data_dir=tmp_path, download=False)


def test_bank_downloads_pinned_revision(tmp_path, monkeypatch):
    src = tmp_path / "hub"
    src.mkdir()
    _write_bank(src)
    calls = []

    def hf_hub_download(repo_id, filename, repo_type, revision, cache_dir, local_dir):
        calls.append((repo_id, filename, repo_type, revision))
        return str(src / filename)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    bank = DeepExtractorGlitchBank()
    assert len(bank) == 4 * len(CLASSES)
    assert {c[1] for c in calls} == set(FILES.values())
    assert all(c[0] == glitch_bank.HF_REPO_ID and c[2] == "dataset" and c[3] == glitch_bank.HF_REVISION
               for c in calls)


# -- McGAN analytic glitches -----------------------------------------------------------------

FS = 1024.0


def _t(fs=FS, duration=1.0):
    return np.arange(int(duration * fs)) / fs


def _peak1(h):
    return h / np.abs(h).max(axis=-1, keepdims=True)


@pytest.mark.parametrize("kind", sorted(ANALYTIC_GLITCHES))
def test_shapes_peak_and_reproducible(kind):
    kw = dict(timeperiod=1.5) if kind == "scattered_light_arch" else {}   # arches fit in 2 s
    a = analytic_glitch(kind, 5, 2048.0, duration=2.0, generator=torch.Generator().manual_seed(3), **kw)
    b = analytic_glitch(kind, 5, 2048.0, duration=2.0, generator=torch.Generator().manual_seed(3), **kw)
    assert a.shape == (5, 4096) and a.dtype == torch.float32
    torch.testing.assert_close(a, b)
    if kind not in ("scattered_light_arch", "fast_scattering"):           # unit amplitude, not peak 1
        torch.testing.assert_close(a.abs().amax(-1), torch.ones(5))


def test_sine_gaussian_formula():
    h, p = sine_gaussian(4, FS, generator=torch.Generator().manual_seed(0), dtype=torch.float64,
                         return_params=True)
    f0, q, t0, phi = (p[k].numpy()[:, None] for k in ("f0", "q", "t0", "phi"))
    assert ((70 <= f0) & (f0 <= 250)).all() and ((3 <= q) & (q <= 20)).all()
    assert ((0.4 <= t0) & (t0 <= 0.6)).all()
    assert len(np.unique(phi)) == 4                     # one phase per glitch
    tau = q / (np.sqrt(2) * np.pi * f0)
    t = _t()
    ref = np.exp(-1.0 * (t - t0) ** 2 / (tau ** 2)) * np.sin(2 * np.pi * f0 * (t - t0) + phi)
    np.testing.assert_allclose(h.numpy(), _peak1(ref), atol=1e-12)


def test_ringdown_formula():
    h, p = ringdown(4, FS, generator=torch.Generator().manual_seed(0), dtype=torch.float64,
                    return_params=True)
    f0, q, t0, phi = (p[k].numpy()[:, None] for k in ("f0", "q", "t0", "phi"))
    assert ((9 <= q) & (q <= 20)).all()
    tau = q / (np.sqrt(2) * np.pi * f0)
    t = _t()
    ref = ((t - t0) > 0) * np.exp(-1.0 * ((t - t0) / tau)) * np.sin(2 * np.pi * f0 * (t - t0) + phi)
    np.testing.assert_allclose(h.numpy(), _peak1(ref), atol=1e-12)


def test_gaussian_blip_formula():
    h, p = gaussian_blip(4, FS, generator=torch.Generator().manual_seed(0), dtype=torch.float64,
                         return_params=True)
    t0, tau = p["t0"].numpy()[:, None], p["tau"].numpy()[:, None]
    # McGAN leaves the blip unscaled; its sampled peak is just below 1 when t0 is off the grid
    np.testing.assert_allclose(h.numpy(), _peak1(np.exp(-(_t() - t0) ** 2 / tau ** 2)), atol=1e-12)


def test_white_noise_burst_band_and_envelope():
    h, p = white_noise_burst(64, FS, tau=1e-3, t0=0.5, generator=torch.Generator().manual_seed(0),
                             dtype=torch.float64, return_params=True)
    t = _t()
    # McGAN's envelope exp(-(t - t0)^2 / tau): nothing beyond a few widths sqrt(tau / 2)
    far = np.abs(t - 0.5) > 6 * math.sqrt(1e-3 / 2)
    assert h[:, far].abs().max() < 1e-6
    # power concentrated in McGAN's [70, 250] Hz band (envelope-broadened at the edges)
    power = (torch.fft.rfft(h, dim=-1).abs() ** 2).mean(0).numpy()
    f = np.fft.rfftfreq(h.shape[-1], 1 / FS)
    assert power[(f > 50) & (f < 300)].sum() > 0.95 * power.sum()


def test_analytic_glitch_injects_at_snr():
    fs, T = 2048.0, 8192
    glitch = sine_gaussian(2, fs, t0=0.5, f0=150.0, q=10.0, dtype=torch.float64).view(1, 2, -1)
    strain = torch.zeros(1, 2, T, dtype=torch.float64)
    asd = torch.ones(T // 2 + 1, dtype=torch.float64)
    out = GlitchInjector(fs, f_low=20.0)(strain, glitch, asd, snr=torch.tensor([[8.0, 12.0]]))
    torch.testing.assert_close(glitch_snr(out, fs), torch.tensor([[8.0, 12.0]], dtype=torch.float64))
    assert out[0, 0].abs().argmax().item() == pytest.approx(T // 2, abs=5)


def test_unknown_kind():
    with pytest.raises(ValueError):
        analytic_glitch("koi_fish", 1, FS)


# -- ArchEnemy scattered-light arches --------------------------------------------------------

def test_scattered_light_matches_archenemy_model():
    fs = 2048.0
    h, p = scattered_light_arch(3, fs, duration=8.0, t0=4.0, generator=torch.Generator().manual_seed(0),
                                dtype=torch.float64, return_params=True)
    assert h.shape == (3, 16384)
    for i in range(3):
        f_f, T, phi = (float(p[k][i]) for k in ("fringe_frequency", "timeperiod", "phi"))
        assert 20 <= f_f <= 80 and 1.8 <= T <= 5.5
        # the paper's model on ArchEnemy's grid, with its Tukey(0.2) taper
        t = np.arange(-T / 2.0, T / 2.0, 1.0 / fs)
        f_rep = 1.0 / (2.0 * T)
        ref = np.sin((f_f / f_rep) * np.sin(2 * np.pi * f_rep * t) + phi)
        ref = ref * scipy.signal.windows.tukey(len(ref), 0.2)
        start = int(round((4.0 - T / 2) * fs))
        np.testing.assert_allclose(h[i, start:start + len(ref)].numpy(), ref, atol=1e-9)
        assert h[i, :start].abs().max() == 0 and h[i, start + len(ref):].abs().max() == 0


def test_scattered_light_injects_and_checks_fit():
    fs = 2048.0
    arch = scattered_light_arch(2, fs, duration=8.0, fringe_frequency=40.0, timeperiod=3.0,
                                dtype=torch.float64).view(1, 2, -1)
    strain = torch.zeros(1, 2, 16384, dtype=torch.float64)
    asd = torch.ones(8193, dtype=torch.float64)
    out = GlitchInjector(fs, f_low=15.0)(strain, arch, asd, snr=torch.tensor([[10.0, 20.0]]))
    torch.testing.assert_close(glitch_snr(out, fs), torch.tensor([[10.0, 20.0]], dtype=torch.float64))
    with pytest.raises(ValueError):
        scattered_light_arch(1, fs, duration=4.0, timeperiod=5.0, t0=1.0)


# -- Antiglitch -----------------------------------------------------------------------------

def test_antiglitch_matches_fglitch_from_sample():
    fs, n = 8192.0, 1024
    h, p = antiglitch_glitch(4, fs, duration=n / fs, t0=(0.06, 0.065), generator=torch.Generator().manual_seed(0),
                             dtype=torch.float64, return_params=True)
    freqs = np.linspace(0, 4096, 513)                   # Antiglitch's grid
    for i in range(4):
        f0, gbw, t0, phi = (float(p[k][i]) for k in ("f0", "gbw", "t0", "phi"))
        # Antiglitch: amp * fsignal * exp(-2 pi i time f), time from the centre (its ``center``)
        with np.errstate(divide="ignore"):
            fsignal = np.exp(-0.5 * gbw * (np.log(freqs) - np.log(f0)) ** 2)
        amp = np.exp(1j * (phi - np.pi / 2))
        ref = np.roll(np.fft.irfft(amp * fsignal * np.exp(-2j * np.pi * (t0 - n / fs / 2) * freqs), n), n // 2)
        np.testing.assert_allclose(h[i].numpy(), ref / np.abs(ref).max(), atol=1e-12)


def test_antiglitch_phase_and_injection():
    fs = 4096.0
    h = antiglitch_glitch(1, fs, duration=1.0, f0=60.0, gbw=2.0, t0=0.5, phi=math.pi / 2, dtype=torch.float64)
    torch.testing.assert_close(h[0, 2048 - 400:2048], h[0, 2049:2049 + 400].flip(0))    # symmetric about t0
    assert h[0].abs().argmax().item() == 2048
    glitch = antiglitch_glitch(2, fs, duration=1.0, t0=0.5, dtype=torch.float64).view(1, 2, -1)
    strain = torch.zeros(1, 2, 16384, dtype=torch.float64)
    out = GlitchInjector(fs, f_low=20.0)(strain, glitch, torch.ones(8193, dtype=torch.float64),
                                         snr=torch.tensor([[8.0, 12.0]]))
    torch.testing.assert_close(glitch_snr(out, fs), torch.tensor([[8.0, 12.0]], dtype=torch.float64))


def test_population_antiglitch_class():
    """Swapping a class's generator for antiglitch_glitch is a config change only."""
    cfg = {"sample_rate": 4096.0, "classes": {"Blip": {
        "generator": "antiglitch_glitch", "rate": 1.0, "f0": [12.0, 260.0], "gbw": [0.29, 4.2],
        "log_uniform": ["f0", "gbw"], "phases": [0.0, math.pi], "duration": 0.5}}}
    glitch, params = GlitchPopulation(cfg).sample("Blip", 64, torch.Generator().manual_seed(1), dtype=torch.float64)
    assert glitch.shape == (64, 2048) and set(params) >= {"f0", "gbw", "t0", "phi", "snr", "phase"}
    assert (params["t0"] == 0.25).all() and 12.0 <= float(params["f0"].min()) <= float(params["f0"].max()) <= 260.0
    with pytest.raises(ValueError):
        GlitchPopulation({"sample_rate": 4096.0, "classes": {"Blip": {"generator": "antiglitch_glitch", "q": 3.0}}})


# -- glitch population (GWForge-style config) ------------------------------------------------

from pathlib import Path

import yaml

from sage.data.noise.glitch_population import GlitchPopulation, power_law_snr

CONFIG = Path(__file__).resolve().parent / "data" / "glitch_population.yaml"


def _dense_config(glitches_per_segment=(5, 30), **weights):
    """The test config in dense mode; classes named in ``weights`` get that weight, the others 1."""
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["glitches_per_segment"] = list(glitches_per_segment)
    for name, c in cfg["classes"].items():
        c["weight"] = weights.get(name, 1.0)
    return cfg


def test_power_law_snr():
    g = torch.Generator().manual_seed(0)
    s = power_law_snr(200000, (5.0, 200.0), 2.3, g)
    assert s.min() >= 5.0 and s.max() <= 200.0
    # median of p ~ s^-2.3 on [5, 200]: inverse CDF at u = 1/2
    k = 1 - 2.3
    median = (0.5 * (5.0 ** k + 200.0 ** k)) ** (1 / k)
    assert float(s.median()) == pytest.approx(median, rel=0.02)
    lu = power_law_snr(200000, (5.0, 200.0), 1.0, g)
    assert float(torch.log(lu).mean()) == pytest.approx(0.5 * (math.log(5) + math.log(200)), rel=0.01)


def test_population_config_classes():
    pop = GlitchPopulation(CONFIG)
    assert pop.detectors == ["H1", "L1"] and pop.sample_rate == 2048.0
    assert pop.rate("Blip", "H1") == 1.0 and pop.rate("SineGaussian", "L1") == 4.0 and pop.rate("Ringdown", "H1") == 0.0
    assert {c["generator"] for c in pop.classes.values()} == set(ANALYTIC_GLITCHES)    # every analytic shape
    g = torch.Generator().manual_seed(1)
    for name, c in pop.classes.items():
        glitch, params = pop.sample(name, 3, g, dtype=torch.float64)
        assert glitch.shape == (3, int(round(c["duration"] * 2048))) and torch.isfinite(glitch).all()
        low, high = c["snr_range"]
        assert ((params["snr"] >= low) & (params["snr"] <= high)).all()
    # Blip phase 0 or pi in GWForge's cosine convention: symmetric about the centre
    glitch, params = pop.sample("Blip", 4, g, dtype=torch.float64)
    assert set(params["phase"].tolist()) <= {0.0, math.pi}
    c = glitch.shape[-1] // 2
    torch.testing.assert_close(glitch[:, c - 200:c], glitch[:, c + 1:c + 201].flip(-1), atol=1e-3, rtol=0)
    assert (torch.sign(glitch[:, c]) == torch.where(params["phase"] == 0, 1.0, -1.0).double()).all()


def test_population_counts_and_injection():
    fs, T = 2048.0, 8.0
    n = int(fs * T)
    cfg = dict(detectors=["H1", "L1"], sample_rate=fs, classes=dict(
        Tomte=dict(generator="sine_gaussian", rate={"H1": 0.0, "L1": 2 * 3600 / T}, f0=[30, 65], q=[4, 12],
                   phases=[math.pi], snr_range=[10, 50], snr_index=2.2, duration=1.0)))
    pop = GlitchPopulation(cfg)
    g = torch.Generator().manual_seed(3)
    counts = [len(pop.draw(T, "L1", g)) for _ in range(400)]
    assert np.mean(counts) == pytest.approx(2.0, rel=0.1)
    assert all(len(pop.draw(T, "H1", g)) == 0 for _ in range(20))
    # a single glitch has exactly its drawn SNR; H1 untouched
    asd = torch.ones(n // 2 + 1, dtype=torch.float64)
    while True:
        out, events = pop.inject(torch.zeros(2, n, dtype=torch.float64), asd, g)
        if len(events[1]) == 1:
            break
    assert events[0] == [] and out[0].abs().max() == 0
    ev = events[1][0]
    assert float(glitch_snr(out[1], fs)) == pytest.approx(ev["snr"], rel=1e-6)
    assert ev["cls"] == "Tomte" and ev["detector"] == "L1" and 0.5 <= ev["time"] <= T - 0.5
    assert out[1].abs().argmax().item() / fs == pytest.approx(ev["time"], abs=0.05)


def test_population_rejects_bad_configs():
    base = dict(detectors=["H1"], sample_rate=2048.0)
    for bad in (dict(generator="koi_fish"),
                dict(generator="gaussian_blip", f0=[1, 2]),
                dict(generator="gaussian_blip", phases=[0.0]),
                dict(generator="sine_gaussian", rate={"V1": 1.0}),
                dict(generator="sine_gaussian", snr_range=[10, 5])):
        with pytest.raises(ValueError):
            GlitchPopulation(dict(base, classes=dict(X=bad)))


def test_population_dense_mode():
    pop = GlitchPopulation(_dense_config(ScatteredLight=0.5))
    assert pop.per_segment == (5, 30)
    g = torch.Generator().manual_seed(4)
    counts, classes = [], collections.Counter()
    for _ in range(200):
        ev = pop.draw(8.0, "H1", g)
        counts.append(len(ev))
        classes.update(e["cls"] for e in ev)
        assert all(0.0 <= e["time"] <= 8.0 and 5.0 <= e["snr"] <= 100.0 for e in ev)
    assert min(counts) >= 5 and max(counts) <= 30 and np.mean(counts) == pytest.approx(17.5, rel=0.1)
    # weights: ScatteredLight 0.5, the five others 1
    frac = classes["ScatteredLight"] / sum(classes.values())
    assert frac == pytest.approx(0.5 / 5.5, rel=0.25)
    cfg = dict(detectors=["H1"], sample_rate=2048.0, glitches_per_segment=[3, 3], classes=dict(
        A=dict(generator="gaussian_blip", weight=0.0), B=dict(generator="ringdown", weight=2.0)))
    ev = GlitchPopulation(cfg).draw(4.0, "H1", g)
    assert len(ev) == 3 and {e["cls"] for e in ev} == {"B"}
    with pytest.raises(ValueError):
        GlitchPopulation(dict(cfg, glitches_per_segment=[5, 2]))


def test_population_window():
    cfg = dict(detectors=["H1"], sample_rate=2048.0, glitches_per_segment=[20, 20],
               classes=dict(B=dict(generator="sine_gaussian", duration=0.5)))
    pop = GlitchPopulation(cfg)
    ev = pop.draw(7.0, "H1", torch.Generator().manual_seed(0), window=(1.0, 6.0))
    assert len(ev) == 20 and all(1.25 <= e["time"] <= 5.75 for e in ev)
    with pytest.raises(ValueError):
        pop.draw(7.0, "H1", window=(1.0, 8.0))


def test_population_apply_equals_add_glitch():
    """The vectorised injection is add_glitch applied glitch by glitch."""
    from sage.data.noise.glitch_noise import add_glitch
    pop = GlitchPopulation(_dense_config())
    fs = pop.sample_rate
    n = int(6 * fs)
    g = torch.Generator().manual_seed(7)
    strain = torch.randn(2, 2, n, generator=g, dtype=torch.float64)          # (batch, H1/L1, time)
    asd = torch.rand(2, 1000, generator=g, dtype=torch.float64) + 0.5
    out, events = pop.inject(strain, asd, g, f_low=10.0, f_high=900.0, window=(1.0, 5.0))
    ref = strain.reshape(-1, n).clone()
    asd_s = asd.expand(2, 2, 1000).reshape(-1, 1000)
    for s, evs in enumerate(events):
        for e in evs:
            ref[s:s + 1] = add_glitch(ref[s:s + 1], e["glitch"][None], asd_s[s], e["snr"], fs, t_inj=e["time"],
                                      f_low=10.0, f_high=900.0, representation=pop.classes[e["cls"]]["representation"])
    assert sum(map(len, events)) > 30
    torch.testing.assert_close(out.reshape(-1, n), ref, rtol=0, atol=1e-9 * float(ref.abs().max()))



def test_population_log_uniform_weights_and_probability():
    pop = GlitchPopulation(CONFIG)
    g = torch.Generator().manual_seed(9)
    _, params = pop.sample("Blip", 20000, g, dtype=torch.float64)
    logf = torch.log(params["f0"])
    assert float(params["f0"].min()) >= 12.0 and float(params["f0"].max()) <= 260.0
    assert float(logf.mean()) == pytest.approx(0.5 * (math.log(12) + math.log(260)), rel=0.01)
    assert float(torch.log(params["gbw"]).mean()) == pytest.approx(0.5 * (math.log(0.29) + math.log(4.2)), abs=0.02)
    # dense mode without weights: class mix from the per-detector rates; rate-0 classes never drawn
    cfg = dict(yaml.safe_load(CONFIG.read_text()), glitches_per_segment=[50, 50])
    dense = GlitchPopulation(cfg)
    torch.testing.assert_close(dense.weights("L1"), torch.tensor([2.0, 1.0, 4.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    cls = collections.Counter(e["cls"] for _ in range(40) for e in dense.draw(4.0, "L1", g))
    assert cls["Ringdown"] == cls["WhiteNoiseBurst"] == cls["GaussianBlip"] == 0
    assert cls["SineGaussian"] / sum(cls.values()) == pytest.approx(4.0 / 7.0, rel=0.1)
    half = GlitchPopulation(dict(cfg, segment_probability=0.5))
    empty = sum(len(half.draw(4.0, "L1", g)) == 0 for _ in range(400))
    assert empty == pytest.approx(200, abs=40)
    with pytest.raises(ValueError):
        GlitchPopulation(dict(cfg, segment_probability=1.5))


# -- gengli blips --------------------------------------------------------------------------

def test_gengli_glitch_matches_get_glitch_and_is_reproducible():
    gengli = pytest.importorskip("gengli")
    from sage.data.noise import gengli_glitch
    fs = 4096.0
    state = torch.get_rng_state()
    h, p = gengli_glitch(3, fs, duration=1.0, t0=(0.4, 0.6), generator=torch.Generator().manual_seed(5),
                         dtype=torch.float64, return_params=True)
    torch.testing.assert_close(torch.get_rng_state(), state)          # caller's global RNG untouched
    again = gengli_glitch(3, fs, duration=1.0, t0=(0.4, 0.6), generator=torch.Generator().manual_seed(5),
                          dtype=torch.float64)
    torch.testing.assert_close(h, again)
    assert h.shape == (3, 4096)
    torch.testing.assert_close(h.abs().amax(-1), torch.ones(3, dtype=torch.float64))
    # gengli's blips, peak-normalised and centred at t0
    g = torch.Generator().manual_seed(5)
    _uniform_t0 = 0.4 + 0.2 * torch.rand(3, generator=g, dtype=torch.float64)
    seed = int(torch.randint(2 ** 31 - 1, (1,), generator=g))
    ref = gengli.glitch_generator("L1").get_glitch(3, srate=fs, seed=seed)
    ref = ref / np.abs(ref).max(axis=-1, keepdims=True)
    L = ref.shape[-1]
    for i in range(3):
        start = int(round(float(p["t0"][i]) * fs)) - L // 2
        np.testing.assert_allclose(h[i, start:start + L].numpy(), ref[i], atol=1e-12)
    torch.testing.assert_close(p["t0"], _uniform_t0)


def test_population_gengli_class():
    pytest.importorskip("gengli")
    pop = GlitchPopulation({"sample_rate": 4096.0, "classes": {
        "GengliBlip": {"generator": "gengli_glitch", "detector": "H1", "rate": 1.0, "duration": 0.5}}})
    glitch, params = pop.sample("GengliBlip", 2, torch.Generator().manual_seed(0))
    assert glitch.shape == (2, 2048)
    torch.testing.assert_close(params["t0"], torch.full((2,), 0.25, dtype=torch.float64))


def test_gaussian_blip_tau_cap():
    """With f_low, tau stays below 1 / (pi f_low) (a blip stays a blip); the population passes its f_low."""
    from sage.data.noise import gaussian_blip
    cap = 1 / (math.pi * 10.0)
    _, params = gaussian_blip(500, 1024.0, tau=(0.01, 0.05), f_low=10.0, return_params=True,
                              generator=torch.Generator().manual_seed(0))
    assert float(params["tau"].max()) <= cap and float(params["tau"].min()) >= 0.01
    _, params = gaussian_blip(500, 1024.0, tau=(0.01, 0.05), return_params=True,
                              generator=torch.Generator().manual_seed(0))
    assert float(params["tau"].max()) > cap                           # unchanged without f_low
    with pytest.raises(ValueError):
        gaussian_blip(2, 1024.0, tau=(0.04, 0.05), f_low=10.0)       # the whole range above the cap
    config = dict(sample_rate=1024.0, classes=dict(GaussianBlip=dict(generator="gaussian_blip", tau=[0.01, 0.05])))
    _, params = GlitchPopulation(config, f_low=10.0).sample("GaussianBlip", 500, torch.Generator().manual_seed(0))
    assert float(params["tau"].max()) <= cap


def test_load_asd_txt_zero_below_first_frequency(tmp_path):
    from sage.data.noise import load_asd_txt, sample_synthetic_noise
    path = tmp_path / "asd.txt"
    np.savetxt(path, np.column_stack([np.arange(10.0, 500.0, 0.5), np.full(980, 1e-23)]))
    _, asd = sample_synthetic_noise(4.0, [load_asd_txt(path)], detectors=1, batch=1, sample_rate=1024.0, seed=0,
                                    is_asd=True, dtype=torch.float64)
    asd = torch.as_tensor(asd).reshape(-1)
    frequencies = torch.linspace(0, 512.0, asd.numel(), dtype=torch.float64)  # its own grid, 0 to Nyquist
    assert (asd[frequencies < 9.99] == 0).all() and torch.allclose(asd[(frequencies >= 10) & (frequencies < 499)],
                                                                    torch.tensor(1e-23, dtype=torch.float64))


def test_population_omicron_ratio():
    """With omicron_ratio, the drawn SNR is Omicron's and the optimal SNR is it divided by r."""
    base = {"generator": "white_noise_burst", "tau": [1e-4, 1e-2], "log_uniform": ["tau"], "snr_range": [5.0, 100.0],
            "duration": 1.0}
    table = {"parameter": "tau", "points": [[1e-4, 0.8], [1e-2, 0.4]]}
    pop = GlitchPopulation({"sample_rate": 2048.0, "classes": {
        "Plain": dict(base), "Constant": dict(base, omicron_ratio=0.5), "Table": dict(base, omicron_ratio=table)}})
    _, plain = pop.sample("Plain", 50, torch.Generator().manual_seed(2), dtype=torch.float64)
    assert "snr_omicron" not in plain
    _, constant = pop.sample("Constant", 50, torch.Generator().manual_seed(2), dtype=torch.float64)
    torch.testing.assert_close(constant["snr_omicron"], plain["snr"])        # the same draws as without the key
    torch.testing.assert_close(constant["snr"], 2 * plain["snr"])
    _, tabled = pop.sample("Table", 200, torch.Generator().manual_seed(3), dtype=torch.float64)
    ratio = tabled["snr_omicron"] / tabled["snr"]
    expected = 0.8 - 0.4 * torch.log(tabled["tau"] / 1e-4) / math.log(100)  # linear in log(tau)
    torch.testing.assert_close(ratio, expected)
    # held at the ends
    ends = pop.omicron_ratio("Table", {"tau": torch.tensor([1e-6, 1.0], dtype=torch.float64)})
    torch.testing.assert_close(ends, torch.tensor([0.8, 0.4], dtype=torch.float64))
    for bad in (1.2, 0.0, {"parameter": "tau", "points": [[1e-2, 0.5], [1e-4, 0.6]]},
                {"parameter": "tau", "points": [[1e-4, 0.5]]}, {"points": [[1e-4, 0.5], [1e-2, 0.6]]}):
        with pytest.raises(ValueError):
            GlitchPopulation({"sample_rate": 2048.0, "classes": {"Bad": dict(base, omicron_ratio=bad)}})


def test_scattered_light_default_is_one_arch():
    """n_harmonics = n_train = 1 is the single arch, with the same random stream."""
    kw = dict(duration=4.0, fringe_frequency=(20.0, 40.0), timeperiod=(2.0, 3.0))
    one = scattered_light_arch(5, 2048, generator=torch.Generator().manual_seed(2), **kw)
    explicit = scattered_light_arch(5, 2048, n_harmonics=1, n_train=1, generator=torch.Generator().manual_seed(2), **kw)
    assert torch.equal(one, explicit)


def test_scattered_light_harmonics_stack_at_multiples_of_the_fringe_frequency():
    """Two harmonics: the spectrum's power reaches 2 f_f, one arch's stops near f_f."""
    fs, f_f = 2048, 30.0
    kw = dict(duration=4.0, fringe_frequency=f_f, timeperiod=3.0, taper_alpha=0.0)
    one = scattered_light_arch(1, fs, generator=torch.Generator().manual_seed(0), dtype=torch.float64, **kw)[0]
    two, params = scattered_light_arch(1, fs, n_harmonics=2, harmonic_ratio=1.0, dtype=torch.float64,
                                       generator=torch.Generator().manual_seed(0), return_params=True, **kw)
    freqs = np.fft.rfftfreq(len(one), 1 / fs)
    band = (freqs > 1.2 * f_f) & (freqs < 1.9 * f_f)

    def share(h):
        power = np.abs(np.fft.rfft(h[0] if h.dim() > 1 else h)) ** 2
        return power[band].sum() / power.sum()

    assert share(one) < 0.01 < share(two)
    assert int(params["n_harmonics"][0]) == 2


def test_scattered_light_train_repeats_every_period():
    """A train of 3 arches of T = 2 s centred at 4 s covers 1-7 s and is silent outside."""
    fs = 1024
    h, params = scattered_light_arch(1, fs, duration=8.0, t0=4.0, fringe_frequency=25.0, timeperiod=2.0, n_train=3,
                                     return_params=True)
    t = np.arange(h.shape[-1]) / fs
    loud = np.abs(h[0].numpy()) > 1e-6
    assert t[loud].min() >= 1.0 - 1 / fs and t[loud].max() <= 7.0
    assert not loud[(t < 0.99) | (t > 7.01)].any()
    assert int(params["n_train"][0]) == 3
    with pytest.raises(ValueError):
        scattered_light_arch(1, fs, duration=5.0, timeperiod=2.0, n_train=3)


def test_scattered_light_counts_drawn_from_probabilities():
    """n_harmonics = [P(1), P(2), P(3)]: every count drawn, in roughly those shares."""
    _, params = scattered_light_arch(2000, 256, duration=4.0, fringe_frequency=20.0, timeperiod=2.0,
                                     n_harmonics=[0.6, 0.3, 0.1], generator=torch.Generator().manual_seed(0),
                                     return_params=True)
    shares = np.bincount(params["n_harmonics"].numpy(), minlength=4)[1:] / 2000
    assert np.allclose(shares, [0.6, 0.3, 0.1], atol=0.04)


def test_scattered_light_partial_train_runs_past_the_window():
    """partial_train: a train of 3 arches of T = 3 s in a 4 s array, one arch centred, the others cut at the ends."""
    fs = 512
    h, params = scattered_light_arch(200, fs, duration=4.0, fringe_frequency=30.0, timeperiod=3.0, n_train=3,
                                     partial_train=True, generator=torch.Generator().manual_seed(0),
                                     return_params=True)
    offsets = ((params["train_centre"] - params["t0"]) / params["timeperiod"]).numpy()
    assert set(np.round(offsets).astype(int)) == {-1, 0, 1}            # the centred arch is any of the three
    edges = h[:, : fs // 4].abs().amax(dim=1) > 0.1                       # signal in the first 0.25 s
    assert edges.any() and (~edges).any()                                 # cut trains and lone ends both occur
    with pytest.raises(ValueError):
        scattered_light_arch(1, fs, duration=4.0, timeperiod=3.0, n_train=3)


def test_scattered_light_partial_train_keeps_the_single_arch():
    """partial_train with n_train = 1 is the single arch."""
    kw = dict(duration=4.0, fringe_frequency=(20.0, 40.0), timeperiod=(2.0, 3.0))
    one = scattered_light_arch(5, 1024, generator=torch.Generator().manual_seed(4), **kw)
    partial = scattered_light_arch(5, 1024, partial_train=True, generator=torch.Generator().manual_seed(4), **kw)
    assert torch.allclose(one, partial)


def test_fast_scattering_without_microseism_is_a_train_of_arches():
    """r = 0 is scattered_light_arch's train with T = 1 / (2 f_m)."""
    kw = dict(duration=3.0, fringe_frequency=40.0, dtype=torch.float64, return_params=True)
    train, params = scattered_light_arch(1, 2048, timeperiod=0.25, n_train=8,
                                         generator=torch.Generator().manual_seed(0), **kw)
    fast = fast_scattering(1, 2048, motion_frequency=2.0, microseism_ratio=0.0, n_arches=8,
                           phi=float(params["phi"][0]), **kw)[0]
    torch.testing.assert_close(fast, train)


def test_fast_scattering_microseism_halves_the_arch_rate():
    """The fringe frequency repeats at 2 f_m with r = 0, and at f_m with r = 2 and the microseism at its fastest."""
    fs, f_m = 4096, 2.0
    seconds = np.arange(int(2.0 * fs)) / fs

    def main_rate(ratio):
        fringe = np.abs(np.cos(2 * np.pi * f_m * seconds) + ratio)
        power = np.abs(np.fft.rfft(fringe - fringe.mean()))
        return np.fft.rfftfreq(len(seconds), 1 / fs)[power.argmax()]

    assert main_rate(0.0) == 2 * f_m and main_rate(2.0) == f_m


def test_fast_scattering_stays_below_its_fringe_frequency_and_checks_fit():
    """The power is below f_f = A_1 + A_2 for every ratio, and a train longer than the array is refused."""
    fs, f_f = 2048, 40.0
    h, params = fast_scattering(50, fs, duration=3.0, fringe_frequency=f_f, n_arches=8, dtype=torch.float64,
                                generator=torch.Generator().manual_seed(1), return_params=True)
    power = torch.fft.rfft(h).abs() ** 2
    above = torch.fft.rfftfreq(h.shape[-1], 1 / fs) > 1.3 * f_f
    assert (power[:, above].sum(-1) / power.sum(-1)).max() < 0.02
    assert params["microseism_ratio"].min() >= 0 and params["microseism_ratio"].max() <= 2
    with pytest.raises(ValueError, match="fit"):
        fast_scattering(1, fs, duration=1.0, n_arches=8)
