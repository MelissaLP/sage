"""Tests for sage.dsp.qtransform: the torch port of gwpy's TimeSeries.q_transform.

Compares QTransform with gwpy's ``q_transform(whiten=False)`` on noise with sine-Gaussian
glitches, for several settings, and checks the chain FIRWhitening -> QTransform against gwpy's
whiten -> q_transform. gwpy rounds normalised energies to float32, so with ``norm`` the
float64 module differs from gwpy by ~1e-7; without normalisation the two agree to ~1e-15.
"""

import warnings

import numpy as np
import pytest
import torch

from sage.dsp.qtransform import QTransform, _median

gwpy_ts = pytest.importorskip("gwpy.timeseries")

FS = 2048.0
T = 4096


def _data(seed=0):
    """(2, 2, T) white noise; a loud short glitch in [0, 0] and a longer one in [1, 1]."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    x = rng.normal(size=(2, 2, T))
    x[0, 0] += 6 * np.sin(2 * np.pi * 150 * (t - 1.2)) * np.exp(-((t - 1.2) / 0.01) ** 2)
    x[1, 1] += 4 * np.sin(2 * np.pi * 400 * (t - 0.7)) * np.exp(-((t - 0.7) / 0.05) ** 2)
    return x


def _gwpy(x, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gwpy_ts.TimeSeries(x, sample_rate=FS).q_transform(whiten=False, **kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(qrange=(4, 64), frange=(10, 1000)),
    dict(frange=(20, 500), tres=0.002, fres=1.0),
    dict(logf=True, fres=300, outseg=(0.5, 1.5)),
    dict(norm="mean"),
    dict(norm=False),
    dict(mismatch=0.1, qrange=(8, 32)),
], ids=["default", "frange", "tres-fres", "logf-outseg", "mean", "nonorm", "mismatch"])
def test_matches_gwpy_q_transform(kwargs):
    x = _data()
    qt = QTransform(FS, T, dtype=torch.float64, **kwargs)
    out, q = qt(torch.tensor(x), return_q=True)
    rtol = 1e-12 if kwargs.get("norm", True) is False else 1e-6   # gwpy's float32 rounding
    for i in range(2):
        for d in range(2):
            ref = _gwpy(x[i, d], **kwargs)
            assert out.shape[-2:] == ref.shape
            assert float(q[i, d]) == pytest.approx(ref.q)
            np.testing.assert_allclose(out[i, d].numpy(), ref.value, atol=rtol * np.abs(ref.value).max())
    np.testing.assert_allclose(qt.times.numpy(), ref.times.value)
    np.testing.assert_allclose(qt.frequencies.numpy(), ref.frequencies.value)


def test_search_window_and_per_series_gps():
    """gps selects the loudest plane inside gps +/- search / 2, per series if gps is a tensor."""
    x = _data()
    qt = QTransform(FS, T, search=0.3, dtype=torch.float64)
    gps = torch.tensor([[1.2, 0.7], [1.2, 0.7]], dtype=torch.float64)
    out, q = qt(torch.tensor(x), gps=gps, return_q=True)
    for i in range(2):
        for d in range(2):
            ref = _gwpy(x[i, d], gps=float(gps[i, d]), search=0.3)
            assert float(q[i, d]) == pytest.approx(ref.q)
            np.testing.assert_allclose(out[i, d].numpy(), ref.value, atol=1e-6 * np.abs(ref.value).max())


@pytest.mark.parametrize("norm", ["median", False])
def test_best_q_matches_forward(norm):
    """best_q picks forward's plane, per series, with and without a search window."""
    x = torch.tensor(_data())
    qt = QTransform(FS, T, search=0.3, norm=norm, dtype=torch.float64)
    gps = torch.tensor([[1.2, 0.7], [1.2, 0.7]], dtype=torch.float64)
    for g in (None, gps):
        _, q = qt(x, gps=g, return_q=True)
        assert torch.equal(qt.best_q(x, gps=g), q)
    assert qt.best_q(x[0, 0]).shape == ()


@pytest.mark.parametrize("norm", ["median", False])
def test_best_q_at_matches_best_q_per_time(norm):
    """best_q_at, the energies computed once, picks best_q's plane around each time, edges included."""
    x = torch.tensor(_data())
    qt = QTransform(FS, T, search=0.3, norm=norm, dtype=torch.float64)
    times = [0.1, 0.7, 1.2, T / FS - 0.05]
    q = qt.best_q_at(x, times)
    assert q.shape == x.shape[:-1] + (len(times),)
    for k, t in enumerate(times):
        assert torch.equal(q[..., k], qt.best_q(x, gps=t))


def test_float32_and_leading_dims():
    x = torch.tensor(_data())
    out64 = QTransform(FS, T, dtype=torch.float64)(x)
    qt32 = QTransform(FS, T)
    out32 = qt32(x.float())
    assert out32.dtype == torch.float32
    np.testing.assert_allclose(out32.numpy(), out64.numpy(), atol=1e-4 * out64.abs().max().item())
    # any leading shape; a single series gives (n_times, n_freqs)
    assert qt32(x[0, 0].float()).shape == out32.shape[-2:]
    assert qt32(x.reshape(4, T).float()).shape == (4, *out32.shape[-2:])
    # .double() switches the module's precision
    assert qt32.double()(x).dtype == torch.float64


def test_after_fir_whitening_matches_gwpy_whiten():
    """FIRWhitening -> QTransform == gwpy's whiten (edges cropped) -> q_transform, for the installed gwpy."""
    import gwpy
    from gwpy.frequencyseries import FrequencySeries
    from sage.dsp.whiten import FIRWhitening

    fs, n = 2048.0, 8 * 2048
    f = np.linspace(0, fs / 2, n // 2 + 1)
    asd = 1e-23 * np.sqrt((20.0 / np.maximum(f, 5.0)) ** 8 + 1.0 + (np.maximum(f, 5.0) / 300.0) ** 2)
    rng = np.random.default_rng(3)
    colour = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * asd, n=n) * np.sqrt(fs / 2)
    taper = "planck" if int(gwpy.__version__.split(".")[0]) < 4 else "hann"
    wh = FIRWhitening(fs, fduration=2.0, dtype=torch.float64, taper=taper)
    white = wh(torch.tensor(colour).reshape(1, 1, n), asd=torch.tensor(asd).reshape(1, -1))[0, 0]

    ref_white = gwpy_ts.TimeSeries(colour, sample_rate=fs).whiten(
        asd=FrequencySeries(asd, df=f[1]), fduration=2.0).value[wh.pad:n - wh.pad]
    qt = QTransform(fs, white.numel(), frange=(10, 900), dtype=torch.float64)
    ref = _gwpy(ref_white, frange=(10, 900))
    np.testing.assert_allclose(qt(white).numpy(), ref.value, atol=1e-6 * np.abs(ref.value).max())


@pytest.mark.parametrize("taper", ["hann", "planck"])
def test_fir_whitening_transfer_taper(taper):
    """The transfer taper is gwpy 4's ``_truncate_transfer`` ("hann") or gwpy 3's ``truncate_transfer``
    with its Planck window ("planck"), written out here so both are checked whatever gwpy is installed."""
    import scipy.signal
    from scipy.special import expit
    from sage.dsp.whiten import FIRWhitening

    transfer = np.random.default_rng(0).normal(size=200) + 1j * np.random.default_rng(1).normal(size=200)
    for ncorner in (0, 7):
        ref = transfer.copy()
        ref[:ncorner] = 0
        if taper == "hann":
            w = scipy.signal.windows.tukey(10, alpha=1.0)
            ref[ncorner:ncorner + 5] *= w[:5]
            ref[-5:] *= w[-5:]
        else:
            w = np.ones(200 - ncorner)
            w[0] = w[-1] = 0
            k = np.arange(1, 5)
            w[1:5] *= expit(-5 * (1.0 / k + 1.0 / (k - 5)))
            w[-5:-1] *= expit(5 * (1.0 / (k - 5) + 1.0 / k))
            ref[ncorner:] *= w
        out = FIRWhitening(2048.0, taper=taper, dtype=torch.float64)._truncate_transfer(
            torch.tensor(transfer), ncorner)
        np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        FIRWhitening(2048.0, taper="tukey")


def test_fir_whitening_window_is_float64_exact():
    """The FIR window is scipy's periodic Hann to float64 precision (a float32-built window gives
    ~1e-4 errors on real strain)."""
    import scipy.signal
    from sage.dsp.whiten import FIRWhitening

    win = FIRWhitening(4096.0, fduration=2.0, dtype=torch.float64)._ntaps_window.numpy()
    np.testing.assert_allclose(win, scipy.signal.get_window("hann", 8192), rtol=0, atol=1e-15)


def test_default_fres_as_gwpy():
    """Without fres: 0.5 Hz steps, or 500 log-spaced frequencies with logf, as gwpy's q_transform."""
    x = torch.randn(T, dtype=torch.float64)
    for logf in (False, True):
        qt = QTransform(FS, T, frange=(20, 500), logf=logf, dtype=torch.float64)
        ref = _gwpy(x.numpy(), frange=(20, 500), logf=logf)
        np.testing.assert_allclose(qt.frequencies.numpy(), ref.frequencies.value)
    with pytest.raises(ValueError):
        QTransform(FS, T, logf=True, fres=0.5)


def test_fir_whitening_shapes_numpy_and_output_dtype():
    """(T,), (D, T) and numpy inputs give the (B, D, T) result in the input's shape; output_dtype
    returns float32 from a float64 filter."""
    from sage.dsp.whiten import FIRWhitening

    fs, n = 2048.0, 8 * 2048
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, n))
    f = np.linspace(0, fs / 2, 4097)
    asd = np.sqrt(1.0 + (30.0 / np.maximum(f, 1.0)) ** 4)                # (F,) on a coarser grid
    wh = FIRWhitening(fs, dtype=torch.float64)
    ref = wh(torch.tensor(x).reshape(1, 2, n), torch.tensor(asd).reshape(1, -1))      # (1, 2, n - 2 pad)
    out1 = wh(x[0], asd)                                                  # numpy (T,), (F,)
    assert out1.shape == (n - 2 * wh.pad,) and out1.dtype == torch.float64
    torch.testing.assert_close(out1, ref[0, 0])
    torch.testing.assert_close(wh(torch.tensor(x), torch.tensor(asd)), ref[0])        # (D, T)
    out32 = FIRWhitening(fs, dtype=torch.float64, output_dtype=torch.float32)(x[0], asd)
    assert out32.dtype == torch.float32
    torch.testing.assert_close(out32, ref[0, 0].float())
    with pytest.raises(ValueError):
        wh(torch.zeros(1, 1, 1, n, dtype=torch.float64), asd)


def test_median_is_numpys():
    x = torch.randn(3, 5, 8, dtype=torch.float64)
    np.testing.assert_allclose(_median(x).squeeze(-1).numpy(), np.median(x.numpy(), axis=-1))
    y = torch.randn(3, 7, dtype=torch.float64)
    np.testing.assert_allclose(_median(y).squeeze(-1).numpy(), np.median(y.numpy(), axis=-1))


def test_errors():
    qt = QTransform(FS, T)
    with pytest.raises(ValueError):
        qt(torch.zeros(2, T - 1))
    bad = torch.zeros(T)
    bad[10] = float("nan")
    with pytest.raises(ValueError):
        qt(bad)
    with pytest.raises(NotImplementedError):
        QTransform(FS, T, fres=None)
    with pytest.raises(ValueError):
        QTransform(FS, T, norm="max")


def test_gradients_off_by_default():
    x = torch.tensor(_data()[0, 0], requires_grad=True)
    out = QTransform(FS, T, dtype=torch.float64)(x)
    assert not out.requires_grad


@pytest.mark.parametrize("gps", [None, 1.0])
def test_gradients_match_finite_differences(gps):
    """differentiable=True: autograd gradient == numerical gradient (small setup, float64)."""
    fs, n = 256.0, 512
    rng = np.random.default_rng(5)
    t = np.arange(n) / fs
    x0 = rng.normal(size=(2, n))
    x0[0] += 5 * np.sin(2 * np.pi * 40 * (t - 1.0)) * np.exp(-((t - 1.0) / 0.03) ** 2)
    qt = QTransform(fs, n, qrange=(4, 16), frange=(8, 100), tres=0.05, fres=2.0,
                    dtype=torch.float64, differentiable=True)
    x = torch.tensor(x0, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: qt(v, gps=gps), (x,), fast_mode=True)
    # same values as without gradients, and a usable gradient for e.g. adversarial updates
    out = qt(x, gps=gps)
    qt.differentiable = False
    np.testing.assert_array_equal(out.detach().numpy(), qt(x, gps=gps).numpy())
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


# -- invertible tiles ----------------------------------------------------------------------------

@pytest.mark.parametrize("q", [5.7, 45.3])
def test_tiles_inverse_round_trip(q):
    """inverse(tiles(x)) == x on the plane's band (coverage > rcond * max), 0 elsewhere."""
    qt = QTransform(FS, T, qrange=(4, 64), frange=(20, 500), norm=False, dtype=torch.float64)
    x = torch.tensor(_data()[:, 0])
    rec = qt.inverse(qt.tiles(x, q), q)
    c = qt.coverage(q)
    cov = c > 1e-3 * c.max()
    X, R = torch.fft.rfft(x), torch.fft.rfft(rec)
    f = torch.fft.rfftfreq(T, 1 / FS)
    assert cov[(f > 25) & (f < 450)].all()
    np.testing.assert_allclose(R[:, cov].numpy(), X[:, cov].numpy(), atol=1e-8 * float(X.abs().max()))
    assert R[:, ~cov].abs().max() < 1e-10 * X.abs().max()


def test_tiles_are_gwpy_tile_energies():
    """|tiles|^2 equals the raw tile energies of forward's rows at each row's own tile times."""
    qt = QTransform(FS, T, qrange=(4, 64), norm=False, dtype=torch.float64)
    x = torch.tensor(_data()[:, 1])
    X = qt._fft(x)
    for p, q in enumerate(qt.qs):
        Z = qt.tiles(x, q)
        ncols = Z.shape[-1]
        for name, ntiles in qt._planes[p][0]:
            energy = qt._group_energy(X, name)                            # (2, R, ntiles)
            rows = getattr(qt, name + "_rows")
            np.testing.assert_allclose((Z[:, rows, ::ncols // ntiles].abs() ** 2).numpy(), energy.numpy(),
                                       rtol=1e-9, atol=1e-12 * float(energy.max()))
    assert Z.shape[-2] == len(qt.tile_frequencies(q)) and Z.shape[-1] == len(qt.tile_times(q))


def test_tiles_inverse_differentiable():
    qt = QTransform(FS, T, qrange=(8, 8), frange=(20, 500), norm=False, dtype=torch.float64, differentiable=True)
    x = torch.tensor(_data()[0, 0], requires_grad=True)
    rec = qt.inverse(qt.tiles(x, 8.0), 8.0)
    rec.pow(2).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
    with pytest.raises(ValueError):
        qt.inverse(torch.zeros(3, 4, dtype=torch.complex128), 8.0)


def test_inverse_of_masked_tiles_is_bounded():
    """Masking tiles must not blow up the far window tails (rcond): output energy <= input energy."""
    qt = QTransform(FS, T, qrange=(4, 64), frange=(20, 500), norm=False, dtype=torch.float64)
    x = torch.tensor(_data()[0, 0])
    for q in qt.qs:
        Z = qt.tiles(x, q)
        mask = torch.rand(Z.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64) > 0.5
        rec = qt.inverse(Z * mask, q)
        assert rec.norm() <= x.norm()


def test_several_windows_are_each_the_single_window_transform():
    x = torch.tensor(_data())
    c = 1.2                                                    # the loud glitch of [0, 0]
    windows = [(c - d / 2, c + d / 2) for d in (0.25, 0.5, 1.0)]
    qt = QTransform(FS, T, outseg=windows, tbin=200, logf=True, fbin=64, frange=(20, 800), dtype=torch.float64)
    out, q = qt(x, return_q=True)
    assert out.shape == (2, 2, 3, 200, 64) and qt.times.shape == (3, 200)
    for w, seg in enumerate(windows):
        one = QTransform(FS, T, outseg=seg, tbin=200, logf=True, fbin=64, frange=(20, 800), dtype=torch.float64)
        ref, q1 = one(x, return_q=True)
        torch.testing.assert_close(out[..., w, :, :], ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(qt.times[w], one.times)
        torch.testing.assert_close(q, q1)


def test_tbin_fbin_and_gwpy_equivalent():
    x = _data()
    qt = QTransform(FS, T, outseg=(0.5, 1.5), tbin=500, fbin=200, frange=(20, 500), dtype=torch.float64)
    out = qt(torch.tensor(x))
    assert out.shape == (2, 2, 500, 200)
    np.testing.assert_allclose(qt.times.numpy(), 0.5 + np.arange(500) * 0.002)
    np.testing.assert_allclose(qt.frequencies.numpy()[[0, -1]], [20, 500])          # both ends included
    log = QTransform(FS, T, outseg=(0.5, 1.5), tbin=500, logf=True, fbin=300, dtype=torch.float64)
    ref = _gwpy(x[0, 0], outseg=(0.5, 1.5), tres=0.002, logf=True, fres=300)        # tbin = window / tres
    np.testing.assert_allclose(log(torch.tensor(x))[0, 0].numpy(), ref.value, atol=1e-6 * np.abs(ref.value).max())
    with pytest.raises(ValueError, match="tres or tbin"):
        QTransform(FS, T, tres=0.01, tbin=100)
    with pytest.raises(ValueError, match="fres or fbin"):
        QTransform(FS, T, fres=1.0, fbin=100)
    with pytest.raises(ValueError, match="need tbin"):
        QTransform(FS, T, outseg=[(0, 1), (0.5, 1.5)])
