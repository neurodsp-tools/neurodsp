import numpy as np

from neurodsp.rhythm.lc import lagged_coherence_1freq


def test_nyquist_coherence():
    sig = np.random.default_rng(0).normal(size=(10, 8))
    coefs = np.fft.rfft(sig * np.hanning(8))[:, -1]
    expected = abs(np.vdot(coefs[:-1], coefs[1:])) / (
        np.linalg.norm(coefs[:-1]) * np.linalg.norm(coefs[1:]))
    actual = lagged_coherence_1freq(sig.ravel(), 100, 50, 4)
    np.testing.assert_allclose(actual, expected)
