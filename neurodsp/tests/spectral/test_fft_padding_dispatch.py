import numpy as np

from neurodsp.spectral.power import compute_spectrum, compute_spectrum_fft


def test_fft_padding_dispatch():
    sig = np.arange(10, dtype=float)
    freqs, power = compute_spectrum(sig, 32, method='fft', nfft=32)
    expected_freqs, expected_power = compute_spectrum_fft(sig, 32, nfft=32)
    np.testing.assert_allclose(freqs, np.arange(17))
    np.testing.assert_allclose(freqs, expected_freqs)
    np.testing.assert_allclose(power, expected_power)
