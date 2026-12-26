"""Tests for neurodsp.sim.combined."""

from pytest import approx, mark, raises

from neurodsp.sim import sim_powerlaw
from neurodsp.spectral import compute_spectrum

from neurodsp.tests.tsettings import FS, N_SECONDS, FREQ1, FREQ2, EXP1
from neurodsp.tests.tutils import check_sim_output

from neurodsp.sim.combined import *

###################################################################################################
###################################################################################################

def test_sim_combined():

    components = {'sim_oscillation' : {'freq' : FREQ1},
                   'sim_powerlaw' : {'exponent' : -2}}

    out = sim_combined(N_SECONDS, FS, components)
    check_sim_output(out)

    # Test case with multiple uses of same function
    components = {'sim_oscillation' : [{'freq' : FREQ1}, {'freq' : FREQ2}],
                  'sim_powerlaw' : {'exponent' : -2}}
    variances = [0.5, 0.5, 1]
    out = sim_combined(N_SECONDS, FS, components, variances)
    check_sim_output(out)

    # Check the variance mismatch error
    variances = [0.5, 1]
    with raises(ValueError):
        out = sim_combined(N_SECONDS, FS, components, variances)

def test_sim_peak_oscillation():

    sig_ap = sim_powerlaw(N_SECONDS, FS)
    sig = sim_peak_oscillation(sig_ap, FS, FREQ1, bw=4, height=2)

    check_sim_output(sig)

    # Ensure the peak is at or close (+/- 5hz) to FREQ1
    _, powers_ap = compute_spectrum(sig_ap, FS)
    _, powers = compute_spectrum(sig, FS)

    assert abs(np.argmax(powers-powers_ap) - FREQ1) < 5

@mark.parametrize('n_samples', [63, 64])
def test_sim_peak_oscillation_frequency_bins(n_samples, monkeypatch):

    # A one-second input has 1 Hz FFT bins, even when it has no Nyquist bin.
    fs = n_samples
    times = np.arange(n_samples) / fs
    sig_ap = np.cos(2 * np.pi * 2 * times) + np.cos(2 * np.pi * 7 * times)
    monkeypatch.setattr(np.random, 'rand', lambda: 0.)

    sig = sim_peak_oscillation(sig_ap, fs, freq=7., bw=0.025, height=1.)
    power = np.abs(np.fft.rfft(sig)) ** 2

    # Compare with the unboosted 2 Hz bin to cancel the output normalization.
    assert power[7] / power[2] == approx(10.)

def test_sim_combined_peak():

    components = {'sim_powerlaw' : {'exponent' : -2},
                  'sim_peak_oscillation' : {'freq' : FREQ1, 'bw' : 4, 'height' : 2}}

    out = sim_combined_peak(N_SECONDS, FS, components)
    check_sim_output(out)

def test_sim_modulated_signal():

    msig1 = sim_modulated_signal(N_SECONDS, FS,
                                'sim_oscillation', {'freq' : 10},
                                'sim_oscillation', {'freq' : 1})
    check_sim_output(msig1)

    msig2 = sim_modulated_signal(N_SECONDS, FS,
                                 'sim_oscillation', {'freq' : 10},
                                 'sim_powerlaw', {})
    check_sim_output(msig2)
