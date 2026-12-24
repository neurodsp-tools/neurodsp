"""Checker functions for neurodsp.spectral."""

from scipy.fft import next_fast_len

###################################################################################################
###################################################################################################

def check_windowing_settings(fs, window, nperseg, noverlap, fast_len=False):
    """Check settings used for defining windows.

    Parameters
    ----------
    fs : float
        Sampling rate, in Hz.
    window : str or tuple or array_like
        Desired window to use. See scipy.signal.get_window for a list of available windows.
        If array_like, the array will be used as the window and its length must be nperseg.
    nperseg : int or None
        Length of each segment, in number of samples.
    noverlap : int or None
        Number of points to overlap between segments.
    fast_len : bool, optional, default: False
        If True, updates nperseg to the next fastest length to reduce computation time.
        See scipy.fft.next_fast_len for details.

    Returns
    -------
    nperseg : int
        Length of each segment, in number of samples.
    noverlap : int
        Number of points to overlap between segments.
    """

    # Set the nperseg, if not provided
    if nperseg is None:

        # If the window is a string or tuple, defaults to 1 second of data
        if isinstance(window, (str, tuple)):
            nperseg = int(fs)
        # If the window is an array, defaults to window length
        else:
            nperseg = len(window)
            assert not fast_len, "Cannot use fast_len if setting length to a defined window."

    nperseg = int(nperseg)
    if fast_len:
        nperseg = next_fast_len(nperseg)

    if noverlap is not None:
        noverlap = int(noverlap)

    return nperseg, noverlap


def check_mt_settings(n_samples, fs, bandwidth, n_tapers):
    """Check settings used for computing spectra using the multitaper method.

    Parameters
    ----------
    n_samples : int
        Number of samples in the signal.
    fs : float
        Sampling rate, in Hz.
    bandwidth : float or None
        Bandwidth of the multitaper window, in Hz.
        If None, will use 8 * fs / n_samples.
    n_tapers : int or None
        Number of tapers to use.
        If None, will use bandwidth * n_samples / fs.

    Returns
    -------
    nw : float
        Standardized half bandwidth (used to compute DPSS).
    n_tapers : int
        Number of tapers.
    """

    # set bandwidth
    if bandwidth is None:
        bandwidth = 8 * fs / n_samples # MNE default

    # check bandwidth - break if alpha < 1
    alpha = n_samples * bandwidth / (fs * 2)
    if alpha < 1:
        raise ValueError("Bandwidth too narrow for signal length and sampling rate. "
                         "Try increasing bandwidth. n_samples * bandwidth / (fs * 2) must be >1.")

    # compute nw
    nw = bandwidth * n_samples / (fs * 2)

    # compute max number of DPSS tapers
    if n_tapers is None:
        n_tapers = int(2 * nw)

    return nw, n_tapers
