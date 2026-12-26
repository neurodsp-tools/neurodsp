import numpy as np

from neurodsp.utils.data import create_freqs


def test_frequency_endpoint():
    np.testing.assert_array_equal(create_freqs(1, 6, 2), [1, 3, 5])
    np.testing.assert_array_equal(create_freqs(6, 1, -2), [6, 4, 2])
    np.testing.assert_allclose(create_freqs(0, 0.3, 0.1), [0, 0.1, 0.2, 0.3])
