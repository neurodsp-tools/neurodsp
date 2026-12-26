import numpy as np

from neurodsp.utils.data import create_freqs


def test_frequency_bound():
    np.testing.assert_array_equal(create_freqs(1, 8, 3), [1, 4, 7])
    np.testing.assert_array_equal(create_freqs(8, 1, -3), [8, 5, 2])
    np.testing.assert_allclose(create_freqs(0, 0.3, 0.1), [0, 0.1, 0.2, 0.3])
