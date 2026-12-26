import numpy as np

from neurodsp.utils.data import create_times


def test_fractional_sample_duration():
    times = create_times(0.25, 10, start_val=1.5)
    np.testing.assert_allclose(times, [1.5, 1.6, 1.7])
    np.testing.assert_allclose(create_times(1, 4), [0, 0.25, 0.5, 0.75])
