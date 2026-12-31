import numpy as np
import pytest

from yupi.core.featurizers import TimeGlobalFeaturizer
from yupi.trajectory import Trajectory


@pytest.mark.parametrize(("from_zero", "expected_mean"), [(True, 4.0), (False, 14.0)])
def test_time_features_preserve_input_times(from_zero: bool, expected_mean: float) -> None:
    times = [10.0, 11.0, 13.0, 16.0, 20.0]
    traj = Trajectory(x=[0, 1, 2, 3, 4], t=times)

    features = TimeGlobalFeaturizer(from_zero=from_zero).featurize([traj])

    assert features[0, 0] == pytest.approx(expected_mean)
    np.testing.assert_array_equal(traj.t, times)
    assert traj.t_0 == times[0]
