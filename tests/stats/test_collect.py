import logging

import numpy as np
import pytest

from yupi import Trajectory, Vector
from yupi.stats._stats import collect


@pytest.mark.parametrize("at", [0, 1, 2.0, -1])
@pytest.mark.parametrize("velocity", [False, True])
@pytest.mark.parametrize("use_func", [False, True])
@pytest.mark.parametrize("concat", [False, True])
def test_collect_at_uses_velocity_and_func(
    at: int | float, velocity: bool, use_func: bool, concat: bool
) -> None:
    traj = Trajectory(x=[0, 5, 7, 20], y=[2, 1, 4, 3], dt=2)
    step = int(at / traj.dt) if isinstance(at, float) else at

    def transform(vec: Vector) -> Vector:
        return vec.delta * 100

    vector = traj.v if velocity else traj.r
    expected = transform(vector) if use_func else vector
    actual = collect(
        [traj], at=at, velocity=velocity, func=transform if use_func else None, concat=concat
    )
    np.testing.assert_allclose(actual, [expected[step]])


@pytest.mark.parametrize("at", [4, 8.0, -4])
@pytest.mark.parametrize("warnings_enabled", [True, False])
def test_collect_at_skips_short_trajectory(
    at: int | float, warnings_enabled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    short = Trajectory(x=[0, 5, 7], dt=2, traj_id="short")
    long = Trajectory(x=[0, 5, 7, 20, 25, 30], dt=2, traj_id="long")
    step = int(at / long.dt) if isinstance(at, float) else at
    calls: list[int] = []

    def transform(vec: Vector) -> Vector:
        calls.append(len(vec))
        return vec + 1

    with caplog.at_level(logging.WARNING, logger="yupi.stats._stats"):
        actual = collect([short, long], at=at, warnings=warnings_enabled, func=transform)

    np.testing.assert_allclose(actual, [long.r[step] + 1])
    assert calls == [len(long.r)]
    messages = [r.message for r in caplog.records if r.name == "yupi.stats._stats"]
    assert len(messages) == int(warnings_enabled)


@pytest.mark.parametrize("warnings_enabled", [True, False])
def test_collect_at_all_short_is_empty(warnings_enabled: bool) -> None:
    traj = Trajectory(x=[0, 5, 7])
    assert collect([traj], at=3, warnings=warnings_enabled).size == 0


@pytest.mark.parametrize("velocity", [False, True])
@pytest.mark.parametrize("warnings_enabled", [True, False])
def test_collect_lag_without_concat_skips_short(
    velocity: bool, warnings_enabled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    short = Trajectory(x=[0, 1, 2], dt=2, traj_id="short")
    long = Trajectory(x=[0, 5, 7, 20, 25, 30], dt=2, traj_id="long")
    lag = 3
    expected = long.r[lag:] - long.r[:-lag]
    if velocity:
        expected /= long.dt * lag

    with caplog.at_level(logging.WARNING, logger="yupi.stats._stats"):
        result = collect(
            [short, long], lag=lag, velocity=velocity, warnings=warnings_enabled, concat=False
        )

    np.testing.assert_allclose(result, [expected])
    messages = [r.message for r in caplog.records if r.name == "yupi.stats._stats"]
    assert len(messages) == int(warnings_enabled)


@pytest.mark.parametrize("at", [0, 1, 2.0, -1])
def test_collect_at_accepts_scalar_per_sample(at: int | float) -> None:
    traj = Trajectory(x=[0, 5, 7, 20], y=[2, 1, 4, 3], dt=2)
    step = int(at / traj.dt) if isinstance(at, float) else at

    def speed(vec: Vector) -> Vector:
        norm = vec.norm
        assert isinstance(norm, Vector)
        return norm

    np.testing.assert_allclose(
        collect([traj], at=at, velocity=True, func=speed), [speed(traj.v)[step]]
    )
