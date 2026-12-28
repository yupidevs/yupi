from pathlib import Path

import pytest

from tests.core.serializers.utils import compare_trajectories_csv, trajectories
from yupi import Trajectory
from yupi.core.serializers import CSVSerializer


@pytest.mark.parametrize("traj", trajectories())
def test_csv_serializer(traj: Trajectory) -> None:
    _path = Path("t1.csv")
    CSVSerializer.save(traj, _path, overwrite=True)

    with pytest.raises(FileExistsError):
        CSVSerializer.save(traj, _path)

    loaded_traj = CSVSerializer.load(_path)
    compare_trajectories_csv(traj, loaded_traj)
    Path.unlink(_path)


def test_csv_serializer_keeps_several_extra_keys(tmp_path: Path) -> None:
    traj = Trajectory(x=[0, 1, 2], extra={"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
    path = tmp_path / "traj.csv"

    CSVSerializer.save(traj, path)

    compare_trajectories_csv(traj, CSVSerializer.load(path))
