"""Unit tests for the angle-axis observations of the manipulator environments."""

from unittest.mock import patch

import numpy as np
import pytest
from crisp_py.utils.geometry import Pose
from scipy.spatial.transform import Rotation

from crisp_gym.envs.manipulator_env import ManipulatorCartesianEnv
from crisp_gym.envs.manipulator_env_config import NoCamFrankaEnvConfig, ObservationKeys

GRIPPER_DOWN = Rotation.from_euler("x", 180, degrees=True)


def rotate(axis: str, angles: np.ndarray) -> Rotation:
    """Return the rotations around an axis for all angles in degrees."""
    return Rotation.from_euler(axis, angles[:, None], degrees=True)


@pytest.fixture
def env() -> ManipulatorCartesianEnv:
    """Create an environment with angle-axis observations and without any ROS2 communication."""
    with (
        patch("crisp_gym.envs.manipulator_env.rclpy"),
        patch("crisp_gym.envs.manipulator_env.Robot"),
        patch("crisp_gym.envs.manipulator_env.Gripper"),
    ):
        env = ManipulatorCartesianEnv(
            config=NoCamFrankaEnvConfig(
                orientation_representation="angle_axis",
                observations_to_include_to_state=[
                    ObservationKeys.CARTESIAN_OBS,
                    ObservationKeys.TARGET_OBS,
                ],
            )
        )
        env.gripper.value = 0.5
        yield env


def observe(env: ManipulatorCartesianEnv, rotations: Rotation, key: str) -> np.ndarray:
    """Return the observed rotation vectors while the robot moves through the rotations."""
    rotation_vectors = []
    for rotation in rotations:
        env.robot.end_effector_pose = Pose(position=np.zeros(3), orientation=rotation)
        env.robot.target_pose = Pose(position=np.zeros(3), orientation=rotation)
        rotation_vectors.append(env.get_obs()[key][3:])
    return np.array(rotation_vectors)


@pytest.mark.parametrize("key", [ObservationKeys.CARTESIAN_OBS, ObservationKeys.TARGET_OBS])
@pytest.mark.parametrize(
    "rotations",
    [
        pytest.param(
            rotate("x", np.linspace(-40, 40, 80)) * GRIPPER_DOWN,
            id="tilt_gripper_pointing_down",
        ),
        pytest.param(
            rotate("z", np.linspace(0, 360, 180)) * GRIPPER_DOWN,
            id="turn_gripper_pointing_down",
        ),
        pytest.param(
            rotate("x", np.linspace(40, -40, 80)),
            id="cross_identity",
        ),
        pytest.param(
            rotate("x", np.linspace(180, 900, 360)),
            id="multiple_turns",
        ),
    ],
)
def test_angle_axis_observations_are_correct_and_continuous(
    env: ManipulatorCartesianEnv, rotations: Rotation, key: str
):
    """Test that the observations describe the rotations of the robot and do not jump."""
    rotation_vectors = observe(env, rotations, key)

    errors = (Rotation.from_rotvec(rotation_vectors).inv() * rotations).magnitude()
    np.testing.assert_allclose(errors, 0.0, atol=1e-5)

    steps = np.linalg.norm(np.diff(rotation_vectors, axis=0), axis=1)
    assert steps.max() < 0.1


def test_first_angle_axis_observation_is_consistent(env: ManipulatorCartesianEnv):
    """Test that episodes which start with a slightly different tilt start with a similar vector."""
    first_vectors = []
    for angle in [-1.0, 1.0]:
        env._previous_rotation_vector = None
        start = rotate("x", np.array([angle])) * GRIPPER_DOWN
        first_vectors.append(observe(env, start, ObservationKeys.CARTESIAN_OBS)[0])

    np.testing.assert_allclose(first_vectors[0], first_vectors[1], atol=np.deg2rad(2.1))


def test_first_angle_axis_observation_is_correct(env: ManipulatorCartesianEnv):
    """Test that the first observation describes the rotation of the robot for any rotation."""
    quaternions = np.random.default_rng(0).normal(size=(200, 4))
    for rotation in Rotation.from_quat(quaternions):
        env._previous_rotation_vector = None
        rotation_vector = observe(env, [rotation], ObservationKeys.CARTESIAN_OBS)[0]
        error = (Rotation.from_rotvec(rotation_vector).inv() * rotation).magnitude()
        assert error < 1e-5
