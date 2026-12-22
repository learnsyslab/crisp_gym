"""Unit tests for the joint actions of the manipulator environments."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
from crisp_py.utils.geometry import Pose
from scipy.spatial.transform import Rotation

from crisp_gym.envs.manipulator_env import ManipulatorJointEnv
from crisp_gym.envs.manipulator_env_config import NoCamFrankaEnvConfig
from crisp_gym.record.record_functions import make_teleop_fn

START_JOINT = np.array([0.0, -0.8, 0.0, -2.4, 0.0, 1.6, 0.8])
LEADER_JOINT = np.array([0.1, -0.7, 0.0, -2.3, 0.0, 1.7, 0.7])


def make_joint_env(use_relative_actions: bool) -> ManipulatorJointEnv:
    """Create a joint environment without any ROS2 communication."""
    with (
        patch("crisp_gym.envs.manipulator_env.rclpy"),
        patch("crisp_gym.envs.manipulator_env.Robot"),
        patch("crisp_gym.envs.manipulator_env.Gripper"),
    ):
        env = ManipulatorJointEnv(
            config=NoCamFrankaEnvConfig(use_relative_actions=use_relative_actions)
        )
    env.gripper.value = 0.5
    env.robot.end_effector_pose = Pose(np.zeros(3), Rotation.identity())
    env.robot.joint_values = START_JOINT.copy()
    env.robot.target_joint = START_JOINT.copy()
    env.robot.set_target_joint = lambda q: setattr(env.robot, "target_joint", q)
    return env


@pytest.mark.parametrize(
    ("use_relative_actions", "action_joint", "expected_target"),
    [
        (True, np.full(7, 0.01), START_JOINT + 0.02),
        (False, LEADER_JOINT, LEADER_JOINT),
    ],
)
def test_joint_action_sets_target(
    use_relative_actions: bool, action_joint: np.ndarray, expected_target: np.ndarray
):
    """Test that relative actions are added to the target and absolute actions replace it."""
    env = make_joint_env(use_relative_actions)

    for _ in range(2):
        env.step(np.append(action_joint, 0.5), block=False)

    np.testing.assert_allclose(env.robot.target_joint, expected_target)


def test_absolute_joint_target_does_not_alias_action():
    """Test that reusing the action array does not change the target of the robot."""
    env = make_joint_env(use_relative_actions=False)
    action = np.append(LEADER_JOINT, 0.5)

    env.step(action, block=False)
    action[:] = 0.0

    np.testing.assert_allclose(env.robot.target_joint, LEADER_JOINT)


def test_absolute_joint_teleop_follows_leader():
    """Test that the target of the follower is the joint configuration of the leader."""
    env = make_joint_env(use_relative_actions=False)
    leader = Mock()
    leader.gripper.value = 0.5
    leader.robot.end_effector_pose = Pose(np.zeros(3), Rotation.identity())
    leader.robot.joint_values = LEADER_JOINT

    teleop_fn = make_teleop_fn(env, leader)
    for _ in range(5):
        teleop_fn()

    np.testing.assert_allclose(env.robot.target_joint, LEADER_JOINT)
