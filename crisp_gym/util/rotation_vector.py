"""Utility functions for rotation vectors (angle-axis representation)."""

import numpy as np
from numpy.typing import NDArray


def unwrap_rotation_vector(rotation_vector: NDArray, previous: NDArray | None = None) -> NDArray:
    """Remove jumps from a sequence of rotation vectors without changing the rotations.

    A rotation vector keeps describing the same rotation if full turns are added to its angle.
    Note that negating it does not: this gives the inverse rotation, which is only the same
    rotation for exactly half a turn.

    Args:
        rotation_vector (NDArray): Current rotation vector.
        previous (NDArray | None): Rotation vector returned for the previous time step, or None for
            the first one.

    Returns:
        NDArray: The equivalent rotation vector which is closest to the previous one.
    """
    angle = np.linalg.norm(rotation_vector)
    if angle == 0:
        return rotation_vector
    axis = rotation_vector / angle

    if previous is not None:
        turns = np.round((np.dot(previous, axis) - angle) / (2 * np.pi))
    else:
        # Close to half a turn, e.g. if the gripper points down, the sign of the axis is arbitrary.
        # Make sure that the first element is positive for consistency.
        turns = -1 if rotation_vector[0] < 0 and angle > np.pi / 2 else 0

    return (angle + 2 * np.pi * turns) * axis
