"""Pose helpers for Lab 2 (CARLA 1.0 conventions).

A pose is either a 4x4 homogeneous matrix or [x, y, z, roll, pitch, yaw] in meters and degrees, expressed in CARLA's
sensor axes (x forward, y right, z up). Matrices follow carla.Transform.get_matrix().
"""
import numpy as np
import carla
from scipy.spatial.transform import Rotation


def pose_to_matrix(pose):
    """[x, y, z, roll, pitch, yaw] (m, deg) -> 4x4 matrix, same convention as carla.Transform.get_matrix()."""
    x, y, z, roll, pitch, yaw = [float(v) for v in np.asarray(pose).reshape(-1)[:6]]
    return np.array(carla.Transform(carla.Location(x=x, y=y, z=z),
                                    carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)).get_matrix())


def matrix_to_pose(matrix):
    """4x4 matrix -> [x, y, z, roll, pitch, yaw] (m, deg). Inverse of pose_to_matrix."""
    m = np.asarray(matrix)
    pitch = np.degrees(np.arcsin(np.clip(m[2, 0], -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    roll = np.degrees(np.arctan2(-m[2, 1], m[2, 2]))
    return np.array([m[0, 3], m[1, 3], m[2, 3], roll, pitch, yaw])


def as_matrix(pose):
    """Accept a 4x4 matrix or a 6-vector and return a 4x4 matrix."""
    pose = np.asarray(pose, dtype=float)
    return pose if pose.shape == (4, 4) else pose_to_matrix(pose)


def relative_pose(matrix_0, matrix_t):
    """Pose of frame t expressed in frame 0 (both world-from-sensor 4x4 matrices)."""
    return np.linalg.inv(matrix_0) @ matrix_t


def trajectory_entry(matrix):
    """4x4 world pose -> [x, y, z, qw, qx, qy, qz] column, the format utils/ate.py expects."""
    m = np.asarray(matrix)
    qx, qy, qz, qw = Rotation.from_matrix(m[:3, :3]).as_quat()
    return np.array([m[0, 3], m[1, 3], m[2, 3], qw, qx, qy, qz]).reshape((7, 1))
