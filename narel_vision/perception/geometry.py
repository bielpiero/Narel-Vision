from __future__ import annotations
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

def erode(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    return ndimage.binary_erosion(mask, iterations=int(pixels))

def touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())

def points_3d(mask: np.ndarray, depth_mm: np.ndarray, K, z_min: float, z_max: float, percentile: float) -> np.ndarray:
    v, u = np.nonzero(mask)
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    ok = np.isfinite(z) & (z > z_min) & (z <= z_max)
    u, v, z = (u[ok], v[ok], z[ok])
    if z.size == 0:
        return np.empty((0, 3))
    inf, sup = np.percentile(z, [percentile, 100.0 - percentile])
    ok = (z >= inf) & (z <= sup)
    u, v, z = (u[ok], v[ok], z[ok])
    fx, fy, cx, cy = K
    return np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))

def matrix_from_tf(transform):
    q, t = (transform.rotation, transform.translation)
    R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    return (R, np.array([t.x, t.y, t.z]))

def planar_pose(R: np.ndarray, t: np.ndarray) -> tuple:
    return (float(t[0]), float(t[1]), float(np.arctan2(R[1, 0], R[0, 0])))

def new_pose(trajectory, pose: tuple, step_m: float, step_deg: float) -> bool:
    if not len(trajectory):
        return True
    x, y, yaw = trajectory[-1]
    rotation_angle = abs((pose[2] - yaw + np.pi) % (2 * np.pi) - np.pi)
    return bool(np.hypot(pose[0] - x, pose[1] - y) >= step_m or np.degrees(rotation_angle) >= step_deg)

def footprint_box(points: np.ndarray, percentile: float, ground_z: float=0.0) -> dict:
    xy = points[:, :2]
    center = np.median(xy, axis=0)
    _, vectors = np.linalg.eigh(np.cov((xy - center).T))
    axis = vectors[:, 1]
    axes = np.column_stack((axis, (-axis[1], axis[0])))
    local = (xy - center) @ axes
    inf, sup = np.percentile(local, [percentile, 100.0 - percentile], axis=0)
    length, width = sup - inf
    center = center + (inf + sup) / 2.0 @ axes.T
    z_inf, z_sup = np.percentile(points[:, 2] - ground_z, [percentile, 100.0 - percentile])
    yaw = np.arctan2(axis[1], axis[0])
    return {'x': float(center[0]), 'y': float(center[1]), 'z': float((z_inf + z_sup) / 2.0), 'length': float(length), 'width': float(width), 'height': float(z_sup - z_inf), 'yaw': float((yaw + np.pi / 2.0) % np.pi - np.pi / 2.0), 'z_min': float(z_inf), 'z_max': float(z_sup)}
