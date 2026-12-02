from __future__ import annotations
import numpy as np

def is_reliable(p: dict, cfg: dict) -> bool:
    return p['n_obs'] >= cfg['obs_min'] and p['confidence'] >= cfg['min_confidence'] and (not p['truncated'])

def dimension_difference_ratio(m: dict, p: dict) -> float:
    a = np.array([m['length'], m['width']], dtype=float)
    b = np.array([p['length'], p['width']], dtype=float)
    return float(np.mean(np.abs(a - b) / np.maximum(np.maximum(a, b), 1e-06)))

def decide_pair(m: dict, p: dict, cfg: dict) -> dict:
    discrepancy = float(np.hypot(m['x'] - p['x'], m['y'] - p['y']))
    dimension_difference = dimension_difference_ratio(m, p)
    res = {'status': 'uncertain', 'position': None, 'review': [], 'discrepancy': discrepancy, 'dimension_difference': dimension_difference}
    if not is_reliable(p, cfg):
        return res
    if m['object_class'] != p['object_class']:
        res.update(status='uncertain_label', review=['uncertain_label'])
        return res
    res['status'] = 'confirmed'
    if discrepancy > cfg['correction_threshold']:
        res['position'] = (p['x'], p['y'])
    if dimension_difference > cfg['dimension_threshold']:
        res['review'].append('dimension_mismatch')
    return res

def contains_point(room: dict, x: float, y: float) -> bool:
    return room['position_x'] <= x <= room['position_x'] + room['width'] and room['position_y'] <= y <= room['position_y'] + room['height']

def room_at(map_data: dict, x: float, y: float):
    for room in map_data['rooms']:
        if contains_point(room, x, y):
            return room['name']
    return None

def in_view(m: dict, pose: tuple, range_limits: tuple, fov_deg: float) -> bool:
    dx, dy = (m['x'] - pose[0], m['y'] - pose[1])
    distance = float(np.hypot(dx, dy))
    angle = (np.arctan2(dy, dx) - pose[2] + np.pi) % (2 * np.pi) - np.pi
    return range_limits[0] <= distance <= range_limits[1] and abs(np.degrees(angle)) <= fov_deg / 2.0
