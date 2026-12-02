from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
UNMATCHED = 1000000.0

def normalize_class(name: str, synonyms: dict) -> str:
    n = str(name).strip().lower()
    return synonyms.get(n, n)

def to_map_frame(objects: list, pose: tuple) -> list:
    x0, y0, yaw0 = pose
    c, s = (np.cos(yaw0), np.sin(yaw0))
    output = []
    for o in objects:
        n = dict(o)
        n['x'] = float(x0 + c * o['x'] - s * o['y'])
        n['y'] = float(y0 + s * o['x'] + c * o['y'])
        n['yaw'] = float((o['yaw'] + yaw0 + np.pi / 2.0) % np.pi - np.pi / 2.0)
        output.append(n)
    return output

def get_map_objects(map_data: dict, synonyms: dict) -> list:
    objects = []
    for room in map_data['rooms']:
        for ob in room['objects']:
            sides = sorted([ob['width'], ob['height']], reverse=True)
            objects.append({'id': ob['object_id'], 'object_class': normalize_class(ob['object_class'], synonyms), 'x': ob['position_x'], 'y': ob['position_y'], 'length': sides[0], 'width': sides[1], 'orientation_deg': ob.get('orientation', 0.0), 'room': room['name']})
    return objects

def match_objects(map_objects: list, perceived_objects: list, max_distance: float, class_penalty: float):
    if not map_objects or not perceived_objects:
        return ([], list(range(len(map_objects))), list(range(len(perceived_objects))))
    cost = np.array([[np.hypot(m['x'] - p['x'], m['y'] - p['y']) + (0.0 if m['object_class'] == p['object_class'] else class_penalty) for p in perceived_objects] for m in map_objects])
    gate = np.where(cost <= max_distance, cost, UNMATCHED)
    rows, cols = linear_sum_assignment(gate)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] <= max_distance]
    unmatched_map = sorted(set(range(len(map_objects))) - {i for i, _ in pairs})
    unmatched_perception = sorted(set(range(len(perceived_objects))) - {j for _, j in pairs})
    return (pairs, unmatched_map, unmatched_perception)
