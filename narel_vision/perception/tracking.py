from __future__ import annotations
from collections import Counter, deque
import numpy as np
from scipy.optimize import linear_sum_assignment
UNMATCHED = 1000000.0

def axial_mean(angles) -> float:
    a = np.asarray(angles, dtype=float)
    mean_value = 0.5 * np.arctan2(np.sin(2 * a).mean(), np.cos(2 * a).mean())
    return float((mean_value + np.pi / 2.0) % np.pi - np.pi / 2.0)

def _similar(a: dict, b: dict, tolerance: float=0.3) -> bool:
    da = np.sort([a['length'], a['width']])
    db = np.sort([b['length'], b['width']])
    dif = np.abs(da - db) / np.maximum(np.maximum(da, db), 1e-06)
    return bool(dif.mean() < tolerance)

def remove_duplicates(detections: list, distance: float=0.15) -> list:
    retained = []
    for d in sorted(detections, key=lambda d: -d['confidence']):
        repeated = any((np.hypot(d['x'] - c['x'], d['y'] - c['y']) < distance and _similar(d, c) for c in retained))
        if not repeated:
            retained.append(d)
    return retained

class Track:

    def __init__(self, track_id: int, window: int) -> None:
        self.id = track_id
        self.obs = deque(maxlen=window)
        self.n_obs = 0

    def add_object(self, detection: dict) -> None:
        self.obs.append(detection)
        self.n_obs += 1

    def position(self) -> np.ndarray:
        return np.median([[o['x'], o['y']] for o in self.obs], axis=0)

    def votes(self) -> Counter:
        votes = Counter()
        for o in self.obs:
            votes[o['object_class']] += o['confidence']
        return votes

    def gate(self, base: float, relative: float) -> float:
        length = float(np.median([o['length'] for o in self.obs]))
        return max(base, relative * length)

    def estimate(self) -> dict:
        votes = self.votes()
        object_class = votes.most_common(1)[0][0]
        own = [o for o in self.obs if o['object_class'] == object_class]

        def median_value(field, items=None):
            return float(np.median([o[field] for o in items or self.obs]))
        return {'id': self.id, 'object_class': object_class, 'confidence': median_value('confidence', own), 'agreement': float(votes[object_class] / sum(votes.values())), 'x': median_value('x'), 'y': median_value('y'), 'z': median_value('z'), 'length': median_value('length'), 'width': median_value('width'), 'height': median_value('height'), 'z_min': median_value('z_min'), 'z_max': median_value('z_max'), 'yaw': axial_mean([o['yaw'] for o in self.obs]), 'n_obs': self.n_obs, 'truncated': bool(np.mean([o['truncated'] for o in self.obs]) > 0.5)}

class Tracker:

    def __init__(self, max_distance: float=0.4, window: int=60, class_penalty: float=0.05, relative_gate: float=0.5) -> None:
        self.max_distance = max_distance
        self.relative_gate = relative_gate
        self.window = window
        self.class_penalty = class_penalty
        self.tracks: list[Track] = []
        self._next = 0

    def _cost(self, track: Track, d: dict) -> float:
        x, y = track.position()
        cost = float(np.hypot(d['x'] - x, d['y'] - y))
        if track.votes().most_common(1)[0][0] != d['object_class']:
            cost += self.class_penalty
        return cost

    def update(self, detections: list) -> None:
        detections = remove_duplicates(detections)
        assigned = set()
        if self.tracks and detections:
            cost = np.array([[self._cost(p, d) for d in detections] for p in self.tracks])
            limit = np.array([[p.gate(self.max_distance, self.relative_gate)] for p in self.tracks])
            gate = np.where(cost <= limit, cost, UNMATCHED)
            for i, j in zip(*linear_sum_assignment(gate)):
                if cost[i, j] <= limit[i, 0]:
                    self.tracks[i].add_object(detections[j])
                    assigned.add(j)
        for j, d in enumerate(detections):
            if j not in assigned:
                track = Track(self._next, self.window)
                track.add_object(d)
                self.tracks.append(track)
                self._next += 1

    def summary(self, obs_min: int=1) -> list:
        return [p.estimate() for p in self.tracks if p.n_obs >= obs_min]
