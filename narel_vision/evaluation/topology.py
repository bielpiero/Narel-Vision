from __future__ import annotations
import argparse
import json
from itertools import combinations
import numpy as np
from narel_vision.refinement.correction import contains_point
MARGIN_M = 0.05

def _corners(ob: dict) -> np.ndarray:
    a, b = (ob['width'] / 2.0, ob['height'] / 2.0)
    th = np.radians(ob.get('orientation', 0.0))
    c, s = (np.cos(th), np.sin(th))
    rotation_angle = np.array([[c, -s], [s, c]])
    local = np.array([[a, b], [-a, b], [-a, -b], [a, -b]])
    return local @ rotation_angle.T + np.array([ob['position_x'], ob['position_y']])

def _overlap(p: np.ndarray, q: np.ndarray, margin: float) -> bool:
    for polygon in (p, q):
        for i in range(4):
            border = polygon[(i + 1) % 4] - polygon[i]
            axis = np.array([-border[1], border[0]])
            axis = axis / np.linalg.norm(axis)
            pp, qq = (p @ axis, q @ axis)
            gap = min(pp.max(), qq.max()) - max(pp.min(), qq.min())
            if gap <= margin + 1e-09:
                return False
    return True

def violations(map_data: dict, margin: float=MARGIN_M) -> dict:
    outside, fixed = ([], [])
    for room in map_data['rooms']:
        for ob in room['objects']:
            if not contains_point(room, ob['position_x'], ob['position_y']):
                outside.append(ob['object_id'])
            if not ob.get('navigable', False):
                fixed.append(ob)
    overlaps = [(a['object_id'], b['object_id']) for a, b in combinations(fixed, 2) if _overlap(_corners(a), _corners(b), margin)]
    return {'outside_room': len(outside), 'overlaps': len(overlaps), '_outside': outside, '_overlaps': overlaps}

def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate topology')
    ap.add_argument('maps', nargs='+', metavar='NAME=file.json')
    a = ap.parse_args()
    results = {}
    for arg in a.maps:
        name, path = arg.split('=', 1)
        with open(path, encoding='utf-8') as f:
            results[name] = violations(json.load(f))
    print('| metric | ' + ' | '.join(results) + ' |')
    print('|---|' + '---|' * len(results))
    for key in ('outside_room', 'overlaps'):
        print(f'| {key} | ' + ' | '.join((str(r[key]) for r in results.values())) + ' |')
    for name, r in results.items():
        for o in r['_outside']:
            print(f'[{name}] outside its room: {o}')
        for p, q in r['_overlaps']:
            print(f'[{name}] overlap: {p} and {q}')
if __name__ == '__main__':
    main()
