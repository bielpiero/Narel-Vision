from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import time
from datetime import datetime
import numpy as np
import yaml
from narel_vision.refinement import hitl
from narel_vision.refinement.alignment import to_map_frame, match_objects, normalize_class, get_map_objects
from narel_vision.refinement.correction import decide_pair, contains_point, in_view, is_reliable, room_at
from narel_vision.refinement.navigability import navigability_summary

def as_document(input_data: dict) -> dict:
    if 'map_data' in input_data:
        return copy.deepcopy(input_data)
    return {'map_data': copy.deepcopy(input_data), 'extras': {}, 'pending': {}, 'review_queue': [], 'action_log': [], 'meta': {}}

def _new_extra(origin: str='llm') -> dict:
    return {'status': 'unobserved', 'origin': origin, 'locked': False, 'provenance': {'position': origin, 'object_class': origin}}

def _match_with_memory(map_objects: list, perceived_objects: list, extras: dict, cr: dict):
    by_track = {p.get('id'): j for j, p in enumerate(perceived_objects)}
    fixed_pairs, used = ([], set())
    for i, m in enumerate(map_objects):
        j = by_track.get(extras.get(m['id'], {}).get('track'))
        if j is None or j in used:
            continue
        p = perceived_objects[j]
        if np.hypot(m['x'] - p['x'], m['y'] - p['y']) <= cr['matching_distance']:
            fixed_pairs.append((i, j))
            used.add(j)
    free_map_indices = [i for i in range(len(map_objects)) if i not in {i for i, _ in fixed_pairs}]
    free_perception_indices = [j for j in range(len(perceived_objects)) if j not in used]
    pairs, unmatched_m, unmatched_p = match_objects([map_objects[i] for i in free_map_indices], [perceived_objects[j] for j in free_perception_indices], cr['matching_distance'], cr['class_penalty'])
    pairs = fixed_pairs + [(free_map_indices[i], free_perception_indices[j]) for i, j in pairs]
    return (pairs, [free_map_indices[i] for i in unmatched_m], [free_perception_indices[j] for j in unmatched_p])

def refine(input_data: dict, perception: dict, cfg: dict) -> dict:
    cr, wheelchair = (cfg['refinement'], cfg['wheelchair'])
    aliases = cr.get('synonyms', {})
    doc = as_document(input_data)
    map_data, extras = (doc['map_data'], doc['extras'])
    doc['pending'], doc['review_queue'] = ({}, [])
    review_queue = doc['review_queue']
    perceived_objects = [dict(o, object_class=normalize_class(o['object_class'], aliases)) for o in perception['objects']]
    if perception.get('frame') != 'map':
        pp = wheelchair['pose_in_map']
        pose = (pp['x'], pp['y'], np.deg2rad(pp['yaw_deg']))
        perceived_objects = to_map_frame(perceived_objects, pose)
        poses = [pose]
    else:
        poses = [tuple(p) for p in perception.get('trajectory', [])]
    map_objects = get_map_objects(map_data, aliases)
    pairs, unmatched_map, unmatched_perception = _match_with_memory(map_objects, perceived_objects, extras, cr)
    objects = {ob['object_id']: ob for h in map_data['rooms'] for ob in h['objects']}
    rooms = {h['name']: h for h in map_data['rooms']}
    for i, j in pairs:
        m, p = (map_objects[i], perceived_objects[j])
        e = extras.setdefault(m['id'], _new_extra())
        e['track'] = p.get('id')
        if e.get('locked'):
            continue
        r = decide_pair(m, p, cr)
        e.update(status=r['status'], n_obs=p['n_obs'], confidence=round(p['confidence'], 3), discrepancy=round(r['discrepancy'], 3), dimension_difference=round(r['dimension_difference'], 3), observed={'length': round(p['length'], 3), 'width': round(p['width'], 3), 'height': round(p['height'], 3), 'yaw_deg': round(float(np.degrees(p['yaw'])), 1)})
        reasons = list(r['review'])
        if r['position'] is not None:
            nx, ny = r['position']
            room_name = rooms[m['room']]
            if contains_point(room_name, nx, ny):
                objects[m['id']]['position_x'] = round(float(nx), 3)
                objects[m['id']]['position_y'] = round(float(ny), 3)
                e['provenance']['position'] = 'perception'
            else:
                reasons.append('outside_room')
        for reason in reasons:
            review_queue.append({'object': m['id'], 'reason': reason, 'detail': _detail(reason, r, p)})
    for i in unmatched_map:
        m = map_objects[i]
        e = extras.setdefault(m['id'], _new_extra())
        if e.get('locked'):
            continue
        e['status'] = 'unobserved'
        range_limits = (cfg['perception']['z_min'], cfg['perception']['z_max'])
        if any((in_view(m, pose, range_limits, wheelchair['fov_horizontal_deg']) for pose in poses)):
            review_queue.append({'object': m['id'], 'reason': 'expected_object_not_seen', 'detail': 'Within the field of view with no nearby detected object'})
    discarded = 0
    rejected = set(doc.get('discarded', []))
    for n, j in enumerate(unmatched_perception, start=1):
        p = perceived_objects[j]
        new_id = f"new_{p['id']}" if 'id' in p else f'new_{n:02d}'
        if new_id in rejected:
            continue
        if not is_reliable(p, cr):
            discarded += 1
            continue
        doc['pending'][new_id] = {k: p[k] for k in ('object_class', 'x', 'y', 'length', 'width', 'height', 'yaw', 'n_obs', 'confidence')}
        room_name = room_at(map_data, p['x'], p['y'])
        doc['pending'][new_id]['room'] = room_name
        review_queue.append({'object': new_id, 'reason': 'new_object', 'detail': f"{p['object_class']} at ({p['x']:.2f}, {p['y']:.2f}) " + (f'inside «{room_name}»' if room_name else 'outside all rooms')})
    doc['navigability'] = navigability_summary(map_data, doc['pending'].values(), wheelchair, cr)
    statuses = [e['status'] for e in extras.values()]
    doc['summary'] = {est: statuses.count(est) for est in sorted(set(statuses))}
    doc['summary'].update(pending=len(doc['pending']), discarded_low_evidence=discarded, under_review=len(review_queue))
    return doc

def _detail(reason: str, r: dict, p: dict) -> str:
    if reason == 'uncertain_label':
        return f"Map class differs; detected «{p['object_class']}»"
    if reason == 'dimension_mismatch':
        return f"Size differs by {100 * r['dimension_difference']:.0f} %"
    return f"Detected position lies outside its room ({r['discrepancy']:.2f} m discrepancy)"

def _sha256(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

def _read(path: str) -> dict:
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def _write(path: str, content: dict) -> None:
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(content, f, ensure_ascii=False, indent=2)
    os.replace(path + '.tmp', path)

def cycle(a, cfg: dict) -> dict:
    live = os.path.join(a.output, 'live_map.json')
    if a.watch and os.path.exists(live):
        input_data = _read(live)
    else:
        input_data = as_document(_read(a.map_data))
    if a.watch:
        input_data = hitl.apply_pending(input_data, a.actions)
    doc = refine(input_data, _read(a.perception), cfg)
    doc['meta'] = {**doc.get('meta', {}), 'date': datetime.now().isoformat(timespec='seconds'), 'map_sha256': _sha256(a.map_data), 'perception_sha256': _sha256(a.perception), 'refinement': cfg['refinement'], 'wheelchair': cfg['wheelchair']}
    names = ('live_map.json', 'live_map_compatible.json') if a.watch else ('map_B.json', 'map_B_compatible.json')
    os.makedirs(a.output, exist_ok=True)
    for name, content in zip(names, (doc, doc['map_data'])):
        _write(os.path.join(a.output, name), content)
    return doc

def main() -> None:
    ap = argparse.ArgumentParser(description='Refine semantic maps')
    ap.add_argument('--map', dest='map_data', required=True, help='Map A (JSON)')
    ap.add_argument('--perception', required=True, help='perception.json')
    ap.add_argument('--config', default='config/config.yaml')
    ap.add_argument('--output', default='results/maps')
    ap.add_argument('--pose', nargs=3, type=float, metavar=('X', 'Y', 'YAW'), help='wheelchair pose in the map (m, m, degrees); overrides wheelchair.pose_in_map')
    ap.add_argument('--watch', type=float, metavar='SECONDS', help='Moving wheelchair: repeat refinement every SECONDS and apply queued actions')
    ap.add_argument('--actions', default=None, help='Action queue (default OUTPUT/actions.jsonl)')
    a = ap.parse_args()
    a.actions = a.actions or os.path.join(a.output, 'actions.jsonl')
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    if a.pose:
        cfg['wheelchair']['pose_in_map'] = dict(zip(('x', 'y', 'yaw_deg'), a.pose))
    doc = None
    try:
        while True:
            try:
                doc = cycle(a, cfg)
                print(f"Summary: {doc['summary']}")
            except (OSError, json.JSONDecodeError) as e:
                if not a.watch:
                    raise
                print(f'Skipped cycle: {e}')
            if not a.watch:
                break
            time.sleep(a.watch)
    except KeyboardInterrupt:
        pass
    if doc is None:
        return
    for object_id, e in doc['extras'].items():
        print(f"  {object_id:<20} {e['status']:<15} {e.get('discrepancy', '-')}")
    for r in doc['review_queue']:
        print(f"  [review] {r['object']}: {r['reason']} - {r['detail']}")
    print(f"Navigability: {doc['navigability']}")
if __name__ == '__main__':
    main()
