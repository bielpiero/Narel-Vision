from __future__ import annotations
import argparse
import csv
import json
import os
from datetime import datetime
import numpy as np
import yaml
from narel_vision.refinement.alignment import to_map_frame, match_objects, normalize_class, get_map_objects
from narel_vision.refinement.correction import is_reliable
OBJECT_FIELDS = ['trial', 'date', 'gt_object', 'object_class', 'detected', 'track_id', 'confidence', 'n_obs', 'truncated', 'reliable', 'position_error_m', 'x_error_m', 'y_error_m', 'forward_error_m', 'lateral_error_m', 'range_error_m', 'bearing_error_deg', 'length_error_m', 'width_error_m', 'yaw_error_deg', 'z_min_m', 'z_max_m']
SUMMARY_FIELDS = ['trial', 'date', 'frame', 'n_gt', 'n_tracks', 'n_other_classes', 'tp', 'fp', 'duplicates', 'spurious', 'fn', 'precision', 'recall', 'f1', 'reliable_tp', 'reliable_fp', 'reliable_fn', 'reliable_precision', 'reliable_recall', 'reliable_f1', 'mean_position_error_m']

def _axial_error(a_deg: float, b_deg: float) -> float:
    return abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)

def _to_wheelchair(x: float, y: float, pose: tuple) -> tuple:
    dx, dy = (x - pose[0], y - pose[1])
    c, s = (np.cos(pose[2]), np.sin(pose[2]))
    return (c * dx + s * dy, -s * dx + c * dy)

def _round_values(value, counts: int=3):
    return None if value is None else round(float(value), counts)

def score(gt: list, tracks: list, cfg: dict, reliable_only: bool) -> dict:
    cr = cfg['refinement']
    classes = {o['object_class'] for o in gt}
    candidates = [p for p in tracks if p['object_class'] in classes]
    if reliable_only:
        candidates = [p for p in candidates if is_reliable(p, cr)]
    pairs, unmatched_gt, unmatched_track = match_objects(gt, candidates, cfg['evaluation']['matching_distance'], 1000.0)
    duplicates = 0
    for j in unmatched_track:
        p = candidates[j]
        duplicates += any((gt[i]['object_class'] == p['object_class'] and np.hypot(gt[i]['x'] - p['x'], gt[i]['y'] - p['y']) <= cr['matching_distance'] for i, _ in pairs))
    tp, fp, fn = (len(pairs), len(unmatched_track), len(unmatched_gt))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'pairs': pairs, 'candidates': candidates, 'tp': tp, 'fp': fp, 'fn': fn, 'duplicates': duplicates, 'spurious': fp - duplicates, 'precision': precision, 'recall': recall, 'f1': f1}

def tracks_in_map(perception: dict, pose, synonyms: dict) -> list:
    tracks = [dict(o, object_class=normalize_class(o['object_class'], synonyms)) for o in perception['objects']]
    if perception.get('frame') == 'map':
        return tracks
    if pose is None:
        raise SystemExit(f"perception.json is in frame «{perception.get('frame')}»: provide --pose X Y YAW_DEGREES (wheelchair pose in map).")
    return to_map_frame(tracks, (pose[0], pose[1], np.deg2rad(pose[2])))

def object_rows(gt: list, tracks: list, result: dict, pose, cfg: dict, trial: str, date: str) -> list:
    cr = cfg['refinement']
    by_gt = {i: result['candidates'][j] for i, j in result['pairs']}
    rows = []
    for i, o in enumerate(gt):
        row = dict.fromkeys(OBJECT_FIELDS)
        row.update(trial=trial, date=date, gt_object=o['id'], object_class=o['object_class'], detected=int(i in by_gt))
        p = by_gt.get(i)
        if p is not None:
            dx, dy = (p['x'] - o['x'], p['y'] - o['y'])
            sides = sorted([p['length'], p['width']], reverse=True)
            row.update(track_id=p.get('id'), confidence=_round_values(p['confidence']), n_obs=p['n_obs'], truncated=int(p['truncated']), reliable=int(is_reliable(p, cr)), position_error_m=_round_values(np.hypot(dx, dy)), x_error_m=_round_values(dx), y_error_m=_round_values(dy), length_error_m=_round_values(sides[0] - o['length']), width_error_m=_round_values(sides[1] - o['width']), z_min_m=_round_values(p.get('z_min')), z_max_m=_round_values(p.get('z_max')))
            if o['length'] > 1.2 * o['width']:
                row['yaw_error_deg'] = _round_values(_axial_error(float(np.degrees(p['yaw'])), o['orientation_deg']), 1)
            if pose is not None:
                ae, le = _to_wheelchair(p['x'], p['y'], pose)
                ag, lg = _to_wheelchair(o['x'], o['y'], pose)
                row.update(forward_error_m=_round_values(ae - ag), lateral_error_m=_round_values(le - lg), range_error_m=_round_values(np.hypot(ae, le) - np.hypot(ag, lg)), bearing_error_deg=_round_values(np.degrees(np.arctan2(le, ae) - np.arctan2(lg, ag)), 2))
        rows.append(row)
    return rows

def warnings(rows: list, all_tracks: dict, other_tracks: int, limit: float) -> list:
    msg = []
    if not all_tracks['candidates']:
        msg.append('No tracks of evaluated classes: wait longer or check camera, TF and framing.')
    for f in rows:
        if not f['detected']:
            msg.append(f"{f['gt_object']}: NOT detected.")
            continue
        if not f['reliable']:
            msg.append(f"{f['gt_object']}: unreliable track (confidence {f['confidence']}, n_obs {f['n_obs']}, truncated {bool(f['truncated'])}); refinement would not use it.")
        if f['position_error_m'] is not None and f['position_error_m'] > limit:
            msg.append(f"{f['gt_object']}: position error {f['position_error_m']} m > {limit} m; check wheelchair pose, camera mounting and ground truth.")
    if all_tracks['duplicates']:
        msg.append(f"{all_tracks['duplicates']} duplicate track(s) of an already detected object.")
    if all_tracks['spurious']:
        msg.append(f"{all_tracks['spurious']} track(s) of evaluated classes without ground-truth matches (another object in view?).")
    if other_tracks:
        msg.append(f'{other_tracks} track(s) of other classes (not scored).')
    return msg

def _append_csv(path: str, fields: list, rows: list) -> None:
    new_object = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_object:
            w.writeheader()
        w.writerows(rows)

def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate perception')
    ap.add_argument('--gt', required=True, help='Ground-truth map')
    ap.add_argument('--perception', required=True, help='perception.json')
    ap.add_argument('--pose', nargs=3, type=float, metavar=('X', 'Y', 'YAW_DEGREES'), help='Wheelchair pose in the map (stationary wheelchair)')
    ap.add_argument('--config', default='config/config.yaml')
    ap.add_argument('--trial', default='trial', help='Identifier')
    ap.add_argument('--output', help='Directory for objects.csv and summary.csv')
    ap.add_argument('--error-warning', type=float, default=0.3, help='Position error warning threshold (m)')
    a = ap.parse_args()
    with open(a.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    with open(a.gt, encoding='utf-8') as f:
        gt = get_map_objects(json.load(f), cfg['refinement']['synonyms'])
    with open(a.perception, encoding='utf-8') as f:
        perception = json.load(f)
    in_map = perception.get('frame') == 'map'
    if in_map and a.pose:
        print('Warning: perception.json is already in the map frame; --pose ignored for track positions.')
    tracks = tracks_in_map(perception, a.pose, cfg['refinement']['synonyms'])
    pose = None if in_map or not a.pose else (a.pose[0], a.pose[1], np.deg2rad(a.pose[2]))
    date = datetime.now().isoformat(timespec='seconds')
    all_tracks = score(gt, tracks, cfg, reliable_only=False)
    reliable_tracks = score(gt, tracks, cfg, reliable_only=True)
    rows = object_rows(gt, tracks, all_tracks, pose, cfg, a.trial, date)
    classes = {o['object_class'] for o in gt}
    other_tracks = sum((p['object_class'] not in classes for p in tracks))
    errors = [f['position_error_m'] for f in rows if f['position_error_m'] is not None]
    summary = {'trial': a.trial, 'date': date, 'frame': perception.get('frame'), 'n_gt': len(gt), 'n_tracks': len(tracks), 'n_other_classes': other_tracks, 'tp': all_tracks['tp'], 'fp': all_tracks['fp'], 'duplicates': all_tracks['duplicates'], 'spurious': all_tracks['spurious'], 'fn': all_tracks['fn'], 'precision': _round_values(all_tracks['precision']), 'recall': _round_values(all_tracks['recall']), 'f1': _round_values(all_tracks['f1']), 'reliable_tp': reliable_tracks['tp'], 'reliable_fp': reliable_tracks['fp'], 'reliable_fn': reliable_tracks['fn'], 'reliable_precision': _round_values(reliable_tracks['precision']), 'reliable_recall': _round_values(reliable_tracks['recall']), 'reliable_f1': _round_values(reliable_tracks['f1']), 'mean_position_error_m': _round_values(np.mean(errors)) if errors else None}
    print(f"Trial {a.trial}: frame {perception.get('frame')}, {len(tracks)} track(s), {len(gt)} reference object(s)")
    for f in rows:
        if f['detected']:
            extra = f" range {f['range_error_m']:+} m, bearing {f['bearing_error_deg']:+}°" if f['range_error_m'] is not None else ''
            print(f"  {f['gt_object']:<14} {f['object_class']:<13} error {f['position_error_m']} m (x {f['x_error_m']:+}, y {f['y_error_m']:+}){extra}; conf {f['confidence']}, n_obs {f['n_obs']}, reliable {bool(f['reliable'])}")
        else:
            print(f"  {f['gt_object']:<14} {f['object_class']:<13} NOT detected")
    print('  All tracks: TP {tp} FP {fp} (dup {duplicates}, esp {spurious}) FN {fn}  P {precision:.2f} R {recall:.2f} F1 {f1:.2f}'.format(**all_tracks))
    print('  Reliable tracks only:     TP {tp} FP {fp} FN {fn}  P {precision:.2f} R {recall:.2f} F1 {f1:.2f}'.format(**reliable_tracks))
    for m in warnings(rows, all_tracks, other_tracks, a.error_warning):
        print(f'  [!] {m}')
    if a.output:
        os.makedirs(a.output, exist_ok=True)
        _append_csv(os.path.join(a.output, 'objects.csv'), OBJECT_FIELDS, rows)
        _append_csv(os.path.join(a.output, 'summary.csv'), SUMMARY_FIELDS, [summary])
if __name__ == '__main__':
    main()
