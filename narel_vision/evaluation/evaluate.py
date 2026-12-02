from __future__ import annotations
import argparse
import csv
import json
import numpy as np
import yaml
from narel_vision.refinement.alignment import match_objects, get_map_objects
from narel_vision.refinement.navigability import OCCUPIED, build_grid, connection_status, bounds

def _common_bounds(*maps) -> tuple:
    c = np.array([bounds(m) for m in maps])
    return (c[:, 0].min(), c[:, 1].min(), c[:, 2].max(), c[:, 3].max())

def _axial_error(a_deg: float, b_deg: float) -> float:
    return abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)

def evaluate(est: dict, gt: dict, cfg: dict) -> dict:
    ce, aliases = (cfg['evaluation'], cfg['refinement'].get('synonyms', {}))
    o_est, o_gt = (get_map_objects(est, aliases), get_map_objects(gt, aliases))
    pairs, fp, fn = match_objects(o_est, o_gt, ce['matching_distance'], 1000.0)
    tp = len(pairs)
    precision = tp / (tp + len(fp)) if tp + len(fp) else 0.0
    recall = tp / (tp + len(fn)) if tp + len(fn) else 0.0
    err_pos = [float(np.hypot(o_est[i]['x'] - o_gt[j]['x'], o_est[i]['y'] - o_gt[j]['y'])) for i, j in pairs]
    err_dim = [float(np.mean([abs(o_est[i][k] - o_gt[j][k]) / max(o_gt[j][k], 1e-06) for k in ('length', 'width')])) for i, j in pairs]
    err_ori = [_axial_error(o_est[i]['orientation_deg'], o_gt[j]['orientation_deg']) for i, j in pairs if o_gt[j]['length'] > 1.2 * o_gt[j]['width']]
    lim, res = (_common_bounds(est, gt), cfg['refinement']['grid_resolution'])
    r_est = build_grid(est, res, lim=lim)
    r_gt = build_grid(gt, res, lim=lim)
    estimated_occupied, gt_occupied = (r_est.cells == OCCUPIED, r_gt.cells == OCCUPIED)
    union = int((estimated_occupied | gt_occupied).sum())
    width, minimum = (cfg['wheelchair']['width'], cfg['refinement']['min_passage_width'])
    estimated_connections = connection_status(est, r_est, width, minimum)
    gt_connections = connection_status(gt, r_gt, width, minimum)
    common = [k for k in gt_connections if k in estimated_connections]
    correct_connections = sum((estimated_connections[k]['status'] == gt_connections[k]['status'] for k in common))
    return {'objects': len(o_est), 'true_positives': tp, 'false_positives': len(fp), 'missed': len(fn), 'precision': round(precision, 3), 'recall': round(recall, 3), 'f1': round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0, 'mean_position_error_m': round(float(np.mean(err_pos)), 3) if err_pos else None, 'position_rmse_m': round(float(np.sqrt(np.mean(np.square(err_pos)))), 3) if err_pos else None, 'mean_dimension_error': round(float(np.mean(err_dim)), 3) if err_dim else None, 'mean_orientation_error_deg': round(float(np.mean(err_ori)), 1) if err_ori else None, 'occupancy_iou': round(int((estimated_occupied & gt_occupied).sum()) / union, 3) if union else 1.0, 'correct_connections': f'{correct_connections}/{len(common)}', '_errors': {o_est[i]['id']: e for (i, _), e in zip(pairs, err_pos)}}

def compare(maps: dict, gt: dict, cfg: dict) -> dict:
    tau = cfg['evaluation']['position_error_threshold']
    results = {n: evaluate(m, gt, cfg) for n, m in maps.items()}
    base = next(iter(results.values()))['_errors']
    for r in results.values():
        e = r.pop('_errors')
        r['corrected_inconsistencies'] = sum((1 for k, v in e.items() if k in base and base[k] > tau >= v))
        r['new_inconsistencies'] = sum((1 for k, v in e.items() if k in base and base[k] <= tau < v))
    return results

def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate semantic maps')
    ap.add_argument('--gt', required=True)
    ap.add_argument('--map', dest='map_data', nargs='+', required=True, help='NAME=file.json (first is reference)')
    ap.add_argument('--config', default='config/config.yaml')
    ap.add_argument('--output', help='Results CSV')
    a = ap.parse_args()
    with open(a.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    with open(a.gt, encoding='utf-8') as f:
        gt = json.load(f)
    maps = {}
    for item in a.map_data:
        name, _, path = item.partition('=')
        with open(path, encoding='utf-8') as f:
            maps[name] = json.load(f)
    results = compare(maps, gt, cfg)
    metrics = list(next(iter(results.values())))
    print('| metric | ' + ' | '.join(results) + ' |')
    print('|---|' + '---|' * len(results))
    for m in metrics:
        print(f'| {m} | ' + ' | '.join((str(r[m]) for r in results.values())) + ' |')
    if a.output:
        with open(a.output, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['metric', *results])
            for m in metrics:
                w.writerow([m, *(r[m] for r in results.values())])
if __name__ == '__main__':
    main()
