import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from narel_vision.evaluation.evaluate import compare
from narel_vision.evaluation.topology import violations
from narel_vision.perception.geometry import touches_border
from narel_vision.perception.tracking import Tracker
from narel_vision.refinement import hitl
from narel_vision.refinement.alignment import match_objects, to_map_frame
from narel_vision.refinement.refine import refine

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / 'examples' / name).read_text())


@pytest.fixture
def example():
    cfg = yaml.safe_load((ROOT / 'config/config.yaml').read_text())
    cfg['wheelchair']['pose_in_map'] = {'x': 1.0, 'y': 2.0, 'yaw_deg': 0.0}
    return load('map_A.json'), load('perception.json'), cfg


def test_transform():
    result = to_map_frame([{'x': 1.0, 'y': 0.0, 'yaw': 0.0}], (2, 3, np.pi / 2))
    assert (result[0]['x'], result[0]['y']) == pytest.approx((2, 4))


def test_matching():
    obj = {'x': 1.0, 'y': 2.0, 'object_class': 'chair'}
    assert match_objects([obj], [obj], 0.5, 0.3) == ([(0, 0)], [], [])


def test_tracking():
    detection = dict(x=1.0, y=2.0, z=0.5, length=0.5, width=0.4, height=0.8, z_min=0.1, z_max=0.9, yaw=0.0, confidence=0.8, object_class='chair', truncated=False)
    tracker = Tracker()
    tracker.update([detection])
    tracker.update([detection])
    assert len(tracker.summary()) == 1
    assert tracker.summary()[0]['n_obs'] == 2


def test_border():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    assert not touches_border(mask)
    mask[0, 2] = True
    assert touches_border(mask)


def test_refinement(example):
    initial, perception, cfg = example
    result = refine(initial, perception, cfg)
    assert result['extras']['chair_01']['status'] == 'confirmed'
    assert len(result['pending']) == 1
    metrics = compare({'A': initial, 'B': result['map_data']}, load('ground_truth_map.json'), cfg)
    assert metrics['B']['position_rmse_m'] < metrics['A']['position_rmse_m']
    assert metrics['B']['corrected_inconsistencies'] == 1


def test_human_review(example):
    initial, perception, cfg = example
    result = refine(initial, perception, cfg)
    reviewed = hitl.accept_new(result, next(iter(result['pending'])))
    assert not reviewed['pending']
    assert len(result['pending']) == 1
    assert len(reviewed['map_data']['rooms'][0]['objects']) == len(result['map_data']['rooms'][0]['objects']) + 1
