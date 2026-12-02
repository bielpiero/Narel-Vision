from __future__ import annotations
import copy
import json
import os
from datetime import datetime
import numpy as np
from narel_vision.refinement.correction import room_at

def _find(doc: dict, object_id: str):
    for room in doc['map_data']['rooms']:
        for ob in room['objects']:
            if ob['object_id'] == object_id:
                return (room, ob)
    raise KeyError(f'Object does not exist: {object_id}')

def _close(doc: dict, action: str, object_id: str, **detail) -> dict:
    doc['review_queue'] = [r for r in doc['review_queue'] if r['object'] != object_id]
    doc['action_log'].append({'date': datetime.now().isoformat(timespec='seconds'), 'action': action, 'object': object_id, **detail})
    return doc

def _new_id(doc: dict, object_class: str) -> str:
    base = object_class.replace(' ', '_')
    existing = {ob['object_id'] for h in doc['map_data']['rooms'] for ob in h['objects']}
    n = 1
    while f'{base}_{n:02d}' in existing:
        n += 1
    return f'{base}_{n:02d}'

def _map_object(object_id, object_class, x, y, width, height, orientation_deg):
    return {'object_id': object_id, 'object_class': object_class, 'navigable': False, 'position_x': round(float(x), 3), 'position_y': round(float(y), 3), 'width': round(float(width), 3), 'height': round(float(height), 3), 'shape': 'rectangle', 'orientation': round(float(orientation_deg), 1)}

def confirm(doc: dict, object_id: str) -> dict:
    new_object = copy.deepcopy(doc)
    _find(new_object, object_id)
    new_object['extras'][object_id].update(status='confirmed', locked=True)
    return _close(new_object, 'confirm', object_id)

def change_label(doc: dict, object_id: str, object_class: str) -> dict:
    new_object = copy.deepcopy(doc)
    _, ob = _find(new_object, object_id)
    before, ob['object_class'] = (ob['object_class'], object_class)
    e = new_object['extras'][object_id]
    e.update(status='confirmed', locked=True)
    e['provenance']['object_class'] = 'user'
    return _close(new_object, 'change_label', object_id, before=before, after=object_class)

def move_object(doc: dict, object_id: str, x: float, y: float) -> dict:
    new_object = copy.deepcopy(doc)
    _, ob = _find(new_object, object_id)
    before = [ob['position_x'], ob['position_y']]
    ob['position_x'], ob['position_y'] = (round(float(x), 3), round(float(y), 3))
    e = new_object['extras'][object_id]
    e.update(status='confirmed', locked=True)
    e['provenance']['position'] = 'user'
    return _close(new_object, 'move_object', object_id, before=before, after=[x, y])

def apply_measurements(doc: dict, object_id: str) -> dict:
    new_object = copy.deepcopy(doc)
    _, ob = _find(new_object, object_id)
    obs = new_object['extras'][object_id]['observed']
    before = [ob['width'], ob['height'], ob['orientation']]
    ob['width'], ob['height'] = (obs['length'], obs['width'])
    ob['orientation'] = obs['yaw_deg']
    new_object['extras'][object_id].update(locked=True)
    return _close(new_object, 'apply_measurements', object_id, before=before, after=[ob['width'], ob['height'], ob['orientation']])

def delete_object(doc: dict, object_id: str) -> dict:
    new_object = copy.deepcopy(doc)
    room, ob = _find(new_object, object_id)
    room['objects'].remove(ob)
    new_object['extras'].pop(object_id, None)
    return _close(new_object, 'delete_object', object_id, object_class=ob['object_class'])

def accept_new(doc: dict, pending_id: str, room: str | None=None) -> dict:
    new_object = copy.deepcopy(doc)
    p = new_object['pending'].pop(pending_id)
    room = room or p.get('room') or room_at(new_object['map_data'], p['x'], p['y'])
    if room is None:
        raise ValueError('Object outside all rooms: specify a room')
    object_id = _new_id(new_object, p['object_class'])
    room = next((h for h in new_object['map_data']['rooms'] if h['name'] == room))
    room['objects'].append(_map_object(object_id, p['object_class'], p['x'], p['y'], p['length'], p['width'], np.degrees(p['yaw'])))
    new_object['extras'][object_id] = {'status': 'confirmed', 'origin': 'perception', 'locked': True, 'n_obs': p['n_obs'], 'confidence': p['confidence'], 'provenance': {'position': 'perception', 'object_class': 'perception'}}
    return _close(new_object, 'accept_new', pending_id, created=object_id, room=room)

def reject_new(doc: dict, pending_id: str) -> dict:
    new_object = copy.deepcopy(doc)
    new_object['pending'].pop(pending_id)
    new_object.setdefault('discarded', []).append(pending_id)
    return _close(new_object, 'reject_new', pending_id)

def add_object(doc: dict, object_class: str, x: float, y: float, width: float, height: float, room: str, orientation_deg: float=0.0) -> dict:
    new_object = copy.deepcopy(doc)
    room = next((h for h in new_object['map_data']['rooms'] if h['name'] == room))
    object_id = _new_id(new_object, object_class)
    room['objects'].append(_map_object(object_id, object_class, x, y, width, height, orientation_deg))
    new_object['extras'][object_id] = {'status': 'confirmed', 'origin': 'user', 'locked': True, 'provenance': {'position': 'user', 'object_class': 'user'}}
    return _close(new_object, 'add_object', object_id, room=room)
ACTIONS = {f.__name__: f for f in (confirm, change_label, move_object, apply_measurements, delete_object, accept_new, reject_new, add_object)}

def enqueue_action(path: str, action, *args, **kwargs) -> None:
    line = json.dumps({'action': action.__name__, 'args': list(args), 'kwargs': kwargs}, ensure_ascii=False)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def apply_pending(doc: dict, path: str) -> dict:
    if not os.path.exists(path):
        return doc
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')[:-1]
    applied = doc.get('meta', {}).get('applied_actions', 0)
    for line in lines[applied:]:
        try:
            command = json.loads(line)
            doc = ACTIONS[command['action']](doc, *command.get('args', []), **command.get('kwargs', {}))
        except (KeyError, ValueError, TypeError, StopIteration) as e:
            doc['action_log'].append({'date': datetime.now().isoformat(timespec='seconds'), 'action': 'error', 'detail': str(e), 'command': line})
    doc.setdefault('meta', {})['applied_actions'] = len(lines)
    return doc
