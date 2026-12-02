from __future__ import annotations
from dataclasses import dataclass
import numpy as np
FREE, OCCUPIED, OUTSIDE = (0, 100, -1)

@dataclass
class Grid:
    cells: np.ndarray
    origin: tuple
    resolution: float

    def value(self, x: float, y: float) -> int:
        j = int(np.floor((x - self.origin[0]) / self.resolution))
        i = int(np.floor((y - self.origin[1]) / self.resolution))
        height, width = self.cells.shape
        return int(self.cells[i, j]) if 0 <= i < height and 0 <= j < width else OUTSIDE

def bounds(map_data: dict) -> tuple:
    boxes = [(r['position_x'], r['position_y'], r['position_x'] + r['width'], r['position_y'] + r['height']) for r in map_data['rooms']]
    gs = map_data.get('global_space')
    if gs:
        boxes.append((0.0, 0.0, gs['width'], gs['height']))
    if not boxes:
        return (0.0, 0.0, 1.0, 1.0)
    a = np.array(boxes, dtype=float)
    return (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 2].max()), float(a[:, 3].max()))

def _mark_occupied(cells, xs, ys, cx, cy, length, width, yaw, circle=False):
    radius = 0.5 * np.hypot(length, width)
    cols = np.nonzero(np.abs(xs - cx) <= radius)[0]
    rows = np.nonzero(np.abs(ys - cy) <= radius)[0]
    if cols.size == 0 or rows.size == 0:
        return
    X, Y = np.meshgrid(xs[cols], ys[rows])
    dx, dy = (X - cx, Y - cy)
    if circle:
        inside = dx ** 2 + dy ** 2 <= (length / 2.0) ** 2
    else:
        c, s = (np.cos(yaw), np.sin(yaw))
        inside = (np.abs(dx * c + dy * s) <= length / 2.0) & (np.abs(-dx * s + dy * c) <= width / 2.0)
    sub = cells[np.ix_(rows, cols)]
    sub[inside & (sub != OUTSIDE)] = OCCUPIED
    cells[np.ix_(rows, cols)] = sub

def build_grid(map_data: dict, resolution: float, pending=(), lim: tuple | None=None) -> Grid:
    x0, y0, x1, y1 = lim or bounds(map_data)
    nx = max(1, int(np.ceil((x1 - x0) / resolution)))
    ny = max(1, int(np.ceil((y1 - y0) / resolution)))
    xs = x0 + (np.arange(nx) + 0.5) * resolution
    ys = y0 + (np.arange(ny) + 0.5) * resolution
    cells = np.full((ny, nx), OUTSIDE, dtype=np.int16)
    for r in map_data['rooms']:
        in_x = (xs >= r['position_x']) & (xs <= r['position_x'] + r['width'])
        in_y = (ys >= r['position_y']) & (ys <= r['position_y'] + r['height'])
        cells[np.ix_(in_y, in_x)] = FREE
    for r in map_data['rooms']:
        for ob in r['objects']:
            if not ob['navigable']:
                _mark_occupied(cells, xs, ys, ob['position_x'], ob['position_y'], ob['width'], ob['height'], np.deg2rad(ob.get('orientation', 0.0)), ob.get('shape') == 'circle')
    for p in pending:
        _mark_occupied(cells, xs, ys, p['x'], p['y'], p['length'], p['width'], p['yaw'])
    return Grid(cells, (x0, y0), resolution)

def _longest_run(free_cells: list) -> int:
    best = current = 0
    for free in free_cells:
        current = current + 1 if free else 0
        best = max(best, current)
    return best

def _door(connection: dict, rooms: dict):
    r = rooms[connection['origin_room']]
    rx, ry, rw, rh = (r['position_x'], r['position_y'], r['width'], r['height'])
    off = connection.get('wall_offset')
    wall = connection['wall_position']
    if wall in ('north', 'south'):
        cx = rx + (off if off is not None else rw / 2.0)
        cy = ry + rh if wall == 'north' else ry
        return ((cx, cy), (1, 0), (0, 1 if wall == 'north' else -1))
    cy = ry + (off if off is not None else rh / 2.0)
    cx = rx + rw if wall == 'east' else rx
    return ((cx, cy), (0, 1), (1 if wall == 'east' else -1, 0))

def connection_status(map_data: dict, grid: Grid, wheelchair_width: float, min_width: float, inset: float=0.25) -> dict:
    rooms = {r['name']: r for r in map_data['rooms']}
    statuses = {}
    for connection in map_data.get('connections', []):
        if connection['origin_room'] not in rooms:
            continue
        (cx, cy), (ax, ay), (nx, ny) = _door(connection, rooms)
        res = grid.resolution
        passages = np.arange(-connection['width'] / 2.0, connection['width'] / 2.0 + 1e-09, res)
        widths = []
        for side in (-inset, inset):
            free_cells = [grid.value(cx + t * ax + side * nx, cy + t * ay + side * ny) != OCCUPIED for t in passages]
            widths.append(_longest_run(free_cells) * res)
        width = min(widths)
        status = 'passable' if width >= wheelchair_width else 'restricted' if width >= min_width else 'blocked'
        key = f"{connection['origin_room']}->{connection['destination_room']}"
        statuses[key] = {'free_width': round(float(width), 2), 'status': status}
    return statuses

def navigability_summary(map_data: dict, pending, wheelchair: dict, cfg: dict) -> dict:
    grid = build_grid(map_data, cfg['grid_resolution'], pending)
    free_cells = int((grid.cells == FREE).sum())
    occupied_cells = int((grid.cells == OCCUPIED).sum())
    cell = cfg['grid_resolution'] ** 2
    return {'free_area_m2': round(free_cells * cell, 2), 'occupied_area_m2': round(occupied_cells * cell, 2), 'connections': connection_status(map_data, grid, wheelchair['width'], cfg['min_passage_width'])}
