"""The shared, continuous coordinate transform for semantic BEV and operator goals."""
import math

import numpy as np


def viewport(grid, pose, size=720):
    # Only the two bounding intervals are needed. Avoid allocating an
    # N-by-2 coordinate array for every known cell on each live display frame.
    known = grid.grid > 0
    rows = np.flatnonzero(known.any(axis=1))
    cols = np.flatnonzero(known.any(axis=0))
    anchor = grid.cells(pose[:2])
    if len(rows):
        low = np.minimum([cols[0], rows[0]], anchor) - 12
        high = np.maximum([cols[-1], rows[-1]], anchor) + 12
    else:
        low, high = anchor - 30, anchor + 30
    span = min(grid.config.cells, max(60, int(max(high - low)) + 1))
    low = np.clip(np.floor((low + high - span) / 2).astype(int), 0, grid.config.cells - span)
    origin = np.asarray(grid.origin, float)
    minimum = origin + low * grid.config.resolution
    maximum = minimum + span * grid.config.resolution
    return {'width': int(size), 'height': int(size), 'origin': origin.tolist(),
            'resolution': float(grid.config.resolution), 'low_cell': low.tolist(), 'span': int(span),
            'bounds': {'x_min': float(minimum[0]), 'x_max': float(maximum[0]),
                       'y_min': float(minimum[1]), 'y_max': float(maximum[1])},
            'metres_per_pixel': float(span * grid.config.resolution / size),
            'axes': '+x right, +y up',
            'pixel_coordinates': 'continuous image edges; (0,0) is top-left'}


def pixel_to_map(view, point):
    u, v = map(float, point)
    bounds = view['bounds']
    return [bounds['x_min'] + u / view['width'] * (bounds['x_max'] - bounds['x_min']),
            bounds['y_max'] - v / view['height'] * (bounds['y_max'] - bounds['y_min'])]


def map_to_pixel(view, point):
    x, y = map(float, point[:2])
    bounds = view['bounds']
    return [(x - bounds['x_min']) / (bounds['x_max'] - bounds['x_min']) * view['width'],
            (bounds['y_max'] - y) / (bounds['y_max'] - bounds['y_min']) * view['height']]


def arrow_goal(view, tail, head, minimum_pixels=8.):
    points = [list(map(float, p)) for p in (tail, head)]
    if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points):
        raise ValueError('Arrow must contain finite pixel coordinates')
    if any(not (0 <= p[0] < view['width'] and 0 <= p[1] < view['height']) for p in points):
        raise ValueError('Arrow lies outside the selected BEV frame')
    if math.dist(*points) < minimum_pixels:
        raise ValueError('Drag at least 8 image pixels to specify a heading')
    start, end = (pixel_to_map(view, p) for p in points)
    return {'x': start[0], 'y': start[1], 'yaw': math.atan2(end[1] - start[1], end[0] - start[0])}
