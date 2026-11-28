"""Coordinates of the public vertically flipped RAB navigation PNG.

The caller supplies only published map metadata. This adapter never loads a
private height grid, fills unknown cells or interprets colors as collision truth.
"""
from dataclasses import dataclass
import math
import numpy as np
from mobilerua.envs.rab.profile import MAP_PIXELS_PER_CELL


@dataclass(frozen=True)
class PublicMapCoordinates:
    origin_xy: tuple[float, float]
    resolution_m: float
    shape_cells: tuple[int, int]

    def __post_init__(self):
        if (np.asarray(self.origin_xy).shape != (2,) or not np.isfinite(self.origin_xy).all()
                or not np.isfinite(self.resolution_m) or self.resolution_m <= 0
                or len(self.shape_cells) != 2
                or any(type(value) is not int or value <= 0 for value in self.shape_cells)):
            raise ValueError('Expected explicit public origin, resolution and positive map shape')

    def pixel_to_map(self, row, col):
        h, w = self.shape_cells
        scale = MAP_PIXELS_PER_CELL
        if not np.isfinite([row, col]).all() or not (0 <= row < h * scale and 0 <= col < w * scale):
            raise ValueError('Pixel outside the public map image')
        x = self.origin_xy[0] + col * self.resolution_m / scale
        y = self.origin_xy[1] + h * self.resolution_m - row * self.resolution_m / scale
        return np.array([x, y])

    def map_to_pixel(self, xy):
        xy = np.asarray(xy, float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('Expected finite map XY')
        col = (xy[0] - self.origin_xy[0]) / self.resolution_m * MAP_PIXELS_PER_CELL
        row = (self.shape_cells[0] - (xy[1] - self.origin_xy[1]) / self.resolution_m) * MAP_PIXELS_PER_CELL
        return np.array([row, col])

    @staticmethod
    def arrow_yaw(start_row_col, end_row_col):
        delta = np.asarray(end_row_col, float) - np.asarray(start_row_col, float)
        if delta.shape != (2,) or not np.isfinite(delta).all() or not np.any(delta):
            raise ValueError('Expected two distinct finite map pixels')
        return math.atan2(-delta[0], delta[1])
