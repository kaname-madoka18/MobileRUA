"""Project occupied boxes intersecting a height interval onto a grid plane."""
import torch


def height_projection_keys(keys, resolution, height_range, plane_key):
    low, high = height_range
    height = keys[:, 2] * resolution
    xy = torch.unique(keys[(height + resolution > low) & (height < high), :2], dim=0)
    return torch.cat((xy, torch.full((len(xy), 1), plane_key,
        device=keys.device, dtype=keys.dtype)), dim=1)
