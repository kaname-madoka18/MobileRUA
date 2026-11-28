"""Bounded CUDA storage for sealed native-TSDF voxel submaps.

The native Mapper owns integration. This table retains its observed voxel
output, not RGB-D, and resolves overlapping evidence by observation time.
Sealed geometry moves rigidly with retained ORB capture anchors. Clear evidence
in an open window is reversible until that window is sealed, so replaying its
corrected depths cannot resurrect a removed surface or erase unrelated history.
"""
from __future__ import annotations

import math

import numpy as np
import torch


class SubmapCapacityError(RuntimeError):
    pass


def voxel_codes(keys):
    shifted = keys + (1 << 20)
    if bool(((shifted < 0) | (shifted >= (1 << 21))).any()):
        raise ValueError('Submap coordinates exceed the signed 21-bit voxel range')
    return (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]


def latest_rows(tables):
    """GPU last-observation merge; occupied wins a same-timestamp tie."""
    tables = [t for t in tables if len(t['keys'])]
    if not tables:
        return None
    if len(tables) == 1:
        rows = tables[0]
    else:
        rows = {k: torch.cat([t[k] for t in tables]) for k in tables[0]}
    codes = voxel_codes(rows['keys'])
    order = torch.argsort(rows['step'] * 4 + rows['state'].long(), stable=True)
    order = order[torch.argsort(codes[order], stable=True)]
    sorted_codes = codes[order]
    last = torch.ones(len(order), dtype=torch.bool, device=order.device)
    last[:-1] = sorted_codes[:-1] != sorted_codes[1:]
    take = order[last]
    return {k: v[take] for k, v in rows.items()}


class VoxelSubmaps:
    def __init__(self, *, device, resolution=.05, max_voxels=1_000_000,
                 max_bytes=512 * 1024**2, max_anchors=32):
        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError('Submap resolution must be positive and finite')
        for value in (max_voxels, max_bytes, max_anchors):
            if isinstance(value, bool) or int(value) != value or value <= 0:
                raise ValueError('Submap capacity limits must be positive integers')
        self.device, self.resolution = torch.device(device), float(resolution)
        self.max_voxels, self.max_bytes, self.max_anchors = int(max_voxels), int(max_bytes), int(max_anchors)
        self.reset()

    def _empty(self):
        return {name: torch.empty((0, *shape), dtype=dtype, device=self.device)
                for name, shape, dtype in (
                    ('keys', (3,), torch.int64), ('state', (), torch.uint8),
                    ('low', (), torch.float32), ('high', (), torch.float32),
                    ('sources', (3,), torch.int64), ('step', (), torch.int64),
                    ('anchor', (), torch.int64), ('local', (3,), torch.float64),
                    ('local_low', (3,), torch.float64), ('local_high', (3,), torch.float64))}

    def reset(self):
        self.data, self.clears = self._empty(), self._empty()
        self.anchors = {}
        self.sealed_windows = 0
        self.merged_anchors = 0

    @staticmethod
    def bytes(rows):
        return sum(v.numel() * v.element_size() for v in rows.values())

    def _check(self, data, clears):
        count = len(data['keys'])
        size = self.bytes(data) + self.bytes(clears)
        if count > self.max_voxels or len(clears['keys']) > self.max_voxels or size > self.max_bytes:
            raise SubmapCapacityError(
                f'Sealed voxel map capacity reached ({count} voxels, {size} bytes); '
                'retain the existing map and pause navigation until reset or capacity is increased')

    def anchored(self, rows, anchor, camera):
        camera = torch.as_tensor(camera, dtype=torch.float64, device=self.device)
        center = (rows['keys'].double() + .5) * self.resolution
        low, high = center.clone(), center.clone()
        low[:, 2], high[:, 2] = rows['low'].double(), rows['high'].double()
        out = dict(rows)
        out['anchor'] = torch.full((len(center),), int(anchor), dtype=torch.int64, device=self.device)
        for name, points in (('local', center), ('local_low', low), ('local_high', high)):
            out[name] = (points - camera[:3, 3]) @ camera[:3, :3]
        return out

    def observe_clear(self, keys, sources, *, step, capture_index, anchor, camera):
        """Record proven free space, without mutating the sealed baseline."""
        if not len(keys):
            return
        sources = sources.long().clone()
        sources[:, 1:] = sources[:, :2].clone()
        sources[:, 0] = int(capture_index)
        n = len(keys)
        rows = dict(keys=keys.long(), state=torch.ones(n, dtype=torch.uint8, device=self.device),
                    low=torch.full((n,), float('nan'), device=self.device),
                    high=torch.full((n,), float('nan'), device=self.device), sources=sources,
                    step=torch.full((n,), int(step), dtype=torch.int64, device=self.device))
        rows = self.anchored(rows, anchor, camera)
        merged = latest_rows((self.clears, rows))
        self._check(self.data, merged)
        self.anchors[int(anchor)] = np.asarray(camera, dtype=np.float64).copy()
        self.clears = merged

    def clear_replay(self):
        self.clears = self._empty()
        self._prune_anchors()

    def combined(self, active=None):
        # Sealed and clear tables are already sorted and unique. Avoid sorting
        # a whole old map again when no reversible clear overlay is present.
        if not len(self.clears['keys']):
            base = self.data if len(self.data['keys']) else None
        elif not len(self.data['keys']):
            base = self.clears
        else:
            base = latest_rows((self.data, self.clears))
        if active is None or not len(active['keys']):
            return self._empty() if base is None else base
        if active is not None and len(active['keys']) and base is not None:
            # A native ray-free value alone must not erase a sealed obstacle.
            # Only the explicit same-capture nine-depth visibility test may
            # authorize that transition, through the reversible clear table.
            old_codes = voxel_codes(base['keys'])
            new_codes = voxel_codes(active['keys'])
            at = torch.searchsorted(old_codes, new_codes)
            safe = at.clamp_max(len(old_codes) - 1)
            conflict = ((at < len(old_codes)) & (old_codes[safe] == new_codes)
                        & (base['state'][safe] == 2) & (active['state'] == 1))
            active = {k: v[~conflict] for k, v in active.items()}
        merged = latest_rows([t for t in (base, active) if t is not None])
        return self._empty() if merged is None else merged

    def seal(self, active, anchor, camera):
        active = self.anchored(active, anchor, camera)
        merged = self.combined(active)
        self._check(merged, self._empty())
        self.data, self.clears = merged, self._empty()
        self.anchors[int(anchor)] = np.asarray(camera, dtype=np.float64).copy()
        self.sealed_windows += 1
        self._prune_anchors()
        self._compact_anchors()

    def _prune_anchors(self):
        used = set(torch.cat((self.data['anchor'], self.clears['anchor'])).unique().cpu().tolist())
        self.anchors = {i: p for i, p in self.anchors.items() if i in used}

    def _compact_anchors(self):
        # Merge old submaps into a nearby retained anchor without deleting a
        # single voxel. Later loop closure uses the representative's rigid pose.
        while len(self.anchors) > self.max_anchors:
            old = min(self.anchors)
            target = min((i for i in self.anchors if i != old),
                         key=lambda i: np.linalg.norm(self.anchors[i][:3, 3] - self.anchors[old][:3, 3]))
            a = torch.as_tensor(self.anchors[old], dtype=torch.float64, device=self.device)
            b = torch.as_tensor(self.anchors[target], dtype=torch.float64, device=self.device)
            for table in (self.data, self.clears):
                at = table['anchor'] == old
                for name in ('local', 'local_low', 'local_high'):
                    world = table[name][at] @ a[:3, :3].T + a[:3, 3]
                    table[name][at] = (world - b[:3, 3]) @ b[:3, :3]
                table['anchor'][at] = target
            del self.anchors[old]
            self.merged_anchors += 1

    def correct(self, poses):
        changed = 0
        for index, pose in poses.items():
            if index not in self.anchors:
                continue
            matrix = torch.as_tensor(pose, dtype=torch.float64, device=self.device)
            for table in (self.data, self.clears):
                at = table['anchor'] == index
                if not bool(at.any()):
                    continue
                world = table['local'][at] @ matrix[:3, :3].T + matrix[:3, 3]
                # Values numerically on a grid boundary keep their intended
                # cell. Centers are normally half a voxel from that boundary.
                table['keys'][at] = torch.floor(world / self.resolution + 1e-9).long()
                lo = table['local_low'][at] @ matrix[:3, :3].T + matrix[:3, 3]
                hi = table['local_high'][at] @ matrix[:3, :3].T + matrix[:3, 3]
                table['low'][at] = torch.minimum(lo[:, 2], hi[:, 2]).float()
                table['high'][at] = torch.maximum(lo[:, 2], hi[:, 2]).float()
            self.anchors[index] = np.asarray(pose, dtype=np.float64).copy()
            changed += 1
        if changed:
            for name in ('data', 'clears'):
                table = getattr(self, name)
                if len(table['keys']):
                    setattr(self, name, latest_rows((table,)))
            self._prune_anchors()
        return changed

    def capture_indices(self):
        values = [self.data['sources'].reshape(-1), self.clears['sources'].reshape(-1),
                  self.data['anchor'], self.clears['anchor']]
        ids = torch.cat(values).unique()
        return set(ids[ids >= 0].cpu().tolist())

    def report(self):
        return dict(sealed_windows=self.sealed_windows, sealed_submap_anchors=len(self.data['anchor'].unique()),
                    merged_submap_anchors=self.merged_anchors,
                    sealed_voxels=len(self.data['keys']), pending_free_voxels=len(self.clears['keys']),
                    sealed_voxel_bytes=self.bytes(self.data) + self.bytes(self.clears),
                    sealed_voxel_budget_bytes=self.max_bytes, sealed_voxel_limit=self.max_voxels,
                    sealed_submap_anchor_limit=self.max_anchors)
