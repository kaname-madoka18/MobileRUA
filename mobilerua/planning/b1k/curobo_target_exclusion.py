"""Request-scoped fixed target exclusion; the observed world is intact."""
from mobilerua.manipulation.b1k.target_collision import exclusion_radius, mask_world_cost


class TargetCollisionExclusion:
    def __init__(self):
        self.value = None
        self._device_values = {}
        self._graph_values = {}
        self.report = dict(active=False)

    def update(self, value):
        exclusion = None
        if value is not None:
            arm = value['arm']
            if arm not in ('left', 'right'):
                raise ValueError('Invalid target exclusion arm')
            radius = exclusion_radius(value['radius'])
            if radius:
                exclusion = dict(value, arm=arm, radius=radius, center=list(value['center']))
        changed = exclusion != self.value
        self.value = exclusion
        if changed:
            self._device_values.clear()
            for values in self._graph_values.values():
                import torch
                values.copy_(torch.as_tensor(self._parameters(), device=values.device, dtype=values.dtype))
        self.report = (dict(active=False) if exclusion is None else dict(
            active=True, **exclusion, center_frame='map',
            follows_trajectory=False, full_sphere_containment=True,
            collision_scope='world_only', historical_map_modified=False))
        return changed

    def _parameters(self):
        # Negative radius disables exemption without a captured Python branch.
        return ([*self.value['center'], self.value['radius']]
            if self.value is not None else [0., 0., 0., -1.])

    def prepare_graph_inputs(self, device, dtype):
        """Keep mutable target parameters at addresses borrowed by native graphs."""
        import torch
        key = (torch.device(device), dtype)
        if key not in self._graph_values:
            self._graph_values[key] = torch.as_tensor(self._parameters(), device=device, dtype=dtype)

    def world_cost(self, state, full, *, swept=False):
        if self._graph_values:
            spheres = state.robot_spheres
            key = (spheres.device, spheres.dtype)
            self.prepare_graph_inputs(*key)
            values = self._graph_values[key]
            return mask_world_cost(state, full, dict(center=values[:3], radius=values[3]), swept=swept)
        if self.value is None:
            return full
        spheres = state.robot_spheres
        key = (spheres.device, spheres.dtype)
        value = self._device_values.get(key)
        if value is None:
            import torch
            # A request's map-space target is fixed throughout native IK and
            # TrajOpt. Upload it once instead of once per collision evaluation.
            value = dict(self.value, center=torch.as_tensor(self.value['center'],
                device=spheres.device, dtype=spheres.dtype))
            self._device_values[key] = value
        return mask_world_cost(state, full, value, swept=swept)
