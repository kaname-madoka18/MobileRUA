"""Request-scoped escape from measured native self-collision."""
from copy import copy

import torch


def _recovery_chunk(pair_distance, initial_pairs, cleared_before=None, *, terminal=True):
    """Carry first-clear history across bounded batches of trajectory samples."""
    depth = pair_distance.clamp_min(0.)
    cleared = (pair_distance <= 0.).cumsum(dim=1, dtype=torch.int32) > 0
    if cleared_before is not None:
        cleared |= cleared_before[:, None]
    exempt = initial_pairs[None, None] & ~cleared
    violations = torch.where(exempt, torch.zeros_like(depth), depth)
    if terminal:
        # Chunk boundaries are intermediate samples, not strict endpoints.
        violations = torch.cat((violations[:, :-1], depth[:, -1:]), dim=1)
    return violations.amax(-1, keepdim=True), cleared[:, -1].clone()


def recovery_violations(pair_distance, initial_pairs):
    """Allow initial contiguous contact; new/re-entered/terminal contact is strict."""
    return _recovery_chunk(pair_distance, initial_pairs)[0]


class StartSelfCollisionConstraint:
    """Use cuRobo's own per-pair CUDA distances in trajectory metrics only."""

    def __init__(self, original, *, chunk_steps=64):
        from curobo._src.cost.cost_self_collision import SelfCollisionCost
        config = copy(original.config)
        config.store_pair_distance = True
        self.original = original
        self.native = SelfCollisionCost(config)
        self.active = False
        self.initial_pairs = None
        self.chunk_steps = chunk_steps

    def __getattr__(self, name):
        return getattr(self.original, name)

    @torch.no_grad()
    def capture(self, spheres):
        self.native.setup_batch_tensors(1, 1)
        self.native.forward(spheres.reshape(1, 1, -1, 4))
        self.initial_pairs = self.native._pair_distance[0, 0].gt(0.).clone()
        self.active = bool(self.initial_pairs.any())
        # A warm dense rollout must not recreate the full all-pair buffer.
        # The next metrics call allocates only a bounded slice.
        return int(self.initial_pairs.sum())

    def setup_batch_tensors(self, batch_size, horizon):
        self.original.setup_batch_tensors(batch_size, horizon)
        if self.active:
            self.native.setup_batch_tensors(batch_size, min(horizon, self.chunk_steps))

    def forward(self, robot_spheres):
        if not self.active:
            return self.original.forward(robot_spheres)
        # Keep the identical native kernel, pair list and returned values.
        # Only batch time slices; carry clearance history per seed so an
        # original overlap cannot become exempt again after first clearing.
        batch, horizon = robot_spheres.shape[:2]
        cleared = None
        chunks = []
        for start in range(0, horizon, self.chunk_steps):
            end = min(start + self.chunk_steps, horizon)
            self.native.setup_batch_tensors(batch, end - start)
            cost = self.native.forward(robot_spheres[:, start:end].contiguous())
            violation, cleared = _recovery_chunk(self.native._pair_distance,
                self.initial_pairs, cleared, terminal=end == horizon)
            # Materialize output before the native scratch buffer is reused.
            chunks.append(torch.where(violation > 0., cost, torch.zeros_like(cost)))
        return torch.cat(chunks, dim=1)


@torch.no_grad()
def configure_start_self_recovery(planner, current, *, enabled=True):
    """Refresh only native trajectory feasibility; all optimizer losses stay intact.

    IK configurations and PRM nodes remain strict. Both coarse trajectory and
    exported interpolated-trajectory metrics use the same native-pair rule.
    A cached planner is rebound on every request and cannot retain exemptions.
    """
    spheres = planner.compute_kinematics(current).robot_spheres
    solver = planner.trajopt_solver
    rollouts = [solver.core.metrics_rollout, *solver.core.additional_metrics_rollouts.values()]
    roles = []
    for rollout in rollouts:
        manager = rollout.metrics_constraint_manager
        if manager is None:
            continue
        original = manager.get_cost('self_collision')
        if original is None:
            continue
        if not isinstance(original, StartSelfCollisionConstraint):
            original = StartSelfCollisionConstraint(original)
            manager.costs['self_collision'] = original
        count = original.capture(spheres) if enabled else 0
        if not enabled:
            original.active = False
        roles.append(dict(rollout=rollout.rollout_instance_name, initial_pair_count=count))
    return dict(active=any(r['initial_pair_count'] for r in roles),
        initial_pair_count=max((r['initial_pair_count'] for r in roles), default=0),
        capture='measured_request_start_native_cuda_pairs',
        constraint_scope='native_trajopt_and_interpolated_trajectory',
        original_self_collision_loss=True, native_pair_geometry_unchanged=True,
        new_pairs_strict=True, existing_pairs_must_exit=True, terminal_self_collision_strict=True,
        exemption='initial_contiguous_contact_only', per_sample_monotonicity_required=False,
        world_collision_policy_unchanged=True, components=roles)
