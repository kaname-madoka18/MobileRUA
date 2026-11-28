"""Native collision queries with independent loss and feasibility scenes."""
from dataclasses import replace
import torch

from curobo._src.geom.collision.collision_scene import SceneCollision


class TargetCollisionScene(SceneCollision):
    def __init__(self, config, exclusion):
        self._scene_config = config
        self.full = SceneCollision.from_config(replace(config, scene_model=self.owned_scene(config.scene_model)))
        super().__init__(data=self.full.data, checker=self.full.checker,
            device_cfg=self.full.device_cfg, scene_model=self.full.scene_model)
        self.exclusion = exclusion
        self.constraint = self.full
        self._constraint_cache = None
        self.world_sphere_mask = None
        self.exclusion_affects_loss = False

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, 'full'), name)

    @staticmethod
    def owned_scene(scene):
        if isinstance(scene, list):
            return [TargetCollisionScene.owned_scene(value) for value in scene]
        if scene is None:
            return None
        # Native model loading clears its previous borrowed tensor storage.
        # Each solver owns a copy so reloading cannot erase the source ESDF.
        return replace(scene, objects=None, voxel=None if scene.voxel is None else [v.clone() for v in scene.voxel])

    def load_collision_model(self, scene_model, env_idx=0):
        self.full.load_collision_model(self.owned_scene(scene_model), env_idx)
        self.scene_model = scene_model
        # A new world cannot inherit a previous request's frozen exclusions.
        self.constraint = self.full

    def load_constraint_model(self, scene_model=None):
        """Change native binary feasibility queries, preserving loss/gradients."""
        if scene_model is None:
            self.constraint = self.full
            return
        owned = self.owned_scene(scene_model)
        if self._constraint_cache is None:
            self._constraint_cache = SceneCollision.from_config(
                replace(self._scene_config, scene_model=owned))
        else:
            self._constraint_cache.load_collision_model(owned)
        self.constraint = self._constraint_cache

    def _query(self, method, state, collision_buffer, *args, **kwargs):
        # V2-Fast can reduce all spheres inside the native kernel. Apply our
        # per-sphere masks before that reduction; broadcasting an already
        # reduced cost would assign an exempt contact to unrelated spheres.
        args=list(args)
        sum_index=6 if 'swept' in method else 4
        loss_index=sum_index-1
        summed=args[sum_index] if len(args)>sum_index else kwargs.pop('sum_distance',False)
        if len(args)>sum_index:args[sum_index]=False
        else:kwargs['sum_distance']=False
        # Native kernels must propagate the per-sphere output mask backward.
        if len(args)>loss_index:args[loss_index]=True
        else:kwargs['return_loss']=True
        scene = self.constraint if method.endswith('sphere_collision') else self.full
        full = getattr(scene, method)(state, collision_buffer, *args, **kwargs)
        if self.world_sphere_mask is not None:
            full = torch.where(self.world_sphere_mask, full, torch.zeros_like(full))
        # Public reach restores Friday's target mask for loss and feasibility.
        # Other planners retain their independent full-loss/constraint scenes.
        if (method.endswith('sphere_collision') or self.exclusion_affects_loss) and self.exclusion is not None:
            full=self.exclusion.world_cost(state, full, swept='swept' in method)
        return full.sum(dim=-1,keepdim=True) if summed else full

    def get_sphere_distance(self, *args, **kwargs):
        return self._query('get_sphere_distance', *args, **kwargs)

    def get_sphere_collision(self, *args, **kwargs):
        return self._query('get_sphere_collision', *args, **kwargs)

    def get_swept_sphere_distance(self, *args, **kwargs):
        return self._query('get_swept_sphere_distance', *args, **kwargs)

    def get_swept_sphere_collision(self, *args, **kwargs):
        return self._query('get_swept_sphere_collision', *args, **kwargs)
