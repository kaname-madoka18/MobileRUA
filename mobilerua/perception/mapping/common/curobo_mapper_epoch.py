"""Owner-scoped coordinate epochs for a single persistent native mapper."""
from __future__ import annotations


class MapperEpoch:
    def __init__(self, *, allow_unscoped_diagnostics=False):
        self.owner_id = None
        self.map_epoch = None
        self.allow_unscoped_diagnostics = bool(allow_unscoped_diagnostics)

    @staticmethod
    def _fields(request):
        owner = request.get('mapper_owner_id')
        epoch = request.get('map_epoch')
        if not isinstance(owner, str) or not owner or type(epoch) is not int or epoch < 0:
            raise ValueError('Mapper requires an owner ID and nonnegative integer map epoch')
        return owner, epoch

    def begin(self, request, reset):
        owner, epoch = self._fields(request)
        if self.owner_id is not None and owner != self.owner_id:
            raise ValueError('Foreign mapper owner cannot reset this map')
        if self.map_epoch is not None and epoch < self.map_epoch:
            raise ValueError('Obsolete mapper epoch cannot reset current geometry')
        changed = self.map_epoch is None or epoch > self.map_epoch
        if changed:
            # Commit the protocol state only after the native owner has cleared
            # all TSDF/history/cache state. The owner serializes this callback.
            reset()
            self.owner_id, self.map_epoch = owner, epoch
        return dict(mapper_owner_id=self.owner_id, map_epoch=self.map_epoch, epoch_reset=changed)

    def require(self, request):
        if (self.owner_id is None and self.allow_unscoped_diagnostics
                and 'mapper_owner_id' not in request and 'map_epoch' not in request):
            return
        owner, epoch = self._fields(request)
        if self.owner_id is None:
            raise ValueError('Mapper epoch must begin before applying observations')
        if owner != self.owner_id:
            raise ValueError('Foreign mapper owner cannot use this map')
        if epoch != self.map_epoch:
            raise ValueError('Mapper apply epoch does not match the active local frame')

    def session_reset(self):
        self.owner_id = self.map_epoch = None

    def metadata(self):
        return dict(mapper_owner_id=self.owner_id, map_epoch=self.map_epoch)
