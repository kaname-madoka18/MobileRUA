"""Bound resident solvers without destroying handles used by a planning request."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps


class SolverCache(OrderedDict):
    def __init__(self, maximum_entries, *, release, collect, maximum_large_entries=None):
        super().__init__()
        self.maximum_entries = maximum_entries
        self.maximum_large_entries = maximum_large_entries
        self.release = release
        self.collect = collect
        self.evictions = 0
        self._depth = 0
        self._pinned = set()
        self._large = set()

    def acquire(self, key, *, large=False):
        """Touch an existing solver or reserve space before constructing one."""
        if large:
            self._large.add(key)
        else:
            self._large.discard(key)
        if key in self:
            self.move_to_end(key)
        else:
            large_target = self.maximum_large_entries
            if large_target is not None and large:
                large_target -= 1
            self._trim(self.maximum_entries - 1, large_target=large_target)
        if self._depth:
            self._pinned.add(key)

    def _trim(self, target, *, large_target=None):
        removed = 0

        def evict(key):
            nonlocal removed
            solver = self.pop(key)
            self._large.discard(key)
            self.release(key, solver)
            self.evictions += 1
            removed += 1

        if large_target is None:
            large_target = self.maximum_large_entries
        if large_target is not None:
            large_count = sum(key in self._large for key in self)
            # Make room for a new large solver before constructing it. Prefer
            # evicting the old large profile over needlessly dropping an arm.
            for key in list(self):
                if large_count <= large_target:
                    break
                if key in self._large and key not in self._pinned:
                    evict(key)
                    large_count -= 1
        for key in list(self):
            if len(self) <= target:
                break
            if key in self._pinned:
                continue
            evict(key)
        if removed:
            self.collect()

    @contextmanager
    def request(self):
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if not self._depth:
                self._pinned.clear()
                # A single request may temporarily need more than the cache
                # limit for native fallbacks. Complete all of them first.
                self._trim(self.maximum_entries)
                self._large.intersection_update(self)


def planning_request(method):
    @wraps(method)
    def scoped(self, *args, **kwargs):
        with self.planners.request():
            return method(self, *args, **kwargs)
    return scoped
