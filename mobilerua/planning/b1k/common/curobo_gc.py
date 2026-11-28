"""Limit repeated GC scans to objects created after an owned worker starts."""
import gc
import time


class StartupHeapGCFreeze:
    """Freeze the startup heap before constructing any native solver graphs.

    Explicit native collections still visit every later object, including
    discarded CUDA graphs. This scope belongs to an isolated worker process;
    it must not freeze a host that already owns per-request solver state.
    Existing freezes belong to the caller and are left untouched.
    """

    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self._owned = False
        self.report = dict(enabled=self.enabled, owned=False)

    def __enter__(self):
        began = time.perf_counter()
        try:
            previous = gc.get_freeze_count()
            self.report['previous_frozen_objects'] = previous
            if self.enabled and previous == 0:
                gc.collect()
                gc.freeze()
                self._owned = True
            self.report.update(owned=self._owned, frozen_objects=gc.get_freeze_count())
        except Exception as error:
            # An optional runtime optimization cannot reject a planning request.
            self.report['setup_error'] = repr(error)
        self.report['setup_seconds'] = time.perf_counter() - began
        return self

    def __exit__(self, *exception):
        if self._owned:
            began = time.perf_counter()
            try:
                gc.unfreeze()
                self._owned = False
                gc.collect()
                self.report.update(restored=True, final_frozen_objects=gc.get_freeze_count())
            except Exception as error:
                self.report['cleanup_error'] = repr(error)
            self.report['cleanup_seconds'] = time.perf_counter() - began
        return False
