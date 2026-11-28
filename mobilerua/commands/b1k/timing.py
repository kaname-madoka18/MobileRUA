"""A policy IPC request uses execution time, sharing the native budget pauses."""
import time


class RequestClock:
    def __init__(self, bridge, seconds, *, clock=time.monotonic):
        self.bridge=bridge;self.seconds=float(seconds);self.clock=clock
        self.started=clock();self.excluded_start=self.excluded()

    def excluded(self):
        clocks=[getattr(self.bridge,n,None) for n in ('task_budget_clock','episode_budget_clock')]
        return max((c.excluded_seconds for c in clocks if c is not None),default=0.)

    def remaining(self):
        active=self.clock()-self.started-max(0.,self.excluded()-self.excluded_start)
        return self.seconds-max(0.,active)
