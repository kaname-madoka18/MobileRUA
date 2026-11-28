"""Monotonic execution budgets with explicitly excluded controller wait intervals."""
import math
import time


class ExecutionBudget:
    def __init__(self, seconds, *, start=None, clock=time.monotonic):
        if not math.isfinite(seconds) or seconds<=0:raise ValueError('Budget seconds must be positive')
        self.seconds=float(seconds);self.clock=clock
        self.start=clock() if start is None else float(start)
        self.excluded=0.;self.paused_at=None

    @property
    def excluded_seconds(self):
        return self.excluded+(0. if self.paused_at is None else max(0.,self.clock()-self.paused_at))

    @property
    def deadline(self):return self.start+self.seconds+self.excluded_seconds

    def pause(self):
        if self.paused_at is not None:raise RuntimeError('Budget already paused')
        self.paused_at=self.clock()

    def resume(self):
        if self.paused_at is None:raise RuntimeError('Budget is not paused')
        self.excluded+=max(0.,self.clock()-self.paused_at);self.paused_at=None

    def report(self):
        wall=max(0.,self.clock()-self.start);excluded=self.excluded_seconds
        return dict(budget_seconds=self.seconds,wall_seconds=wall,excluded_controller_wait_seconds=excluded,
                    execution_seconds=max(0.,wall-excluded),paused_at_monotonic=self.paused_at,
                    reported_at_monotonic=self.clock(),deadline_monotonic=self.deadline)


def effective_deadline(bridge):
    clocks=[getattr(bridge,name,None) for name in ('task_budget_clock','episode_budget_clock')]
    clocks=[c for c in clocks if c is not None]
    deadlines=[c.deadline for c in clocks] or [bridge.deadline]
    official=getattr(bridge,'official_evaluation_clock',None)
    if official is not None:deadlines.append(official.deadline)
    return min(deadlines)


def worker_execution_seconds(wall_seconds, budget_report):
    """Supervisor watchdog uses the same exclusion, including an ongoing pause."""
    report=budget_report or {}
    excluded=float(report.get('excluded_controller_wait_seconds',0.))
    if report.get('paused_at_monotonic') is not None:
        now=time.monotonic();reported=float(report.get('reported_at_monotonic',now))
        paused=float(report['paused_at_monotonic']);limit=float(report.get('controller_wait_limit_seconds',3600))
        if report.get('controller_request_timeout_clock')=='execution':
            excluded+=max(0.,now-reported)
        else:
            # Other controller modes retain their wall-clock watchdog.
            excluded+=max(0.,min(now-paused,limit)-min(reported-paused,limit))
    return max(0.,float(wall_seconds)-excluded)
