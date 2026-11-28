"""Official query/physics wall-time accounting, independent of simulation ticks."""
import math
import time


DEFAULT_QUERY_LIMIT_SECONDS = 1800


class EvaluationClock:
    def __init__(self, seconds, *, environments=1, query_limit=DEFAULT_QUERY_LIMIT_SECONDS, clock=time.monotonic):
        if not math.isfinite(seconds) or seconds<=0 or query_limit<=0 or not math.isfinite(query_limit):
            raise ValueError('Evaluation and query budgets must be positive and finite')
        if isinstance(environments,bool) or not isinstance(environments,int) or environments<1:
            raise ValueError('The original environment count must be a positive integer')
        self.seconds=float(seconds);self.environments=environments
        self.query_limit=float(query_limit);self.clock=clock;self.created=clock()
        self.queries=0;self.steps=0;self.policy_seconds=0.;self.simulator_seconds=0.
        self.first_query_seconds=0.;self.phase=None;self.started=None
        self.failure_reason=None;self.finished=None

    @property
    def accounted_seconds(self):
        value=self.policy_seconds+self.simulator_seconds/self.environments
        if self.phase=='query':value+=max(0.,self.clock()-self.started)
        elif self.phase=='step':value+=max(0.,self.clock()-self.started)/self.environments
        return value

    @property
    def deadline(self):
        if self.finished is not None:return math.inf
        if self.failure_reason or self.accounted_seconds>=self.seconds:return -math.inf
        if self.phase=='first_query':return self.started+self.query_limit
        if self.phase=='query':
            return min(self.started+self.query_limit,
                self.started+self.seconds-self.policy_seconds-self.simulator_seconds/self.environments)
        if self.phase=='step':
            return self.started+(self.seconds-self.policy_seconds-self.simulator_seconds/self.environments)*self.environments
        return math.inf

    @property
    def expired(self):
        return bool(self.failure_reason or self.accounted_seconds>=self.seconds or
            self.phase in ('first_query','query') and self.clock()>=self.deadline)

    def begin_query(self):
        self._begin('first_query' if self.queries==0 else 'query')

    def _begin(self, phase):
        if self.phase is not None or self.finished is not None:raise RuntimeError('Evaluation phase overlaps or is closed')
        self.phase=phase;self.started=self.clock()

    def end_query(self):
        if self.phase not in ('first_query','query'):raise RuntimeError('No policy query is active')
        duration=max(0.,self.clock()-self.started)
        if self.clock()>=self.deadline:
            self.failure_reason=('first_query_timeout' if self.phase=='first_query' else
                'query_timeout' if duration>=self.query_limit else 'episode_wall_budget')
        if self.phase=='first_query':self.first_query_seconds=duration
        else:self.policy_seconds+=duration
        self.queries+=1;self.phase=None;self.started=None

    def begin_step(self):
        self._begin('step')

    def end_step(self):
        if self.phase!='step':raise RuntimeError('No simulator step is active')
        self.simulator_seconds+=max(0.,self.clock()-self.started)
        self.steps+=1;self.phase=None;self.started=None
        if self.accounted_seconds>=self.seconds:self.failure_reason='episode_wall_budget'

    def finish(self):
        if self.phase is not None:raise RuntimeError('Cannot finalize an active evaluation phase')
        if self.finished is None:self.finished=self.clock()

    def report(self):
        return dict(protocol='official_query_and_simulator_wall_v1',budget_seconds=self.seconds,
            accounted_wall_seconds=self.accounted_seconds,
            policy_query_wall_seconds=self.policy_seconds,
            simulator_step_wall_seconds=self.simulator_seconds,
            simulator_step_charged_seconds=self.simulator_seconds/self.environments,
            first_query_excluded_seconds=self.first_query_seconds,
            initialization_and_first_query_excluded=True,
            fixed_environment_count=self.environments,query_limit_seconds=self.query_limit,
            query_count=self.queries,simulator_step_calls_accounted=self.steps,
            remaining_seconds=max(0.,self.seconds-self.accounted_seconds),
            expired=self.expired,failure_reason=self.failure_reason,
            phase=self.phase,reported_at_monotonic=self.clock(),
            collection_wall_seconds=(self.finished if self.finished is not None else self.clock())-self.created)
