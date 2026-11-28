"""Single-flight global planning, isolated from live collision/control RPCs."""
from concurrent.futures import Future
from threading import Thread
import copy
import time


def plan_route(client, request):
    """One generic base/body/endpoint planning chain over a frozen request."""
    began=time.perf_counter()
    # Native plan_cspace enables PRM from its second attempt. Keep the fast
    # first solve, then permit bounded graph seeding before leaving this branch.
    reply=client.call('base_plan',**request,max_candidates=1,max_attempts=3,
        allow_goal_adjustment=False)
    review_curve=reply.get('review_candidate')
    base={k:v for k,v in reply.items() if k not in ('poses','body_postures','review_candidate')}
    if reply['status']!='planned':
        reply=client.call('body_plan',**request,max_candidates=1,max_attempts=2)
        if reply.get('review_candidate')is not None:review_curve=reply['review_candidate']
        reply['base_attempt']=base
        if reply['status']!='planned':
            body={k:v for k,v in reply.items() if k not in ('poses','body_postures','review_candidate')}
            reply=client.call('base_plan',**request,max_candidates=2,max_attempts=3,
                allow_goal_adjustment=True)
            reply['body_attempt']=body
    if reply['status']!='planned'and request.get('include_review_candidate'):
        from mobilerua.planning.b1k.common.curobo_candidate import retain_candidate
        retain_candidate(reply,review_curve)
    reply['planning_chain_seconds']=time.perf_counter()-began
    return reply


class AsyncRoutePlanner:
    """The owner polls a future; only this thread uses the separate client.

    Initialization is lazy and happens once before submission. No navigator,
    simulator, live map or controller client is accessed from the thread.
    """
    def __init__(self, client_factory, *, release_after_plan=False):
        self.factory=client_factory;self.client=None
        self.future=None;self.thread=None;self.closed=False
        self.release_after_plan=bool(release_after_plan)

    def submit(self, snapshot, request):
        if self.closed:raise RuntimeError('Route planner is closed')
        if self.future is not None and not self.future.done():
            raise RuntimeError('Global planning already has a request in flight')
        if self.client is None:self.client=self.factory()
        snapshot=copy.deepcopy(snapshot);request=copy.deepcopy(request)
        future=Future();self.future=future
        def work():
            if not future.set_running_or_notify_cancel():return
            try:
                self.client.call('update_world',**snapshot)
                result=plan_route(self.client,request)
                if self.release_after_plan:
                    began=time.perf_counter()
                    cleanup=self.client.call('release_route_planners')
                    result['resource_cleanup']=dict(cleanup,seconds=time.perf_counter()-began)
            except BaseException as error:
                if self.release_after_plan:
                    # A failed transport cannot safely accept a cleanup RPC.
                    # Drop that owned client before the next explicit request.
                    client=self.client;self.client=None
                    if client is not None:
                        try:client.close()
                        except BaseException as cleanup_error:
                            error.add_note(f'Route client cleanup failed: {cleanup_error!r}')
                future.set_exception(error)
            else:future.set_result(result)
        self.thread=Thread(target=work,name='curobo-global-route',daemon=True)
        self.thread.start()
        return future

    def close(self):
        if self.closed:return
        self.closed=True
        if self.client is not None:self.client.close()
        if self.thread is not None:
            self.thread.join(3.)
            if self.thread.is_alive():raise RuntimeError('Global planning RPC did not close')
