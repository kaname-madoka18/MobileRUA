"""CPU wall-time diagnostics without CUDA synchronization or solver changes."""
import time


def timed_call(timings, name, function, *args, **kwargs):
    began=time.perf_counter()
    try:return function(*args,**kwargs)
    finally:timings[name]=timings.get(name,0.)+time.perf_counter()-began


def finish_plan_timing(reply, timings, began):
    child=reply.get('planning_timing')
    if child is not None and child is not timings:
        timings['returned_candidate_timing']=child
    timings['total_seconds']=time.perf_counter()-began
    timings['timing_scope']='inclusive CPU wall time; recursive candidates are nested; no extra CUDA synchronization'
    reply['planning_timing']=timings
    return reply
