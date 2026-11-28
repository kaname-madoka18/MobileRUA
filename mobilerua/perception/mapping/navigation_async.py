"""B1K capture and fusion orchestration."""
from concurrent.futures import Future
from threading import Lock, Thread
from queue import Empty, Queue
import copy
import time
from pathlib import Path
import numpy as np
from PIL import Image
from mobilerua.planning.navigation.common.navigation_async import floor_hypothesis

def freeze_observation(obs, *, geometry_source='vggt'):
    if geometry_source not in ('vggt','gt_depth'):
        raise ValueError('Unsupported navigation geometry source')
    excluded = () if geometry_source=='gt_depth' else ('head_depth','head_intrinsic')
    return {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v))
            for k, v in obs.items() if k not in excluded}


class _CaptureExecutor:
    """One persistent daemon owns model captures and their GPU context calls.

    SingleFlightMapping admits one future at a time; the queue only bridges
    control and worker threads. Closing never waits for a running model call.
    """
    def __init__(self):
        self._queue=Queue(maxsize=1)
        self._lock=Lock()
        self._closed=False
        self.thread=Thread(target=self._work,daemon=True,name='navigation-capture-io')
        self.thread.start()

    def submit(self,function,*args):
        with self._lock:
            if self._closed:raise RuntimeError('Capture executor is closed')
            future=Future()
            self._queue.put_nowait((future,function,args))
            return future

    def _work(self):
        while True:
            task=self._queue.get()
            if task is None:return
            future,function,args=task
            if not future.set_running_or_notify_cancel():continue
            try:result=function(*args)
            except BaseException as error:future.set_exception(error)
            else:future.set_result(result)

    def close(self):
        with self._lock:
            if self._closed:return
            self._closed=True
            while True:
                try:task=self._queue.get_nowait()
                except Empty:break
                task[0].cancel()
            self._queue.put_nowait(None)


class SingleFlightMapping:
    """Only this worker touches odometry after construction in async mode."""
    def __init__(self, odo, floor_client, directory, result_filter=None, floor_image_preparer=None,
                 geometry_source='vggt'):
        self.odo=odo;self.floor_client=floor_client;self.directory=Path(directory)
        self.future=None;self.pending=None;self.closed=False;self.result_filter=result_filter
        self.floor_image_preparer=floor_image_preparer
        if geometry_source not in ('vggt','gt_depth'):raise ValueError('Unsupported navigation geometry source')
        self.geometry_source=geometry_source
        self._capture_executor=_CaptureExecutor()
        self._close_lock=Lock()

    @property
    def busy(self):return self.future is not None

    def submit(self, capture):
        if self.busy or self.closed:return False
        self.future=self._capture_executor.submit(self._run,capture)
        return True

    def offer(self, capture):
        """Bounded latest-frame mailbox; simulation never waits for a model."""
        if self.closed:
            return 'closed', None
        if not self.busy:
            replaced = None if self.pending is None else self.pending['capture_step']
            self.pending = None
            self.submit(capture)
            return 'submitted', replaced
        replaced = None if self.pending is None else self.pending['capture_step']
        self.pending = capture
        return 'queued' if replaced is None else 'superseded', replaced

    def start_pending(self, prepare=None):
        if self.closed or self.busy or self.pending is None:
            return None
        capture, self.pending = self.pending, None
        if prepare is not None:
            capture = prepare(capture)
        self.submit(capture)
        return capture

    def take(self):
        if self.closed or self.future is None or not self.future.done():return None
        future=self.future;self.future=None
        return future.result()

    def _run(self,capture):
        started=time.monotonic();step=capture['capture_step'];obs=capture['obs']
        image=self.directory/'observations'/f'capture_{step:06d}_head.jpg'
        image.parent.mkdir(exist_ok=True)
        try:
            Image.fromarray(np.asarray(obs['head_rgb'],np.uint8)).save(image,quality=95)
            floor_errors=[]
            if self.geometry_source=='gt_depth':
                from mobilerua.perception.localization.b1k.gt_depth import validate_gt_geometry
                depth,k,confidence=validate_gt_geometry(obs)
                prepared=dict(depth=depth,intrinsic=k,confidence=confidence,metadata={'geometry_source':'gt_depth'})
                if self.result_filter is not None:
                    prepared=self.result_filter(capture,prepared)
                visibility=prepared.get('self_visibility')
                result=self.odo.update(image,step,capture['base_from_camera'],capture['prediction_map_from_base'],
                    gt_observation=obs,gt_pixel_mask=None if visibility is None else visibility['mask'])
                if visibility is not None:result=dict(result,self_visibility=visibility)
            elif self.floor_image_preparer is None:
                floor=self._launch(floor_hypothesis,self.floor_client,image,obs,step,self.directory)
                def provider():
                    try:return floor.result()
                    except Exception as e:
                        floor_errors.append(f'{type(e).__name__}: {e}')
                        return None,None
                ground_options={'ground_provider':provider}
            else:
                def provider_with_intrinsics(intrinsic,service):
                    try:
                        prepared,mask,metadata=self.floor_image_preparer(capture,image,intrinsic,service)
                        return floor_hypothesis(self.floor_client,image,obs,step,self.directory,
                            grounding_image=prepared,self_mask=mask,self_mask_metadata=metadata)
                    except Exception as e:
                        floor_errors.append(f'{type(e).__name__}: {e}')
                        return None,None
                ground_options={'ground_provider_with_intrinsics':provider_with_intrinsics}
            if self.geometry_source!='gt_depth':
                result=self.odo.update(image,step,capture['base_from_camera'],capture['prediction_map_from_base'],
                    **ground_options)
                if self.result_filter is not None:
                    result=self.result_filter(capture,result)
            t=np.asarray(result['map_from_base']);yaw=np.arctan2(t[1,0],t[0,0]);c,s=np.cos(yaw),np.sin(yaw)
            planar=np.array([[c,-s,0,t[0,3]],[s,c,0,t[1,3]],[0,0,1,0],[0,0,0,1]],float)
            self.odo.map_from_base=planar;result['map_from_base']=planar
            floor_error=floor_errors[0] if floor_errors else None
            return dict(capture=capture,result=result,floor_error=floor_error,started=started,finished=time.monotonic())
        except Exception as e:
            # Preserve the single-flight bound even if VGGT fails before a slow
            # floor request returns. Shutdown remains nonblocking (daemon).
            if 'floor' in locals():
                try:floor.result()
                except Exception:pass
            return dict(capture=capture,error=f'{type(e).__name__}: {e}',started=started,finished=time.monotonic())

    @staticmethod
    def _launch(function,*args):
        future=Future()
        def work():
            if not future.set_running_or_notify_cancel():return
            try:future.set_result(function(*args))
            except BaseException as e:future.set_exception(e)
        Thread(target=work,daemon=True,name='navigation-model-io').start()
        return future

    def close(self):
        # Never block control/shutdown on a hung network request. Daemon workers
        # cannot keep interpreter exit alive; clients retain their own timeout.
        with self._close_lock:
            if self.closed:return
            self.closed=True
        self.pending=None
        if self.future is not None:
            if hasattr(self.odo,'close'):
                self.future.add_done_callback(lambda _: self._launch(self.odo.close))
            self.future.cancel()
        elif hasattr(self.odo,'close'):
            self._launch(self.odo.close)
        self._capture_executor.close()
