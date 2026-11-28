"""GPU identity binding usable by a fresh native interpreter without site packages."""


def bind_gpu_identity(worker, device_uuid):
    import subprocess
    original=worker.acquire_gpu
    def query(argv, **kwargs):
        argv=list(argv)
        if '--id' in argv:argv[argv.index('--id')+1]=device_uuid
        return subprocess.check_output(argv,**kwargs)
    def acquire(index, **kwargs):
        lease=original(index,query=query,**kwargs)
        if lease.uuid!=device_uuid:
            lease.close()
            raise RuntimeError('Native GPU lease differs from the assigned UUID')
        return lease
    worker.acquire_gpu=acquire
