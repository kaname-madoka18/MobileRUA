"""Owned sensor snapshots with one host wait per CUDA stream."""


def copy_tensors_to_numpy(values, *, readonly=()):
    import torch
    buffers={};streams={}
    for name,value in values.items():
        value=value.detach()
        if value.device.type=='cuda':
            # Pack RGB on device, instead of copying RGBA then repacking on CPU.
            value=value.contiguous()
            host=torch.empty(value.shape,dtype=value.dtype,device='cpu',pin_memory=True)
            host.copy_(value,non_blocking=True)
            stream=torch.cuda.current_stream(value.device)
            streams[(value.device.index,stream.cuda_stream)]=stream
            buffers[name]=host
        else:
            buffers[name]=value.cpu().clone()
    # All cameras and optional depths refer to this same simulation frame.
    # Never synchronize unrelated background fusion/search streams.
    for stream in streams.values():stream.synchronize()
    result={name:value.numpy() for name,value in buffers.items()}
    for name in readonly:
        if name in result:result[name].flags.writeable=False
    return result
