"""Select native tensor execution before cuRobo decorates controller kernels."""


def configure_tensor_execution(config):
    """Use ordinary CUDA tensor operations inside the existing native graphs.

    Motion workers can opt back into native Torch compilation. Mapping keeps
    its original runtime settings. CUDA graph flags, checks, solver parameters
    and mathematical kernels are not changed here.
    """
    from curobo import runtime
    import curobo._src.runtime as internal_runtime

    motion = not config.get('curobo_mapper_only')
    if motion:
        compile_tensors = bool(config.get('curobo_tensor_compile', False))
        for module in (runtime, internal_runtime):
            module.torch_compile = compile_tensors
            module.torch_jit = compile_tensors
    return dict(motion=motion,
        torch_compile=bool(getattr(internal_runtime, 'torch_compile', True)),
        torch_jit=bool(getattr(internal_runtime, 'torch_jit', True)),
        cuda_graphs=bool(getattr(internal_runtime, 'cuda_graphs', True)),
        skip_checks=bool(getattr(internal_runtime, 'skip_checks', True)))
