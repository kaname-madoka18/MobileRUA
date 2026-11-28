#!/usr/bin/env bash
set -euo pipefail
HARNESS_ROOT="${HARNESS_ROOT:-$PWD}"
[[ -f "$HARNESS_ROOT/mobilerua/config/b1k/paths.py" ]] || { echo "Use an explicit HARNESS_ROOT" >&2; exit 2; }
export B1K_GPU="${SIM_PHYSICAL_GPU:?Use an allocated simulation GPU}"
export OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$HARNESS_ROOT:$HARNESS_ROOT/deployment${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MOBILERUA_SCHEDULE_ORIGIN="${MOBILERUA_SCHEDULE_ORIGIN:-owned_simulation_task}"
: "${CUDA_VISIBLE_DEVICES:?Use the allocated GPU UUID}"
: "${SIM_WORKER_DIR:?Use an owned, finite simulation task}"
B1K_CUDA_DRIVER="${B1K_CUDA_DRIVER:-/lib/x86_64-linux-gnu/libcuda.so.1}"
[[ -r "$B1K_CUDA_DRIVER" ]] || { echo "CUDA driver library unavailable: $B1K_CUDA_DRIVER" >&2; exit 2; }
B1K_DRIVER_LINKS="$SIM_WORKER_DIR/cache/cuda-driver"
mkdir -p -- "$B1K_DRIVER_LINKS"
ln -s -- "$(readlink -f -- "$B1K_CUDA_DRIVER")" "$B1K_DRIVER_LINKS/libcuda.so"
ln -s -- "$(readlink -f -- "$B1K_CUDA_DRIVER")" "$B1K_DRIVER_LINKS/libcuda.so.1"
export TRITON_LIBCUDA_PATH="$B1K_DRIVER_LINKS"
export LIBRARY_PATH="$B1K_DRIVER_LINKS${LIBRARY_PATH:+:$LIBRARY_PATH}"
cd -- "$HARNESS_ROOT"
if [[ -z "${HARNESS_VALIDATION_GATE:-}" ]]; then
  B1K_PREVIOUS_ARGUMENT=""
  for B1K_ARGUMENT in "$@"; do
    if [[ "$B1K_PREVIOUS_ARGUMENT" == "--run" && -f "$B1K_ARGUMENT/runtime_validation.json" ]]; then
      export HARNESS_VALIDATION_GATE="$B1K_ARGUMENT/runtime_validation.json"
      break
    fi
    if [[ "$B1K_ARGUMENT" == --run=* && -f "${B1K_ARGUMENT#--run=}/runtime_validation.json" ]]; then
      export HARNESS_VALIDATION_GATE="${B1K_ARGUMENT#--run=}/runtime_validation.json"
      break
    fi
    B1K_PREVIOUS_ARGUMENT="$B1K_ARGUMENT"
  done
fi
"${SIM_PYTHON:-python3}" -m mobilerua.sim.b1k.binding
exec "${SIM_PYTHON:-python3}" -u -m mobilerua.sim.b1k.simulation_client_entry \
  --entry "$HARNESS_ROOT/mobilerua/sim/b1k/worker.py" -- "$@"
