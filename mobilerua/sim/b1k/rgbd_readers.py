"""Allowed RGB-D reading hooks from the pinned RoboHarness wrapper."""
import time
from types import MethodType

_OFFICIAL_RGBD_MODALITIES=frozenset({"rgb","depth_linear"})
_RGBD_PROFILE_TOTALS={"get_data_s":0.,"preprocess_s":0.,"calls":0}

def _raw_annotator_data(raw_observation):
    return (
        raw_observation["data"]
        if isinstance(raw_observation, dict)
        else raw_observation
    )


def _cpu_rgbd_sensor_get_obs(sensor):
    """Materialize official RGB-D as owned CPU arrays for the evaluator."""
    if not sensor.initialized:
        raise RuntimeError("vision sensor must be initialized before observation")
    modalities = set(sensor._modalities)
    unsupported = modalities - _OFFICIAL_RGBD_MODALITIES
    if unsupported:
        raise RuntimeError(
            "official CPU camera reader received unsupported modalities: "
            f"{sorted(unsupported)}"
        )

    observation = {}
    profile_enabled = bool(
        getattr(sensor, "_eval_test_profile_rgbd", False)
    )
    for modality in modalities:
        # Evaluator keeps the prior observation alive while the next frame is
        # rendered. Copy here so Replicator cannot recycle a live render buffer.
        if profile_enabled:
            started = time.perf_counter()
            raw_observation = sensor._annotators[modality].get_data(
                device="cpu",
                do_array_copy=True,
            )
            _RGBD_PROFILE_TOTALS["get_data_s"] += (
                time.perf_counter() - started
            )
        else:
            raw_observation = sensor._annotators[modality].get_data(
                device="cpu",
                do_array_copy=True,
            )
        data = _raw_annotator_data(raw_observation)
        if profile_enabled:
            started = time.perf_counter()
            observation[modality] = sensor._preprocess_cpu_obs(data, modality)
            _RGBD_PROFILE_TOTALS["preprocess_s"] += (
                time.perf_counter() - started
            )
            _RGBD_PROFILE_TOTALS["calls"] += 1
        else:
            observation[modality] = sensor._preprocess_cpu_obs(data, modality)
    return observation, {}


def _install_cpu_rgbd_reader(sensor, *, profile_enabled=False):
    sensor._eval_test_profile_rgbd = bool(profile_enabled)
    sensor._get_obs = MethodType(_cpu_rgbd_sensor_get_obs, sensor)
