"""The upstream allowed RGB-D contract, created before the sensor graphs exist."""
from copy import deepcopy


def configure_cameras(robot_config, evaluation_config):
    config=deepcopy(robot_config)
    sensors=config.setdefault('sensor_config',{})
    for role,name in evaluation_config['camera_sensor_names'].items():
        key=name.removeprefix(config['name']+':')
        sensor=deepcopy(sensors.get(key,sensors.get('VisionSensor',{})))
        sensor['modalities']=['rgb','depth_linear']
        dimension=720 if role=='head' else 480
        sensor.setdefault('sensor_kwargs',{}).update(image_height=dimension,image_width=dimension)
        sensors[key]=sensor
    return config


def make_wrapper():
    import omnigibson as og
    from omnigibson.envs import EnvironmentWrapper
    from mobilerua.sim.b1k.rgbd_readers import _install_cpu_rgbd_reader
    class RoboHarnessRGBDFullResWrapper(EnvironmentWrapper):
        def __init__(self,env):
            super().__init__(env=env)
            for sensor in env.robots[0].sensors.values():
                if hasattr(sensor,'image_height'):
                    _install_cpu_rgbd_reader(sensor)
            og.sim.update_handles()
            env.load_observation_space()
    return RoboHarnessRGBDFullResWrapper


# Defer the simulator import when the pure configuration helper is used offline.
def __getattr__(name):
    if name!='RGBDFullResWrapper':raise AttributeError(name)
    wrapper=make_wrapper()
    globals()[name]=wrapper
    return wrapper
