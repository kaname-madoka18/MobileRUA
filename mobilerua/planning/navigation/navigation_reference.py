"""R1Pro chassis reference binding."""
import numpy as np

def footprint_center(kin, geometry):
    """Fixed XY AABB centre of public chassis/wheel visuals at zero steering."""
    points = []
    for name, vertices, *_ in geometry:
        if name != 'base_link' and not name.startswith(('steer_motor_link', 'wheel_motor_link')):
            continue
        transform = kin.fk(name, {})
        points.append(np.asarray(vertices) @ transform[:3, :3].T+transform[:3, 3])
    if not points:
        raise ValueError('Navigation centre requires public chassis geometry')
    points = np.concatenate(points)[:, :2]
    return (points.min(0)+points.max(0))/2
