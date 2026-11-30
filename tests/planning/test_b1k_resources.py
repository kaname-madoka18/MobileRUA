"""真实静态机器人资源可直接构造原生规划输入，无需 GPU。"""
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from mobilerua.robots.r1_pro.paths import robot_urdf
from mobilerua.planning.b1k.curobo_robot import prepare_robot


def test_native_robot_preparation_retains_geometry_and_joint_layout(tmp_path):
    if not Path(robot_urdf()).is_file():
        pytest.skip('External R1 Pro asset bundle not bound; run mobilerua.robots.r1_pro.asset_cache bind')
    urdf,spheres=prepare_robot(robot_urdf(),tmp_path/'robot',navigation_protection_radius_m=.4)
    assert Path(urdf).is_relative_to(tmp_path)
    tree=ET.parse(urdf)
    names={j.attrib['name'] for j in tree.findall('joint')}
    assert {'navigation_x','navigation_y','navigation_yaw'} <= names
    assert 'left_arm_joint8' in names and 'right_arm_joint8' in names
    assert spheres['collision_sphere_cover']['mesh_sha256']
    assert len(spheres['collision_spheres']['left_gripper_finger_link1'])>0
