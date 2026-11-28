"""Pure NumPy transforms, URDF tree evaluation and image projection.

This module uses a local URDF and explicitly named joint positions. It does
not import a simulator or select a robot. Coordinates follow the supplied URDF.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(rpy: np.ndarray) -> np.ndarray:
    r, p, y = np.asarray(rpy, dtype=np.float64)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    # URDF fixed-axis roll-pitch-yaw: Rz(yaw) Ry(pitch) Rx(roll).
    return np.array(
        [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
         [-sp, cp * sr, cp * cr]], dtype=np.float64
    )


def _quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _homogeneous(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3], m[:3, 3] = r, t
    return m


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c+x*x*C, x*y*C-z*s, x*z*C+y*s],
        [y*x*C+z*s, c+y*y*C, y*z*C-x*s],
        [z*x*C-y*s, z*y*C+x*s, c+z*z*C],
    ], dtype=np.float64)


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


class URDFTree:
    """Robot-neutral evaluator using explicit named joint positions."""

    def __init__(self, urdf_path: str | Path):
        self.urdf_path = Path(urdf_path).resolve()
        root = ET.parse(str(urdf_path)).getroot()
        self.links = {x.attrib["name"] for x in root.findall("link")}
        self.joints: dict[str, Joint] = {}
        self.children: dict[str, list[str]] = {}
        self.parent_joint: dict[str, Joint] = {}
        for node in root.findall("joint"):
            name = node.attrib["name"]
            parent = node.find("parent").attrib["link"]
            child = node.find("child").attrib["link"]
            origin = node.find("origin")
            xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            axis_node = node.find("axis")
            axis = np.fromstring(axis_node.attrib.get("xyz", "0 0 0"), sep=" ") if axis_node is not None else np.zeros(3)
            limit = node.find("limit")
            lower = float(limit.attrib.get("lower", "-inf")) if limit is not None else -np.inf
            upper = float(limit.attrib.get("upper", "inf")) if limit is not None else np.inf
            j = Joint(name, parent, child, node.attrib.get("type", "fixed"), _homogeneous(_rpy(rpy), xyz), axis, lower, upper)
            self.joints[name] = j
            self.children.setdefault(parent, []).append(name)
            self.parent_joint[child] = j
        roots = self.links.difference(self.parent_joint)
        self.root = "base_link" if "base_link" in roots else sorted(roots)[0]
        self._cache: dict[tuple[str, tuple[tuple[str, float], ...]], np.ndarray] = {}


    def _joint_transform(self, j: Joint, qmap: dict[str, float]) -> np.ndarray:
        m = j.origin.copy()
        if j.kind in ("revolute", "continuous"):
            m = m @ _homogeneous(_axis_angle(j.axis, qmap.get(j.name, 0.0)), np.zeros(3))
        elif j.kind == "prismatic":
            m[:3, 3] += j.axis * qmap.get(j.name, 0.0)
        return m


    def fk(self, link: str, qmap: dict[str, float] | None = None, *, base_pose: np.ndarray | None = None) -> np.ndarray:
        """Return 4x4 transform from base_link to ``link``."""
        qmap = qmap or {}
        parts = []
        cur = link
        while cur != self.root:
            j = self.parent_joint.get(cur)
            if j is None:
                raise KeyError(f"link {cur!r} is disconnected from root {self.root!r}")
            parts.append(self._joint_transform(j, qmap))
            cur = j.parent
        out = np.eye(4)
        for part in reversed(parts):
            out = out @ part
        if base_pose is not None:
            out = np.asarray(base_pose, float) @ out
        return out


    def fk_many(self, links, qmap=None):
        """One posture traversal, sharing ancestors without retaining stale joints."""
        qmap={} if qmap is None else qmap
        resolved={self.root:np.eye(4)}
        def resolve(link):
            if link not in resolved:
                joint=self.parent_joint.get(link)
                if joint is None:raise KeyError('Disconnected public URDF link: '+str(link))
                resolved[link]=resolve(joint.parent)@self._joint_transform(joint,qmap)
            return resolved[link]
        return [resolve(link) for link in links]

    def jacobian(self, link, qmap, joint_names):
        """Geometric Jacobian in the root frame for explicitly selected joints."""
        end=self.fk(link,qmap)[:3,3]
        chain=[];cur=link
        while cur!=self.root:
            joint=self.parent_joint[cur];chain.append(joint);cur=joint.parent
        wanted={name:i for i,name in enumerate(joint_names)}
        if len(wanted)!=len(joint_names):raise ValueError('Duplicate Jacobian joint')
        result=np.zeros((6,len(joint_names)));pose=np.eye(4);found=set()
        for joint in reversed(chain):
            origin=pose@joint.origin
            if joint.name in wanted:
                axis=origin[:3,:3]@joint.axis
                norm=np.linalg.norm(axis)
                if norm<1e-12:raise ValueError('Invalid active joint axis')
                axis/=norm;i=wanted[joint.name];found.add(joint.name)
                if joint.kind in ('revolute','continuous'):
                    result[:3,i]=np.cross(axis,end-origin[:3,3]);result[3:,i]=axis
                elif joint.kind=='prismatic':result[:3,i]=axis
                else:raise ValueError('A fixed joint cannot be active')
            pose=pose@self._joint_transform(joint,qmap)
        if found!=set(wanted):raise ValueError('Active joint is not an ancestor of the tool')
        return result
