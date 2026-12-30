"""Quasi-static sagittal support-edge check with a locked upright ankle and a horizontal COM load."""

import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from src.model.mjcf import compile_model, paper_xml
from src.model.pendulum import PROFILES


def tipping_load(direction, dt):
    p = PROFILES["OF"]
    # Both fixtures use the same finite physical sphere inertia, geometry and mass.
    plants = []
    for free in (False, True):
        root = ET.fromstring(paper_xml(p, dt, contact=free))
        root.find(".//body[@name='human']/inertial").set(
            "diaginertia", " ".join([str(0.4 * p.body_mass_kg * 0.1**2)] * 3)
        )
        body = root.find(".//body[@name='human']")
        body.remove(body.find("joint[@name='ankle']"))
        root.remove(root.find("actuator"))
        plants.append(compile_model(ET.tostring(root, encoding="unicode")))
    fixed, fixed_data = plants[0]
    mujoco.mj_forward(fixed, fixed_data)
    mass = fixed.body_mass.sum()
    weight = mass * p.gravity_m_s2
    foot = fixed.geom("foot_1").id
    edge = fixed_data.geom_xpos[foot, 0] + direction * fixed.geom_size[foot, 0]
    load_height = fixed_data.xipos[fixed.body("human").id, 2]
    critical = weight * abs(edge - fixed_data.subtree_com[0, 0]) / load_height

    free, data = plants[1]
    body = free.body("human").id
    foot_ids = {free.geom(name).id for name in ("foot_1", "foot_-1")}
    midpoint = fixed_data.geom_xpos[foot, 0]
    first = persistent = None
    for step in range(round(3 / dt)):
        # Settle for 0.5 s, then ramp at one theoretical tipping load per 2 s.
        force = max(0.0, (step * dt - 0.5) / 2) * critical
        data.xfrc_applied[body, 0] = direction * force
        mujoco.mj_step(free, data)
        if step * dt < 0.5:
            continue
        trailing = 0.0
        for index in range(data.ncon):
            c = data.contact[index]
            if (c.geom1 in foot_ids or c.geom2 in foot_ids) and direction * (c.pos[0] - midpoint) < 0:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(free, data, index, wrench)
                trailing += wrench[0]
        if trailing < weight * 0.001:
            if first is None:
                first = force
            if persistent is None:
                persistent = force
        else:
            persistent = None
    if persistent is None:
        raise RuntimeError("Trailing support did not remain unloaded through the end of the ramp")
    return {
        "dt_s": dt,
        "unloaded_edge": "heel" if direction > 0 else "toe",
        "static_limit_n": critical,
        "first_unload_n": first,
        "measured_load_n": persistent,
        "relative_error": persistent / critical - 1,
    }


if __name__ == "__main__":
    print(json.dumps([tipping_load(sign, dt) for sign in (-1, 1) for dt in (0.001, 0.0005)], indent=2))
