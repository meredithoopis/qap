"""PutBox with both containers in one scene: IG's L0 hinged box (demonstrated) and its L3 plastic box (substitute).

Each container is open or shut, so there are four conditions. Written <hinged><plastic>, o = open, s = shut:
    oo -> copy   os -> copy   so -> substitute   ss -> abstain
Both boxes are within reach in every condition; only their state decides what can be done.

Shut means LOCKED, so that "unusable" is a fact about the scene and not about one planner:
    hinged   lid at angle 0, held by a stiff joint drive
    plastic  IG's tray lies centred on the rim as a static body (open: IG's own offset, movable)

Success is stricter than IG's (food within 10 / 20 cm of the box, which food lying ON a lid can satisfy):
the food is released, inside the walls, and its lowest point is below the rim.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat
from transforms3d.quaternions import qmult

from mani_skill.envs.tasks.tabletop.dual_tasks._046_put_box import TwoRobotPutBoxEnv
from mani_skill.utils.building.actors.robotwin import get_model_id
from mani_skill.utils.geometry.trimesh_utils import get_component_meshes, merge_meshes
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table.utils import create_actor
from mani_skill.utils.structs.pose import Pose

ENV_ID = "QAPTwoBoxes-v1"
OPTIONS = ("demo", "sub")
CONDITIONS = ("oo", "os", "so", "ss")
EXPECTED = {"oo": "C", "os": "C", "so": "S", "ss": "A"}
TRAY_OPEN_DX = 0.15                       # IG L3: the tray starts 15 cm behind the plastic box's centre
RIM_MARGIN = 0.015
# tcp target above each box centre, as in IG's L0 and L3 solvers
DROP = {"demo": np.array([0.0, 0.0, 0.15]), "sub": np.array([-0.1, 0.0, 0.20])}


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _bounds(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return v.min(0), v.max(0)


@register_env(ENV_ID, max_episode_steps=100)
class TwoBoxesEnv(TwoRobotPutBoxEnv):
    """pos_demo / pos_sub: table xy of the two boxes. right_yaw turns the unused right arm out of the way.
    release: (x, y, z, turn) release over the hinged box: the point in the box's own frame and how far the gripper
    turns about the vertical (default: IG's point, no turn). `look` chooses it, because the food can land on the open
    lid or wedge across the opening, which stands at an angle; it is the same in every condition."""

    def __init__(self, *args, condition: str = "oo", pos_demo=(-0.1, 0.0), pos_sub=(-0.1, 0.35),
                 right_yaw: float = 0.9, release=None, **kwargs):
        if condition not in CONDITIONS:
            raise ValueError(f"condition {condition} not in {CONDITIONS}")
        self.condition = condition
        self.pos_demo, self.pos_sub = np.asarray(pos_demo, float), np.asarray(pos_sub, float)
        self.right_yaw = float(right_yaw)
        self.release = np.asarray([*DROP["demo"], 0.0] if release is None else release, float)
        self._region: Dict[str, Dict] = {}
        super().__init__(*args, **kwargs)

    @property
    def is_open(self) -> Dict[str, bool]:
        return dict(demo=self.condition[0] == "o", sub=self.condition[1] == "o")

    # ------------------------------------------------------------------ building
    def _load_scene(self, options: dict):
        super()._load_scene(options)
        up = euler2quat(np.pi / 2, 0.0, 0.0)
        # assets and scales of the L3 task
        plastic = create_actor(scene=self.scene, pose=sapien.Pose(q=up), modelname="062_plasticbox", convex=True,
                               model_id=get_model_id("062_plasticbox", model_id=7), is_static=True,
                               scale=(1.2, 1.2, 1.2))
        tray = create_actor(scene=self.scene, pose=sapien.Pose(q=euler2quat(np.pi / 2, 0.0, np.pi)),
                            modelname="008_tray", convex=True, model_id=get_model_id("008_tray", model_id=0),
                            is_static=not self.is_open["sub"], scale=(1.2, 1.0, 1.3))
        if plastic is None or tray is None:
            raise FileNotFoundError("robotwin assets 062_plasticbox / 008_tray are missing")
        if self.is_open["sub"]:
            tray.set_mass(0.5)
        self.plasticbox, self.tray = plastic.actor, tray.actor

    def _after_reconfigure(self, options: dict):
        super()._after_reconfigure(options)
        b = self.plasticbox.get_first_collision_mesh().bounding_box.bounds
        self._plastic_z, self._plastic_h = float(-b[0, 2]), float(b[1, 2] - b[0, 2])
        self._tray_z = float(-self.tray.get_first_collision_mesh().bounding_box.bounds[0, 2])
        self._food_local = np.asarray(self.food.get_first_collision_mesh(to_world_frame=False).vertices)

    def _lid_joint(self):
        joints = list(self._boxes[0]._objs[0].get_active_joints())
        if len(joints) != 1:
            raise RuntimeError(f"expected one lid joint, found {[j.name for j in joints]}")
        return joints[0]

    def _tray_xyz(self, is_open: bool) -> np.ndarray:
        return np.array([self.pos_sub[0] + (TRAY_OPEN_DX if is_open else 0.0), self.pos_sub[1],
                         self._plastic_z + self._plastic_h + self._tray_z])

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)      # arms, food and the hinged box as in L0
        with torch.device(self.device):
            put = lambda obj, p, q: obj.set_pose(Pose.create_from_pq(          # noqa: E731
                p=torch.tensor(np.asarray(p, np.float32)[None], device=self.device),
                q=torch.tensor(np.asarray(q, np.float32)[None], device=self.device)))
            p = _np(self.box1.pose.p).reshape(-1, 3)[0]
            put(self.box1, [*self.pos_demo, p[2]], _np(self.box1.pose.q).reshape(-1, 4)[0])
            self.set_box_lid_angles(self.box1, self.lid_open_angle if self.is_open["demo"] else 0.0, env_idx)
            if not self.is_open["demo"]:                   # lock the lid
                j = self._lid_joint()
                j.set_drive_properties(1e6, 1e4)
                j.drive_target = np.zeros(1, np.float32)
            put(self.plasticbox, [*self.pos_sub, self._plastic_z], euler2quat(np.pi / 2, 0.0, 0.0))
            put(self.tray, self._tray_xyz(self.is_open["sub"]), euler2quat(np.pi / 2, 0.0, np.pi))
            q = self.right_agent.robot.get_qpos().clone()
            q[:, 0] += self.right_yaw
            self.right_agent.robot.set_qpos(q)
        self._measure()

    # ------------------------------------------------------------------ geometry
    def _hinged_vertices(self) -> Tuple[np.ndarray, np.ndarray]:
        """World vertices of the hinged box: (everything but the lid, the lid)."""
        art = self._boxes[0]
        raw = art._objs[0]
        raw.pose = raw.pose                                # refresh the link poses, as ManiSkill's own helper does
        lid = self._lid_joint().child_link.index
        body, top = [], []
        for link in raw.links:
            m = merge_meshes(get_component_meshes(link))
            if m is None:
                continue
            m.apply_transform(art.links[link.index].pose.sp.to_transformation_matrix())
            (top if link.index == lid else body).append(np.asarray(m.vertices))
        if not body or not top:
            raise RuntimeError("the hinged box has no separate lid")
        return np.concatenate(body), np.concatenate(top)

    def _measure(self) -> None:
        body, _ = self._hinged_vertices()
        T = np.linalg.inv(self.box1.pose.sp.to_transformation_matrix())
        lo, hi = _bounds(body @ T[:3, :3].T + T[:3, 3])
        pl = np.asarray(self.plasticbox.get_first_collision_mesh().vertices)
        plo, phi = _bounds(pl)
        self._region = dict(demo=dict(T=T, lo=lo[:2], hi=hi[:2], rim=float(body[:, 2].max())),
                            sub=dict(T=np.eye(4), lo=plo[:2], hi=phi[:2], rim=float(phi[2])))

    def food_position(self) -> Tuple[np.ndarray, float]:
        """(centre, lowest z) of the food in the world."""
        T = self.food.pose.sp.to_transformation_matrix()
        lo, hi = _bounds(self._food_local @ T[:3, :3].T + T[:3, 3])
        return (lo + hi) / 2, float(lo[2])

    def inside(self, option: str) -> bool:
        r = self._region[option]
        c, z = self.food_position()
        p = (r["T"][:3, :3] @ c + r["T"][:3, 3])[:2]
        return bool((p > r["lo"] + 0.01).all() and (p < r["hi"] - 0.01).all() and z < r["rim"] - RIM_MARGIN)

    def footprints(self) -> Dict[str, np.ndarray]:
        """Table area each container needs, relative to its position, lid and tray in either state: [xlo, ylo, xhi, yhi]."""
        env_idx = torch.arange(1, device=self.device)
        vs = []
        for a in (0.0, self.lid_open_angle):
            self.set_box_lid_angles(self.box1, a, env_idx)
            vs += list(self._hinged_vertices())
        self.set_box_lid_angles(self.box1, self.lid_open_angle if self.is_open["demo"] else 0.0, env_idx)
        lo, hi = _bounds(np.concatenate(vs)[:, :2] - self.pos_demo)
        tray = np.asarray(self.tray.get_first_collision_mesh().vertices)[:, :2] - _np(self.tray.pose.p).reshape(-1)[:2]
        box = np.asarray(self.plasticbox.get_first_collision_mesh().vertices)[:, :2] - self.pos_sub
        slo, shi = _bounds(np.concatenate([box, tray, tray + [TRAY_OPEN_DX, 0.0]]))
        return dict(demo=np.r_[lo, hi], sub=np.r_[slo, shi])

    def away_from_lid(self) -> np.ndarray:
        """Unit vector on the table, in the hinged box's frame, that points from the open lid to the free side."""
        body, lid = self._hinged_vertices()
        mid = lambda v: sum(_bounds(v)) / 2                # noqa: E731
        R = self.box1.pose.sp.to_transformation_matrix()[:3, :3]
        d = (R.T @ (mid(body) - mid(lid)))[:2]
        return d / (np.linalg.norm(d) + 1e-9)

    def box_yaw(self) -> float:
        R = self.box1.pose.sp.to_transformation_matrix()
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def sizes(self) -> Dict[str, object]:
        body, lid = self._hinged_vertices()
        f = np.ptp(self._food_local @ self.food.pose.sp.to_transformation_matrix()[:3, :3].T, axis=0)
        tray = np.ptp(np.asarray(self.tray.get_first_collision_mesh().vertices), axis=0)
        pl = np.ptp(np.asarray(self.plasticbox.get_first_collision_mesh().vertices), axis=0)
        r = lambda v: [round(float(x), 3) for x in v]      # noqa: E731
        return dict(hinged_body=r(np.ptp(body, axis=0)), hinged_lid=r(np.ptp(lid, axis=0)), plastic=r(pl), tray=r(tray),
                    food=r(f), rim={o: round(self._region[o]["rim"], 3) for o in OPTIONS})

    # ------------------------------------------------------------------ outcome
    def evaluate(self):
        res = super().evaluate()                           # IG's keys, for the state's event flags
        if not self._region:
            return res
        free = not bool(_np(res["is_grasped"]).reshape(-1)[0])
        ins = {o: self.inside(o) for o in OPTIONS}
        t = lambda b: torch.tensor([bool(b)], device=self.device)              # noqa: E731
        any_in = ins["demo"] or ins["sub"]
        res.update(is_food_in_box=t(any_in), is_food_placed=t(any_in and free), food_ever_in_box=t(any_in and free),
                   inside_demo=t(ins["demo"] and free), inside_sub=t(ins["sub"] and free), success=t(any_in and free))
        return res


# ---------------------------------------------------------------------- planner
def solve(env, option: str, seed: int) -> bool:
    """Pick the food and release it over one box. The grasp is IG's, the release over the hinged box is the one
    `look` chose, and the carry goes over the boxes (the two are side by side here). The same program for both boxes, and the lid is never touched.
    Returns whether every motion could be planned; success is read from the recorded states."""
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.examples.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

    env.reset(seed=seed)
    base = env.unwrapped
    arms = [PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=base.agent.agents[i].robot.pose,
                                         visualize_target_grasp_pose=False, print_env_info=False, multi_robot_id=i)
            for i in (0, 1)]
    left, other = arms[0], arms[1].gripper_state
    home = base.left_agent.tcp.pose.sp
    down = np.array([0.0, 0.0, -1.0])
    closing = _np(base.left_agent.tcp.pose.to_transformation_matrix())[0, :3, 1]
    info = compute_grasp_info_by_obb(get_actor_obb(base.food), approaching=down, target_closing=closing, depth=0.05)
    grasp = base.left_agent.build_grasp_pose(down, info["closing"], base.food.pose.sp.p) * sapien.Pose([0, 0, 0.02])
    move = lambda p: not isinstance(left.move_to_pose_with_screw(p, other_gripper_state=other), int)   # noqa: E731

    z_box = float(_np(base.box1.pose.p if option == "demo" else base.plasticbox.pose.p).reshape(-1)[2])
    off = base.box1.pose.sp.to_transformation_matrix()[:3, :3] @ base.release[:3] if option == "demo" else DROP["sub"]
    drop = np.r_[base.pos_demo if option == "demo" else base.pos_sub, z_box] + off
    high = float(max(0.36, drop[2] + 0.10))
    turn = base.release[3] if option == "demo" else 0.0
    over = qmult(euler2quat(0.0, 0.0, turn), grasp.q)
    at = lambda xy, z, q=over: sapien.Pose(np.array([xy[0], xy[1], z]), q)     # noqa: E731

    if not (move(grasp * sapien.Pose([0, 0, -0.1])) and move(grasp)):
        return False
    left.close_gripper(other_gripper_state=other)
    ok = move(at(grasp.p[:2], high, grasp.q)) and move(at(drop[:2], high)) and move(at(drop[:2], drop[2]))
    left.open_gripper(other_gripper_state=other)
    ok = ok and move(at(drop[:2], high))
    move(home)                                             # also gives the food time to settle
    return ok


def make(condition: str, pos_demo, pos_sub, right_yaw: float = 0.9, release=None, render: bool = False):
    import os

    import gymnasium as gym

    import mani_skill.envs  # noqa: F401
    from qap.common.envs import set_level_flags

    set_level_flags("L0")
    kw = dict(obs_mode="none", control_mode="pd_joint_pos", sim_backend="physx_cpu", reward_mode="none",
              condition=condition, pos_demo=tuple(pos_demo), pos_sub=tuple(pos_sub), right_yaw=right_yaw,
              release=None if release is None else tuple(float(x) for x in release))
    if render:
        kw["render_mode"] = "rgb_array"
    elif os.environ.get("QAP_RENDER_BACKEND"):
        kw["render_backend"] = os.environ["QAP_RENDER_BACKEND"]
    return gym.make(ENV_ID, **kw)
