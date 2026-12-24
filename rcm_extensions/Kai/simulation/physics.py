"""Inertia-aware Cartesian torque tracking with Jacobian-based RCM constraint feedback."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

import config as C
from hole import Hole
@dataclass
class PhysicsMetrics:
    max_position_error: float = 0.0
    max_orientation_error: float = 0.0
    max_rcm_error: float = 0.0
    min_plate_clearance: float = float("inf")
    max_torque_fraction: float = 0.0
    max_requested_torque_fraction: float = 0.0
    max_torque_rate_fraction: float = 0.0
    first_torque_rate_limit_time: float | None = None
    first_torque_rate_limit_phase: str = ""
    trajectory_slowdown_steps: int = 0
    first_trajectory_slowdown_time: float | None = None
    min_trajectory_rate: float = 1.0
    first_torque_saturation_time: float | None = None
    first_torque_saturation_joint: int | None = None
    first_torque_saturation_phase: str = ""
    first_torque_saturation_requested_fraction: float = 0.0
    first_torque_saturation_position_error: float = 0.0
    first_torque_saturation_rcm_error: float = 0.0
    first_saturation_tracking_torque_nm: float = 0.0
    first_saturation_rcm_torque_nm: float = 0.0
    first_saturation_rotation_torque_nm: float = 0.0
    first_saturation_bias_torque_nm: float = 0.0
    max_actual_tip_speed: float = 0.0
    max_reference_tip_speed: float = 0.0
    max_actual_stroke_speed: float = 0.0
    max_reference_stroke_speed: float = 0.0
    plate_contacts: set[tuple[str, str]] | None = None
    plate_contact_steps: int = 0
    max_plate_penetration: float = 0.0
    first_plate_contact_time: float | None = None
    first_plate_contact_phase: str = ""
    first_plate_contact_pairs: list[tuple[str, str]] | None = None


class TorqueFollower:
    """Track Cartesian references with operational-space compensation and RCM feedback."""

    def __init__(self, model, data, plan, hole: Hole | None, board_normal=None, drawing_lift: float | None = None,
                 kp_lateral: float = 20000.0,
                 kd_lateral: float = 200.0, kp_normal: float = 1500.0, kd_normal: float = 70.0,
                 kp_rotation: float = 2000.0, kd_rotation: float = 100.0,
                 kp_rcm: float = 400000.0, kd_rcm: float = 1000.0,
                 torque_rate_limit: bool = True, max_tracking_error: float = 0.004,
                 max_rcm_error: float = 0.001, max_requested_torque_fraction: float = 0.95,
                 adaptive_speed: bool = True):
        self.model, self.data, self.plan, self.hole = model, data, plan, hole
        if hole is None and board_normal is None:
            raise ValueError("A board normal is required when the trajectory has no RCM hole.")
        n = hole.normal if board_normal is None else np.asarray(board_normal, float)
        n = n / np.linalg.norm(n)
        self.drawing_lift = drawing_lift
        projection = np.outer(n, n)
        self.kp_position = kp_lateral * (np.eye(3) - projection) + kp_normal * projection
        self.kd_position = kd_lateral * (np.eye(3) - projection) + kd_normal * projection
        self.kp_rotation, self.kd_rotation = kp_rotation, kd_rotation
        self.kp_rcm, self.kd_rcm = kp_rcm, kd_rcm
        self.torque_rate_limit = torque_rate_limit
        self.max_tracking_error = max_tracking_error
        self.max_rcm_error = max_rcm_error
        self.max_requested_torque_fraction = max_requested_torque_fraction
        self.adaptive_speed = adaptive_speed
        self.last_requested_torque_fraction = 0.0
        self.dt = model.opt.timestep
        self.metrics = PhysicsMetrics(plate_contacts=set())
        self.plate_geom_ids = {
            geom_id for geom_id in range(model.ngeom)
            if (model.geom(geom_id).name or "").startswith(("plate", "stand"))
        }
        self.geom_names = tuple(model.geom(geom_id).name or "" for geom_id in range(model.ngeom))
        self.time = 0.0
        self.hold_pose = plan(0.0)[:2]
        self.steps = 0
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.jp_dot, self.jr_dot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.mass_matrix = np.zeros((model.nv, model.nv))
        self.previous_desired_velocity = np.zeros(6)
        self.previous_torque = data.qfrc_bias[:7].copy()

    @property
    def done(self) -> bool:
        return self.time >= self.plan.duration

    def pause(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        tcp = self.model.site("tcp").id
        self.hold_pose = (self.data.site_xpos[tcp].copy(),
                          self.data.site_xmat[tcp].reshape(3, 3).copy())

    def step(self, advance: bool = True) -> None:
        mujoco.mj_forward(self.model, self.data)
        tcp = self.model.site("tcp").id
        current_position = self.data.site_xpos[tcp].copy()
        current_rotation = self.data.site_xmat[tcp].reshape(3, 3).copy()
        current_target_position = self.hold_pose[0]
        current_tracking_error = float(np.linalg.norm(current_target_position - current_position))
        current_rcm_error = (
            self.hole.axis_distance(current_position, current_rotation[:, 2])
            if self.hole is not None else 0.0
        )
        position_rate = min(1.0, self.max_tracking_error / max(current_tracking_error, 1e-12))
        rcm_rate = min(1.0, self.max_rcm_error / max(current_rcm_error, 1e-12))
        torque_rate = min(
            1.0,
            self.max_requested_torque_fraction
            / max(self.last_requested_torque_fraction, 1e-12),
        )
        trajectory_rate = (
            max(0.05, min(position_rate, rcm_rate, torque_rate))
            if self.adaptive_speed else 1.0
        )
        if advance and trajectory_rate < 0.999:
            self.metrics.trajectory_slowdown_steps += 1
            if self.metrics.first_trajectory_slowdown_time is None:
                self.metrics.first_trajectory_slowdown_time = self.time
        self.metrics.min_trajectory_rate = min(self.metrics.min_trajectory_rate, trajectory_rate)

        if advance and not self.done:
            next_time = min(self.time + self.dt * trajectory_rate, self.plan.duration)
            p_des, R_des, _ = self.plan(next_time)
            p_prev, R_prev = self.hold_pose
            v_des = (p_des - p_prev) / self.dt
            q, w_des = np.zeros(4), np.zeros(3)
            mujoco.mju_mat2Quat(q, (R_des @ R_prev.T).ravel())
            mujoco.mju_quat2Vel(w_des, q, 1.0 / self.dt)
            desired_velocity = np.r_[v_des, w_des]
            self.time = next_time
            self.hold_pose = (p_des, R_des)
        else:
            p_des, R_des = self.hold_pose
            v_des, w_des = np.zeros(3), np.zeros(3)
            desired_velocity = np.zeros(6)

        p_actual = self.data.site_xpos[tcp].copy()
        R_actual = self.data.site_xmat[tcp].reshape(3, 3).copy()
        mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, tcp)
        v_actual = self.jp[:, :7] @ self.data.qvel[:7]
        w_actual = self.jr[:, :7] @ self.data.qvel[:7]
        self.metrics.max_actual_tip_speed = max(
            self.metrics.max_actual_tip_speed, float(np.linalg.norm(v_actual))
        )
        self.metrics.max_reference_tip_speed = max(
            self.metrics.max_reference_tip_speed, float(np.linalg.norm(v_des))
        )
        virtual = self.plan.virtual_at(self.time)
        in_stroke = (self.drawing_lift is not None and self.plan.stroke_at(self.time) >= 0
                     and virtual is not None and virtual[0][2] <= self.drawing_lift + 1e-6)
        if in_stroke:
            self.metrics.max_actual_stroke_speed = max(
                self.metrics.max_actual_stroke_speed, float(np.linalg.norm(v_actual))
            )
            self.metrics.max_reference_stroke_speed = max(
                self.metrics.max_reference_stroke_speed, float(np.linalg.norm(v_des))
            )

        rot = R_des @ R_actual.T
        q, rot_error = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(q, rot.ravel())
        mujoco.mju_quat2Vel(rot_error, q, 1.0)
        desired_acceleration = (desired_velocity - self.previous_desired_velocity) / self.dt
        self.previous_desired_velocity = desired_velocity
        mujoco.mj_jacDot(
            self.model, self.data, self.jp_dot, self.jr_dot,
            self.data.site_xpos[tcp], int(self.model.site_bodyid[tcp]),
        )
        jacobian = np.vstack((self.jp[:, :7], self.jr[:, :7]))
        jacobian_dot_velocity = np.r_[
            self.jp_dot[:, :7] @ self.data.qvel[:7],
            self.jr_dot[:, :7] @ self.data.qvel[:7],
        ]
        reference_acceleration = desired_acceleration - jacobian_dot_velocity
        tracking_error = np.r_[p_des - p_actual, rot_error]
        velocity_error = np.r_[v_des - v_actual, w_des - w_actual]
        tool_length = C.TIP_FROM_FLANGE
        task_scale = np.diag([1.0, 1.0, 1.0, tool_length, tool_length, tool_length])
        scaled_jacobian = task_scale @ jacobian
        scaled_acceleration = task_scale @ reference_acceleration
        scaled_error = task_scale @ tracking_error
        scaled_velocity_error = task_scale @ velocity_error
        kp_task = np.diag([
            *np.diag(self.kp_position),
            *([self.kp_rotation / tool_length**2] * 3),
        ])
        kd_task = np.diag([
            *np.diag(self.kd_position),
            *([self.kd_rotation / tool_length**2] * 3),
        ])
        mujoco.mj_fullM(self.model, self.data, self.mass_matrix)
        mass = self.mass_matrix[:7, :7]
        minv_jt = np.linalg.solve(mass, scaled_jacobian.T)
        operational_inertia = np.linalg.pinv(scaled_jacobian @ minv_jt, rcond=1e-8)
        task_feedback = kp_task @ scaled_error + kd_task @ scaled_velocity_error
        task_force = operational_inertia @ scaled_acceleration + task_feedback
        tracking_torque = scaled_jacobian.T @ task_force
        if self.hole is None:
            axis_error = np.zeros(3)
            rcm_force = np.zeros(3)
        else:
            axis = R_actual[:, 2]
            to_hole = self.hole.centre - p_actual
            axis_error = to_hole - (to_hole @ axis) * axis
            axis_skew = np.array([
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ])
            axis_jacobian = -axis_skew @ self.jr[:, :7]
            projection = np.eye(3) - np.outer(axis, axis)
            rcm_jacobian = (
                -projection @ self.jp[:, :7]
                - np.outer(axis, to_hole) @ axis_jacobian
                - float(to_hole @ axis) * axis_jacobian
            )
            axis_error_rate = rcm_jacobian @ self.data.qvel[:7]
            rcm_force = -self.kp_rcm * axis_error - self.kd_rcm * axis_error_rate
        rcm_torque = (
            np.zeros(7) if self.hole is None else rcm_jacobian.T @ rcm_force
        )
        rotation_torque = np.zeros(7)
        bias_torque = self.data.qfrc_bias[:7].copy()
        tau = bias_torque + tracking_torque + rcm_torque + rotation_torque
        requested_fraction = np.abs(tau / C.TAU_MAX)
        self.last_requested_torque_fraction = float(np.max(requested_fraction))
        self.metrics.max_requested_torque_fraction = max(
            self.metrics.max_requested_torque_fraction, float(np.max(requested_fraction))
        )
        if (self.metrics.first_torque_saturation_time is None
                and np.any(requested_fraction > 1.0)):
            joint = int(np.argmax(requested_fraction))
            virtual = self.plan.virtual_at(self.time)
            self.metrics.first_torque_saturation_time = self.time
            self.metrics.first_torque_saturation_joint = joint + 1
            self.metrics.first_torque_saturation_requested_fraction = float(requested_fraction[joint])
            self.metrics.first_torque_saturation_position_error = float(np.linalg.norm(p_des - p_actual))
            self.metrics.first_torque_saturation_rcm_error = (
                self.hole.axis_distance(p_actual, axis) if self.hole is not None else 0.0
            )
            self.metrics.first_saturation_tracking_torque_nm = float(tracking_torque[joint])
            self.metrics.first_saturation_rcm_torque_nm = float(rcm_torque[joint])
            self.metrics.first_saturation_rotation_torque_nm = float(rotation_torque[joint])
            self.metrics.first_saturation_bias_torque_nm = float(bias_torque[joint])
            self.metrics.first_torque_saturation_phase = (
                "approach" if virtual is None else
                f"stroke {self.plan.stroke_at(self.time) + 1}, lift {1000 * virtual[0][2]:.1f} mm"
            )
        if self.torque_rate_limit:
            max_torque_delta = C.TAU_RATE_MAX * self.dt
            requested_delta = tau - self.previous_torque
            self.metrics.max_torque_rate_fraction = max(
                self.metrics.max_torque_rate_fraction,
                float(np.max(np.abs(requested_delta) / max_torque_delta)),
            )
            if (self.metrics.first_torque_rate_limit_time is None
                    and np.any(np.abs(requested_delta) > max_torque_delta)):
                virtual = self.plan.virtual_at(self.time)
                self.metrics.first_torque_rate_limit_time = self.time
                self.metrics.first_torque_rate_limit_phase = (
                    "approach" if virtual is None else
                    f"stroke {self.plan.stroke_at(self.time) + 1}, lift {1000 * virtual[0][2]:.1f} mm"
                )
            tau = self.previous_torque + np.clip(
                requested_delta, -max_torque_delta, max_torque_delta
            )
        clipped = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        self.previous_torque = clipped.copy()
        self.metrics.max_torque_fraction = max(
            self.metrics.max_torque_fraction, float(np.max(np.abs(clipped / C.TAU_MAX)))
        )
        self.data.ctrl[:7] = clipped
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        p_actual = self.data.site_xpos[tcp]
        R_actual = self.data.site_xmat[tcp].reshape(3, 3)
        self.metrics.max_position_error = max(
            self.metrics.max_position_error, float(np.linalg.norm(p_actual - p_des))
        )
        rot = R_des @ R_actual.T
        angle = np.arccos(np.clip((np.trace(rot) - 1) / 2, -1.0, 1.0))
        self.metrics.max_orientation_error = max(self.metrics.max_orientation_error, float(angle))
        axis_error = (
            self.hole.axis_distance(p_actual, R_actual[:, 2])
            if self.hole is not None else 0.0
        )
        if self.hole is not None:
            self.metrics.max_rcm_error = max(self.metrics.max_rcm_error, axis_error)
        contacts = []
        penetrations = []
        for contact in self.data.contact[:self.data.ncon]:
            if contact.geom1 in self.plate_geom_ids or contact.geom2 in self.plate_geom_ids:
                contacts.append((self.geom_names[contact.geom1], self.geom_names[contact.geom2]))
                penetrations.append(max(0.0, -float(contact.dist)))
        if contacts:
            self.metrics.plate_contacts.update(contacts)
            self.metrics.plate_contact_steps += 1
            if penetrations:
                self.metrics.max_plate_penetration = max(
                    self.metrics.max_plate_penetration, max(penetrations)
                )
            if self.metrics.first_plate_contact_time is None:
                virtual = self.plan.virtual_at(self.time)
                self.metrics.first_plate_contact_time = self.time
                self.metrics.first_plate_contact_phase = (
                    "approach" if virtual is None else
                    f"stroke {self.plan.stroke_at(self.time) + 1}, "
                    f"lift {1000 * virtual[0][2]:.1f} mm"
                )
                self.metrics.first_plate_contact_pairs = contacts.copy()
        if self.hole is not None and self.plate_geom_ids and self.steps % 10 == 0:
            tilt = np.arccos(np.clip(abs(R_actual[:, 2] @ self.hole.normal), 0.0, 1.0))
            clearance = self.hole.clearance(tilt, C.TUBE_DIAMETER) - axis_error
            self.metrics.min_plate_clearance = min(self.metrics.min_plate_clearance, clearance)
