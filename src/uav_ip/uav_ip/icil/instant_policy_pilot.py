#!/usr/bin/env python3
# src/uav_ip/uav_ip/icil/instant_policy_pilot.py
"""
instant_policy_pilot.py — Etapa 7B:
Nodo ROS 2 en lazo cerrado para PX4 SITL + Gazebo Harmonic (`gz_x500`) heredando de `BasePilot`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Permitir importar torch/torch_geometric/scipy cuando `ros2 run` invoca /usr/bin/python3
_py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
for _cand in (
    Path.home() / "venv_ip" / "lib" / _py_ver / "site-packages",
    Path.home() / ".local" / "lib" / _py_ver / "site-packages",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
import yaml

from uav_ip.icil.dataset import (
    compute_arc_length,
    compute_past_poses_flu,
    extract_keyframe_actions,
    select_keyframe_indices,
)
from uav_ip.icil.geometry import se3_to_vec4, vec4_to_se3
from uav_ip.icil.policy_net import InstantPolicyNet
from uav_ip.icil.scene_encoder import SceneEncoderPhi
from uav_ip.synthetic_lidar import SyntheticLidarGenerator

try:
    import rclpy
    from px4_msgs.msg import VehicleCommand, VehicleLocalPosition
    from uav_ip.base_pilot import BasePilot

    HAS_ROS2 = True
except ImportError:
    rclpy = None
    VehicleCommand = None
    VehicleLocalPosition = Any
    BasePilot = object  # type: ignore[misc,assignment]
    HAS_ROS2 = False


def load_policy_from_checkpoint(
    checkpoint_path: Union[Path, str],
    device: Optional[torch.device] = None,
) -> Tuple[InstantPolicyNet, Dict[str, Any]]:
    """Reconstruye `InstantPolicyNet` en modo `eval()` desde un checkpoint de `train_policy.py`."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"No existe el checkpoint de política: {ckpt_file}")

    dev = device or torch.device("cpu")
    ckpt = torch.load(ckpt_file, map_location=dev, weights_only=False)
    cfg = dict(ckpt.get("config", {}))

    scene_enc = SceneEncoderPhi(
        num_centroids=int(cfg.get("num_centroids", 32)),
        d_model=int(cfg.get("d_model", 128)),
        pos_scale=float(cfg.get("pos_scale", 0.1)),
        num_freqs=int(cfg.get("num_freqs", 10)),
    )
    model = InstantPolicyNet(
        scene_encoder=scene_enc,
        num_heads=int(cfg.get("num_heads", 4)),
        num_layers=int(cfg.get("num_layers", 2)),
        horizon=int(cfg.get("horizon", 8)),
        action_stride=int(cfg.get("action_stride", 1)),
        dt=float(cfg.get("dt", 0.1)),
        num_past_poses=int(cfg.get("num_past_poses", 0)),
        past_stride=int(cfg.get("past_stride", 3)),
        num_train_timesteps=int(cfg.get("num_train_timesteps", 100)),
        action_scale=cfg.get("action_scale", (0.60, 0.60, 0.40, 0.50)),
        demo_dropout_prob=0.0,
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def load_demos_from_directory(
    demos_dir: Union[Path, str],
    num_demos: int = 2,
    num_keyframes: Union[int, str] = 20,
    max_keyframes: int = 24,
    horizon: int = 8,
    action_stride: int = 1,
    num_past_poses: int = 8,
    past_stride: int = 3,
    exclude_ep_dir: Optional[Path] = None,
) -> Dict[str, torch.Tensor]:
    """Carga `N_demos` episodios aceptados (`episode_*/heterodata.pt`) para `encode_context` (`B=1`)."""
    base = Path(demos_dir).resolve()
    if base.is_file() and base.name == "heterodata.pt":
        pt_files = [base]
    elif (base / "heterodata.pt").is_file():
        pt_files = [base / "heterodata.pt"]
    else:
        pt_files = sorted(base.glob("episode_*/heterodata.pt"))

    excl = exclude_ep_dir.resolve() if exclude_ep_dir is not None else None
    valid_pts: List[Path] = []
    for pt in pt_files:
        meta_file = pt.parent / "episode_meta.json"
        if meta_file.is_file():
            with open(meta_file, "r", encoding="utf-8") as mf:
                if json.load(mf).get("validation_status", "accepted") != "accepted":
                    continue
        valid_pts.append(pt)

    filtered = [pt for pt in valid_pts if excl is None or pt.parent.resolve() != excl]
    candidates = filtered or valid_pts
    if not candidates:
        raise FileNotFoundError(
            f"No se encontraron demostraciones aceptadas en: {base}"
        )

    chosen = [candidates[k % len(candidates)] for k in range(max(1, int(num_demos)))]
    clouds, poses, vels, fss, masks = [], [], [], [], []
    pasts, actions, arc_progs, total_arcs = [], [], [], []

    for pt in chosen:
        data = torch.load(pt, map_location="cpu", weights_only=False)
        ag = data["agent"]
        scene_pos = data["scene"].pos.to(torch.float32)
        pos_enu = ag.pos_enu.to(torch.float32)
        yaw_enu = ag.yaw_enu.to(torch.float32)
        pose_se3 = ag.pose_se3.to(torch.float32)
        vel_flu = ag.vel_flu.to(torch.float32)
        fs = ag.flight_state.to(torch.float32)
        action_se3 = ag.action_se3.to(torch.float32)

        kf_idx, kf_mask = select_keyframe_indices(
            pos_enu,
            yaw_enu,
            fs,
            num_keyframes=num_keyframes,
            max_keyframes=max_keyframes,
        )
        arc_len = compute_arc_length(pos_enu)
        denom = max(float(arc_len[-1].item()) if arc_len.numel() > 0 else 1.0, 1.0)
        prog = (arc_len[kf_idx] / denom).clamp(0.0, 1.0) * kf_mask.to(torch.float32)

        ep_tmp = {
            "T_ep": int(pos_enu.shape[0]),
            "pose_se3": pose_se3,
            "flight_state": fs,
            "action_se3": action_se3,
        }
        d_act = extract_keyframe_actions(
            ep_tmp, kf_idx, kf_mask, horizon=horizon, action_stride=action_stride
        )

        if num_past_poses > 0:
            d_past = torch.stack(
                [
                    compute_past_poses_flu(
                        pose_se3,
                        pose_se3[int(kf_idx[l_i].item())],
                        int(kf_idx[l_i].item()),
                        num_past_poses=num_past_poses,
                        past_stride=past_stride,
                    )
                    if bool(kf_mask[l_i].item())
                    else torch.zeros((4 * num_past_poses,), dtype=torch.float32)
                    for l_i in range(int(kf_idx.numel()))
                ],
                dim=0,
            )
        else:
            d_past = torch.zeros((int(kf_idx.numel()), 0), dtype=torch.float32)

        clouds.append(scene_pos[kf_idx])
        poses.append(pose_se3[kf_idx])
        vels.append(vel_flu[kf_idx])
        fss.append(fs[kf_idx])
        masks.append(kf_mask)
        pasts.append(d_past)
        actions.append(d_act)
        arc_progs.append(prog)
        total_arcs.append(torch.tensor(denom, dtype=torch.float32))

    return {
        "demo_clouds": torch.stack(clouds, dim=0).unsqueeze(0),
        "demo_poses_se3": torch.stack(poses, dim=0).unsqueeze(0),
        "demo_vel_flu": torch.stack(vels, dim=0).unsqueeze(0),
        "demo_flight_state": torch.stack(fss, dim=0).unsqueeze(0),
        "demo_mask": torch.stack(masks, dim=0).unsqueeze(0),
        "demo_past_poses_flu": torch.stack(pasts, dim=0).unsqueeze(0),
        "demo_actions": torch.stack(actions, dim=0).unsqueeze(0),
        "demo_arc_progress": torch.stack(arc_progs, dim=0).unsqueeze(0),
        "demo_total_arc": torch.stack(total_arcs, dim=0).unsqueeze(0),
    }


def ned_vel_to_horizontal_flu(vel_ned: Sequence[float], yaw_enu: float) -> torch.Tensor:
    """Convierte velocidad PX4 NED `[vn, ve, vd]` al marco Horizontal FLU `(1, 3)`."""
    ve, vn, vu = float(vel_ned[1]), float(vel_ned[0]), -float(vel_ned[2])
    c, s = math.cos(yaw_enu), math.sin(yaw_enu)
    return torch.tensor([[c * ve + s * vn, -s * ve + c * vn, vu]], dtype=torch.float32)


def build_receding_horizon_spline(
    t0_s: float,
    pos0_enu: Sequence[float],
    yaw0_enu: float,
    pred_delta_se3: torch.Tensor,
    pred_fs_prob: torch.Tensor,
    dt_step: float,
    landing_descent_mps: float = 0.50,
    z_min_m: float = 0.12,
) -> Dict[str, Any]:
    """Integra los `T` pasos incrementales en ENU y ajusta splines PCHIP evaluables a 50 Hz."""
    T = int(pred_delta_se3.shape[0])
    curr_T = vec4_to_se3(
        torch.tensor(
            [
                float(pos0_enu[0]),
                float(pos0_enu[1]),
                float(pos0_enu[2]),
                float(yaw0_enu),
            ],
            dtype=torch.float64,
        )
    )
    pts = [[float(pos0_enu[0]), float(pos0_enu[1]), float(pos0_enu[2])]]
    yaws = [float(yaw0_enu)]

    dT_cpu = pred_delta_se3.detach().cpu().to(torch.float64)
    fs_cpu = pred_fs_prob.detach().cpu().to(torch.float32)

    for k in range(T):
        cv = se3_to_vec4(curr_T)
        cx, cy, cz, cyaw = (float(cv[i].item()) for i in range(4))
        nv = se3_to_vec4(curr_T @ dT_cpu[k])
        nx, ny, nz, nyaw = (float(nv[i].item()) for i in range(4))
        s_hat = float(fs_cpu[k].item())

        if s_hat < 0.5:
            nx, ny, nyaw = cx, cy, cyaw
            dz = nz - cz
            nz = max(
                z_min_m,
                nz if dz <= -0.20 * dt_step else (cz - landing_descent_mps * dt_step),
            )
        else:
            nz = max(z_min_m, nz)

        curr_T = vec4_to_se3(torch.tensor([nx, ny, nz, nyaw], dtype=torch.float64))
        pts.append([nx, ny, nz])
        yaws.append(nyaw)

    t_knots = np.arange(T + 1, dtype=np.float64) * float(dt_step)
    pos_arr = np.asarray(pts, dtype=np.float64)
    yaw_unwrapped = np.unwrap(np.asarray(yaws, dtype=np.float64))

    ix, iy, iz = (PchipInterpolator(t_knots, pos_arr[:, d]) for d in range(3))
    iyaw = PchipInterpolator(t_knots, yaw_unwrapped)
    return {
        "t0_s": float(t0_s),
        "duration_s": float(t_knots[-1]),
        "ix": ix,
        "iy": iy,
        "iz": iz,
        "iyaw": iyaw,
        "vx": ix.derivative(),
        "vy": iy.derivative(),
        "vz": iz.derivative(),
    }


def eval_horizon_setpoint_enu(
    plan: Dict[str, Any], now_s: float, lead_s: float = 0.08
) -> Tuple[List[float], List[float], float]:
    """Evalúa `(pos_enu, vel_enu, yaw_enu)` compensando el tiempo transcurrido de inferencia."""
    dur = float(plan["duration_s"])
    tau = min(max((float(now_s) - float(plan["t0_s"])) + float(lead_s), 0.0), dur)
    pos_enu = [float(plan["ix"](tau)), float(plan["iy"](tau)), float(plan["iz"](tau))]
    if tau < dur - 1e-4:
        vel_enu = [
            float(plan["vx"](tau)),
            float(plan["vy"](tau)),
            float(plan["vz"](tau)),
        ]
    else:
        vel_enu = [0.0, 0.0, 0.0]
    y_u = float(plan["iyaw"](tau))
    yaw_enu = math.atan2(math.sin(y_u), math.cos(y_u))
    return pos_enu, vel_enu, yaw_enu


class InstantPolicyPilot(BasePilot):
    """Nodo ROS 2 de control cerrado *Instant Policy* para PX4 SITL + Gazebo Harmonic."""

    TAKEOFF_DEFAULT_Z = 1.5
    LANDING_MAX_POS_AGE_S = 0.5
    LANDING_MAX_DETECTOR_AGE_S = 1.5
    LANDING_MAX_Z_ENU_M = 0.25

    def __init__(self) -> None:
        if not HAS_ROS2:
            raise RuntimeError(
                "ROS 2 (rclpy/px4_msgs) no disponible. Ejecute: "
                "source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash"
            )
        super().__init__("instant_policy_pilot")

        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("waypoints_file", "")
        self.declare_parameter("demos_dir", "")
        self.declare_parameter("num_demos", 0)
        self.declare_parameter("num_keyframes", "")
        self.declare_parameter("t_exec", 4)
        self.declare_parameter("ddim_steps", 4)
        self.declare_parameter("lead_time_s", 0.08)
        self.declare_parameter("landing_confirm_cycles", 2)
        self.declare_parameter("landing_persistence_s", 3.0)
        self.declare_parameter("landing_timeout_s", 18.0)
        self.declare_parameter("mission_timeout_s", 180.0)
        self.declare_parameter("device", "auto")

        ckpt_str = (
            self.get_parameter("checkpoint_path").get_parameter_value().string_value
        )
        wp_str = self.get_parameter("waypoints_file").get_parameter_value().string_value
        demos_str = self.get_parameter("demos_dir").get_parameter_value().string_value
        if not ckpt_str or not wp_str:
            self.get_logger().fatal(
                "Debe especificar 'checkpoint_path' y 'waypoints_file'."
            )
            raise SystemExit(1)

        wp_path = Path(wp_str).resolve()
        if not wp_path.is_file():
            self.get_logger().fatal(f"No existe waypoints_file: {wp_path}")
            raise SystemExit(1)

        with open(wp_path, "r", encoding="utf-8") as fh:
            wp_cfg = yaml.safe_load(fh)

        dev_arg = self.get_parameter("device").get_parameter_value().string_value
        self.device = torch.device(
            "cuda"
            if (dev_arg == "auto" and torch.cuda.is_available())
            else ("cpu" if dev_arg == "auto" else dev_arg)
        )
        self.model, ckpt_cfg = load_policy_from_checkpoint(ckpt_str, device=self.device)

        n_demos_param = int(
            self.get_parameter("num_demos").get_parameter_value().integer_value
        )
        n_demos = (
            n_demos_param if n_demos_param > 0 else int(ckpt_cfg.get("num_demos", 2))
        )
        kf_str = (
            self.get_parameter("num_keyframes")
            .get_parameter_value()
            .string_value.strip()
        )
        num_kf: Union[int, str] = (
            ("adaptive" if kf_str.lower() == "adaptive" else int(kf_str))
            if kf_str
            else ckpt_cfg.get("num_keyframes", 20)
        )
        max_kf = int(ckpt_cfg.get("max_keyframes", 24))

        demos_root = (
            Path(demos_str).resolve()
            if demos_str
            else (
                wp_path.parent.parent
                if wp_path.parent.name.startswith("episode_")
                else wp_path.parent
            )
        )
        excl_dir = (
            wp_path.parent if wp_path.parent.name.startswith("episode_") else None
        )
        demos = load_demos_from_directory(
            demos_root,
            n_demos,
            num_kf,
            max_kf,
            horizon=self.model.horizon,
            action_stride=self.model.action_stride,
            num_past_poses=self.model.num_past_poses,
            past_stride=self.model.past_stride,
            exclude_ep_dir=excl_dir,
        )

        with torch.no_grad():
            self.ctx_cache = self.model.encode_context(
                demos["demo_clouds"].to(self.device),
                demos["demo_poses_se3"].to(self.device),
                demos["demo_vel_flu"].to(self.device),
                demos["demo_flight_state"].to(self.device),
                demo_mask=demos["demo_mask"].to(self.device),
                demo_past_poses_flu=demos["demo_past_poses_flu"].to(self.device),
                demo_actions=demos["demo_actions"].to(self.device),
                demo_arc_progress=demos["demo_arc_progress"].to(self.device),
                demo_total_arc=demos["demo_total_arc"].to(self.device),
            )
        self.mean_demo_arc_m = float(self.ctx_cache["mean_demo_arc_m"][0].item())
        self._pose_history_10hz: List[torch.Tensor] = []
        self._last_hist_sample_s = -1e9
        self._cum_arc_m = 0.0

        # `landmarks` y `landing_pad` se pasan SOLO al sensor LiDAR sintético, nunca al controlador
        self.landmarks = wp_cfg.get("landmarks") or []
        self.landing_pad = wp_cfg.get("landing", None)
        self.lidar_gen = SyntheticLidarGenerator(
            r_max=10.0, scale_factor=1.0, target_points=2048
        )

        sp = wp_cfg.get("start_pose") or {}
        self.start_enu = [
            float(sp.get("x", 0.0)),
            float(sp.get("y", 0.0)),
            float(sp.get("z", self.TAKEOFF_DEFAULT_Z)),
        ]
        self.start_yaw_enu = float(sp.get("yaw", 0.0))

        self.t_exec = max(
            1,
            min(
                int(self.get_parameter("t_exec").get_parameter_value().integer_value),
                self.model.horizon,
            ),
        )
        self.ddim_steps = max(
            1, int(self.get_parameter("ddim_steps").get_parameter_value().integer_value)
        )
        self.lead_time_s = float(
            self.get_parameter("lead_time_s").get_parameter_value().double_value
        )
        self.landing_confirm_cycles = max(
            1,
            int(
                self.get_parameter("landing_confirm_cycles")
                .get_parameter_value()
                .integer_value
            ),
        )
        self.landing_persistence_s = float(
            self.get_parameter("landing_persistence_s")
            .get_parameter_value()
            .double_value
        )
        self.landing_timeout_s = float(
            self.get_parameter("landing_timeout_s").get_parameter_value().double_value
        )
        self.mission_timeout_s = float(
            self.get_parameter("mission_timeout_s").get_parameter_value().double_value
        )
        self.dt_step = float(self.model.dt * self.model.action_stride)
        self.replan_period_s = self.t_exec * self.dt_step

        self.current_vel_ned = [0.0, 0.0, 0.0]
        self.current_heading_ned = 0.0
        self._takeoff_alt_reached = False
        self.curr_flight_state = 1.0
        self.landing_streak = 0
        self.infer_step_idx = 0
        self.mission_start_s: Optional[float] = None
        self.land_start_time = None
        self.landed_persistence_start_time = None
        self.land_latch_ned = [0.0, 0.0, 0.0]
        self.target_yaw_ned = self.yaw_gazebo_to_ned(self.start_yaw_enu)
        self.exit_code = 0

        self._plan_lock = threading.Lock()
        self._active_plan: Optional[Dict[str, Any]] = None
        self._pending_should_land: Optional[bool] = None
        self._infer_busy = False
        self._last_plan_trigger_s = -1e9

        self.get_logger().info(
            f"InstantPolicyPilot listo (device={self.device}, N_demos={n_demos}, L={num_kf}, "
            f"T={self.model.horizon}, T_exec={self.t_exec}, K={self.ddim_steps})."
        )
        self.timer = self.create_timer(0.02, self._control_loop)

    def _pos_callback(self, msg: VehicleLocalPosition) -> None:
        super()._pos_callback(msg)
        if all(math.isfinite(float(v)) for v in (msg.vx, msg.vy, msg.vz)):
            self.current_vel_ned = [float(msg.vx), float(msg.vy), float(msg.vz)]
        if math.isfinite(float(msg.heading)):
            self.current_heading_ned = float(msg.heading)

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _run_inference_worker(
        self,
        snap_t_s: float,
        pos_enu: List[float],
        yaw_enu: float,
        vel_ned: List[float],
        fs_val: float,
        step_seed: int,
        live_past: Optional[torch.Tensor],
        live_prog: float,
    ) -> None:
        t_wall = time.perf_counter()
        try:
            cloud_np = self.lidar_gen.generate_pointcloud(
                drone_pose=[pos_enu[0], pos_enu[1], pos_enu[2], yaw_enu],
                landmarks=self.landmarks,
                landing=self.landing_pad,
                as_tensor=False,
                seed=42 + step_seed,
            )
            live_cloud = (
                torch.from_numpy(np.asarray(cloud_np, dtype=np.float32))
                .unsqueeze(0)
                .to(self.device)
            )
            live_vel = ned_vel_to_horizontal_flu(vel_ned, yaw_enu).to(self.device)
            live_fs = torch.tensor([[fs_val]], dtype=torch.float32, device=self.device)

            dT, fs_prob = self.model.predict_actions(
                live_cloud=live_cloud,
                live_vel_flu=live_vel,
                live_flight_state=live_fs,
                ctx_cache=self.ctx_cache,
                num_ddim_steps=self.ddim_steps,
                live_past_poses_flu=live_past,
                live_progress=torch.tensor([[live_prog]], device=self.device),
            )
            should_land = bool(float(fs_prob[0, : self.t_exec].mean().item()) < 0.5)
            plan = build_receding_horizon_spline(
                t0_s=snap_t_s,
                pos0_enu=pos_enu,
                yaw0_enu=yaw_enu,
                pred_delta_se3=dT[0],
                pred_fs_prob=fs_prob[0],
                dt_step=self.dt_step,
            )
            plan["latency_ms"] = (time.perf_counter() - t_wall) * 1000.0
            with self._plan_lock:
                self._active_plan = plan
                self._pending_should_land = should_land
        except Exception as exc:
            self.get_logger().error(f"Error en worker de inferencia: {exc}")
        finally:
            with self._plan_lock:
                self._infer_busy = False

    def _control_loop(self) -> None:
        if self.px4_timestamp == 0:
            return

        now_s = self._now_s()
        target_ned = list(self.current_pos_ned)
        vel_ff_ned: Optional[List[float]] = None

        if self.nav_state == 0:
            self.target_yaw_ned = self.yaw_gazebo_to_ned(self.start_yaw_enu)

        elif self.nav_state == 1:
            curr_enu = self.ned_to_gazebo(self.current_pos_ned)
            self.target_yaw_ned = self.yaw_gazebo_to_ned(self.start_yaw_enu)
            if not self._takeoff_alt_reached:
                target_ned = self.gazebo_to_ned([0.0, 0.0, self.start_enu[2]])
                if abs(curr_enu[2] - self.start_enu[2]) < 0.20:
                    self._takeoff_alt_reached = True
            else:
                target_ned = self.gazebo_to_ned(self.start_enu)
                if math.dist(curr_enu, self.start_enu) < 0.25:
                    self.nav_state = 2
                    self.mission_start_s = now_s
                    self.get_logger().info(
                        "start_pose alcanzada. Activando lazo cerrado Instant Policy..."
                    )

        elif self.nav_state == 2:
            if (
                self.mission_start_s is not None
                and (now_s - self.mission_start_s) >= self.mission_timeout_s
            ):
                self.get_logger().error(
                    f"Timeout de misión ({self.mission_timeout_s:.1f}s). Saliendo con error."
                )
                self.exit_code = 1
                self.nav_state = 5

            if now_s - self._last_hist_sample_s >= self.model.dt:
                self._last_hist_sample_s = now_s
                pos_h = self.ned_to_gazebo(self.current_pos_ned)
                yaw_h = self.yaw_ned_to_gazebo(self.current_heading_ned)
                T_h = vec4_to_se3(
                    torch.tensor(
                        [pos_h[0], pos_h[1], pos_h[2], yaw_h], dtype=torch.float32
                    )
                )
                if self._pose_history_10hz:
                    self._cum_arc_m += float(
                        torch.linalg.norm(
                            T_h[:3, 3] - self._pose_history_10hz[-1][:3, 3]
                        ).item()
                    )
                self._pose_history_10hz.append(T_h)
                max_hist = self.model.num_past_poses * self.model.past_stride + 4
                if len(self._pose_history_10hz) > max_hist:
                    self._pose_history_10hz = self._pose_history_10hz[-max_hist:]

            with self._plan_lock:
                if self._pending_should_land is not None:
                    should_land = self._pending_should_land
                    self._pending_should_land = None
                    self.curr_flight_state = 0.0 if should_land else 1.0
                    self.landing_streak = (
                        (self.landing_streak + 1) if should_land else 0
                    )
                    if self.landing_streak >= self.landing_confirm_cycles:
                        self.land_latch_ned = list(self.current_pos_ned)
                        self.get_logger().info(
                            f"s_hat < 0.5 sostenido ({self.landing_streak} ciclos). Enclavando VEHICLE_CMD_NAV_LAND..."
                        )
                        self.nav_state = 3
                busy = self._infer_busy
                active_plan = self._active_plan

            if (
                self.nav_state == 2
                and (not busy)
                and (now_s - self._last_plan_trigger_s >= self.replan_period_s)
            ):
                with self._plan_lock:
                    self._infer_busy = True
                self._last_plan_trigger_s = now_s
                self.infer_step_idx += 1
                pos_enu = self.ned_to_gazebo(self.current_pos_ned)
                yaw_enu = self.yaw_ned_to_gazebo(self.current_heading_ned)

                curr_T = vec4_to_se3(
                    torch.tensor(
                        [pos_enu[0], pos_enu[1], pos_enu[2], yaw_enu],
                        dtype=torch.float32,
                    )
                )
                live_past: Optional[torch.Tensor] = None
                if self.model.num_past_poses > 0 and self._pose_history_10hz:
                    live_past = (
                        compute_past_poses_flu(
                            torch.stack(self._pose_history_10hz, dim=0),
                            curr_T,
                            len(self._pose_history_10hz) - 1,
                            num_past_poses=self.model.num_past_poses,
                            past_stride=self.model.past_stride,
                        )
                        .unsqueeze(0)
                        .to(self.device)
                    )
                live_prog = min(
                    max(self._cum_arc_m / max(self.mean_demo_arc_m, 1.0), 0.0), 1.5
                )

                threading.Thread(
                    target=self._run_inference_worker,
                    args=(
                        now_s,
                        pos_enu,
                        yaw_enu,
                        list(self.current_vel_ned),
                        self.curr_flight_state,
                        self.infer_step_idx,
                        live_past,
                        live_prog,
                    ),
                    daemon=True,
                ).start()

            if self.nav_state == 2 and active_plan is not None:
                sp_enu, v_enu, y_enu = eval_horizon_setpoint_enu(
                    active_plan, now_s, lead_s=self.lead_time_s
                )
                target_ned = self.gazebo_to_ned(sp_enu)
                vel_ff_ned = self.gazebo_to_ned(v_enu)
                self.target_yaw_ned = self.yaw_gazebo_to_ned(y_enu)

        elif self.nav_state == 3:
            target_ned = list(self.land_latch_ned)
            self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.nav_state = 4

        elif self.nav_state == 4:
            now_clk = self.get_clock().now()
            if self.land_start_time is None:
                self.land_start_time = now_clk
            elapsed = (now_clk - self.land_start_time).nanoseconds * 1e-9
            curr_enu = self.ned_to_gazebo(self.current_pos_ned)
            pos_age = (
                (now_clk - self.last_pos_recv_time).nanoseconds * 1e-9
                if self.last_pos_recv_time
                else float("inf")
            )
            ld_age = (
                (now_clk - self.last_land_detected_recv_time).nanoseconds * 1e-9
                if self.last_land_detected_recv_time
                else float("inf")
            )

            ok = bool(
                0.0 <= pos_age <= self.LANDING_MAX_POS_AGE_S
                and 0.0 <= ld_age <= self.LANDING_MAX_DETECTOR_AGE_S
                and self.landed_detected
                and curr_enu[2] <= self.LANDING_MAX_Z_ENU_M
            )
            if ok:
                if self.landed_persistence_start_time is None:
                    self.landed_persistence_start_time = now_clk
                persisted_s = (
                    now_clk - self.landed_persistence_start_time
                ).nanoseconds * 1e-9
            else:
                self.landed_persistence_start_time = None
                persisted_s = 0.0

            if ok and persisted_s >= self.landing_persistence_s:
                self.get_logger().info(
                    f"Aterrizaje confirmado (z={curr_enu[2]:.2f}m, persisted={persisted_s:.2f}s)."
                )
                self.exit_code = 0
                self.nav_state = 5
            elif elapsed >= self.landing_timeout_s:
                self.get_logger().error(
                    f"Timeout de aterrizaje ({elapsed:.1f}s >= {self.landing_timeout_s:.1f}s)."
                )
                self.exit_code = 1
                self.nav_state = 5

        elif self.nav_state == 5:
            raise SystemExit(self.exit_code)

        self.publish_offboard_mode(use_velocity=(vel_ff_ned is not None))
        if self.nav_state < 4:
            self.publish_trajectory_setpoint(
                target_ned[0],
                target_ned[1],
                target_ned[2],
                self.target_yaw_ned,
                velocity=vel_ff_ned,
            )
        self.handle_arming()


def main(args=None) -> None:
    if not HAS_ROS2:
        raise RuntimeError(
            "Ejecute source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash"
        )
    rclpy.init(args=args)
    node = InstantPolicyPilot()
    exit_code = 0
    try:
        rclpy.spin(node)
    except SystemExit as e:
        exit_code = int(e.code) if isinstance(e.code, int) else (1 if e.code else 0)
        node.get_logger().info(f"Nodo terminado con codigo {exit_code}.")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
