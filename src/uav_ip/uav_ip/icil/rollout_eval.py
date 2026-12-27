# src/uav_ip/uav_ip/icil/rollout_eval.py
"""
rollout_eval.py — Etapa 6:
Evaluador en lazo cerrado cinemático a 10 Hz -> interpolación PCHIP 50 Hz -> validate_episode_data.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
from torch import Tensor
import yaml

from uav_ip.icil.dataset import InContextDataset, extract_nominal_horizon
from uav_ip.icil.geometry import se3_to_vec4, vec4_to_se3
from uav_ip.icil.policy_net import InstantPolicyNet
from uav_ip.synthetic_lidar import SyntheticLidarGenerator
from uav_ip.validate_episode import validate_episode_data


def load_episode_waypoints(pt_path: Union[Path, str]) -> Dict[str, Any]:
    """Carga el diccionario `waypoints.yaml` asociado a un archivo `heterodata.pt` o directorio de episodio."""
    p = Path(pt_path)
    ep_dir = p if p.is_dir() else p.parent
    for cand in (ep_dir / "waypoints.yaml", ep_dir.parent / "waypoints.yaml"):
        if cand.is_file():
            with open(cand, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            if isinstance(cfg, dict):
                return cfg
    raise FileNotFoundError(f"No se encontró waypoints.yaml para {pt_path}")


def select_task_demos(
    dataset: InContextDataset,
    task_id: str,
    exclude_ep_idx: int,
    num_demos: Optional[int] = None,
) -> Dict[str, Tensor]:
    """Selecciona determinísticamente `N_demos` demostraciones del mismo task con batch `B=1`."""
    n_demos = dataset.num_demos if num_demos is None else int(num_demos)
    all_eps = dataset.task_to_episodes[task_id]
    candidates = [idx for idx in all_eps if idx != exclude_ep_idx] or list(all_eps)
    chosen = [candidates[k % len(candidates)] for k in range(n_demos)]

    return {
        "demo_clouds": torch.stack([dataset.episodes[d]["demo_cloud"] for d in chosen], dim=0).unsqueeze(0),
        "demo_poses_se3": torch.stack([dataset.episodes[d]["demo_pose_se3"] for d in chosen], dim=0).unsqueeze(0),
        "demo_vel_flu": torch.stack([dataset.episodes[d]["demo_vel_flu"] for d in chosen], dim=0).unsqueeze(0),
        "demo_flight_state": torch.stack(
            [dataset.episodes[d]["demo_flight_state"] for d in chosen], dim=0
        ).unsqueeze(0),
        "demo_mask": torch.stack([dataset.episodes[d]["demo_mask"] for d in chosen], dim=0).unsqueeze(0),
    }


def interpolate_rollout_to_50hz_telemetry(
    timestamps_s: np.ndarray,
    pos_enu: np.ndarray,
    yaw_enu: np.ndarray,
    landed: bool,
    sample_rate_hz: float = 50.0,
    rest_duration_s: float = 1.0,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Interpola una trayectoria ENU cerrada (10 Hz) a 50 Hz con splines PCHIP y empaqueta
    telemetría PX4 NED compatible con `validate_episode_data`. Solo añade ventana de
    reposo con `VehicleLandDetected.landed = True` si el episodio aterrizó (`landed=True`).
    """
    t_in = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    pos_in = np.asarray(pos_enu, dtype=np.float64)
    yaw_in = np.asarray(yaw_enu, dtype=np.float64).reshape(-1)

    if len(t_in) < 2:
        t_in = np.array([0.0, 0.1], dtype=np.float64)
        pos_in = np.vstack([pos_in[:1], pos_in[:1]])
        yaw_in = np.array([yaw_in[0], yaw_in[0]], dtype=np.float64)

    dt = 1.0 / float(sample_rate_hz)
    t_end = float(t_in[-1])
    t_flight = np.arange(0.0, t_end + 0.5 * dt, dt, dtype=np.float64)
    if t_flight[-1] > t_end:
        t_flight[-1] = t_end

    xf = PchipInterpolator(t_in, pos_in[:, 0])(t_flight)
    yf = PchipInterpolator(t_in, pos_in[:, 1])(t_flight)
    zf = PchipInterpolator(t_in, pos_in[:, 2])(t_flight)
    yaw_unwrapped = PchipInterpolator(t_in, np.unwrap(yaw_in))(t_flight)
    yawf = np.arctan2(np.sin(yaw_unwrapped), np.cos(yaw_unwrapped))

    if landed:
        n_rest = max(10, int(round(float(rest_duration_s) / dt)))
        t_rest = t_end + np.arange(1, n_rest + 1, dtype=np.float64) * dt
        t_eval = np.concatenate([t_flight, t_rest])
        xe = np.concatenate([xf, np.full(n_rest, xf[-1])])
        ye = np.concatenate([yf, np.full(n_rest, yf[-1])])
        ze = np.concatenate([zf, np.full(n_rest, zf[-1])])
        yawe = np.concatenate([yawf, np.full(n_rest, yawf[-1])])
        rest_start_idx = len(t_flight)
    else:
        t_eval, xe, ye, ze, yawe = t_flight, xf, yf, zf, yawf
        rest_start_idx = len(t_eval) + 1

    pos_50 = np.column_stack([xe, ye, ze])
    n_total = len(t_eval)
    vel_50 = np.zeros_like(pos_50)
    if n_total > 1:
        vel_50[1:] = np.diff(pos_50, axis=0) / dt
        vel_50[0] = vel_50[1]
    if landed:
        vel_50[rest_start_idx:] = 0.0

    base_s = 100.0
    odom_msgs: List[Dict[str, Any]] = []
    for i in range(n_total):
        t_us = int(round((base_s + t_eval[i]) * 1e6))
        yaw_ned = math.pi / 2.0 - float(yawe[i])
        odom_msgs.append(
            {
                "timestamp": t_us * 1000,
                "timestamp_us": t_us,
                "timestamp_sample_us": t_us,
                "pose_frame": 1,
                "velocity_frame": 1,
                "position": [float(pos_50[i, 1]), float(pos_50[i, 0]), float(-pos_50[i, 2])],
                "q": [math.cos(0.5 * yaw_ned), 0.0, 0.0, math.sin(0.5 * yaw_ned)],
                "velocity": [float(vel_50[i, 1]), float(vel_50[i, 0]), float(-vel_50[i, 2])],
                "reset_counter": 0,
            }
        )

    step_ld = max(1, int(round(0.20 / dt)))
    land_msgs: List[Dict[str, Any]] = []
    for idx in range(0, n_total, step_ld):
        t_us_ld = int(round((base_s + t_eval[idx]) * 1e6))
        is_landed = bool(landed and idx >= rest_start_idx)
        land_msgs.append(
            {
                "timestamp": t_us_ld * 1000,
                "timestamp_us": t_us_ld,
                "landed": is_landed,
                "ground_contact": is_landed,
                "maybe_landed": is_landed,
                "freefall": False,
                "at_rest": is_landed,
            }
        )
    last_t_us = int(round((base_s + t_eval[-1]) * 1e6))
    if not land_msgs or land_msgs[-1]["timestamp_us"] != last_t_us:
        is_landed = bool(landed)
        land_msgs.append(
            {
                "timestamp": last_t_us * 1000,
                "timestamp_us": last_t_us,
                "landed": is_landed,
                "ground_contact": is_landed,
                "maybe_landed": is_landed,
                "freefall": False,
                "at_rest": is_landed,
            }
        )

    return {
        "odometry": odom_msgs,
        "local_pos": [],
        "land_detected": land_msgs,
        "vehicle_status": [],
        "setpoints": [],
        "timesync_status": [],
    }


@torch.no_grad()
def rollout_episode(
    ep: Dict[str, Any],
    waypoints_cfg: Dict[str, Any],
    model: Optional[InstantPolicyNet] = None,
    demos: Optional[Dict[str, Tensor]] = None,
    ctx_cache: Optional[Dict[str, Tensor]] = None,
    lidar_gen: Optional[SyntheticLidarGenerator] = None,
    *,
    oracle: bool = False,
    t_exec: int = 4,
    num_ddim_steps: int = 8,
    horizon: Optional[int] = None,
    action_stride: Optional[int] = None,
    dt: Optional[float] = None,
    z_landing: float = 0.08,
    landing_descent_mps: float = 0.50,
    max_steps: Optional[int] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Ejecuta un rollout cerrado cinemático a 10 Hz y lo audita con PCHIP 50 Hz + `validate_episode_data`."""
    if not oracle and model is None:
        raise ValueError("Debe proporcionar `model` cuando `oracle=False`.")

    T = int(horizon if horizon is not None else (model.horizon if model is not None else 8))
    stride = max(1, int(action_stride if action_stride is not None else (model.action_stride if model is not None else 1)))
    dt_base = float(dt if dt is not None else (model.dt if model is not None else 0.1))
    dt_step = dt_base * stride
    exec_steps = max(1, min(int(t_exec), T))

    T_ep = int(ep["pos_enu"].shape[0])
    limit_steps = int(max_steps) if max_steps is not None else max(T_ep + 60, int(round(T_ep * 1.5)))

    if not oracle:
        assert model is not None
        if hasattr(model, "eval"):
            model.eval()
        if device is None:
            params = list(model.parameters()) if isinstance(model, torch.nn.Module) else []
            device = params[0].device if params else torch.device("cpu")

        if ctx_cache is None:
            if demos is None:
                raise ValueError("Pase `demos` o `ctx_cache` cuando `oracle=False`.")
            add_b = demos["demo_clouds"].ndim == 4
            d_clouds = (demos["demo_clouds"].unsqueeze(0) if add_b else demos["demo_clouds"]).to(device)
            d_poses = (demos["demo_poses_se3"].unsqueeze(0) if add_b else demos["demo_poses_se3"]).to(device)
            d_vel = (demos["demo_vel_flu"].unsqueeze(0) if add_b else demos["demo_vel_flu"]).to(device)
            d_fs = (demos["demo_flight_state"].unsqueeze(0) if add_b else demos["demo_flight_state"]).to(device)
            d_mask = demos.get("demo_mask")
            if d_mask is not None:
                d_mask = (d_mask.unsqueeze(0) if add_b else d_mask).to(device)
            ctx_cache = model.encode_context(d_clouds, d_poses, d_vel, d_fs, demo_mask=d_mask)

        if lidar_gen is None:
            lidar_gen = SyntheticLidarGenerator(r_max=10.0, scale_factor=1.0, target_points=2048)

    # `landmarks` y `landing_pad` se usan únicamente en el renderizador LiDAR, nunca en el control
    landmarks = waypoints_cfg.get("landmarks", [])
    landing_pad = waypoints_cfg.get("landing", None)

    init_pos = ep["pos_enu"][0].detach().cpu().to(torch.float64)
    init_yaw = float(ep["yaw_enu"][0].item())
    curr_T = vec4_to_se3(torch.tensor([init_pos[0].item(), init_pos[1].item(), init_pos[2].item(), init_yaw], dtype=torch.float64))
    curr_vel_flu = ep["vel_flu"][0].detach().cpu().to(torch.float32).clone()
    curr_fs = float(ep["flight_state"][0].item())

    traj_t: List[float] = [0.0]
    traj_pos: List[np.ndarray] = [init_pos.numpy().copy()]
    traj_yaw: List[float] = [init_yaw]

    step_count = 0
    landed = False

    while step_count < limit_steps and not landed:
        if oracle:
            ep_cursor = step_count * stride
            if ep_cursor < T_ep - 1:
                gt_dT, gt_fs, _ = extract_nominal_horizon(ep, ep_cursor, horizon=T, action_stride=stride)
                pred_delta_se3 = gt_dT.detach().cpu().to(torch.float64)
                pred_fs_prob = gt_fs.detach().cpu().to(torch.float32)
            else:
                pred_delta_se3 = torch.eye(4, dtype=torch.float64).unsqueeze(0).expand(T, 4, 4).clone()
                pred_fs_prob = torch.zeros((T, 1), dtype=torch.float32)
        else:
            assert model is not None and lidar_gen is not None and device is not None
            curr_v = se3_to_vec4(curr_T)
            pose_list = [float(curr_v[0].item()), float(curr_v[1].item()), float(curr_v[2].item()), float(curr_v[3].item())]
            cloud_np = lidar_gen.generate_pointcloud(
                drone_pose=pose_list,
                landmarks=landmarks,
                landing=landing_pad,
                as_tensor=False,
                seed=int(seed + step_count),
            )
            live_cloud = torch.from_numpy(np.asarray(cloud_np, dtype=np.float32)).unsqueeze(0).to(device=device)
            live_vel = curr_vel_flu.view(1, 3).to(device=device, dtype=torch.float32)
            live_fs = torch.tensor([[curr_fs]], device=device, dtype=torch.float32)

            dT_out, fs_out = model.predict_actions(
                live_cloud=live_cloud,
                live_vel_flu=live_vel,
                live_flight_state=live_fs,
                ctx_cache=ctx_cache,
                num_ddim_steps=num_ddim_steps,
            )
            pred_delta_se3 = dT_out[0].detach().cpu().to(torch.float64)
            pred_fs_prob = fs_out[0].detach().cpu().to(torch.float32)

        for k in range(exec_steps):
            if step_count >= limit_steps:
                break

            curr_v = se3_to_vec4(curr_T)
            curr_x, curr_y, curr_z, curr_yaw = (float(curr_v[i].item()) for i in range(4))
            cand_v = se3_to_vec4(curr_T @ pred_delta_se3[k])
            cand_x, cand_y, cand_z, cand_yaw = (float(cand_v[i].item()) for i in range(4))
            s_hat = float(pred_fs_prob[k].item())

            # Aterrizaje honesto: fijar (curr_x, curr_y) y descender verticalmente sin leer `landing`
            honest_descent = (not oracle and s_hat < 0.5) or (oracle and (step_count * stride) >= T_ep - 1)
            if honest_descent:
                next_x, next_y, next_yaw = curr_x, curr_y, curr_yaw
                dz_cand = cand_z - curr_z
                raw_z = cand_z if dz_cand <= -0.20 * dt_step else (curr_z - float(landing_descent_mps) * dt_step)
                next_z = max(float(z_landing), raw_z)
                curr_fs = 0.0
                if next_z <= float(z_landing) + 1e-6:
                    landed = True
            else:
                next_x, next_y, next_z, next_yaw = cand_x, cand_y, max(0.0, cand_z), cand_yaw
                curr_fs = 0.0 if s_hat < 0.5 else 1.0

            next_T = vec4_to_se3(torch.tensor([next_x, next_y, next_z, next_yaw], dtype=torch.float64))
            vel_enu = (next_T[:3, 3] - curr_T[:3, 3]) / dt_step
            curr_vel_flu = torch.matmul(next_T[:3, :3].T, vel_enu).to(torch.float32)

            curr_T = next_T
            step_count += 1
            traj_t.append(step_count * dt_step)
            traj_pos.append(np.array([next_x, next_y, next_z], dtype=np.float64))
            traj_yaw.append(next_yaw)

            if landed:
                break

    rollout_t = np.asarray(traj_t, dtype=np.float64)
    rollout_pos = np.vstack(traj_pos).astype(np.float64)
    rollout_yaw = np.asarray(traj_yaw, dtype=np.float64)

    gt_pos = ep["pos_enu"].detach().cpu().numpy().astype(np.float64)
    if stride == 1 and abs(dt_step - 0.1) < 1e-9 and len(rollout_pos) >= T_ep:
        aligned_pos = rollout_pos[:T_ep]
    else:
        t_gt = np.arange(T_ep, dtype=np.float64) * 0.1
        aligned_pos = np.column_stack([np.interp(t_gt, rollout_t, rollout_pos[:, d]) for d in range(3)])

    disp_err = np.linalg.norm(aligned_pos - gt_pos, axis=-1)
    ade_m = float(np.mean(disp_err))
    fde_m = float(disp_err[-1])

    telemetry_50hz = interpolate_rollout_to_50hz_telemetry(
        timestamps_s=rollout_t,
        pos_enu=rollout_pos,
        yaw_enu=rollout_yaw,
        landed=landed,
    )
    report = validate_episode_data(telemetry_50hz, waypoints_cfg, pilot_exit_code=0)

    return {
        "validation_status": report["validation_status"],
        "accepted": bool(report["validation_status"] == "accepted"),
        "rejection_reasons": report["rejection_reasons"],
        "ade_m": ade_m,
        "fde_m": fde_m,
        "landed": landed,
        "num_steps": step_count,
        "rollout_t_s": rollout_t,
        "rollout_pos_enu": rollout_pos,
        "rollout_yaw_enu": rollout_yaw,
        "validation_report": report,
    }


@torch.no_grad()
def evaluate_dataset_rollouts(
    dataset: InContextDataset,
    model: Optional[InstantPolicyNet] = None,
    *,
    oracle: bool = False,
    t_exec: int = 4,
    num_ddim_steps: int = 8,
    num_demos: Optional[int] = None,
    one_episode_per_task: bool = False,
    max_episodes: Optional[int] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evalúa un conjunto de episodios de `InContextDataset` en lazo cerrado y resume métricas."""
    lidar_gen = None if oracle else SyntheticLidarGenerator(r_max=10.0, scale_factor=1.0, target_points=2048)

    if one_episode_per_task:
        ep_indices = [eps[0] for eps in dataset.task_to_episodes.values() if eps]
    else:
        ep_indices = list(range(len(dataset.episodes)))
    if max_episodes is not None:
        ep_indices = ep_indices[: int(max_episodes)]

    results: List[Dict[str, Any]] = []
    for idx, ep_idx in enumerate(ep_indices):
        ep = dataset.episodes[ep_idx]
        wp_cfg = load_episode_waypoints(ep["pt_path"])
        demos = None if oracle else select_task_demos(dataset, ep["task_id"], ep_idx, num_demos=num_demos)
        res = rollout_episode(
            ep=ep,
            waypoints_cfg=wp_cfg,
            model=model,
            demos=demos,
            lidar_gen=lidar_gen,
            oracle=oracle,
            t_exec=t_exec,
            num_ddim_steps=num_ddim_steps,
            seed=seed + idx * 1000,
            device=device,
        )
        res["task_id"] = ep["task_id"]
        res["episode_id"] = ep["episode_id"]
        results.append(res)

    n_eval = len(results)
    n_acc = sum(1 for r in results if r["accepted"])
    return {
        "num_episodes": n_eval,
        "num_accepted": n_acc,
        "success_rate": float(n_acc / max(1, n_eval)),
        "mean_ade_m": float(np.mean([r["ade_m"] for r in results])) if results else 0.0,
        "mean_fde_m": float(np.mean([r["fde_m"] for r in results])) if results else 0.0,
        "results": results,
    }