"""Dataset In-Context, splits JSON, keyframes por arco, historial SE(3) y horizonte 4-DoF."""

from __future__ import annotations

from collections import OrderedDict
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.utils.data import Dataset

from uav_ip.icil.geometry import (
    cumulative_to_incremental,
    invert_se3,
    se3_to_vec4,
    vec4_to_se3,
    wrap_angle,
)

SPLIT_MAP: Dict[str, str] = {
    "train": "train",
    "val": "val",
    "held_out": "held_out",
    "test": "held_out",
}


def load_split_tasks(dataset_root: Union[Path, str], split: str) -> List[str]:
    """Carga estrictamente la lista de tareas desde splits/{train,val,held_out}_tasks.json."""
    if split not in SPLIT_MAP:
        raise ValueError(
            f"Split desconocido '{split}'. Opciones validas: {list(SPLIT_MAP.keys())}"
        )

    canonical_split = SPLIT_MAP[split]
    split_file = Path(dataset_root) / "splits" / f"{canonical_split}_tasks.json"
    if not split_file.is_file():
        raise FileNotFoundError(f"No existe el archivo de split oficial: {split_file}")

    with open(split_file, "r", encoding="utf-8") as f:
        payload = json.load(f)

    tasks = payload.get("tasks", [])
    if not isinstance(tasks, list) or len(tasks) == 0:
        raise ValueError(
            f"El archivo de split {split_file} no contiene una lista valida en 'tasks'."
        )
    return [str(t) for t in tasks]


def compute_arc_length(pos_enu: Tensor) -> Tensor:
    """Longitud de arco acumulada (T,) en metros (estrictamente invariante a SE(3))."""
    if pos_enu.shape[0] == 0:
        return torch.zeros((0,), dtype=torch.float32, device=pos_enu.device)
    if pos_enu.shape[0] == 1:
        return torch.zeros((1,), dtype=torch.float32, device=pos_enu.device)
    pos = pos_enu.detach().to(dtype=torch.float64)
    seg_dists = torch.linalg.norm(pos[1:] - pos[:-1], dim=-1)
    arc = torch.cat(
        [
            torch.zeros(1, dtype=torch.float64, device=pos.device),
            torch.cumsum(seg_dists, dim=0),
        ],
        dim=0,
    )
    return arc.to(dtype=torch.float32)


def compute_past_poses_flu(
    pose_se3_seq: Tensor,
    curr_pose_se3: Tensor,
    t_ref: int,
    num_past_poses: int = 8,
    past_stride: int = 3,
) -> Tensor:
    """
    Historial local SE(3)-invariante (4 * num_past_poses,):
    T_rel(m) = T_we(curr)^{-1} @ T_we(max(0, t_ref - m * past_stride)) -> [dx, dy, dz, dyaw].
    """
    h_p = max(0, int(num_past_poses))
    if h_p == 0:
        return torch.zeros((0,), dtype=torch.float32, device=curr_pose_se3.device)

    stride = max(1, int(past_stride))
    m = torch.arange(1, h_p + 1, dtype=torch.long, device=pose_se3_seq.device)
    past_idx = torch.clamp(int(t_ref) - m * stride, min=0)
    curr_inv = invert_se3(curr_pose_se3.to(torch.float32)).unsqueeze(0)
    T_rel = torch.matmul(curr_inv, pose_se3_seq[past_idx].to(torch.float32))
    return se3_to_vec4(T_rel).reshape(-1)


def _uniform_arc_subsegment(
    arc_len: Tensor, t_start: int, t_end: int, m_slots: int
) -> List[int]:
    """Selecciona `m_slots` indices estrictamente crecientes entre [t_start, t_end] uniformes en arco."""
    if m_slots <= 0:
        return []
    if m_slots == 1:
        return [int(t_start)]
    span = int(t_end - t_start) + 1
    if m_slots >= span:
        return list(range(int(t_start), int(t_end) + 1))

    s0 = float(arc_len[t_start].item())
    s1 = float(arc_len[t_end].item())
    if (s1 - s0) <= 1e-8:
        return [
            int(round(v))
            for v in torch.linspace(t_start, t_end, steps=m_slots).tolist()
        ]

    targets = torch.linspace(s0, s1, steps=m_slots, dtype=torch.float64)
    sub_arc = arc_len[t_start : t_end + 1].to(dtype=torch.float64)
    chosen: List[int] = [int(t_start)]
    for j in range(1, m_slots - 1):
        low = chosen[-1] + 1
        high = int(t_end) - (m_slots - 1 - j)
        rel_low = low - int(t_start)
        rel_high = high - int(t_start)
        best_rel = rel_low + int(
            torch.argmin(torch.abs(sub_arc[rel_low : rel_high + 1] - targets[j])).item()
        )
        chosen.append(int(t_start) + best_rel)
    chosen.append(int(t_end))
    return chosen


def select_keyframe_indices(
    pos_enu: Tensor,
    yaw_enu: Tensor,
    flight_state: Tensor,
    num_keyframes: Union[int, str] = 20,
    max_keyframes: int = 24,
    target_arc_step_m: float = 1.5,
) -> Tuple[Tensor, Tensor]:
    """
    Selecciona keyframes ordenados temporalmente con espaciado uniforme por longitud de arco,
    anclando siempre `0`, `t_land` (si existe) y `T - 1`:
      - Si num_keyframes es int (L): retorna (indices (L,), mask (L,) todo True).
      - Si num_keyframes == 'adaptive': retorna (indices (max_keyframes,), mask (max_keyframes,)).
    """
    del yaw_enu  # conservado en firma por compatibilidad
    T = int(pos_enu.shape[0])
    is_adaptive = isinstance(num_keyframes, str)
    if is_adaptive and num_keyframes != "adaptive":
        raise ValueError(
            f"num_keyframes debe ser un entero >= 2 o 'adaptive', recibido: {num_keyframes}"
        )

    L_pad = int(max_keyframes) if is_adaptive else int(num_keyframes)
    if L_pad < 2:
        raise ValueError(f"El numero de keyframes debe ser >= 2, recibido: {L_pad}")

    if T == 0:
        return torch.zeros(L_pad, dtype=torch.long), torch.zeros(
            L_pad, dtype=torch.bool
        )

    s_flat = flight_state.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    if T <= 2:
        idx = torch.linspace(0, T - 1, steps=L_pad).round().to(torch.long)
        mask = torch.ones(L_pad, dtype=torch.bool)
        if is_adaptive:
            mask[T:] = False
        return idx, mask

    arc_len = compute_arc_length(pos_enu.detach().to(device="cpu")).to(
        dtype=torch.float64
    )
    total_len = float(arc_len[-1].item())

    if is_adaptive:
        arc_slots = (
            int(math.ceil(max(total_len, 1.0) / max(0.5, float(target_arc_step_m)))) + 2
        )
        target_k = min(L_pad, max(4, min(T, arc_slots)))
    else:
        target_k = min(L_pad, T)

    land_idx = torch.nonzero(s_flat < 0.5, as_tuple=False).reshape(-1)
    t_land = int(land_idx[0].item()) if land_idx.numel() > 0 else -1

    if target_k >= 3 and 0 < t_land < T - 1:
        frac = (
            (float(arc_len[t_land].item()) / total_len)
            if total_len > 1e-8
            else (t_land / float(T - 1))
        )
        q_raw = int(round(frac * (target_k - 1)))
        q_min = max(1, target_k - (T - t_land))
        q_max = min(target_k - 2, t_land)
        q_land = max(q_min, min(q_max, q_raw))
        left = _uniform_arc_subsegment(arc_len, 0, t_land, q_land + 1)
        right = _uniform_arc_subsegment(arc_len, t_land, T - 1, target_k - q_land)
        selected_sorted = left + right[1:]
    else:
        selected_sorted = _uniform_arc_subsegment(arc_len, 0, T - 1, target_k)

    k_valid = len(selected_sorted)
    padded = (
        (selected_sorted + [selected_sorted[-1]] * (L_pad - k_valid))
        if k_valid < L_pad
        else selected_sorted[:L_pad]
    )
    indices = torch.tensor(padded, dtype=torch.long)
    mask = torch.ones(L_pad, dtype=torch.bool)
    if is_adaptive and k_valid < L_pad:
        mask[k_valid:] = False
    return indices, mask


def extract_nominal_horizon(
    ep: Dict[str, Any],
    t: int,
    horizon: int = 8,
    action_stride: int = 1,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Extrae (gt_delta_se3, gt_flight_state, action_valid_mask) para el instante nominal t."""
    T_ep = int(ep["T_ep"])
    ks_raw = t + torch.arange(1, horizon + 1, dtype=torch.long) * max(
        1, int(action_stride)
    )
    valid_mask = ks_raw < T_ep
    ks = torch.clamp(ks_raw, max=T_ep - 1)
    gt_flight_state = ep["flight_state"][ks]  # (T, 1)

    if int(action_stride) == 1 and horizon <= int(ep["action_se3"].shape[1]):
        cum_se3 = ep["action_se3"][t, :horizon]
    else:
        T_we_t_inv = invert_se3(ep["pose_se3"][t]).unsqueeze(0)  # (1, 4, 4)
        T_we_ks = ep["pose_se3"][ks]  # (T, 4, 4)
        cum_se3 = torch.matmul(T_we_t_inv, T_we_ks)

    gt_delta_se3 = cumulative_to_incremental(cum_se3)
    return gt_delta_se3, gt_flight_state, valid_mask


def extract_aug_horizon(
    ep: Dict[str, Any],
    aug_i: int,
    horizon: int = 8,
    action_stride: int = 1,
    tube_decay: float = 0.70,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Extrae (gt_delta_se3, gt_flight_state, action_valid_mask) para la muestra Tube Augmentation aug_i."""
    T_ep = int(ep["T_ep"])
    t = int(ep["aug_timestep_idx"][aug_i].item())
    ks_raw = t + torch.arange(1, horizon + 1, dtype=torch.long) * max(
        1, int(action_stride)
    )
    valid_mask = ks_raw < T_ep
    ks = torch.clamp(ks_raw, max=T_ep - 1)
    gt_flight_state = ep["flight_state"][ks]  # (T, 1)

    if int(action_stride) == 1 and horizon <= int(ep["aug_action_se3"].shape[1]):
        cum_se3 = ep["aug_action_se3"][aug_i, :horizon]
    else:
        tilde_pose = ep["aug_pose_se3"][aug_i]
        tilde_pos = ep["aug_pos_enu"][aug_i]
        dp = tilde_pos - ep["pos_enu"][t]
        dyaw = ep["aug_delta_yaw"][aug_i, 0]
        gamma = max(0.0, min(1.0, float(tube_decay)))
        k_steps = torch.arange(1, horizon + 1, dtype=torch.float32)
        decays = (gamma**k_steps) if gamma > 0.0 else torch.zeros_like(k_steps)

        target_pos = ep["pos_enu"][ks] + decays.unsqueeze(-1) * dp.unsqueeze(0)
        target_yaw = wrap_angle(ep["yaw_enu"][ks, 0] + decays * dyaw)
        target_vec4 = torch.cat([target_pos, target_yaw.unsqueeze(-1)], dim=-1)
        T_we_target = vec4_to_se3(target_vec4)
        cum_se3 = torch.matmul(invert_se3(tilde_pose).unsqueeze(0), T_we_target)

    gt_delta_se3 = cumulative_to_incremental(cum_se3)
    return gt_delta_se3, gt_flight_state, valid_mask


def extract_keyframe_actions(
    ep: Dict[str, Any],
    kf_idx: Tensor,
    kf_mask: Tensor,
    horizon: int = 8,
    action_stride: int = 1,
) -> Tensor:
    """Extrae `[dx, dy, dz, dyaw, fs]` por keyframe demo -> `(L, horizon, 5)`."""
    L = int(kf_idx.numel())
    out = torch.zeros((L, int(horizon), 5), dtype=torch.float32)
    for l_i in range(L):
        if not bool(kf_mask[l_i].item()):
            continue
        t_kf = int(kf_idx[l_i].item())
        gt_dT, gt_fs, valid = extract_nominal_horizon(
            ep, t_kf, horizon=horizon, action_stride=action_stride
        )
        vec4 = se3_to_vec4(gt_dT)
        act = torch.cat([vec4, gt_fs.to(torch.float32)], dim=-1)
        act = torch.where(valid.unsqueeze(-1), act, torch.zeros_like(act))
        out[l_i] = act
    return out


class InContextDataset(Dataset):
    """Dataset In-Context para Instant Policy UAV con keyframes por arco, historial y Tube Augmentation."""

    def __init__(
        self,
        dataset_root: Union[Path, str],
        split: str = "train",
        num_demos: int = 2,
        num_keyframes: Union[int, str] = 20,
        max_keyframes: int = 24,
        horizon: int = 8,
        action_stride: int = 1,
        num_past_poses: int = 8,
        past_stride: int = 3,
        include_aug: bool = True,
        tube_decay: float = 0.70,
        deterministic_demos: Optional[bool] = None,
        max_tasks: Optional[int] = None,
        max_cached_episodes: int = 200,
        flight_state_flip_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.num_demos = int(num_demos)
        self.num_keyframes = num_keyframes
        self.max_keyframes = int(max_keyframes)
        self.horizon = int(horizon)
        self.action_stride = int(action_stride)
        self.num_past_poses = max(0, int(num_past_poses))
        self.past_stride = max(1, int(past_stride))
        self.include_aug = bool(include_aug)
        self.tube_decay = float(tube_decay)
        self.deterministic_demos = (
            (split != "train")
            if deterministic_demos is None
            else bool(deterministic_demos)
        )
        self.max_cached_episodes = max(8, int(max_cached_episodes))
        self.flight_state_flip_prob = float(flight_state_flip_prob)
        self._demo_tokens_precomputed = False

        all_tasks = load_split_tasks(self.dataset_root, split)
        self.task_ids = (
            all_tasks[: int(max_tasks)] if max_tasks is not None else all_tasks
        )

        self.episodes: List[Dict[str, Any]] = []
        self.task_to_episodes: Dict[str, List[int]] = {}
        self.samples: List[Tuple[str, int, bool, int]] = []
        self._cloud_cache: OrderedDict[int, Dict[str, Tensor]] = OrderedDict()

        for task_id in self.task_ids:
            task_dir = self.dataset_root / task_id
            if not task_dir.is_dir():
                continue
            ep_dirs = sorted(
                p
                for p in task_dir.iterdir()
                if p.is_dir() and p.name.startswith("episode_")
            )
            task_ep_indices: List[int] = []

            for ep_dir in ep_dirs:
                pt_path = ep_dir / "heterodata.pt"
                if not pt_path.is_file():
                    continue
                meta_path = ep_dir / "episode_meta.json"
                if meta_path.is_file():
                    with open(meta_path, "r", encoding="utf-8") as mf:
                        meta = json.load(mf)
                    if meta.get("validation_status", "accepted") != "accepted":
                        continue

                ep_idx = len(self.episodes)
                ep_record, clouds_bundle = self._load_episode_record(
                    pt_path, task_id, ep_dir.name
                )
                self.episodes.append(ep_record)
                self._put_cloud_cache(ep_idx, clouds_bundle)
                task_ep_indices.append(ep_idx)

                for t in range(ep_record["T_ep"]):
                    self.samples.append((task_id, ep_idx, False, t))
                if self.include_aug:
                    for aug_i in range(ep_record["T_aug"]):
                        self.samples.append((task_id, ep_idx, True, aug_i))

            if task_ep_indices:
                self.task_to_episodes[task_id] = task_ep_indices

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No se encontraron muestras validas en {self.dataset_root} para split='{split}'."
            )

    def _load_episode_record(
        self,
        pt_path: Path,
        task_id: str,
        episode_id: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Tensor]]:
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        agent = data["agent"]
        scene_pos = data["scene"].pos.to(torch.float32)
        pos_enu = agent.pos_enu.to(torch.float32)
        yaw_enu = agent.yaw_enu.to(torch.float32)
        pose_se3 = agent.pose_se3.to(torch.float32)
        vel_flu = agent.vel_flu.to(torch.float32)
        flight_state = agent.flight_state.to(torch.float32)
        action_se3 = agent.action_se3.to(torch.float32)

        # Usar siempre el selector uniforme por longitud de arco (ignora keyframe_indices heredado)
        kf_idx, kf_mask = select_keyframe_indices(
            pos_enu=pos_enu,
            yaw_enu=yaw_enu,
            flight_state=flight_state,
            num_keyframes=self.num_keyframes,
            max_keyframes=self.max_keyframes,
        )

        arc_len = compute_arc_length(pos_enu)
        total_arc_m = float(arc_len[-1].item()) if arc_len.numel() > 0 else 1.0
        arc_denom = max(total_arc_m, 1.0)
        demo_arc_progress = (arc_len[kf_idx] / arc_denom).clamp(0.0, 1.0) * kf_mask.to(
            torch.float32
        )

        if self.num_past_poses > 0:
            demo_past_poses = torch.stack(
                [
                    compute_past_poses_flu(
                        pose_se3,
                        pose_se3[int(kf_idx[l_i].item())],
                        int(kf_idx[l_i].item()),
                        num_past_poses=self.num_past_poses,
                        past_stride=self.past_stride,
                    )
                    if bool(kf_mask[l_i].item())
                    else torch.zeros((4 * self.num_past_poses,), dtype=torch.float32)
                    for l_i in range(int(kf_idx.numel()))
                ],
                dim=0,
            )
        else:
            demo_past_poses = torch.zeros((int(kf_idx.numel()), 0), dtype=torch.float32)

        has_aug = "aug" in data.node_types and int(data["aug"].timestep_idx.numel()) > 0
        if has_aug:
            aug = data["aug"]
            aug_timestep_idx = aug.timestep_idx.to(torch.long)
            aug_scene_pos = aug.scene_pos.to(torch.float32)
            aug_pos_enu = aug.pos_enu.to(torch.float32)
            aug_pose_se3 = aug.pose_se3.to(torch.float32)
            aug_vel_flu = aug.vel_flu.to(torch.float32)
            aug_delta_yaw = aug.delta_yaw.to(torch.float32)
            aug_flight_state_in = aug.flight_state_in.to(torch.float32)
            aug_action_se3 = aug.action_se3.to(torch.float32)
        else:
            aug_timestep_idx = torch.zeros((0,), dtype=torch.long)
            aug_scene_pos = torch.zeros((0, scene_pos.shape[1], 3), dtype=torch.float32)
            aug_pos_enu = torch.zeros((0, 3), dtype=torch.float32)
            aug_pose_se3 = torch.zeros((0, 4, 4), dtype=torch.float32)
            aug_vel_flu = torch.zeros((0, 3), dtype=torch.float32)
            aug_delta_yaw = torch.zeros((0, 1), dtype=torch.float32)
            aug_flight_state_in = torch.zeros((0, 1), dtype=torch.float32)
            aug_action_se3 = torch.zeros(
                (0, action_se3.shape[1], 4, 4), dtype=torch.float32
            )

        ep_record: Dict[str, Any] = {
            "pt_path": pt_path,
            "task_id": task_id,
            "episode_id": episode_id,
            "T_ep": int(pos_enu.shape[0]),
            "T_aug": int(aug_timestep_idx.numel()),
            "pos_enu": pos_enu,
            "yaw_enu": yaw_enu,
            "pose_se3": pose_se3,
            "vel_flu": vel_flu,
            "flight_state": flight_state,
            "action_se3": action_se3,
            "arc_len": arc_len,
            "total_arc_m": torch.tensor(arc_denom, dtype=torch.float32),
            "demo_cloud": scene_pos[kf_idx].clone(),
            "demo_pose_se3": pose_se3[kf_idx].clone(),
            "demo_vel_flu": vel_flu[kf_idx].clone(),
            "demo_flight_state": flight_state[kf_idx].clone(),
            "demo_mask": kf_mask.clone(),
            "demo_past_poses_flu": demo_past_poses,
            "demo_arc_progress": demo_arc_progress,
            "aug_timestep_idx": aug_timestep_idx,
            "aug_pos_enu": aug_pos_enu,
            "aug_pose_se3": aug_pose_se3,
            "aug_vel_flu": aug_vel_flu,
            "aug_delta_yaw": aug_delta_yaw,
            "aug_flight_state_in": aug_flight_state_in,
            "aug_action_se3": aug_action_se3,
        }
        ep_record["demo_action"] = extract_keyframe_actions(
            ep_record,
            kf_idx,
            kf_mask,
            horizon=self.horizon,
            action_stride=self.action_stride,
        )
        clouds_bundle = {
            "scene_pos": scene_pos,
            "aug_scene_pos": aug_scene_pos,
        }
        return ep_record, clouds_bundle

    @torch.no_grad()
    def precompute_demo_scene_tokens(
        self,
        scene_encoder: torch.nn.Module,
        device: Union[torch.device, str],
        batch_size: int = 128,
    ) -> float:
        """
        Pre-calcula una sola vez `(demo_centroids, demo_scene_feats)` con `scene_encoder` congelado
        para todos los episodios, evitando repetir `farthest_point_sample` sobre las demos en cada batch.
        """
        t0 = time.perf_counter()
        dev = torch.device(device)
        was_training = scene_encoder.training
        scene_encoder.eval()

        all_clouds = torch.cat([ep["demo_cloud"] for ep in self.episodes], dim=0)
        c_chunks, f_chunks = [], []
        step = max(1, int(batch_size))
        for start in range(0, int(all_clouds.shape[0]), step):
            end = min(start + step, int(all_clouds.shape[0]))
            c_i, f_i = scene_encoder(all_clouds[start:end].to(dev, non_blocking=True))
            c_chunks.append(c_i.detach().cpu())
            f_chunks.append(f_i.detach().cpu())

        all_c = torch.cat(c_chunks, dim=0)
        all_f = torch.cat(f_chunks, dim=0)
        cursor = 0
        for ep in self.episodes:
            n_kf = int(ep["demo_cloud"].shape[0])
            ep["demo_centroids"] = all_c[cursor : cursor + n_kf].contiguous()
            ep["demo_scene_feats"] = all_f[cursor : cursor + n_kf].contiguous()
            cursor += n_kf

        self._demo_tokens_precomputed = True
        if was_training:
            scene_encoder.eval()
        return time.perf_counter() - t0

    def _put_cloud_cache(self, ep_idx: int, clouds_bundle: Dict[str, Tensor]) -> None:
        self._cloud_cache[ep_idx] = clouds_bundle
        self._cloud_cache.move_to_end(ep_idx)
        while len(self._cloud_cache) > self.max_cached_episodes:
            self._cloud_cache.popitem(last=False)

    def _get_episode_clouds(self, ep_idx: int) -> Dict[str, Tensor]:
        if ep_idx in self._cloud_cache:
            self._cloud_cache.move_to_end(ep_idx)
            return self._cloud_cache[ep_idx]

        pt_path = self.episodes[ep_idx]["pt_path"]
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        scene_pos = data["scene"].pos.to(torch.float32)
        if "aug" in data.node_types and int(data["aug"].timestep_idx.numel()) > 0:
            aug_scene_pos = data["aug"].scene_pos.to(torch.float32)
        else:
            aug_scene_pos = torch.zeros((0, scene_pos.shape[1], 3), dtype=torch.float32)
        bundle = {"scene_pos": scene_pos, "aug_scene_pos": aug_scene_pos}
        self._put_cloud_cache(ep_idx, bundle)
        return bundle

    def _select_demo_episode_indices(
        self, task_id: str, query_ep_idx: int, sample_idx: int
    ) -> List[int]:
        all_eps = self.task_to_episodes[task_id]
        candidates = [idx for idx in all_eps if idx != query_ep_idx]
        if not candidates:
            candidates = list(all_eps)

        if self.deterministic_demos:
            return [
                candidates[(sample_idx + k) % len(candidates)]
                for k in range(self.num_demos)
            ]

        if len(candidates) >= self.num_demos:
            perm = torch.randperm(len(candidates))[: self.num_demos].tolist()
            return [candidates[i] for i in perm]
        picks = torch.randint(0, len(candidates), size=(self.num_demos,)).tolist()
        return [candidates[i] for i in picks]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        task_id, ep_idx, is_aug, step_i = self.samples[idx]
        ep = self.episodes[ep_idx]
        clouds = self._get_episode_clouds(ep_idx)

        if not is_aug:
            t_ref = step_i
            curr_pose = ep["pose_se3"][step_i]
            live_cloud = clouds["scene_pos"][step_i]
            live_vel_flu = ep["vel_flu"][step_i]
            live_flight_state = ep["flight_state"][step_i]
            gt_delta_se3, gt_flight_state, action_valid_mask = extract_nominal_horizon(
                ep, step_i, horizon=self.horizon, action_stride=self.action_stride
            )
        else:
            t_ref = int(ep["aug_timestep_idx"][step_i].item())
            curr_pose = ep["aug_pose_se3"][step_i]
            live_cloud = clouds["aug_scene_pos"][step_i]
            live_vel_flu = ep["aug_vel_flu"][step_i]
            live_flight_state = ep["aug_flight_state_in"][step_i]
            gt_delta_se3, gt_flight_state, action_valid_mask = extract_aug_horizon(
                ep,
                step_i,
                horizon=self.horizon,
                action_stride=self.action_stride,
                tube_decay=self.tube_decay,
            )

        live_past_poses_flu = compute_past_poses_flu(
            ep["pose_se3"],
            curr_pose,
            t_ref,
            num_past_poses=self.num_past_poses,
            past_stride=self.past_stride,
        )
        live_arc_m = ep["arc_len"][t_ref : t_ref + 1]

        demo_ep_indices = self._select_demo_episode_indices(task_id, ep_idx, idx)
        demo_poses_se3 = torch.stack(
            [self.episodes[d]["demo_pose_se3"] for d in demo_ep_indices], dim=0
        )
        demo_vel_flu = torch.stack(
            [self.episodes[d]["demo_vel_flu"] for d in demo_ep_indices], dim=0
        )
        demo_flight_state = torch.stack(
            [self.episodes[d]["demo_flight_state"] for d in demo_ep_indices], dim=0
        )
        demo_mask = torch.stack(
            [self.episodes[d]["demo_mask"] for d in demo_ep_indices], dim=0
        )
        demo_past_poses_flu = torch.stack(
            [self.episodes[d]["demo_past_poses_flu"] for d in demo_ep_indices], dim=0
        )
        demo_actions = torch.stack(
            [self.episodes[d]["demo_action"] for d in demo_ep_indices], dim=0
        )
        demo_arc_progress = torch.stack(
            [self.episodes[d]["demo_arc_progress"] for d in demo_ep_indices], dim=0
        )
        demo_total_arc = torch.stack(
            [self.episodes[d]["total_arc_m"] for d in demo_ep_indices], dim=0
        )

        if self.flight_state_flip_prob > 0.0 and self.split == "train":
            if float(torch.rand(1).item()) < self.flight_state_flip_prob:
                live_flight_state = 1.0 - live_flight_state

        sample: Dict[str, Tensor] = {
            "live_cloud": live_cloud,
            "live_vel_flu": live_vel_flu,
            "live_flight_state": live_flight_state,
            "live_past_poses_flu": live_past_poses_flu,
            "live_arc_m": live_arc_m,
            "demo_poses_se3": demo_poses_se3,
            "demo_vel_flu": demo_vel_flu,
            "demo_flight_state": demo_flight_state,
            "demo_mask": demo_mask,
            "demo_past_poses_flu": demo_past_poses_flu,
            "demo_actions": demo_actions,
            "demo_arc_progress": demo_arc_progress,
            "demo_total_arc": demo_total_arc,
            "gt_delta_se3": gt_delta_se3,
            "gt_flight_state": gt_flight_state,
            "action_valid_mask": action_valid_mask,
        }
        if self._demo_tokens_precomputed:
            sample["demo_centroids"] = torch.stack(
                [self.episodes[d]["demo_centroids"] for d in demo_ep_indices], dim=0
            )
            sample["demo_scene_feats"] = torch.stack(
                [self.episodes[d]["demo_scene_feats"] for d in demo_ep_indices], dim=0
            )
        else:
            sample["demo_clouds"] = torch.stack(
                [self.episodes[d]["demo_cloud"] for d in demo_ep_indices], dim=0
            )
        return sample


def collate_icil_batch(batch: Sequence[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Agrupa una lista de muestras de InContextDataset en un batch de tensores."""
    if len(batch) == 0:
        raise ValueError("collate_icil_batch recibio un batch vacio.")
    keys = batch[0].keys()
    return {k: torch.stack([sample[k] for sample in batch], dim=0) for k in keys}


def compute_action_statistics(dataset: InContextDataset) -> Dict[str, float]:
    """
    Calcula estadisticas fisicas (p99 y max) de las acciones incrementales delta_T_k
    en metros y radianes sobre todos los pasos validos del dataset.
    """
    vec4_chunks: List[Tensor] = []

    for ep in dataset.episodes:
        T_ep = int(ep["T_ep"])
        for t in range(T_ep):
            deltas, _, valid_mask = extract_nominal_horizon(
                ep, t, horizon=dataset.horizon, action_stride=dataset.action_stride
            )
            if valid_mask.any():
                vec4_chunks.append(se3_to_vec4(deltas[valid_mask]))

        if dataset.include_aug:
            for aug_i in range(int(ep["T_aug"])):
                deltas_aug, _, valid_mask_aug = extract_aug_horizon(
                    ep,
                    aug_i,
                    horizon=dataset.horizon,
                    action_stride=dataset.action_stride,
                    tube_decay=dataset.tube_decay,
                )
                if valid_mask_aug.any():
                    vec4_chunks.append(se3_to_vec4(deltas_aug[valid_mask_aug]))

    if not vec4_chunks:
        raise RuntimeError(
            "No se encontraron pasos de accion validos para calcular estadisticas."
        )

    all_vec4 = torch.cat(vec4_chunks, dim=0)  # (N_valid, 4)
    trans_abs = all_vec4[:, :3].abs()
    trans_norm = torch.linalg.norm(all_vec4[:, :3], dim=-1)
    yaw_abs = all_vec4[:, 3].abs()

    def _q99(x: Tensor) -> float:
        return float(torch.quantile(x.to(torch.float64), 0.99).item())

    return {
        "num_valid_steps": float(all_vec4.shape[0]),
        "trans_norm_p99_m": _q99(trans_norm),
        "trans_norm_max_m": float(trans_norm.max().item()),
        "dx_abs_p99_m": _q99(trans_abs[:, 0]),
        "dy_abs_p99_m": _q99(trans_abs[:, 1]),
        "dz_abs_p99_m": _q99(trans_abs[:, 2]),
        "dx_abs_max_m": float(trans_abs[:, 0].max().item()),
        "dy_abs_max_m": float(trans_abs[:, 1].max().item()),
        "dz_abs_max_m": float(trans_abs[:, 2].max().item()),
        "yaw_abs_p99_rad": _q99(yaw_abs),
        "yaw_abs_max_rad": float(yaw_abs.max().item()),
    }
