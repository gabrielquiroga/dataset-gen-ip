# src/uav_ip/test/icil/test_rollout_eval.py
"""Pruebas de Etapa 6: Oráculo (ADE = 0.0, accepted), aterrizaje honesto y rollout cerrado."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = PKG_ROOT.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("scipy")

from uav_ip.icil.dataset import InContextDataset, collate_icil_batch  # noqa: E402
from uav_ip.icil.geometry import vec4_to_se3  # noqa: E402
from uav_ip.icil.policy_net import InstantPolicyNet  # noqa: E402
from uav_ip.icil.rollout_eval import (  # noqa: E402
    evaluate_dataset_rollouts,
    load_episode_waypoints,
    rollout_episode,
    select_task_demos,
)
from uav_ip.icil.scene_encoder import (  # noqa: E402
    SceneEncoderPhi,
    load_pretrained_scene_encoder,
)

CKPT_PATH = REPO_ROOT / "checkpoints" / "scene_encoder.pt"


def _load_frozen_phi_e(num_centroids: int = 32, d_model: int = 128) -> Tuple[SceneEncoderPhi, object, object]:
    """Carga phi_e congelado con caché de tensores durante entrenamiento y devuelve `orig_forward`."""
    if CKPT_PATH.is_file() and num_centroids == 32 and d_model == 128:
        enc, _ = load_pretrained_scene_encoder(CKPT_PATH, device=torch.device("cpu"), freeze=True)
    else:
        enc = SceneEncoderPhi(num_centroids=num_centroids, d_model=d_model)
        enc.eval()
        for p in enc.parameters():
            p.requires_grad = False

    cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    orig_forward = enc.forward

    def _cached_forward(cloud: torch.Tensor, deterministic_fps: bool | None = None):
        if not enc.training and (deterministic_fps is None or deterministic_fps):
            out_c, out_f = [], []
            for i in range(cloud.shape[0]):
                flat = cloud[i].reshape(-1)
                key = (cloud[i].shape, float(flat.sum().item()), tuple(flat[::64].tolist()))
                if key not in cache:
                    c_i, f_i = orig_forward(cloud[i : i + 1], deterministic_fps=True)
                    cache[key] = (c_i[0].detach(), f_i[0].detach())
                c_cached, f_cached = cache[key]
                out_c.append(c_cached.clone())
                out_f.append(f_cached.clone())
            return torch.stack(out_c, dim=0), torch.stack(out_f, dim=0)
        return orig_forward(cloud, deterministic_fps=deterministic_fps)

    enc.forward = _cached_forward  # type: ignore[method-assign]
    return enc, orig_forward, _cached_forward


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    warmup_steps: int = 30,
) -> torch.optim.lr_scheduler.LambdaLR:
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = min(max(float(step - warmup_steps) / float(max(num_steps - warmup_steps, 1)), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


class _DummyImmediateLandPolicy:
    """Política sintética que ordena movimiento XY espurio con s_hat < 0.5 para auditar aterrizaje honesto."""

    horizon = 8
    action_stride = 1
    dt = 0.1

    def encode_context(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        return {}

    def predict_actions(self, live_cloud: torch.Tensor, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        b = live_cloud.shape[0]
        spurious_step = vec4_to_se3(torch.tensor([0.30, -0.25, 0.10, 0.20])).view(1, 1, 4, 4).expand(b, 8, 4, 4)
        land_prob = torch.full((b, 8, 1), 0.05)
        return spurious_step.clone(), land_prob


def test_oracle_rollout_ade_zero_and_accepted() -> None:
    """Modo Oráculo: reemplaza la red por la trayectoria GT verificando ADE = 0.0 y `accepted`."""
    checked = 0
    for ds_name in ("kinematic", "sitl"):
        ds_root = REPO_ROOT / "datasets" / ds_name
        if not (ds_root / "splits" / "train_tasks.json").is_file():
            continue

        ds = InContextDataset(
            dataset_root=ds_root,
            split="train",
            num_demos=1,
            num_keyframes=6,
            horizon=8,
            action_stride=1,
            include_aug=False,
            max_tasks=1,
        )
        summary = evaluate_dataset_rollouts(ds, oracle=True, t_exec=4, max_episodes=2)
        assert summary["num_episodes"] >= 1
        assert summary["success_rate"] == 1.0
        assert summary["mean_ade_m"] < 1e-5
        assert summary["mean_fde_m"] < 1e-5

        for res in summary["results"]:
            print(
                f"[Oracle - {ds_name} {res['task_id']}/{res['episode_id']}] "
                f"status={res['validation_status']} | ADE={res['ade_m']:.6f} m | FDE={res['fde_m']:.6f} m"
            )
            assert res["landed"] is True
            assert res["validation_status"] == "accepted"
            assert res["rejection_reasons"] == []
            assert res["ade_m"] < 1e-5
            checked += 1

    if checked == 0:
        pytest.skip("No se encontraron datasets kinematic/sitl en disco.")


def test_honest_landing_holds_xy_and_rejects_off_pad() -> None:
    """Verifica Decisión #7: si s_hat < 0.5, mantiene (curr_x, curr_y) sin leer `landing` de waypoints.yaml."""
    ep = {
        "pos_enu": torch.tensor([[0.5, -0.4, 1.5], [0.7, -0.4, 1.5]], dtype=torch.float32),
        "yaw_enu": torch.tensor([[0.1], [0.1]], dtype=torch.float32),
        "vel_flu": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32),
        "flight_state": torch.tensor([[1.0], [1.0]], dtype=torch.float32),
    }
    waypoints_cfg = {
        "start_pose": {"x": 0.5, "y": -0.4, "z": 1.5, "yaw": 0.1},
        "landmarks": [{"id": "landmark_1", "type": "pole", "x": 6.0, "y": 0.0, "z": 1.5, "yaw": 0.0}],
        "primitives": [{"type": "slalom", "target": "landmark_1", "side": "left"}],
        "landing": {"x": 15.0, "y": 0.0, "z": 0.05},
    }
    dummy_demos = {
        "demo_clouds": torch.zeros(1, 1, 4, 2048, 3),
        "demo_poses_se3": torch.eye(4).view(1, 1, 1, 4, 4).expand(1, 1, 4, 4, 4).clone(),
        "demo_vel_flu": torch.zeros(1, 1, 4, 3),
        "demo_flight_state": torch.ones(1, 1, 4, 1),
        "demo_mask": torch.ones(1, 1, 4, dtype=torch.bool),
    }

    res = rollout_episode(
        ep=ep,
        waypoints_cfg=waypoints_cfg,
        model=_DummyImmediateLandPolicy(),  # type: ignore[arg-type]
        demos=dummy_demos,
        t_exec=4,
        z_landing=0.08,
    )

    xy_drift = float(np.max(np.abs(res["rollout_pos_enu"][:, :2] - np.array([[0.5, -0.4]]))))
    assert xy_drift < 1e-6, f"El aterrizaje honesto alteró XY: drift={xy_drift}"
    assert res["landed"] is True
    assert abs(float(res["rollout_pos_enu"][-1, 2]) - 0.08) < 1e-6
    assert res["validation_status"] == "rejected"
    assert any("landing_off_pad" in r for r in res["rejection_reasons"])


def test_closed_loop_rollout_overfitted_policy_accepted() -> None:
    """Overfit en 1 episodio real (con Tube Aug + flip de flight_state) y rollout cerrado `accepted`."""
    kin_root = REPO_ROOT / "datasets" / "kinematic"
    sitl_root = REPO_ROOT / "datasets" / "sitl"
    if (kin_root / "splits" / "train_tasks.json").is_file():
        ds_root, max_tasks = kin_root, 15
    elif (sitl_root / "splits" / "train_tasks.json").is_file():
        ds_root, max_tasks = sitl_root, 2
    else:
        pytest.skip("No se encontraron datasets kinematic/sitl en disco.")

    ds = InContextDataset(
        dataset_root=ds_root,
        split="train",
        num_demos=1,
        num_keyframes=6,
        horizon=8,
        action_stride=1,
        include_aug=True,
        deterministic_demos=True,
        max_tasks=max_tasks,
        flight_state_flip_prob=0.20,
    )

    # Elegir el episodio más corto sin órbitas multivuelta (>360°) ambiguas en 1 episodio
    candidates = []
    for idx, ep_rec in enumerate(ds.episodes):
        wp = load_episode_waypoints(ep_rec["pt_path"])
        if all(p.get("type") != "orbit" for p in wp.get("primitives", [])):
            candidates.append((ep_rec["T_ep"], idx, wp))
    assert candidates, "No se encontró episodio candidato sin orbit."
    candidates.sort(key=lambda item: item[0])
    _, ep_idx, waypoints_cfg = candidates[0]
    ep = ds.episodes[ep_idx]

    fixed_demos = select_task_demos(ds, ep["task_id"], exclude_ep_idx=ep_idx, num_demos=1)
    demo_single = {k: v.squeeze(0) for k, v in fixed_demos.items()}

    # Pool de muestras del episodio (sobremuestreando transición/descenso final para aterrizaje limpio)
    sample_pool: list[int] = []
    for s_idx, (_, s_ep_idx, is_aug, step_i) in enumerate(ds.samples):
        if s_ep_idx != ep_idx:
            continue
        sample_pool.append(s_idx)
        t_ref = int(ep["aug_timestep_idx"][step_i].item()) if is_aug else step_i
        if t_ref >= max(0, ep["T_ep"] - 20):
            sample_pool.extend([s_idx, s_idx])

    torch.manual_seed(2026)
    scene_enc, orig_phi_forward, cached_phi_forward = _load_frozen_phi_e(32, 128)
    model = InstantPolicyNet(
        scene_encoder=scene_enc,
        horizon=8,
        action_stride=1,
        num_train_timesteps=25,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    max_train_steps = 600
    batch_size = 32
    scheduler = _make_warmup_cosine_scheduler(optimizer, num_steps=max_train_steps, warmup_steps=30)

    pool_t = torch.tensor(sample_pool, dtype=torch.long)
    losses: list[float] = []
    last_res: Dict[str, object] = {}

    for step in range(1, max_train_steps + 1):
        model.train()
        picks = pool_t[torch.randint(0, len(pool_t), (batch_size,))].tolist()
        items = []
        for s_i in picks:
            sample = ds[s_i]
            sample.update(demo_single)
            items.append(sample)
        batch = collate_icil_batch(items)

        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.item()))

        if step in (300, 450, 600):
            recent_loss = sum(losses[-25:]) / min(len(losses), 25)
            if recent_loss < 0.10 or step == max_train_steps:
                # Ejecutar el rollout con `scene_encoder.forward` original sin caché de test
                scene_enc.forward = orig_phi_forward  # type: ignore[method-assign]
                torch.manual_seed(1234)
                last_res = rollout_episode(
                    ep=ep,
                    waypoints_cfg=waypoints_cfg,
                    model=model,
                    demos=fixed_demos,
                    t_exec=4,
                    num_ddim_steps=8,
                    seed=42,
                )
                if bool(last_res.get("accepted")):
                    break
                # Restaurar caché de phi_e conservando las nubes ya calculadas
                scene_enc.forward = cached_phi_forward  # type: ignore[method-assign]

    init_loss = sum(losses[:15]) / 15.0
    final_loss = sum(losses[-15:]) / 15.0
    print(
        f"[Closed-Loop Overfit - {ep['task_id']}/{ep['episode_id']}] "
        f"steps_train={len(losses)} | loss={init_loss:.4f}->{final_loss:.4f} | "
        f"status={last_res.get('validation_status')} | ADE={last_res.get('ade_m', -1.0):.4f} m | "
        f"FDE={last_res.get('fde_m', -1.0):.4f} m | reasons={last_res.get('rejection_reasons')}"
    )

    assert last_res.get("landed") is True
    assert last_res.get("validation_status") == "accepted", (
        f"Rollout rechazado: {last_res.get('rejection_reasons')}"
    )
    assert last_res.get("rejection_reasons") == []
    assert float(last_res["fde_m"]) < 0.65  # type: ignore[arg-type]
    assert float(last_res["ade_m"]) < 1.50  # type: ignore[arg-type]