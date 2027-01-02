# src/uav_ip/test/icil/test_policy_net.py
"""Pruebas de Etapa 5: ContextGraphPhi (varphi), ActionDenoisingGraphPsi (psi), DDPM/DDIM y Tests Dorados."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = PKG_ROOT.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from uav_ip.icil.dataset import (  # noqa: E402
    collate_icil_batch,
    InContextDataset,
)
from uav_ip.icil.geometry import (  # noqa: E402
    compute_keypoint_flow,
    incremental_to_cumulative,
    invert_se3,
    se3_to_vec4,
    vec4_to_se3,
    wrap_angle,
)
from uav_ip.icil.policy_net import (  # noqa: E402
    ActionDenoisingGraphPsi,
    ContextGraphPhi,
    InstantPolicyNet,
)
from uav_ip.icil.scene_encoder import (  # noqa: E402
    LocalStateEncoderSigma,
    SceneEncoderPhi,
    load_pretrained_scene_encoder,
)

CKPT_PATH = REPO_ROOT / "checkpoints" / "scene_encoder.pt"


def _load_frozen_phi_e(num_centroids: int = 32, d_model: int = 128) -> SceneEncoderPhi:
    if CKPT_PATH.is_file() and num_centroids == 32 and d_model == 128:
        enc, _ = load_pretrained_scene_encoder(
            CKPT_PATH, device=torch.device("cpu"), freeze=True
        )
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
                key = (
                    cloud[i].shape,
                    float(flat.sum().item()),
                    tuple(flat[::64].tolist()),
                )
                if key not in cache:
                    c_i, f_i = orig_forward(cloud[i : i + 1], deterministic_fps=True)
                    cache[key] = (c_i[0].detach(), f_i[0].detach())
                c_cached, f_cached = cache[key]
                out_c.append(c_cached.clone())
                out_f.append(f_cached.clone())
            return torch.stack(out_c, dim=0), torch.stack(out_f, dim=0)
        return orig_forward(cloud, deterministic_fps=deterministic_fps)

    enc.forward = _cached_forward  # type: ignore[method-assign]
    return enc


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    warmup_steps: int = 20,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup lineal corto seguido de decaimiento coseno hasta 0.1 * lr (Apéndice H)."""

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(num_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def test_phi_and_psi_shapes_and_gradients() -> None:
    """Verifica el flujo completo phi_e (congelado) -> sigma -> varphi -> psi y sus gradientes."""
    torch.manual_seed(42)
    B, N_demos, L, T = 2, 2, 6, 8
    d_model = 128

    scene_enc = _load_frozen_phi_e(num_centroids=32, d_model=d_model)
    sigma = LocalStateEncoderSigma(d_model=d_model)
    phi = ContextGraphPhi(d_model=d_model)
    psi = ActionDenoisingGraphPsi(d_model=d_model)

    live_cloud = torch.randn(B, 256, 3)
    live_vel = torch.randn(B, 3)
    live_fs = torch.tensor([[1.0], [0.0]])

    demo_clouds = torch.randn(B, N_demos, L, 256, 3)
    demo_poses = vec4_to_se3(torch.randn(B, N_demos, L, 4) * 0.5)
    demo_vel = torch.randn(B, N_demos, L, 3)
    demo_fs = torch.ones(B, N_demos, L, 1)
    demo_mask = torch.ones(B, N_demos, L, dtype=torch.bool)

    live_kp, live_c, live_f = sigma.encode_observation(
        scene_enc, live_cloud, live_vel, live_fs
    )
    demo_kp = sigma.encode_demo_sequence(
        scene_enc, demo_clouds, demo_vel, demo_fs, demo_mask
    )

    z_live = phi(live_kp, demo_kp, demo_poses, demo_mask=demo_mask)
    assert z_live.shape == (B, 6, d_model)

    noisy_delta_se3 = vec4_to_se3(torch.randn(B, T, 4) * 0.2)
    noisy_fs_norm = torch.randn(B, T, 1)
    timesteps = torch.tensor([10, 75], dtype=torch.long)

    dp_t, dp_r, fs_logits = psi(
        z_live, live_c, live_f, sigma, noisy_delta_se3, noisy_fs_norm, timesteps
    )
    assert dp_t.shape == (B, T, 6, 3)
    assert dp_r.shape == (B, T, 6, 3)
    assert fs_logits.shape == (B, T, 1)

    loss = dp_t.pow(2).mean() + dp_r.pow(2).mean() + fs_logits.pow(2).mean()
    loss.backward()

    for p in scene_enc.parameters():
        assert not p.requires_grad and p.grad is None

    for mod_name, mod in [("sigma", sigma), ("phi", phi), ("psi", psi)]:
        for name, p in mod.named_parameters():
            assert p.grad is not None, f"Falta gradiente en {mod_name}.{name}"
            assert torch.isfinite(p.grad).all(), f"NaN/Inf en {mod_name}.{name}"
            assert p.grad.abs().sum().item() > 0.0, (
                f"Gradiente cero en {mod_name}.{name}"
            )


def test_context_cache_and_padding_isolation() -> None:
    """Verifica equivalencia de encode_context y aislamiento total de keyframes con demo_mask=False."""
    torch.manual_seed(7)
    B, N_demos, L, d_model = 2, 2, 6, 64
    phi = ContextGraphPhi(d_model=d_model)
    phi.eval()

    live_kp = torch.randn(B, 6, d_model)
    demo_kp = torch.randn(B, N_demos, L, 6, d_model)
    demo_poses = vec4_to_se3(torch.randn(B, N_demos, L, 4) * 0.4)
    demo_mask = torch.ones(B, N_demos, L, dtype=torch.bool)
    demo_mask[:, :, 4:] = False  # Últimos 2 keyframes son padding

    ctx_clean = phi.encode_context(demo_kp, demo_poses, demo_mask=demo_mask)
    z_cached = phi.attend_to_live(live_kp, ctx_clean)
    z_direct = phi(live_kp, demo_kp, demo_poses, demo_mask=demo_mask)
    assert (z_cached - z_direct).abs().max().item() < 1e-6

    # Contaminar los frames de padding con valores extremos no debe alterar z_live
    demo_kp_dirty = demo_kp.clone()
    demo_poses_dirty = demo_poses.clone()
    demo_kp_dirty[:, :, 4:] = 1e6
    demo_poses_dirty[:, :, 4:] = vec4_to_se3(torch.tensor([99.0, -88.0, 50.0, 2.5]))

    z_dirty = phi(live_kp, demo_kp_dirty, demo_poses_dirty, demo_mask=demo_mask)
    assert (z_direct - z_dirty).abs().max().item() < 1e-6


def test_context_demo_world_se3_invariance() -> None:
    """Rotar/trasladar el marco mundo de cada demo (G @ T_demo) no debe cambiar z_live."""
    torch.manual_seed(99)
    B, N_demos, L, d_model = 2, 2, 5, 64
    phi = ContextGraphPhi(d_model=d_model)
    phi.eval()

    live_kp = torch.randn(B, 6, d_model)
    demo_kp = torch.randn(B, N_demos, L, 6, d_model)
    demo_poses = vec4_to_se3(torch.randn(B, N_demos, L, 4) * 0.5)

    # Una transformación rígida global distinta para cada demo (B, N_demos, 1, 4, 4)
    G = vec4_to_se3(torch.randn(B, N_demos, 1, 4) * 10.0)
    demo_poses_shifted = torch.matmul(G, demo_poses)

    z_orig = phi(live_kp, demo_kp, demo_poses)
    z_shifted = phi(live_kp, demo_kp, demo_poses_shifted)
    assert (z_orig - z_shifted).abs().max().item() < 1e-5


def test_ddim_svd_oracle_reconstruction() -> None:
    """Con flujo GT exacto, DDIM + SVD 4-DoF recupera la acción limpia (< 1e-5) sin deriva en Z."""
    torch.manual_seed(55)
    model = InstantPolicyNet(scene_encoder=_load_frozen_phi_e(16, 64), horizon=8)
    model.eval()

    gt_vec4 = torch.empty((3, 8, 4)).uniform_(-0.35, 0.35)
    gt_vec4[0].zero_()  # Caso reposo exacto I_4
    gt_delta_se3 = vec4_to_se3(gt_vec4)

    schedule = (
        torch.linspace(model.num_train_timesteps - 1, 0, steps=8)
        .round()
        .to(torch.long)
        .tolist()
    )
    u_norm = torch.randn(3, 8, 4)
    fs_norm = torch.randn(3, 8, 1)
    pred_delta_se3 = vec4_to_se3(u_norm * model.action_scale)

    for idx, t_curr in enumerate(schedule):
        t_prev = schedule[idx + 1] if (idx + 1 < len(schedule)) else -1
        noisy_delta_se3 = vec4_to_se3(u_norm * model.action_scale)

        gt_flow = compute_keypoint_flow(noisy_delta_se3, gt_delta_se3, model.kp_xyz)
        dp_t_norm = gt_flow[..., :3] / model.flow_trans_scale
        dp_r_norm = gt_flow[..., 3:6] / model.flow_rot_scale
        fs_logits = torch.full((3, 8, 1), 10.0)

        u_norm, fs_norm, pred_delta_se3, _ = model._ddim_step(
            noisy_delta_se3, fs_norm, dp_t_norm, dp_r_norm, fs_logits, t_curr, t_prev
        )

    rec_vec4 = se3_to_vec4(pred_delta_se3)
    assert (rec_vec4[..., :3] - gt_vec4[..., :3]).abs().max().item() < 1e-5
    assert wrap_angle(rec_vec4[..., 3] - gt_vec4[..., 3]).abs().max().item() < 1e-5


def test_dorado_overfit_single_episode() -> None:
    """Test Dorado #1: Overfit sobre muestras de 1 episodio real verificando caída de loss y DDIM preciso."""
    kin_root = REPO_ROOT / "datasets" / "kinematic"
    if (kin_root / "splits" / "train_tasks.json").is_file():
        ds = InContextDataset(
            dataset_root=kin_root,
            split="train",
            num_demos=1,
            num_keyframes=5,
            horizon=8,
            action_stride=1,
            include_aug=False,
            deterministic_demos=True,
            max_tasks=1,
        )
        ep0 = [i for i, s in enumerate(ds.samples) if s[1] == 0 and not s[2]]
        s_fly, s_land = ds[ep0[len(ep0) // 4]], ds[ep0[-3]]
    else:
        torch.manual_seed(10)
        base = {
            "live_cloud": torch.randn(2048, 3),
            "live_vel_flu": torch.tensor([1.2, 0.0, 0.0]),
            "live_flight_state": torch.tensor([1.0]),
            "demo_clouds": torch.randn(1, 5, 2048, 3),
            "demo_poses_se3": vec4_to_se3(torch.randn(1, 5, 4) * 0.3),
            "demo_vel_flu": torch.randn(1, 5, 3),
            "demo_flight_state": torch.ones(1, 5, 1),
            "demo_mask": torch.ones(1, 5, dtype=torch.bool),
            "gt_delta_se3": vec4_to_se3(
                torch.tensor([0.15, 0.04, -0.02, 0.05]).expand(8, 4)
            ),
            "gt_flight_state": torch.ones(8, 1),
            "action_valid_mask": torch.ones(8, dtype=torch.bool),
        }
        s_fly = base
        s_land = {
            **base,
            "live_cloud": torch.randn(2048, 3),
            "gt_flight_state": torch.zeros(8, 1),
        }

    eval_batch = collate_icil_batch([s_fly, s_land])
    train_batch = collate_icil_batch(
        [s_fly, s_land, s_fly, s_land]
    )  # B=4 para cubrir ruido bajo y alto

    torch.manual_seed(2025)
    model = InstantPolicyNet(
        scene_encoder=_load_frozen_phi_e(32, 128),
        horizon=8,
        num_train_timesteps=50,
    )
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-4)
    num_steps = 300
    scheduler = _make_warmup_cosine_scheduler(
        optimizer, num_steps=num_steps, warmup_steps=20
    )

    loss_history = []
    flow_history = []
    for _ in range(num_steps):
        optimizer.zero_grad(set_to_none=True)
        out = model.compute_loss(train_batch)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        loss_history.append(out["loss"].item())
        flow_history.append(out["loss_trans"].item() + out["loss_rot"].item())

    init_loss = sum(loss_history[:10]) / 10.0
    final_loss = sum(loss_history[-10:]) / 10.0
    init_flow = sum(flow_history[:10]) / 10.0
    final_flow = sum(flow_history[-10:]) / 10.0
    assert final_loss < 0.30 * init_loss, (
        f"Loss no convergió: {init_loss:.4f} -> {final_loss:.4f}"
    )
    assert final_flow < 0.30 * init_flow, (
        f"Flow loss no convergió: {init_flow:.4f} -> {final_flow:.4f}"
    )

    model.eval()
    torch.manual_seed(42)
    ctx = model.encode_context(
        eval_batch.get("demo_clouds"),
        eval_batch["demo_poses_se3"],
        eval_batch["demo_vel_flu"],
        eval_batch["demo_flight_state"],
        demo_mask=eval_batch["demo_mask"],
        demo_past_poses_flu=eval_batch.get("demo_past_poses_flu"),
        demo_actions=eval_batch.get("demo_actions"),
        demo_arc_progress=eval_batch.get("demo_arc_progress"),
        demo_total_arc=eval_batch.get("demo_total_arc"),
    )
    live_prog = (
        eval_batch["live_arc_m"].reshape(-1)
        / eval_batch["demo_total_arc"].mean(dim=-1).clamp(min=1.0)
        if ("live_arc_m" in eval_batch and "demo_total_arc" in eval_batch)
        else None
    )
    pred_dT, pred_fs = model.predict_actions(
        eval_batch["live_cloud"],
        eval_batch["live_vel_flu"],
        eval_batch["live_flight_state"],
        ctx_cache=ctx,
        live_past_poses_flu=eval_batch.get("live_past_poses_flu"),
        live_progress=live_prog,
        num_ddim_steps=8,
    )

    valid = eval_batch["action_valid_mask"]
    pred_v = se3_to_vec4(pred_dT)[valid]
    gt_v = se3_to_vec4(eval_batch["gt_delta_se3"])[valid]

    trans_err = torch.linalg.norm(pred_v[:, :3] - gt_v[:, :3], dim=-1).mean().item()
    yaw_err = wrap_angle(pred_v[:, 3] - gt_v[:, 3]).abs().mean().item()
    fs_acc = (
        ((pred_fs[valid] > 0.5) == (eval_batch["gt_flight_state"][valid] > 0.5))
        .float()
        .mean()
        .item()
    )

    print(
        f"[Test Dorado #1 - Overfit] flow={init_flow:.4f}->{final_flow:.4f} | "
        f"loss={init_loss:.4f}->{final_loss:.4f} | "
        f"trans_err={trans_err:.4f} m | yaw_err={yaw_err:.4f} rad | fs_acc={fs_acc:.2%}"
    )

    assert trans_err < 0.05, f"Error traslacional excesivo: {trans_err:.4f} m"
    assert yaw_err < 0.05, f"Error rotacional excesivo: {yaw_err:.4f} rad"
    assert fs_acc >= 0.95, f"Accuracy flight_state bajo: {fs_acc:.2%}"


def test_dorado_context_swap_lateral_sign() -> None:
    """
    Test Dorado #2 (Context-Swap):
    Mismo poste frontal (x=+2.5 m, y=0) y EXACTAMENTE la misma observación `live`.
    Al intercambiar solo `ctx_cache` entre demos por izquierda (+Y) y por derecha (-Y),
    la misma red invierte el signo lateral dy, y_T y dyaw.
    """
    torch.manual_seed(777)
    # Escena mundo: poste cilíndrico en (2.5, 0.0) + suelo en z = -1.5 m (512 puntos)
    theta = torch.rand(256) * (2.0 * math.pi)
    pole = torch.stack(
        [
            2.5 + 0.2 * torch.cos(theta),
            0.2 * torch.sin(theta),
            torch.linspace(-1.5, 1.5, 256),
        ],
        dim=-1,
    )
    ground = torch.stack(
        [
            torch.empty(256).uniform_(-1.0, 6.0),
            torch.empty(256).uniform_(-3.5, 3.5),
            torch.full((256,), -1.5),
        ],
        dim=-1,
    )
    world_pts = torch.cat([pole, ground], dim=0)

    def _to_flu(poses_we: torch.Tensor) -> torch.Tensor:
        T_ew = invert_se3(poses_we)
        pts = world_pts.view(*([1] * (poses_we.ndim - 2)), 512, 3).expand(
            *poses_we.shape[:-2], 512, 3
        )
        return torch.matmul(pts, T_ew[..., :3, :3].transpose(-1, -2)) + T_ew[
            ..., :3, 3
        ].unsqueeze(-2)

    live_cloud = _to_flu(
        vec4_to_se3(torch.zeros(4))
    )  # UAV en el origen mirando al poste
    live_vel = torch.tensor([1.5, 0.0, 0.0])
    live_fs = torch.tensor([1.0])

    def _make_side_sample(sign: float) -> dict[str, torch.Tensor]:
        s = torch.linspace(0.0, 1.0, steps=5)
        demos_c, demos_T, demos_v = [], [], []
        for d in range(2):
            amp = (1.1 + 0.1 * d) * sign
            x = 3.0 * s
            y = amp * 0.5 * (1.0 - torch.cos(math.pi * s))
            yaw = torch.atan((amp * 0.5 * math.pi / 3.0) * torch.sin(math.pi * s))
            poses = vec4_to_se3(torch.stack([x, y, torch.zeros_like(s), yaw], dim=-1))
            vels = torch.stack(
                [
                    torch.full((5,), 1.5),
                    0.35 * sign * torch.sin(math.pi * s),
                    torch.zeros(5),
                ],
                dim=-1,
            )
            demos_c.append(_to_flu(poses))
            demos_T.append(poses)
            demos_v.append(vels)

        step_vec4 = torch.tensor([0.18, 0.10 * sign, 0.0, 0.07 * sign]).expand(8, 4)
        return {
            "live_cloud": live_cloud.clone(),
            "live_vel_flu": live_vel.clone(),
            "live_flight_state": live_fs.clone(),
            "demo_clouds": torch.stack(demos_c),
            "demo_poses_se3": torch.stack(demos_T),
            "demo_vel_flu": torch.stack(demos_v),
            "demo_flight_state": torch.ones(2, 5, 1),
            "demo_mask": torch.ones(2, 5, dtype=torch.bool),
            "gt_delta_se3": vec4_to_se3(step_vec4),
            "gt_flight_state": torch.ones(8, 1),
            "action_valid_mask": torch.ones(8, dtype=torch.bool),
        }

    s_left = _make_side_sample(+1.0)
    s_right = _make_side_sample(-1.0)
    assert torch.equal(s_left["live_cloud"], s_right["live_cloud"])

    train_batch = collate_icil_batch([s_left, s_right, s_left, s_right])

    torch.manual_seed(2026)
    model = InstantPolicyNet(
        scene_encoder=_load_frozen_phi_e(32, 128),
        horizon=8,
        num_train_timesteps=50,
    )
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-4)
    num_steps = 300
    scheduler = _make_warmup_cosine_scheduler(
        optimizer, num_steps=num_steps, warmup_steps=20
    )

    for _ in range(num_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(train_batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    ctx_left = model.encode_context(
        s_left["demo_clouds"].unsqueeze(0),
        s_left["demo_poses_se3"].unsqueeze(0),
        s_left["demo_vel_flu"].unsqueeze(0),
        s_left["demo_flight_state"].unsqueeze(0),
        s_left["demo_mask"].unsqueeze(0),
    )
    ctx_right = model.encode_context(
        s_right["demo_clouds"].unsqueeze(0),
        s_right["demo_poses_se3"].unsqueeze(0),
        s_right["demo_vel_flu"].unsqueeze(0),
        s_right["demo_flight_state"].unsqueeze(0),
        s_right["demo_mask"].unsqueeze(0),
    )

    torch.manual_seed(888)
    dT_left, _ = model.predict_actions(
        live_cloud.unsqueeze(0),
        live_vel.unsqueeze(0),
        live_fs.unsqueeze(0),
        ctx_cache=ctx_left,
        num_ddim_steps=8,
    )
    torch.manual_seed(888)
    dT_right, _ = model.predict_actions(
        live_cloud.unsqueeze(0),
        live_vel.unsqueeze(0),
        live_fs.unsqueeze(0),
        ctx_cache=ctx_right,
        num_ddim_steps=8,
    )

    v_left = se3_to_vec4(dT_left[0])
    v_right = se3_to_vec4(dT_right[0])
    dy_left = v_left[:, 1].mean().item()
    dy_right = v_right[:, 1].mean().item()
    dyaw_left = v_left[:, 3].mean().item()
    dyaw_right = v_right[:, 3].mean().item()
    y_end_left = incremental_to_cumulative(dT_left[0])[-1, 1, 3].item()
    y_end_right = incremental_to_cumulative(dT_right[0])[-1, 1, 3].item()

    print(
        f"[Test Dorado #2 - Context-Swap] "
        f"left=(dy={dy_left:+.4f}, dyaw={dyaw_left:+.4f}, y_end={y_end_left:+.4f}) | "
        f"right=(dy={dy_right:+.4f}, dyaw={dyaw_right:+.4f}, y_end={y_end_right:+.4f})"
    )

    assert dy_left > 0.05 and dy_right < -0.05
    assert dyaw_left > 0.03 and dyaw_right < -0.03
    assert y_end_left > 0.40 and y_end_right < -0.40


def test_past_history_progress_and_precomputed_demo_cache() -> None:
    """Verifica invariancia SE(3) de past_poses_flu y equivalencia exacta del pre-caché demo de phi_e."""
    from uav_ip.icil.dataset import compute_arc_length, compute_past_poses_flu

    torch.manual_seed(123)
    seq = vec4_to_se3(torch.randn(20, 4) * torch.tensor([2.0, 2.0, 0.5, 0.8]))
    G = vec4_to_se3(torch.tensor([12.5, -7.3, 3.1, 1.4]))
    seq_g = torch.matmul(G.unsqueeze(0), seq)

    h1 = compute_past_poses_flu(seq, seq[15], 15, num_past_poses=8, past_stride=2)
    h2 = compute_past_poses_flu(seq_g, seq_g[15], 15, num_past_poses=8, past_stride=2)
    assert torch.allclose(h1, h2, atol=1e-5)

    p1 = seq[:, :3, 3]
    p2 = seq_g[:, :3, 3]
    assert torch.allclose(compute_arc_length(p1), compute_arc_length(p2), atol=1e-4)

    enc = SceneEncoderPhi(num_centroids=16, d_model=64, num_mid_points=64)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    sigma = LocalStateEncoderSigma(
        d_model=64, num_heads=4, num_layers=2, k_scene_knn=6, num_past_poses=8
    )
    sigma.eval()

    clouds = torch.randn(2, 2, 4, 128, 3)
    vels = torch.randn(2, 2, 4, 3)
    fss = torch.ones(2, 2, 4, 1)
    mask = torch.ones(2, 2, 4, dtype=torch.bool)
    mask[0, 1, 3] = False
    past = torch.randn(2, 2, 4, 32)

    with torch.no_grad():
        c_flat, f_flat = enc(clouds.reshape(-1, 128, 3))
        out_raw = sigma.encode_demo_sequence(
            enc, clouds, vels, fss, demo_mask=mask, demo_past_poses_flu=past
        )
        out_cached = sigma.encode_demo_sequence(
            enc,
            None,
            vels,
            fss,
            demo_mask=mask,
            demo_past_poses_flu=past,
            demo_centroids=c_flat.reshape(2, 2, 4, 16, 3),
            demo_scene_feats=f_flat.reshape(2, 2, 4, 16, 64),
        )
    assert torch.allclose(out_raw, out_cached, atol=1e-5)
