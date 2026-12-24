# src/uav_ip/test/icil/test_scene_encoder.py
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
torch_geometric = pytest.importorskip("torch_geometric")

REPO_ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = REPO_ROOT / "src" / "uav_ip"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from uav_ip.icil.geometry import vec4_to_se3  # noqa: E402
from uav_ip.icil.scene_encoder import (  # noqa: E402
    LocalStateEncoderSigma,
    OccupancyDecoderPsi,
    SceneEncoderPhi,
    SinusoidalPosEmb3D,
    farthest_point_sample,
    knn_group,
    load_pretrained_scene_encoder,
    sample_synthetic_occupancy_batch,
)


def test_sinusoidal_pos_emb_3d_shapes_and_scale() -> None:
    # 1. Modo Fourier NeRF puro (dim=None -> 6 * num_freqs = 60)
    emb_raw = SinusoidalPosEmb3D(dim=None, scale=0.1, num_freqs=10)
    x = torch.randn(4, 32, 16, 3) * 5.0
    out_raw = emb_raw(x)
    assert out_raw.shape == (4, 32, 16, 60)
    assert torch.isfinite(out_raw).all()

    # 2. Modo con proyección lineal (dim=128)
    emb_proj = SinusoidalPosEmb3D(dim=128, scale=0.1, num_freqs=10)
    out_proj = emb_proj(x)
    assert out_proj.shape == (4, 32, 16, 128)
    assert torch.isfinite(out_proj).all()

    # 3. Sin aliasing en escala de metros (0 m vs 10 m, y 1 m vs 1 + 2*pi m)
    p0 = torch.tensor([[0.0, 0.0, 0.0]])
    p10 = torch.tensor([[10.0, 0.0, 0.0]])
    assert not torch.allclose(emb_raw(p0), emb_raw(p10), atol=1e-2)

    p1 = torch.tensor([[1.0, 0.0, 0.0]])
    p2 = torch.tensor([[1.0 + 2.0 * torch.pi, 0.0, 0.0]])
    assert not torch.allclose(emb_raw(p1), emb_raw(p2), atol=1e-2)

    # 4. Sensibilidad de alta frecuencia en desplazamientos sub-métricos (5 cm)
    p_cm = torch.tensor([[0.05, 0.0, 0.0]])
    diff_cm = (emb_raw(p_cm) - emb_raw(p0)).abs().max().item()
    assert diff_cm > 0.5, f"Falta sensibilidad en alta frecuencia a 5 cm: max_diff={diff_cm}"


def test_fps_and_knn_group() -> None:
    torch.manual_seed(42)
    xyz = torch.randn(2, 256, 3)
    fps_idx = farthest_point_sample(xyz, npoint=32, deterministic=True)
    assert fps_idx.shape == (2, 32)
    fps_idx_2 = farthest_point_sample(xyz, npoint=32, deterministic=True)
    assert torch.equal(fps_idx, fps_idx_2)

    feats = torch.randn(2, 256, 16)
    query_xyz = xyz[:, :32, :]
    rel_xyz, grouped_feats, knn_idx = knn_group(xyz, query_xyz, k=8, support_feats=feats)
    assert rel_xyz.shape == (2, 32, 8, 3)
    assert grouped_feats is not None and grouped_feats.shape == (2, 32, 8, 16)
    assert knn_idx.shape == (2, 32, 8)
    assert rel_xyz[:, :, 0, :].abs().max().item() < 1e-5


@pytest.mark.parametrize("num_centroids", [16, 32, 64])
def test_scene_encoder_phi_multi_m(num_centroids: int) -> None:
    torch.manual_seed(7)
    encoder = SceneEncoderPhi(num_centroids=num_centroids, d_model=128)
    encoder.eval()

    cloud = torch.randn(2, 2048, 3) * 3.0
    with torch.no_grad():
        centroids, feats = encoder(cloud)

    assert centroids.shape == (2, num_centroids, 3)
    assert feats.shape == (2, num_centroids, 128)
    assert torch.isfinite(centroids).all()
    assert torch.isfinite(feats).all()


def test_scene_encoder_phi_translation_invariance() -> None:
    """Verifica la corrección de Etapa 3: trasladar la nube no altera los descriptores locales F_i."""
    torch.manual_seed(17)
    encoder = SceneEncoderPhi(num_centroids=32, d_model=128)
    encoder.eval()

    cloud = torch.randn(2, 512, 3) * 2.5
    shift = torch.tensor([[[3.5, -2.2, 0.8]]])

    with torch.no_grad():
        c1, f1 = encoder(cloud, deterministic_fps=True)
        c2, f2 = encoder(cloud + shift, deterministic_fps=True)

    assert torch.allclose(c2, c1 + shift, atol=1e-4)
    assert torch.allclose(f2, f1, atol=1e-4)


def test_occupancy_decoder_psi_and_gradients() -> None:
    torch.manual_seed(13)
    encoder = SceneEncoderPhi(num_centroids=32, d_model=64, num_mid_points=64)
    decoder = OccupancyDecoderPsi(d_model=64, k_neighbors=4)

    clouds, queries, labels = sample_synthetic_occupancy_batch(
        batch_size=2, num_cloud_points=512, num_queries=128
    )
    assert clouds.shape == (2, 512, 3)
    assert queries.shape == (2, 128, 3)
    assert labels.shape == (2, 128, 1)

    centroids, feats = encoder(clouds)
    logits = decoder(centroids, feats, queries)
    assert logits.shape == (2, 128, 1)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()

    enc_grad_norm = sum(
        p.grad.norm().item() for p in encoder.parameters() if p.grad is not None
    )
    dec_grad_norm = sum(
        p.grad.norm().item() for p in decoder.parameters() if p.grad is not None
    )
    assert enc_grad_norm > 0.0
    assert dec_grad_norm > 0.0


def test_pretrained_checkpoint_if_present(tmp_path: Path) -> None:
    encoder = SceneEncoderPhi(num_centroids=32, d_model=128, num_freqs=10)
    ckpt_file = tmp_path / "scene_encoder_test.pt"
    torch.save(
        {
            "model_state_dict": encoder.state_dict(),
            "num_centroids": 32,
            "d_model": 128,
            "num_mid_points": 128,
            "k_stage1": 16,
            "k_stage2": 16,
            "pos_scale": 0.1,
            "num_freqs": 10,
            "val_accuracy": 0.95,
        },
        ckpt_file,
    )
    loaded, meta = load_pretrained_scene_encoder(ckpt_file, freeze=True)
    assert meta["num_centroids"] == 32
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())

    real_ckpt = REPO_ROOT / "checkpoints" / "scene_encoder.pt"
    if real_ckpt.is_file():
        _, real_meta = load_pretrained_scene_encoder(real_ckpt, freeze=True)
        assert float(real_meta.get("val_accuracy", 0.0)) >= 0.90


# ============================================================================
# Tests Etapa 4: Grafo Local Heterogéneo \sigma (LocalStateEncoderSigma)
# ============================================================================


def test_local_state_encoder_sigma_frozen_phi_and_gradients() -> None:
    torch.manual_seed(21)
    real_ckpt = REPO_ROOT / "checkpoints" / "scene_encoder.pt"
    if real_ckpt.is_file():
        scene_encoder, meta = load_pretrained_scene_encoder(real_ckpt, freeze=True)
        d_model = int(meta["d_model"])
        num_centroids = int(meta["num_centroids"])
        num_freqs = int(meta.get("num_freqs", 10))
    else:
        d_model, num_centroids, num_freqs = 128, 32, 10
        scene_encoder = SceneEncoderPhi(
            num_centroids=num_centroids, d_model=d_model, num_freqs=num_freqs
        )
        scene_encoder.eval()
        for p in scene_encoder.parameters():
            p.requires_grad = False

    sigma = LocalStateEncoderSigma(
        d_model=d_model, num_heads=4, num_layers=2, k_scene_knn=8, pos_scale=0.1, num_freqs=num_freqs
    )

    B = 4
    cloud = torch.randn(B, 2048, 3) * 3.0
    vel_flu = torch.randn(B, 3) * 0.5
    flight_state = torch.tensor([[1.0], [1.0], [0.0], [1.0]])

    kp_feats, centroids, scene_feats = sigma.encode_observation(
        scene_encoder, cloud, vel_flu, flight_state
    )
    assert kp_feats.shape == (B, 6, d_model)
    assert centroids.shape == (B, num_centroids, 3)
    assert scene_feats.shape == (B, num_centroids, d_model)
    assert torch.isfinite(kp_feats).all()

    loss = kp_feats.square().mean()
    loss.backward()

    # 1. Todos los parámetros de \phi_e deben seguir congelados y sin gradiente
    for name, param in scene_encoder.named_parameters():
        assert not param.requires_grad, f"Parámetro de phi_e no congelado: {name}"
        assert param.grad is None, f"Parámetro de phi_e recibió gradiente: {name}"

    # 2. Todos los parámetros de \sigma (incluyendo conv_s2s, conv_s2u, conv_u2u) deben tener gradiente
    for name, param in sigma.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parámetro de sigma sin gradiente: {name}"
            assert torch.isfinite(param.grad).all(), f"Gradiente no finito en sigma: {name}"
            assert param.grad.abs().sum().item() > 0.0, f"Gradiente nulo en sigma: {name}"


def test_local_state_encoder_sigma_imagined_actions() -> None:
    torch.manual_seed(29)
    B, M, T, d_model = 2, 16, 4, 64
    sigma = LocalStateEncoderSigma(d_model=d_model, num_heads=4, num_layers=2, k_scene_knn=6)
    sigma.eval()

    centroids = torch.randn(B, M, 3) * 3.0
    scene_feats = torch.randn(B, M, d_model)
    vel_single = torch.randn(B, 3) * 0.5
    fs_single = torch.ones(B, 1)

    # 1. Si todas las acciones futuras son la identidad I_4, debe coincidir exactamente con forward()
    eye_actions = torch.eye(4).view(1, 1, 4, 4).expand(B, T, 4, 4).clone()
    vel_seq = vel_single.unsqueeze(1).expand(B, T, 3).clone()
    fs_seq = fs_single.unsqueeze(1).expand(B, T, 1).clone()

    with torch.no_grad():
        direct = sigma(centroids, scene_feats, vel_single, fs_single)  # (B, 6, d_model)
        imagined_eye = sigma.encode_imagined_actions(
            centroids, scene_feats, eye_actions, vel_seq, fs_seq
        )
    assert imagined_eye.shape == (B, T, 6, d_model)
    assert torch.allclose(imagined_eye, direct.unsqueeze(1).expand_as(imagined_eye), atol=1e-5)

    # 2. Al desplazar/rotar las poses candidatas, las representaciones deben cambiar y propagar gradientes
    sigma.train()
    moved_vec4 = torch.randn(B, T, 4) * torch.tensor([0.8, 0.5, 0.3, 0.4])
    moved_actions = vec4_to_se3(moved_vec4)
    imagined_moved = sigma.encode_imagined_actions(
        centroids, scene_feats, moved_actions, vel_seq, fs_seq
    )
    assert imagined_moved.shape == (B, T, 6, d_model)
    assert torch.isfinite(imagined_moved).all()
    assert not torch.allclose(imagined_moved, imagined_eye, atol=1e-3)

    imagined_moved.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0
        for p in sigma.parameters()
        if p.requires_grad
    )


def test_local_state_encoder_sigma_demo_sequence_and_mask() -> None:
    torch.manual_seed(34)
    scene_encoder = SceneEncoderPhi(num_centroids=16, d_model=64, num_mid_points=64)
    scene_encoder.eval()
    for p in scene_encoder.parameters():
        p.requires_grad = False

    sigma = LocalStateEncoderSigma(d_model=64, num_heads=4, num_layers=2, k_scene_knn=6)

    B, N_demos, L, N_pts = 2, 2, 5, 256
    demo_clouds = torch.randn(B, N_demos, L, N_pts, 3) * 2.0
    demo_vel = torch.randn(B, N_demos, L, 3) * 0.4
    demo_fs = torch.ones(B, N_demos, L, 1)
    demo_mask = torch.ones(B, N_demos, L, dtype=torch.bool)
    demo_mask[0, 1, 3:] = False  # simular padding al final de una demo adaptativa

    demo_feats = sigma.encode_demo_sequence(
        scene_encoder, demo_clouds, demo_vel, demo_fs, demo_mask=demo_mask, chunk_size=4
    )
    assert demo_feats.shape == (B, N_demos, L, 6, 64)
    assert torch.isfinite(demo_feats).all()
    assert torch.all(demo_feats[0, 1, 3:] == 0.0)
    assert demo_feats[0, 0].abs().sum().item() > 0.0

    demo_feats.square().mean().backward()
    assert all(p.grad is None for p in scene_encoder.parameters())
    assert all(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in sigma.parameters()
        if p.requires_grad
    )


def test_local_state_encoder_sigma_with_real_dataset_batch() -> None:
    kin_root = REPO_ROOT / "datasets" / "kinematic"
    if not (kin_root / "splits" / "train_tasks.json").is_file():
        pytest.skip("Dataset kinematic no encontrado en disco")

    from uav_ip.icil.dataset import InContextDataset, collate_icil_batch

    ds = InContextDataset(
        dataset_root=kin_root,
        split="train",
        num_demos=2,
        num_keyframes=6,
        horizon=8,
        action_stride=1,
        max_tasks=2,
    )
    batch = collate_icil_batch([ds[0], ds[1]])

    real_ckpt = REPO_ROOT / "checkpoints" / "scene_encoder.pt"
    if real_ckpt.is_file():
        scene_encoder, meta = load_pretrained_scene_encoder(real_ckpt, freeze=True)
        d_model = int(meta["d_model"])
        num_freqs = int(meta.get("num_freqs", 10))
    else:
        d_model, num_freqs = 128, 10
        scene_encoder = SceneEncoderPhi(num_centroids=32, d_model=d_model, num_freqs=num_freqs)
        scene_encoder.eval()
        for p in scene_encoder.parameters():
            p.requires_grad = False

    sigma = LocalStateEncoderSigma(
        d_model=d_model, num_heads=4, num_layers=2, k_scene_knn=8, pos_scale=0.1, num_freqs=num_freqs
    )

    live_kp, live_c, live_f = sigma.encode_observation(
        scene_encoder,
        batch["live_cloud"],
        batch["live_vel_flu"],
        batch["live_flight_state"],
    )
    demo_kp = sigma.encode_demo_sequence(
        scene_encoder,
        batch["demo_clouds"],
        batch["demo_vel_flu"],
        batch["demo_flight_state"],
        demo_mask=batch["demo_mask"],
    )

    assert live_kp.shape == (2, 6, d_model)
    assert live_c.shape[0] == 2 and live_f.shape[0] == 2
    assert demo_kp.shape == (2, 2, 6, 6, d_model)
    assert torch.isfinite(live_kp).all()
    assert torch.isfinite(demo_kp).all()

    loss = (live_kp.mean() + demo_kp.mean()).square()
    loss.backward()
    assert all(p.grad is None for p in scene_encoder.parameters())
    assert all(p.grad is not None for p in sigma.parameters() if p.requires_grad)