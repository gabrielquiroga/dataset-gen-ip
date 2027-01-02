# src/uav_ip/uav_ip/icil/scene_encoder.py
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from torch_geometric.nn import TransformerConv
import torch.nn as nn

from uav_ip.icil.geometry import get_uav_keypoints, invert_se3


# ============================================================================
# 1. Codificación Posicional de Fourier 3D (con scale=0.1 interno)
# ============================================================================


class SinusoidalPosEmb3D(nn.Module):
    r"""
    Codificación posicional de Fourier 3D estilo NeRF / Instant Policy (§3.2, Apéndice A):
      e(\Delta p) = [sin(2^0 \pi s \Delta p), cos(2^0 \pi s \Delta p), ...,
                     sin(2^{F-1} \pi s \Delta p), cos(2^{F-1} \pi s \Delta p)]
    Con `scale=0.1` y `num_freqs=10` sobre desplazamientos en metros (s = 1.0):
      - k=0 cubre semiperíodo de 10.0 m (sin aliasing en el alcance LiDAR R <= 10 m).
      - k=9 alcanza resolución de ~1.95 cm (vigas de 10 cm, keypoints de 25 cm, difusión).
    Si `dim` es None retorna exactamente `6 * num_freqs` dimensiones sin parámetros;
    si `dim` se especifica, proyecta linealmente a `dim`.
    """

    def __init__(
        self,
        dim: Optional[int] = None,
        scale: float = 0.1,
        num_freqs: int = 10,
    ) -> None:
        super().__init__()
        if num_freqs < 1:
            raise ValueError(f"num_freqs debe ser >= 1, recibido: {num_freqs}")
        self.num_freqs = int(num_freqs)
        self.scale = float(scale)
        self.raw_dim = 6 * self.num_freqs

        freqs = (2.0 ** torch.arange(self.num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

        if dim is not None:
            self.out_dim = int(dim)
            self.proj: Optional[nn.Linear] = nn.Linear(self.raw_dim, self.out_dim)
        else:
            self.out_dim = self.raw_dim
            self.proj = None

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: Tensor (..., 3) en metros.
        Returns:
            emb: Tensor (..., dim).
        """
        if coords.shape[-1] != 3:
            raise ValueError(
                f"Se esperaba última dimensión 3, recibido: {coords.shape}"
            )

        # Escalado interno para evitar aliasing periódico
        scaled = coords * self.scale  # (..., 3)
        angles = scaled.unsqueeze(-1) * self.freqs.to(
            dtype=coords.dtype, device=coords.device
        )
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(
            start_dim=-2
        )
        if self.proj is not None:
            return self.proj(emb)
        return emb


# ============================================================================
# 2. Utilidades Geométricas de Nube de Puntos (FPS y k-NN en PyTorch)
# ============================================================================


def farthest_point_sample(
    xyz: torch.Tensor,
    npoint: int,
    deterministic: bool = True,
) -> torch.Tensor:
    """
    Farthest Point Sampling (FPS) iterativo sobre lotes en PyTorch.

    Args:
        xyz: Nube de puntos de entrada (B, N, 3).
        npoint: Número de centroides a muestrear (M).
        deterministic: Si True, inicia siempre en el punto más alejado del
            baricentro para garantizar reproducibilidad en evaluación.
    Returns:
        centroids_idx: Índices seleccionados (B, npoint) en int64.
    """
    B, N, _ = xyz.shape
    device = xyz.device
    npoint = int(npoint)

    if N <= npoint:
        base_idx = (
            torch.arange(N, device=device, dtype=torch.long).unsqueeze(0).expand(B, N)
        )
        if N == npoint:
            return base_idx
        pad_idx = base_idx[:, :1].expand(B, npoint - N)
        return torch.cat([base_idx, pad_idx], dim=1)

    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, dtype=xyz.dtype, device=device)

    if deterministic:
        mean_xyz = xyz.mean(dim=1, keepdim=True)
        farthest = ((xyz - mean_xyz) ** 2).sum(dim=-1).argmax(dim=-1)
    else:
        farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)

    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)  # (B, 1, 3)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)  # (B, N)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=-1)

    return centroids


def gather_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Indexa puntos o features según índices por lote.

    Args:
        points: (B, N, C)
        idx: (B, M) o (B, M, K)
    Returns:
        gathered: (B, M, C) o (B, M, K, C)
    """
    B, N, C = points.shape
    if idx.dim() == 2:
        idx_exp = idx.unsqueeze(-1).expand(B, idx.shape[1], C)
        return torch.gather(points, 1, idx_exp)
    elif idx.dim() == 3:
        _, M, K = idx.shape
        idx_flat = idx.reshape(B, M * K).unsqueeze(-1).expand(B, M * K, C)
        out = torch.gather(points, 1, idx_flat)
        return out.reshape(B, M, K, C)
    raise ValueError(f"idx debe tener 2 o 3 dimensiones, recibido: {idx.shape}")


def knn_group(
    support_xyz: torch.Tensor,
    query_xyz: torch.Tensor,
    k: int,
    support_feats: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Agrupa los k vecinos más cercanos de `support_xyz` alrededor de cada punto
    en `query_xyz`.

    Args:
        support_xyz: (B, N, 3)
        query_xyz: (B, M, 3)
        k: Número de vecinos a buscar.
        support_feats: (B, N, C) opcional.
    Returns:
        rel_xyz: (B, M, k, 3) desplazamientos relativos (support - query).
        grouped_feats: (B, M, k, C) o None.
        knn_idx: (B, M, k) índices de los vecinos más cercanos.
    """
    k_eff = min(int(k), support_xyz.shape[1])
    dists = torch.cdist(query_xyz, support_xyz, p=2.0)  # (B, M, N)
    _, knn_idx = torch.topk(dists, k=k_eff, dim=-1, largest=False, sorted=True)

    neighbor_xyz = gather_points(support_xyz, knn_idx)  # (B, M, k_eff, 3)
    rel_xyz = neighbor_xyz - query_xyz.unsqueeze(2)

    grouped_feats = None
    if support_feats is not None:
        grouped_feats = gather_points(support_feats, knn_idx)  # (B, M, k_eff, C)

    return rel_xyz, grouped_feats, knn_idx


# ============================================================================
# 3. Encoder Jerárquico de Escena \phi_e (Set Abstraction)
# ============================================================================


class SetAbstractionLayer(nn.Module):
    """
    Capa Set Abstraction estilo PointNet++ con codificación de Fourier 3D:
      1. Submuestrea `num_centroids` puntos mediante FPS.
      2. Agrupa los `k_neighbors` vecinos más cercanos.
      3. Codifica desplazamientos relativos con `SinusoidalPosEmb3D`.
      4. Aplica MLP por punto y max-pooling sobre la vecindad local.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_centroids: int,
        k_neighbors: int = 16,
        pos_scale: float = 0.1,
        num_freqs: int = 10,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_centroids = int(num_centroids)
        self.k_neighbors = int(k_neighbors)

        self.pos_emb = SinusoidalPosEmb3D(
            dim=None, scale=pos_scale, num_freqs=num_freqs
        )
        mlp_in = self.pos_emb.out_dim + 3 + self.in_channels
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
            nn.Linear(out_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feats: Optional[torch.Tensor] = None,
        deterministic_fps: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3)
            feats: (B, N, C_in) o None
        Returns:
            centroids: (B, M, 3)
            new_feats: (B, M, out_channels)
        """
        fps_idx = farthest_point_sample(
            xyz, self.num_centroids, deterministic=deterministic_fps
        )
        centroids = gather_points(xyz, fps_idx)  # (B, M, 3)

        rel_xyz, grouped_feats, _ = knn_group(
            support_xyz=xyz,
            query_xyz=centroids,
            k=self.k_neighbors,
            support_feats=feats,
        )
        rel_emb = self.pos_emb(rel_xyz)  # (B, M, k, out_channels)

        if grouped_feats is not None:
            cat_in = torch.cat([rel_emb, rel_xyz, grouped_feats], dim=-1)
        else:
            cat_in = torch.cat([rel_emb, rel_xyz], dim=-1)

        point_feats = self.mlp(cat_in)  # (B, M, k, out_channels)
        pooled_feats = point_feats.max(dim=2).values  # (B, M, out_channels)
        return centroids, pooled_feats


class SceneEncoderPhi(nn.Module):
    r"""
    Encoder Geométrico Local de Escena \phi_e (estrictamente invariante a traslación).
    Comprime una nube LiDAR egocéntrica (B, 2048, 3) en M centroides 3D y
    sus descriptores puramente locales (B, M, d_model).
    """

    def __init__(
        self,
        num_centroids: int = 32,
        d_model: int = 128,
        num_mid_points: int = 128,
        k_stage1: int = 16,
        k_stage2: int = 16,
        pos_scale: float = 0.1,
        num_freqs: int = 10,
    ) -> None:
        super().__init__()
        self.num_centroids = int(num_centroids)
        self.d_model = int(d_model)
        self.num_mid_points = int(num_mid_points)
        self.k_stage1 = int(k_stage1)
        self.k_stage2 = int(k_stage2)
        self.pos_scale = float(pos_scale)
        self.num_freqs = int(num_freqs)
        mid_dim = max(self.d_model // 2, 32)
        self.sa1 = SetAbstractionLayer(
            in_channels=0,
            out_channels=mid_dim,
            num_centroids=self.num_mid_points,
            k_neighbors=self.k_stage1,
            pos_scale=self.pos_scale,
            num_freqs=self.num_freqs,
        )
        self.sa2 = SetAbstractionLayer(
            in_channels=mid_dim,
            out_channels=self.d_model,
            num_centroids=self.num_centroids,
            k_neighbors=self.k_stage2,
            pos_scale=self.pos_scale,
            num_freqs=self.num_freqs,
        )
        self.out_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )

    def forward(
        self,
        cloud: torch.Tensor,
        deterministic_fps: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            cloud: Nube de puntos (B, N, 3) en metros (marco FLU).
            deterministic_fps: Si None, usa `not self.training`.
        Returns:
            centroids: (B, M, 3) coordenadas 3D en metros.
            features: (B, M, d_model) descriptores locales.
        """
        if deterministic_fps is None:
            deterministic_fps = not self.training
        mid_xyz, mid_feats = self.sa1(
            cloud, feats=None, deterministic_fps=deterministic_fps
        )
        centroids, local_feats = self.sa2(
            mid_xyz, feats=mid_feats, deterministic_fps=deterministic_fps
        )
        features = self.out_proj(local_feats)
        return centroids, features


# ============================================================================
# 4. Decoder Implícito de Ocupancia 3D \psi_e (Solo Pre-entrenamiento)
# ============================================================================


class OccupancyDecoderPsi(nn.Module):
    r"""
    Decoder de ocupancia implícita \psi_e para pre-entrenar \phi_e.
    Para cada punto query 3D q \in R^3, interpola/agrega los k centroides más
    cercanos ponderados por su desplazamiento relativo codificado en Fourier.
    """

    def __init__(
        self,
        d_model: int = 128,
        k_neighbors: int = 4,
        pos_scale: float = 0.1,
        num_freqs: int = 10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_neighbors = int(k_neighbors)
        self.pos_emb = SinusoidalPosEmb3D(
            dim=None, scale=pos_scale, num_freqs=num_freqs
        )

        in_dim = self.d_model + self.pos_emb.out_dim + 4
        self.neighbor_mlp = nn.Sequential(
            nn.Linear(in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.attn_score = nn.Linear(self.d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

    def forward(
        self,
        centroids: torch.Tensor,
        features: torch.Tensor,
        query_xyz: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            centroids: (B, M, 3)
            features: (B, M, d_model)
            query_xyz: (B, Q, 3) puntos de consulta en metros.
        Returns:
            logits: (B, Q, 1) logits de ocupancia (aplicar BCEWithLogitsLoss).
        """
        rel_xyz, grouped_feats, _ = knn_group(
            support_xyz=centroids,
            query_xyz=query_xyz,
            k=self.k_neighbors,
            support_feats=features,
        )
        dist = torch.linalg.norm(rel_xyz, dim=-1, keepdim=True)  # (B, Q, k, 1)
        rel_emb = self.pos_emb(rel_xyz)  # (B, Q, k, d_model)

        cat = torch.cat([grouped_feats, rel_emb, rel_xyz, dist], dim=-1)
        msg = self.neighbor_mlp(cat)  # (B, Q, k, d_model)
        weights = torch.softmax(self.attn_score(msg), dim=2)  # (B, Q, k, 1)
        agg = (weights * msg).sum(dim=2)  # (B, Q, d_model)
        return self.head(agg)


# ============================================================================
# 5. Generador de Escenas 3D Sintéticas para Pre-entrenamiento de \phi_e
# ============================================================================


def _sample_primitive_points(
    prim_type: int,
    n_pts: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Muestrea puntos sobre la superficie canónica de una primitiva del dominio UAV
    en metros reales (s = 1.0):
      0: pole (cilindro vertical r=0.10m, h=3.0m)
      1: square_gate (marco de 4 barras 1.5m x 1.6m, espesor 0.10m)
      2: circular_gate (toroide R=0.75m, r=0.05m en plano Y-Z)
      3: landing_pad (plataforma 2.0m x 2.0m x 0.10m)
    """
    if prim_type == 0:  # Pole
        theta = torch.empty(n_pts, device=device).uniform_(0.0, 2.0 * math.pi)
        z = torch.empty(n_pts, device=device).uniform_(-1.5, 1.5)
        r = 0.10
        return torch.stack([r * torch.cos(theta), r * torch.sin(theta), z], dim=-1)

    if prim_type == 1:  # Square gate (4 barras en plano Y-Z)
        n_bar = n_pts // 4
        rem = n_pts - 3 * n_bar
        # Barra superior (z = +0.75)
        top = torch.stack(
            [
                torch.empty(n_bar, device=device).uniform_(-0.05, 0.05),
                torch.empty(n_bar, device=device).uniform_(-0.75, 0.75),
                torch.empty(n_bar, device=device).uniform_(0.70, 0.80),
            ],
            dim=-1,
        )
        # Barra inferior (z = -0.75)
        bot = torch.stack(
            [
                torch.empty(n_bar, device=device).uniform_(-0.05, 0.05),
                torch.empty(n_bar, device=device).uniform_(-0.75, 0.75),
                torch.empty(n_bar, device=device).uniform_(-0.80, -0.70),
            ],
            dim=-1,
        )
        # Pilar izquierdo (y = +0.70)
        left = torch.stack(
            [
                torch.empty(n_bar, device=device).uniform_(-0.05, 0.05),
                torch.empty(n_bar, device=device).uniform_(0.65, 0.75),
                torch.empty(n_bar, device=device).uniform_(-0.70, 0.70),
            ],
            dim=-1,
        )
        # Pilar derecho (y = -0.70)
        right = torch.stack(
            [
                torch.empty(rem, device=device).uniform_(-0.05, 0.05),
                torch.empty(rem, device=device).uniform_(-0.75, -0.65),
                torch.empty(rem, device=device).uniform_(-0.70, 0.70),
            ],
            dim=-1,
        )
        return torch.cat([top, bot, left, right], dim=0)

    if prim_type == 2:  # Circular gate (toroide en plano Y-Z)
        u = torch.empty(n_pts, device=device).uniform_(0.0, 2.0 * math.pi)
        v = torch.empty(n_pts, device=device).uniform_(0.0, 2.0 * math.pi)
        R, r = 0.75, 0.05
        x = r * torch.sin(v)
        y = (R + r * torch.cos(v)) * torch.cos(u)
        z = (R + r * torch.cos(v)) * torch.sin(u)
        return torch.stack([x, y, z], dim=-1)

    # Landing pad (2.0m x 2.0m x 0.10m): cara superior (+Z) y 4 bordes laterales
    # Proporciones de área idénticas a synthetic_lidar.generate_canonical_landing_pad:
    # cara superior = 4.0 m^2, 4 laterales = 0.8 m^2 (total 4.8 m^2)
    n_top = int(round(n_pts * (4.0 / 4.8)))
    n_sides = max(0, n_pts - n_top)
    n_s = n_sides // 4
    rem_s = n_sides - 3 * n_s

    top = torch.stack(
        [
            torch.empty(n_top, device=device).uniform_(-1.0, 1.0),
            torch.empty(n_top, device=device).uniform_(-1.0, 1.0),
            torch.full((n_top,), 0.05, device=device),
        ],
        dim=-1,
    )
    s_px = torch.stack(
        [
            torch.full((n_s,), 1.0, device=device),
            torch.empty(n_s, device=device).uniform_(-1.0, 1.0),
            torch.empty(n_s, device=device).uniform_(-0.05, 0.05),
        ],
        dim=-1,
    )
    s_nx = torch.stack(
        [
            torch.full((n_s,), -1.0, device=device),
            torch.empty(n_s, device=device).uniform_(-1.0, 1.0),
            torch.empty(n_s, device=device).uniform_(-0.05, 0.05),
        ],
        dim=-1,
    )
    s_py = torch.stack(
        [
            torch.empty(n_s, device=device).uniform_(-1.0, 1.0),
            torch.full((n_s,), 1.0, device=device),
            torch.empty(n_s, device=device).uniform_(-0.05, 0.05),
        ],
        dim=-1,
    )
    s_ny = torch.stack(
        [
            torch.empty(rem_s, device=device).uniform_(-1.0, 1.0),
            torch.full((rem_s,), -1.0, device=device),
            torch.empty(rem_s, device=device).uniform_(-0.05, 0.05),
        ],
        dim=-1,
    )
    return torch.cat([top, s_px, s_nx, s_py, s_ny], dim=0)


@torch.no_grad()
def sample_synthetic_occupancy_batch(
    batch_size: int = 16,
    num_cloud_points: int = 2048,
    num_queries: int = 1024,
    surface_threshold_m: float = 0.08,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Genera un lote de escenas 3D sintéticas en metros reales (s = 1.0) con
    1 a 4 obstáculos del dominio UAV en radio <= 8.5 m y puntos query etiquetados.

    Returns:
        clouds: (B, num_cloud_points, 3) nube LiDAR de entrada.
        queries: (B, num_queries, 3) puntos 3D de consulta.
        labels: (B, num_queries, 1) etiquetas binarias {0.0, 1.0}.
    """
    if device is None:
        device = torch.device("cpu")

    dense_total = max(4096, num_cloud_points * 2)
    clouds_list = []
    queries_list = []
    labels_list = []

    for _ in range(batch_size):
        num_objs = int(torch.randint(1, 5, (1,)).item())
        dense_pts_per_obj = math.ceil(dense_total / num_objs)

        scene_chunks = []
        for _ in range(num_objs):
            prim_type = int(torch.randint(0, 4, (1,), device=device).item())
            pts = _sample_primitive_points(prim_type, dense_pts_per_obj, device=device)

            yaw = float(
                torch.empty(1, device=device).uniform_(-math.pi, math.pi).item()
            )
            c, s = math.cos(yaw), math.sin(yaw)
            rot = torch.tensor(
                [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device
            )

            # Posición aleatoria uniforme en disco de radio 8.5 m y altura [-2.4, 2.0] m
            r_xy = 8.5 * math.sqrt(float(torch.rand(1, device=device).item()))
            ang_xy = float(
                torch.empty(1, device=device).uniform_(0.0, 2.0 * math.pi).item()
            )
            tx = r_xy * math.cos(ang_xy)
            ty = r_xy * math.sin(ang_xy)
            tz = float(torch.empty(1, device=device).uniform_(-2.4, 2.0).item())
            trans = torch.tensor([tx, ty, tz], device=device)

            scene_chunks.append(pts @ rot.T + trans)

        dense_surface = torch.cat(scene_chunks, dim=0)  # (>= dense_total, 3)

        # Submuestreo aleatorio uniforme a `num_cloud_points` puntos para la nube observada
        perm = torch.randperm(dense_surface.shape[0], device=device)[:num_cloud_points]
        cloud = dense_surface[perm]

        # Muestreo balanceado de queries:
        # - 50% cerca de la superficie (sigma = 0.025 m -> ocupados)
        # - 25% en cáscara intermedia (sigma = 0.25 m -> borde libre/ocupado)
        # - 25% uniforme en el volumen [-9, 9] x [-9, 9] x [-2.8, 2.6] m
        q_pos_n = num_queries // 2
        q_shell_n = num_queries // 4
        q_free_n = num_queries - q_pos_n - q_shell_n

        idx_pos = torch.randint(0, dense_surface.shape[0], (q_pos_n,), device=device)
        q_pos = dense_surface[idx_pos] + torch.randn(q_pos_n, 3, device=device) * 0.025

        idx_shell = torch.randint(
            0, dense_surface.shape[0], (q_shell_n,), device=device
        )
        q_shell = (
            dense_surface[idx_shell] + torch.randn(q_shell_n, 3, device=device) * 0.25
        )

        q_free = torch.stack(
            [
                torch.empty(q_free_n, device=device).uniform_(-9.0, 9.0),
                torch.empty(q_free_n, device=device).uniform_(-9.0, 9.0),
                torch.empty(q_free_n, device=device).uniform_(-2.8, 2.6),
            ],
            dim=-1,
        )

        queries = torch.cat([q_pos, q_shell, q_free], dim=0)  # (Q, 3)

        # Etiqueta exacta por distancia mínima a la superficie densa
        min_dists = (
            torch.cdist(queries.unsqueeze(0), dense_surface.unsqueeze(0))
            .squeeze(0)
            .min(dim=-1)
            .values
        )
        labels = (
            (min_dists <= surface_threshold_m).to(torch.float32).unsqueeze(-1)
        )  # (Q, 1)

        clouds_list.append(cloud)
        queries_list.append(queries)
        labels_list.append(labels)

    return (
        torch.stack(clouds_list, dim=0),
        torch.stack(queries_list, dim=0),
        torch.stack(labels_list, dim=0),
    )


def load_pretrained_scene_encoder(
    checkpoint_path: Union[str, Path],
    device: Optional[torch.device] = None,
    freeze: bool = True,
) -> Tuple[SceneEncoderPhi, Dict]:
    """
    Carga un `SceneEncoderPhi` desde un checkpoint guardado por
    `pretrain_scene_encoder.py` y opcionalmente congela sus pesos.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el checkpoint de scene_encoder: {ckpt_path}"
        )

    ckpt = torch.load(ckpt_path, map_location=device or "cpu", weights_only=False)
    encoder = SceneEncoderPhi(
        num_centroids=int(ckpt.get("num_centroids", 32)),
        d_model=int(ckpt.get("d_model", 128)),
        num_mid_points=int(ckpt.get("num_mid_points", 128)),
        k_stage1=int(ckpt.get("k_stage1", 16)),
        k_stage2=int(ckpt.get("k_stage2", 16)),
        pos_scale=float(ckpt.get("pos_scale", 0.1)),
        num_freqs=int(ckpt.get("num_freqs", 10)),
    )
    encoder.load_state_dict(ckpt["model_state_dict"])
    if device is not None:
        encoder = encoder.to(device)
    if freeze:
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False
    return encoder, ckpt


# ============================================================================
# 6. Etapa 4: Grafo Local Heterogéneo \sigma (Escena Congelada + Estado UAV)
# ============================================================================


class _HeteroSigmaLayer(nn.Module):
    r"""
    Una capa del grafo local heterogéneo \sigma (Instant Policy, Fig. 2 izq.,
    Apéndices C y H) con pesos separados por tipo de arista:
      - ('scene', 'to', 'scene'): k-NN entre centroides de escena (si update_scene=True).
      - ('scene', 'to', 'uav'):   bipartito M -> 6 hacia los keypoints del UAV.
      - ('uav',   'to', 'uav'):   interacción completa 6 -> 6 entre keypoints del UAV.
    """

    def __init__(
        self,
        d_model: int = 128,
        edge_dim: int = 60,
        num_heads: int = 4,
        update_scene: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) debe ser divisible por num_heads ({num_heads})"
            )
        head_dim = d_model // num_heads
        self.update_scene = bool(update_scene)

        if self.update_scene:
            self.conv_s2s = TransformerConv(
                in_channels=d_model,
                out_channels=head_dim,
                heads=num_heads,
                concat=True,
                beta=True,
                edge_dim=edge_dim,
            )
            self.norm_s1 = nn.LayerNorm(d_model)
            self.ffn_s = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            self.norm_s2 = nn.LayerNorm(d_model)

        self.conv_s2u = TransformerConv(
            in_channels=(d_model, d_model),
            out_channels=head_dim,
            heads=num_heads,
            concat=True,
            beta=True,
            edge_dim=edge_dim,
        )
        self.conv_u2u = TransformerConv(
            in_channels=d_model,
            out_channels=head_dim,
            heads=num_heads,
            concat=True,
            beta=True,
            edge_dim=edge_dim,
        )
        self.norm_u1 = nn.LayerNorm(d_model)
        self.ffn_u = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm_u2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x_scene: torch.Tensor,
        x_uav: torch.Tensor,
        edge_s2s: torch.Tensor,
        attr_s2s: torch.Tensor,
        edge_s2u: torch.Tensor,
        attr_s2u: torch.Tensor,
        edge_u2u: torch.Tensor,
        attr_u2u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Mensajes hacia los 6 nodos del UAV (pesos separados + suma, Apéndice C)
        msg_s2u = self.conv_s2u((x_scene, x_uav), edge_s2u, edge_attr=attr_s2u)
        msg_u2u = self.conv_u2u(x_uav, edge_u2u, edge_attr=attr_u2u)
        h_uav = self.norm_u1(x_uav + msg_s2u + msg_u2u)
        new_uav = self.norm_u2(h_uav + self.ffn_u(h_uav))

        # 2. Contextualización escena-escena (solo si alimenta una capa posterior)
        if self.update_scene:
            msg_s2s = self.conv_s2s(x_scene, edge_s2s, edge_attr=attr_s2s)
            h_scene = self.norm_s1(x_scene + msg_s2s)
            new_scene = self.norm_s2(h_scene + self.ffn_s(h_scene))
        else:
            new_scene = x_scene

        return new_scene, new_uav


class LocalStateEncoderSigma(nn.Module):
    r"""
    Codificador de Estado Local Heterogéneo \sigma (Instant Policy, §3.2 y Apéndice C).
    Fusiona los M tokens geométricos locales de \phi_e (congelado) con el estado
    propio del UAV (`vel_flu`, `flight_state`, `past_poses_flu`) sobre los 6 keypoints canónicos.

    Soporta tres modos de uso:
      1. `forward(...)`: sobre `(scene_centroids, scene_feats, vel_flu, flight_state)` -> `(B, 6, d_model)`.
      2. `encode_observation(...)` / `encode_demo_sequence(...)`: ejecuta \phi_e congelado
         bajo `torch.no_grad()` y aplica \sigma sobre observación viva o demos con máscara.
      3. `encode_imagined_actions(...)`: proyecta los centroides de escena al marco
         Horizontal FLU de cada pose futura candidata T_{EA}^{(t, k)} (Instant Policy Ec. 6
         y Apéndice E) para evaluar \sigma(\mathcal{G}_l^a) en Etapa 5.
    """

    NUM_KEYPOINTS: int = 6

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        k_scene_knn: int = 8,
        pos_scale: float = 0.1,
        num_freqs: int = 10,
        num_past_poses: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.k_scene_knn = int(k_scene_knn)
        self.pos_scale = float(pos_scale)
        self.num_freqs = int(num_freqs)
        self.num_past_poses = max(0, int(num_past_poses))
        self.past_dim = 4 * self.num_past_poses

        kp_xyz = get_uav_keypoints(dtype=torch.float32)  # (6, 3) en metros (s = 1.0)
        self.register_buffer("kp_xyz", kp_xyz, persistent=False)

        u2u_src, u2u_dst = [], []
        for i in range(self.NUM_KEYPOINTS):
            for j in range(self.NUM_KEYPOINTS):
                if i != j:
                    u2u_src.append(i)
                    u2u_dst.append(j)
        self.register_buffer(
            "u2u_src_base", torch.tensor(u2u_src, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "u2u_dst_base", torch.tensor(u2u_dst, dtype=torch.long), persistent=False
        )

        self.pos_emb = SinusoidalPosEmb3D(
            dim=None, scale=self.pos_scale, num_freqs=self.num_freqs
        )
        edge_dim = self.pos_emb.out_dim

        self.kp_id_emb = nn.Embedding(self.NUM_KEYPOINTS, self.d_model)
        self.kp_pos_proj = nn.Linear(edge_dim, self.d_model)
        self.state_mlp = nn.Sequential(
            nn.Linear(4 + self.past_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        self.scene_norm = nn.LayerNorm(self.d_model)
        self.kp_in_norm = nn.LayerNorm(self.d_model)

        self.layers = nn.ModuleList(
            [
                _HeteroSigmaLayer(
                    d_model=self.d_model,
                    edge_dim=edge_dim,
                    num_heads=self.num_heads,
                    update_scene=(layer_idx < self.num_layers - 1),
                )
                for layer_idx in range(self.num_layers)
            ]
        )

    def _build_scene_knn_edges(
        self,
        scene_centroids: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = scene_centroids.shape
        device = scene_centroids.device
        if M <= 1:
            idx = torch.arange(B * M, device=device)
            edge_index = torch.stack([idx, idx], dim=0)
            rel = torch.zeros((B * M, 3), device=device, dtype=scene_centroids.dtype)
            return edge_index, self.pos_emb(rel).to(dtype=dtype)

        k_eff = min(self.k_scene_knn, M - 1)
        dists = torch.cdist(scene_centroids, scene_centroids, p=2.0)
        diag_mask = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)
        dists = dists.masked_fill(diag_mask, float("inf"))
        _, nbr_idx = torch.topk(dists, k=k_eff, dim=-1, largest=False)

        nbr_xyz = gather_points(scene_centroids, nbr_idx)
        rel_s2s = scene_centroids.unsqueeze(2) - nbr_xyz
        attr_s2s = self.pos_emb(rel_s2s).to(dtype=dtype).reshape(B * M * k_eff, -1)

        b_off = (torch.arange(B, device=device) * M).view(B, 1, 1)
        src = (b_off + nbr_idx).reshape(-1)
        dst = (
            b_off + torch.arange(M, device=device).view(1, M, 1).expand(B, M, k_eff)
        ).reshape(-1)
        return torch.stack([src, dst], dim=0), attr_s2s

    @staticmethod
    def _build_bipartite_edge_index(
        batch_size: int,
        num_centroids: int,
        num_keypoints: int,
        device: torch.device,
    ) -> torch.Tensor:
        b_idx = torch.arange(batch_size, device=device).view(batch_size, 1, 1)
        m_idx = torch.arange(num_centroids, device=device).view(1, num_centroids, 1)
        k_idx = torch.arange(num_keypoints, device=device).view(1, 1, num_keypoints)
        src = (b_idx * num_centroids + m_idx).expand(
            batch_size, num_centroids, num_keypoints
        )
        dst = (b_idx * num_keypoints + k_idx).expand(
            batch_size, num_centroids, num_keypoints
        )
        return torch.stack([src.reshape(-1), dst.reshape(-1)], dim=0)

    def _build_u2u_edges(
        self,
        batch_size: int,
        kp_xyz: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = kp_xyz.device
        E_u = self.u2u_src_base.numel()
        b_off = (
            torch.arange(batch_size, device=device) * self.NUM_KEYPOINTS
        ).unsqueeze(1)
        src = (b_off + self.u2u_src_base.unsqueeze(0)).reshape(-1)
        dst = (b_off + self.u2u_dst_base.unsqueeze(0)).reshape(-1)

        rel_base = kp_xyz[self.u2u_dst_base] - kp_xyz[self.u2u_src_base]
        attr_base = self.pos_emb(rel_base).to(dtype=dtype)
        attr = (
            attr_base.unsqueeze(0)
            .expand(batch_size, E_u, -1)
            .reshape(batch_size * E_u, -1)
        )
        return torch.stack([src, dst], dim=0), attr

    def _normalize_past_poses(
        self,
        past_poses_flu: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.past_dim == 0:
            return torch.zeros((batch_size, 0), device=device, dtype=dtype)
        if past_poses_flu is None:
            return torch.zeros((batch_size, self.past_dim), device=device, dtype=dtype)
        p = past_poses_flu.reshape(batch_size, -1).to(device=device, dtype=dtype)
        if p.shape[1] != self.past_dim:
            raise ValueError(
                f"past_poses_flu esperado {(batch_size, self.past_dim)}, recibido: {past_poses_flu.shape}"
            )
        return p

    def forward(
        self,
        scene_centroids: torch.Tensor,
        scene_feats: torch.Tensor,
        vel_flu: torch.Tensor,
        flight_state: torch.Tensor,
        past_poses_flu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if scene_centroids.ndim != 3 or scene_centroids.shape[-1] != 3:
            raise ValueError(
                f"scene_centroids debe tener forma (B, M, 3), recibido: {scene_centroids.shape}"
            )
        B, M, _ = scene_centroids.shape
        K = self.NUM_KEYPOINTS
        device = scene_centroids.device
        dtype = scene_feats.dtype

        if scene_feats.shape != (B, M, self.d_model):
            raise ValueError(
                f"scene_feats esperado {(B, M, self.d_model)}, recibido: {scene_feats.shape}"
            )
        if vel_flu.shape != (B, 3):
            raise ValueError(f"vel_flu esperado {(B, 3)}, recibido: {vel_flu.shape}")
        if flight_state.ndim == 1:
            flight_state = flight_state.unsqueeze(-1)
        if flight_state.shape != (B, 1):
            raise ValueError(
                f"flight_state esperado {(B, 1)}, recibido: {flight_state.shape}"
            )

        kp_xyz = self.kp_xyz.to(device=device, dtype=scene_centroids.dtype)
        kp_ids = torch.arange(K, device=device)
        kp_pos_feat = self.kp_pos_proj(self.pos_emb(kp_xyz).to(dtype=dtype))
        kp_base = self.kp_id_emb(kp_ids) + kp_pos_feat

        past_feat = self._normalize_past_poses(past_poses_flu, B, device, dtype)
        proprio = torch.cat(
            [vel_flu.to(dtype=dtype), flight_state.to(dtype=dtype), past_feat], dim=-1
        )
        state_feat = self.state_mlp(proprio).unsqueeze(1)

        x_uav = self.kp_in_norm(kp_base.unsqueeze(0) + state_feat)
        x_scene = self.scene_norm(scene_feats)

        edge_s2s, attr_s2s = self._build_scene_knn_edges(scene_centroids, dtype=dtype)
        rel_s2u = kp_xyz.view(1, 1, K, 3) - scene_centroids.unsqueeze(2)
        attr_s2u = self.pos_emb(rel_s2u).to(dtype=dtype).reshape(B * M * K, -1)
        edge_s2u = self._build_bipartite_edge_index(B, M, K, device=device)
        edge_u2u, attr_u2u = self._build_u2u_edges(B, kp_xyz, dtype=dtype)

        x_scene_flat = x_scene.reshape(B * M, self.d_model)
        x_uav_flat = x_uav.reshape(B * K, self.d_model)

        for layer in self.layers:
            x_scene_flat, x_uav_flat = layer(
                x_scene_flat,
                x_uav_flat,
                edge_s2s,
                attr_s2s,
                edge_s2u,
                attr_s2u,
                edge_u2u,
                attr_u2u,
            )

        return x_uav_flat.reshape(B, K, self.d_model)

    def encode_observation(
        self,
        scene_encoder: SceneEncoderPhi,
        cloud: torch.Tensor,
        vel_flu: torch.Tensor,
        flight_state: torch.Tensor,
        past_poses_flu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Ejecuta \phi_e congelado bajo `torch.no_grad()` y aplica \sigma."""
        if scene_encoder.training:
            scene_encoder.eval()
        with torch.no_grad():
            centroids, feats = scene_encoder(cloud)
        c_det, f_det = centroids.detach(), feats.detach()
        kp_feats = self.forward(
            c_det, f_det, vel_flu, flight_state, past_poses_flu=past_poses_flu
        )
        return kp_feats, c_det, f_det

    def encode_imagined_actions(
        self,
        scene_centroids: torch.Tensor,
        scene_feats: torch.Tensor,
        action_cum_se3: torch.Tensor,
        action_vel_flu: torch.Tensor,
        action_flight_state: torch.Tensor,
        action_past_poses_flu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""Evalúa \sigma(\mathcal{G}_l^a) sobre T poses futuras candidatas `(B, T, 4, 4)`."""
        B, T, _, _ = action_cum_se3.shape
        M = scene_centroids.shape[1]

        T_inv = invert_se3(action_cum_se3)
        R_inv = T_inv[..., :3, :3]
        t_inv = T_inv[..., :3, 3]

        c_exp = scene_centroids.unsqueeze(1).expand(B, T, M, 3)
        c_in_k = torch.matmul(c_exp, R_inv.transpose(-1, -2)) + t_inv.unsqueeze(2)
        f_exp = scene_feats.unsqueeze(1).expand(B, T, M, self.d_model)
        past_flat = (
            action_past_poses_flu.reshape(B * T, self.past_dim)
            if (action_past_poses_flu is not None and self.past_dim > 0)
            else None
        )

        kp_feats = self.forward(
            c_in_k.reshape(B * T, M, 3),
            f_exp.reshape(B * T, M, self.d_model),
            action_vel_flu.reshape(B * T, 3),
            action_flight_state.reshape(B * T, 1),
            past_poses_flu=past_flat,
        )
        return kp_feats.reshape(B, T, self.NUM_KEYPOINTS, self.d_model)

    def encode_demo_sequence(
        self,
        scene_encoder: SceneEncoderPhi,
        demo_clouds: Optional[torch.Tensor],
        demo_vel_flu: torch.Tensor,
        demo_flight_state: torch.Tensor,
        demo_mask: Optional[torch.Tensor] = None,
        chunk_size: int = 64,
        demo_past_poses_flu: Optional[torch.Tensor] = None,
        demo_centroids: Optional[torch.Tensor] = None,
        demo_scene_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Codifica demos `(B, N_demos, L, ...)` -> `(B, N_demos, L, 6, d_model)`.
        Si se proveen `demo_centroids` y `demo_scene_feats` pre-cacheados, omite `scene_encoder`.
        """
        use_precomputed = (demo_centroids is not None) and (
            demo_scene_feats is not None
        )
        if not use_precomputed:
            if (
                demo_clouds is None
                or demo_clouds.ndim != 5
                or demo_clouds.shape[-1] != 3
            ):
                shape = None if demo_clouds is None else demo_clouds.shape
                raise ValueError(
                    f"demo_clouds esperado (B, N_demos, L, N_pts, 3) o tokens pre-cacheados, recibido: {shape}"
                )
            B, N_demos, L, N_pts, _ = demo_clouds.shape
        else:
            assert demo_centroids is not None and demo_scene_feats is not None
            B, N_demos, L, M, _ = demo_centroids.shape

        total_frames = B * N_demos * L
        device = demo_vel_flu.device
        dtype = demo_vel_flu.dtype

        vel_flat = demo_vel_flu.reshape(total_frames, 3)
        fs_flat = demo_flight_state.reshape(total_frames, 1)
        past_flat = (
            demo_past_poses_flu.reshape(total_frames, self.past_dim)
            if (demo_past_poses_flu is not None and self.past_dim > 0)
            else None
        )

        if demo_mask is not None:
            if demo_mask.shape != (B, N_demos, L):
                raise ValueError(
                    f"demo_mask esperado {(B, N_demos, L)}, recibido: {demo_mask.shape}"
                )
            valid_idx = demo_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        else:
            valid_idx = torch.arange(total_frames, device=device)

        out_flat = torch.zeros(
            (total_frames, self.NUM_KEYPOINTS, self.d_model),
            device=device,
            dtype=dtype,
        )
        if valid_idx.numel() == 0:
            return out_flat.reshape(B, N_demos, L, self.NUM_KEYPOINTS, self.d_model)

        if use_precomputed:
            assert demo_centroids is not None and demo_scene_feats is not None
            c_valid = demo_centroids.reshape(total_frames, M, 3)[valid_idx].detach()
            f_valid = demo_scene_feats.reshape(total_frames, M, self.d_model)[
                valid_idx
            ].detach()
        else:
            assert demo_clouds is not None
            if scene_encoder.training:
                scene_encoder.eval()
            v_clouds = demo_clouds.reshape(total_frames, N_pts, 3)[valid_idx]
            centroids_list, feats_list = [], []
            with torch.no_grad():
                for start in range(0, v_clouds.shape[0], chunk_size):
                    end = min(start + chunk_size, v_clouds.shape[0])
                    c_chunk, f_chunk = scene_encoder(v_clouds[start:end])
                    centroids_list.append(c_chunk.detach())
                    feats_list.append(f_chunk.detach())
            c_valid = torch.cat(centroids_list, dim=0)
            f_valid = torch.cat(feats_list, dim=0)

        v_out = self.forward(
            c_valid,
            f_valid,
            vel_flat[valid_idx],
            fs_flat[valid_idx],
            past_poses_flu=(past_flat[valid_idx] if past_flat is not None else None),
        )
        out_flat[valid_idx] = v_out.to(dtype=dtype)
        return out_flat.reshape(B, N_demos, L, self.NUM_KEYPOINTS, self.d_model)
