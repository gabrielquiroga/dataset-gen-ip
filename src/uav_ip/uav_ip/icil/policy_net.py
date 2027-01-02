# src/uav_ip/uav_ip/icil/policy_net.py
r"""
policy_net.py — Etapa 5 (+ ajustes quirúrgicos SE(3) post-Corrida #1):
  - Subetapa 5A: Grafo de Contexto Heterogéneo (\varphi) y Grafo de Denoising de Acciones (\psi).
  - Subetapa 5B: Envoltura DDPM/DDIM + SVD 4-DoF (`InstantPolicyNet`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

from uav_ip.icil.geometry import (
    DEFAULT_ARM_LENGTH_M,
    DEFAULT_SCALE_FACTOR,
    DEFAULT_Z_HEIGHT_M,
    align_keypoints_svd_4dof,
    compute_keypoint_flow,
    get_uav_keypoints,
    incremental_to_cumulative,
    invert_se3,
    se3_to_vec4,
    transform_keypoints,
    vec4_to_se3,
)
from uav_ip.icil.scene_encoder import (
    LocalStateEncoderSigma,
    SceneEncoderPhi,
    SinusoidalPosEmb3D,
)


# ============================================================================
# 1. Bloques Base Reutilizables (Embeddings temporales y bloques Transformer)
# ============================================================================


class SinusoidalTimeEmb(nn.Module):
    r"""Codificación sinusoidal 1D para escalares temporales (k_diff, paso de horizonte o progreso \tau)."""

    def __init__(
        self, dim: int, scale: float = 1.0, max_period: float = 10000.0
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.scale = float(scale)

        half = self.dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(half, dtype=torch.float32)
            / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = (t.to(torch.float32) * self.scale).unsqueeze(-1) * self.freqs.to(
            device=t.device
        )
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(dtype=t.dtype) if t.is_floating_point() else emb


def _make_edge_conv(
    d_model: int,
    num_heads: int,
    edge_dim: int,
    bipartite: bool = False,
) -> TransformerConv:
    """Crea una capa TransformerConv heterogénea con pesos propios para un tipo de arista."""
    if d_model % num_heads != 0:
        raise ValueError(
            f"d_model ({d_model}) debe ser divisible por num_heads ({num_heads})"
        )
    in_ch = (d_model, d_model) if bipartite else d_model
    return TransformerConv(
        in_channels=in_ch,
        out_channels=d_model // num_heads,
        heads=num_heads,
        concat=True,
        beta=True,
        edge_dim=edge_dim,
    )


class _ResidualFFN(nn.Module):
    """Actualización Transformer estándar: Residual + LayerNorm -> FFN (GELU) + LayerNorm."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x + msg)
        return self.norm2(h + self.ffn(h))


# ============================================================================
# 2. Constructores Geométricos de Aristas entre Cuerpos UAV (6 Keypoints)
# ============================================================================

_INTRA_SRC = [i for i in range(6) for j in range(6) if i != j]
_INTRA_DST = [j for i in range(6) for j in range(6) if i != j]
_PAIR_SRC = [i for i in range(6) for j in range(6)]
_PAIR_DST = [j for i in range(6) for j in range(6)]


def build_intra_body_edges(
    positions: torch.Tensor,
    pos_emb: SinusoidalPosEmb3D,
    dtype: torch.dtype,
    valid_frame_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Conecta los 6 keypoints dentro de cada cuerpo UAV válido (30 aristas por frame)."""
    device = positions.device
    frame_idx = (
        torch.arange(positions.shape[0], device=device)
        if valid_frame_mask is None
        else valid_frame_mask.nonzero(as_tuple=False).squeeze(-1)
    )
    if frame_idx.numel() == 0:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, pos_emb.out_dim), dtype=dtype, device=device),
        )

    intra_src = torch.tensor(_INTRA_SRC, dtype=torch.long, device=device)
    intra_dst = torch.tensor(_INTRA_DST, dtype=torch.long, device=device)

    frame_offset = (frame_idx * 6).unsqueeze(1)
    src = (frame_offset + intra_src.unsqueeze(0)).reshape(-1)
    dst = (frame_offset + intra_dst.unsqueeze(0)).reshape(-1)

    pos_valid = positions[frame_idx]
    rel_xyz = pos_valid[:, intra_dst, :] - pos_valid[:, intra_src, :]
    edge_attr = pos_emb(rel_xyz).to(dtype=dtype).reshape(-1, pos_emb.out_dim)
    return torch.stack([src, dst], dim=0), edge_attr


def build_body_pair_edges(
    src_frames: torch.Tensor,
    dst_frames: torch.Tensor,
    p_src: torch.Tensor,
    p_dst: torch.Tensor,
    pos_emb: SinusoidalPosEmb3D,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Conecta los 6 keypoints de cada frame `src_frames[p]` hacia `dst_frames[p]` (36 aristas)."""
    device = src_frames.device
    if src_frames.numel() == 0:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, pos_emb.out_dim), dtype=dtype, device=device),
        )

    pair_src = torch.tensor(_PAIR_SRC, dtype=torch.long, device=device)
    pair_dst = torch.tensor(_PAIR_DST, dtype=torch.long, device=device)

    src = (src_frames.unsqueeze(1) * 6 + pair_src.unsqueeze(0)).reshape(-1)
    dst = (dst_frames.unsqueeze(1) * 6 + pair_dst.unsqueeze(0)).reshape(-1)

    rel_xyz = p_dst[:, pair_dst, :] - p_src[:, pair_src, :]
    edge_attr = pos_emb(rel_xyz).to(dtype=dtype).reshape(-1, pos_emb.out_dim)
    return torch.stack([src, dst], dim=0), edge_attr


# ============================================================================
# 3. Grafo de Contexto Heterogéneo \varphi (ContextGraphPhi)
# ============================================================================


class _IntraDemoLayer(nn.Module):
    """Paso de mensajes dentro de cada demostración (espacial 6<->6 + temporal l<->l+1)."""

    def __init__(self, d_model: int, num_heads: int, edge_dim: int) -> None:
        super().__init__()
        self.conv_intra = _make_edge_conv(d_model, num_heads, edge_dim, bipartite=False)
        self.conv_temporal = _make_edge_conv(
            d_model, num_heads, edge_dim, bipartite=False
        )
        self.ffn = _ResidualFFN(d_model)

    def forward(
        self,
        x: torch.Tensor,
        edge_intra: torch.Tensor,
        attr_intra: torch.Tensor,
        edge_temp: torch.Tensor,
        attr_temp: torch.Tensor,
        valid_node_mask: torch.Tensor,
    ) -> torch.Tensor:
        msg_intra = (
            self.conv_intra(x, edge_intra, edge_attr=attr_intra)
            if edge_intra.shape[1] > 0
            else 0.0
        )
        msg_temp = (
            self.conv_temporal(x, edge_temp, edge_attr=attr_temp)
            if edge_temp.shape[1] > 0
            else 0.0
        )
        return self.ffn(x, msg_intra + msg_temp) * valid_node_mask


class _DemoToLiveLayer(nn.Module):
    """Paso de mensajes desde las demostraciones hacia los 6 keypoints actuales (`live`)."""

    def __init__(
        self, d_model: int, num_heads: int, intra_edge_dim: int, d2l_edge_dim: int
    ) -> None:
        super().__init__()
        self.conv_demo_to_live = _make_edge_conv(
            d_model, num_heads, d2l_edge_dim, bipartite=True
        )
        self.conv_live_intra = _make_edge_conv(
            d_model, num_heads, intra_edge_dim, bipartite=False
        )
        self.ffn = _ResidualFFN(d_model)

    def forward(
        self,
        x_demo: torch.Tensor,
        x_live: torch.Tensor,
        edge_d2l: torch.Tensor,
        attr_d2l: torch.Tensor,
        edge_live: torch.Tensor,
        attr_live: torch.Tensor,
    ) -> torch.Tensor:
        msg_d2l = (
            self.conv_demo_to_live((x_demo, x_live), edge_d2l, edge_attr=attr_d2l)
            if edge_d2l.shape[1] > 0
            else 0.0
        )
        msg_live = self.conv_live_intra(x_live, edge_live, edge_attr=attr_live)
        return self.ffn(x_live, msg_d2l + msg_live)


class ContextGraphPhi(nn.Module):
    r"""
    Grafo de Contexto Heterogéneo \varphi (Instant Policy, §3.2 y Apéndices C/H):
      - `encode_context`: propaga geometría relativa T_{dst}^{-1} T_{src} + acción futura experta
        y progreso de arco normalizado en cada keyframe (invariante SE(3) y cacheable).
      - `attend_to_live`: condiciona `live` codificando `(tau_demo, tau_demo - tau_live)`.
    """

    PROG_DIM: int = 32

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        horizon: int = 8,
        action_scale: Sequence[float] = (0.60, 0.60, 0.40, 0.50),
        pos_scale: float = 0.1,
        num_freqs: int = 10,
        arm_length: float = DEFAULT_ARM_LENGTH_M,
        z_height: float = DEFAULT_Z_HEIGHT_M,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.horizon = int(horizon)
        self.demo_action_dim = self.horizon * 5

        kp_xyz = get_uav_keypoints(
            DEFAULT_SCALE_FACTOR, arm_length, z_height, dtype=torch.float32
        )
        self.register_buffer("kp_xyz", kp_xyz, persistent=False)
        self.register_buffer(
            "action_scale",
            torch.tensor([float(v) for v in action_scale], dtype=torch.float32),
        )

        self.pos_emb = SinusoidalPosEmb3D(
            dim=None, scale=pos_scale, num_freqs=num_freqs
        )
        self.edge_dim = self.pos_emb.out_dim
        self.prog_emb = SinusoidalTimeEmb(dim=self.PROG_DIM, scale=100.0)
        self.d2l_edge_dim = 2 * self.PROG_DIM

        self.demo_cond_proj = nn.Sequential(
            nn.Linear(self.PROG_DIM + self.demo_action_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.demo_in_norm = nn.LayerNorm(self.d_model)
        self.live_in_norm = nn.LayerNorm(self.d_model)

        self.intra_layers = nn.ModuleList(
            [
                _IntraDemoLayer(self.d_model, self.num_heads, self.edge_dim)
                for _ in range(self.num_layers)
            ]
        )
        self.live_layers = nn.ModuleList(
            [
                _DemoToLiveLayer(
                    self.d_model, self.num_heads, self.edge_dim, self.d2l_edge_dim
                )
                for _ in range(self.num_layers)
            ]
        )

    @staticmethod
    def _compute_demo_progress(
        mask_bool: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Progreso normalizado tau in [0, 1] por rango cuando no se entrega `demo_arc_progress`."""
        valid_counts = mask_bool.sum(dim=-1, keepdim=True)
        ranks = (mask_bool.to(torch.long).cumsum(dim=-1) - 1).clamp(min=0)
        denom = (valid_counts - 1).clamp(min=1).to(dtype=dtype)
        return (ranks.to(dtype=dtype) / denom) * mask_bool.to(dtype=dtype)

    def encode_context(
        self,
        demo_kp_feats: torch.Tensor,
        demo_poses_se3: torch.Tensor,
        demo_mask: Optional[torch.Tensor] = None,
        demo_actions: Optional[torch.Tensor] = None,
        demo_arc_progress: Optional[torch.Tensor] = None,
        demo_total_arc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Codifica las demostraciones `(B, N_demos, L, 6, d_model)` en un diccionario cacheable."""
        B, N_demos, L, K, _ = demo_kp_feats.shape
        BN = B * N_demos
        device = demo_kp_feats.device
        dtype = demo_kp_feats.dtype

        mask_bool = (
            torch.ones((B, N_demos, L), dtype=torch.bool, device=device)
            if demo_mask is None
            else demo_mask.to(dtype=torch.bool)
        )
        if demo_arc_progress is not None:
            demo_progress = demo_arc_progress.to(device=device, dtype=dtype).clamp(
                0.0, 1.0
            ) * mask_bool.to(dtype)
        else:
            demo_progress = self._compute_demo_progress(mask_bool, dtype=dtype)

        if demo_actions is not None:
            scale5 = torch.cat(
                [
                    self.action_scale.to(device=device, dtype=dtype),
                    torch.ones(1, device=device, dtype=dtype),
                ],
                dim=0,
            )
            act_norm = (demo_actions.to(device=device, dtype=dtype) / scale5).clamp(
                -2.0, 2.0
            )
            act_flat = act_norm.reshape(B, N_demos, L, self.demo_action_dim)
            act_flat = torch.where(
                mask_bool.unsqueeze(-1), act_flat, torch.zeros_like(act_flat)
            )
        else:
            act_flat = torch.zeros(
                (B, N_demos, L, self.demo_action_dim), device=device, dtype=dtype
            )

        prog_tok = self.prog_emb(demo_progress).to(dtype=dtype)
        cond_feat = self.demo_cond_proj(
            torch.cat([prog_tok, act_flat], dim=-1)
        ).unsqueeze(-2)

        valid_node_mask = (
            mask_bool.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(B, N_demos, L, K, 1)
            .reshape(BN * L * K, 1)
            .to(dtype)
        )
        x_clean = torch.where(
            mask_bool[..., None, None],
            demo_kp_feats + cond_feat,
            torch.zeros_like(demo_kp_feats),
        )
        x_flat = (
            self.demo_in_norm(x_clean).reshape(BN * L * K, self.d_model)
            * valid_node_mask
        )

        kp_xyz = self.kp_xyz.to(device=device, dtype=demo_poses_se3.dtype)
        mask_bn = mask_bool.reshape(BN, L)
        poses_bn = demo_poses_se3.reshape(BN, L, 4, 4)

        edge_intra, attr_intra = build_intra_body_edges(
            positions=kp_xyz.unsqueeze(0).expand(BN * L, K, 3),
            pos_emb=self.pos_emb,
            dtype=dtype,
            valid_frame_mask=mask_bn.reshape(-1),
        )

        src_frames_list: List[torch.Tensor] = []
        dst_frames_list: List[torch.Tensor] = []
        p_src_list: List[torch.Tensor] = []
        for dn in range(BN):
            valid_l = mask_bn[dn].nonzero(as_tuple=False).squeeze(-1)
            if valid_l.numel() < 2:
                continue
            l_prev, l_next = valid_l[:-1], valid_l[1:]
            f_prev = dn * L + l_prev
            f_next = dn * L + l_next

            T_next_from_prev = torch.matmul(
                invert_se3(poses_bn[dn, l_next]), poses_bn[dn, l_prev]
            )
            p_prev_in_next = transform_keypoints(T_next_from_prev, kp_xyz)
            p_next_in_prev = transform_keypoints(invert_se3(T_next_from_prev), kp_xyz)

            src_frames_list.extend([f_prev, f_next])
            dst_frames_list.extend([f_next, f_prev])
            p_src_list.extend([p_prev_in_next, p_next_in_prev])

        if src_frames_list:
            src_frames = torch.cat(src_frames_list, dim=0)
            dst_frames = torch.cat(dst_frames_list, dim=0)
            p_src = torch.cat(p_src_list, dim=0)
            p_dst = kp_xyz.unsqueeze(0).expand(src_frames.numel(), K, 3)
            edge_temp, attr_temp = build_body_pair_edges(
                src_frames, dst_frames, p_src, p_dst, self.pos_emb, dtype
            )
        else:
            edge_temp = torch.empty((2, 0), dtype=torch.long, device=device)
            attr_temp = torch.empty((0, self.edge_dim), dtype=dtype, device=device)

        for layer in self.intra_layers:
            x_flat = layer(
                x_flat, edge_intra, attr_intra, edge_temp, attr_temp, valid_node_mask
            )

        if demo_total_arc is not None:
            valid_d = mask_bool.any(dim=-1).to(dtype=dtype)
            arcs = demo_total_arc.to(device=device, dtype=dtype).clamp(min=1.0)
            mean_demo_arc_m = (arcs * valid_d).sum(dim=-1) / valid_d.sum(dim=-1).clamp(
                min=1.0
            )
        else:
            mean_demo_arc_m = torch.ones((B,), device=device, dtype=dtype)

        return {
            "demo_nodes": x_flat.reshape(B, N_demos, L, K, self.d_model),
            "demo_mask": mask_bool,
            "demo_progress": demo_progress,
            "mean_demo_arc_m": mean_demo_arc_m,
        }

    def attend_to_live(
        self,
        live_kp_feats: torch.Tensor,
        ctx_cache: Dict[str, torch.Tensor],
        active_demo_mask: Optional[torch.Tensor] = None,
        live_progress: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Agrega `ctx_cache` hacia los 6 keypoints actuales produciendo `z_live` (B, 6, d_model)."""
        B, K, _ = live_kp_feats.shape
        device = live_kp_feats.device
        dtype = live_kp_feats.dtype

        demo_nodes = ctx_cache["demo_nodes"]
        demo_mask = ctx_cache["demo_mask"]
        demo_progress = ctx_cache["demo_progress"]
        _, N_demos, L, _, _ = demo_nodes.shape

        eff_mask = demo_mask.to(dtype=torch.bool)
        if active_demo_mask is not None:
            eff_mask = eff_mask & active_demo_mask.to(dtype=torch.bool).unsqueeze(-1)

        if live_progress is None:
            tau_live = torch.zeros((B,), device=device, dtype=dtype)
        else:
            tau_live = (
                live_progress.reshape(B).to(device=device, dtype=dtype).clamp(0.0, 1.5)
            )

        kp_xyz = self.kp_xyz.to(device=device, dtype=torch.float32)

        b_idx, n_idx, l_idx = eff_mask.nonzero(as_tuple=True)
        demo_frames = (b_idx * N_demos + n_idx) * L + l_idx
        V = demo_frames.numel()

        if V > 0:
            k_idx = torch.arange(K, device=device).unsqueeze(0)
            src_d2l = (demo_frames.unsqueeze(1) * K + k_idx).reshape(-1)
            dst_d2l = (b_idx.unsqueeze(1) * K + k_idx).reshape(-1)
            edge_d2l = torch.stack([src_d2l, dst_d2l], dim=0)

            tau_demo = demo_progress[b_idx, n_idx, l_idx].to(dtype=dtype)
            tau_diff = tau_demo - tau_live[b_idx]
            pair_emb = torch.cat(
                [self.prog_emb(tau_demo), self.prog_emb(tau_diff)], dim=-1
            ).to(dtype=dtype)
            attr_d2l = (
                pair_emb.unsqueeze(1)
                .expand(V, K, self.d2l_edge_dim)
                .reshape(V * K, self.d2l_edge_dim)
            )
        else:
            edge_d2l = torch.empty((2, 0), dtype=torch.long, device=device)
            attr_d2l = torch.empty((0, self.d2l_edge_dim), dtype=dtype, device=device)

        edge_live, attr_live = build_intra_body_edges(
            positions=kp_xyz.unsqueeze(0).expand(B, K, 3),
            pos_emb=self.pos_emb,
            dtype=dtype,
        )

        x_demo_flat = demo_nodes.reshape(B * N_demos * L * K, self.d_model).to(
            dtype=dtype
        )
        x_live_flat = self.live_in_norm(live_kp_feats).reshape(B * K, self.d_model)

        for layer in self.live_layers:
            x_live_flat = layer(
                x_demo_flat, x_live_flat, edge_d2l, attr_d2l, edge_live, attr_live
            )

        return x_live_flat.reshape(B, K, self.d_model)

    def forward(
        self,
        live_kp_feats: torch.Tensor,
        demo_kp_feats: torch.Tensor,
        demo_poses_se3: torch.Tensor,
        demo_mask: Optional[torch.Tensor] = None,
        active_demo_mask: Optional[torch.Tensor] = None,
        demo_actions: Optional[torch.Tensor] = None,
        demo_arc_progress: Optional[torch.Tensor] = None,
        demo_total_arc: Optional[torch.Tensor] = None,
        live_progress: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx_cache = self.encode_context(
            demo_kp_feats,
            demo_poses_se3,
            demo_mask=demo_mask,
            demo_actions=demo_actions,
            demo_arc_progress=demo_arc_progress,
            demo_total_arc=demo_total_arc,
        )
        return self.attend_to_live(
            live_kp_feats,
            ctx_cache,
            active_demo_mask=active_demo_mask,
            live_progress=live_progress,
        )


# ============================================================================
# 4. Grafo de Denoising de Acciones \psi (ActionDenoisingGraphPsi)
# ============================================================================


class _PsiLayer(nn.Module):
    """Capa heterogénea sobre los nodos de acción futura (live->act + act_intra + act_temporal)."""

    def __init__(self, d_model: int, num_heads: int, edge_dim: int) -> None:
        super().__init__()
        self.conv_live_to_act = _make_edge_conv(
            d_model, num_heads, edge_dim, bipartite=True
        )
        self.conv_act_intra = _make_edge_conv(
            d_model, num_heads, edge_dim, bipartite=False
        )
        self.conv_act_temporal = _make_edge_conv(
            d_model, num_heads, edge_dim, bipartite=False
        )
        self.ffn = _ResidualFFN(d_model)

    def forward(
        self,
        x_live: torch.Tensor,
        x_act: torch.Tensor,
        edge_l2a: torch.Tensor,
        attr_l2a: torch.Tensor,
        edge_intra: torch.Tensor,
        attr_intra: torch.Tensor,
        edge_temp: torch.Tensor,
        attr_temp: torch.Tensor,
    ) -> torch.Tensor:
        msg_l2a = self.conv_live_to_act((x_live, x_act), edge_l2a, edge_attr=attr_l2a)
        msg_intra = self.conv_act_intra(x_act, edge_intra, edge_attr=attr_intra)
        msg_temp = (
            self.conv_act_temporal(x_act, edge_temp, edge_attr=attr_temp)
            if edge_temp.shape[1] > 0
            else 0.0
        )
        return self.ffn(x_act, msg_l2a + msg_intra + msg_temp)


class ActionDenoisingGraphPsi(nn.Module):
    r"""Grafo de Denoising de Acciones \psi (Instant Policy, §3.3, Ec. 6 y Apéndices C/E)."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        action_stride: int = 1,
        dt: float = 0.1,
        num_past_poses: int = 8,
        past_stride: int = 3,
        pos_scale: float = 0.1,
        num_freqs: int = 10,
        arm_length: float = DEFAULT_ARM_LENGTH_M,
        z_height: float = DEFAULT_Z_HEIGHT_M,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.action_stride = max(1, int(action_stride))
        self.dt = float(dt)
        self.num_past_poses = max(0, int(num_past_poses))
        self.past_stride = max(1, int(past_stride))
        self.arm_length = float(arm_length)

        kp_xyz = get_uav_keypoints(
            DEFAULT_SCALE_FACTOR, arm_length, z_height, dtype=torch.float32
        )
        self.register_buffer("kp_xyz", kp_xyz, persistent=False)

        self.pos_emb = SinusoidalPosEmb3D(
            dim=None, scale=pos_scale, num_freqs=num_freqs
        )
        self.edge_dim = self.pos_emb.out_dim

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(self.d_model, scale=1.0),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.horizon_mlp = nn.Sequential(
            SinusoidalTimeEmb(self.d_model, scale=10.0),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.fs_mlp = nn.Sequential(
            nn.Linear(1, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.delta_mlp = nn.Sequential(
            nn.Linear(6, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        self.live_in_norm = nn.LayerNorm(self.d_model)
        self.act_in_norm = nn.LayerNorm(self.d_model)

        self.layers = nn.ModuleList(
            [
                _PsiLayer(self.d_model, self.num_heads, self.edge_dim)
                for _ in range(self.num_layers)
            ]
        )

        body_in_dim = 6 * self.d_model + 3 + 18
        self.flow_head = nn.Sequential(
            nn.Linear(body_in_dim, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, 3 + 18),
        )
        self.fs_head = nn.Sequential(
            nn.Linear(self.d_model, max(self.d_model // 2, 16)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 16), 1),
        )

    def _build_imagined_past_poses_flu(
        self,
        live_past_poses_flu: Optional[torch.Tensor],
        noisy_cum_se3: torch.Tensor,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Proyecta el historial relativo al marco candidato futuro `s` (vectorizado, SE(3)-invariante)."""
        if self.num_past_poses == 0:
            return None
        B, T, _, _ = noisy_cum_se3.shape
        device = noisy_cum_se3.device
        h_p = self.num_past_poses
        ps = self.past_stride

        if live_past_poses_flu is None:
            past_se3 = (
                torch.eye(4, device=device, dtype=noisy_cum_se3.dtype)
                .view(1, 1, 4, 4)
                .expand(B, h_p, 4, 4)
            )
        else:
            past_se3 = vec4_to_se3(
                live_past_poses_flu.reshape(B, h_p, 4).to(
                    device=device, dtype=noisy_cum_se3.dtype
                )
            )

        eye = (
            torch.eye(4, device=device, dtype=noisy_cum_se3.dtype)
            .view(1, 1, 4, 4)
            .expand(B, 1, 4, 4)
        )
        # Línea de tiempo en marco `live`: [-H_p*ps, ..., -ps, 0, +stride, ..., +T*stride]
        all_se3 = torch.cat(
            [past_se3.flip(dims=[1]), eye, noisy_cum_se3], dim=1
        )  # (B, H_p + 1 + T, 4, 4)
        t_past = -torch.arange(h_p, 0, -1, device=device, dtype=torch.float32) * float(
            ps
        )
        t_curr = torch.zeros((1,), device=device, dtype=torch.float32)
        t_fut = torch.arange(1, T + 1, device=device, dtype=torch.float32) * float(
            self.action_stride
        )
        all_t = torch.cat([t_past, t_curr, t_fut], dim=0)

        target_t = t_fut.unsqueeze(1) - torch.arange(
            1, h_p + 1, device=device, dtype=torch.float32
        ).unsqueeze(0) * float(ps)
        nearest_idx = torch.argmin(
            torch.abs(target_t.unsqueeze(-1) - all_t.view(1, 1, -1)), dim=-1
        )  # (T, H_p)

        ref_se3 = all_se3[:, nearest_idx]  # (B, T, H_p, 4, 4)
        cand_inv = invert_se3(noisy_cum_se3).unsqueeze(2)  # (B, T, 1, 4, 4)
        T_rel = torch.matmul(cand_inv, ref_se3)
        return se3_to_vec4(T_rel).reshape(B, T, h_p * 4).to(dtype=dtype)

    def forward(
        self,
        z_live: torch.Tensor,
        live_centroids: torch.Tensor,
        live_scene_feats: torch.Tensor,
        sigma: LocalStateEncoderSigma,
        noisy_delta_se3: torch.Tensor,
        noisy_fs_norm: torch.Tensor,
        timesteps: torch.Tensor,
        live_past_poses_flu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _, _ = noisy_delta_se3.shape
        K = 6
        device = z_live.device
        dtype = z_live.dtype

        if noisy_fs_norm.ndim == 2:
            noisy_fs_norm = noisy_fs_norm.unsqueeze(-1)

        noisy_cum_se3 = incremental_to_cumulative(noisy_delta_se3)

        dt_step = self.dt * self.action_stride
        dpos = noisy_delta_se3[..., :3, 3]
        R_delta = noisy_delta_se3[..., :3, :3]
        vel_flu = (
            torch.matmul(R_delta.transpose(-1, -2), dpos.unsqueeze(-1)).squeeze(-1)
            / dt_step
        )
        imagined_vel_flu = torch.clamp(vel_flu, -10.0, 10.0).to(dtype=dtype)
        imagined_fs_01 = torch.clamp(0.5 * (noisy_fs_norm + 1.0), 0.0, 1.0).to(
            dtype=dtype
        )
        imagined_past = self._build_imagined_past_poses_flu(
            live_past_poses_flu, noisy_cum_se3, dtype=dtype
        )

        x_act_sigma = sigma.encode_imagined_actions(
            scene_centroids=live_centroids,
            scene_feats=live_scene_feats,
            action_cum_se3=noisy_cum_se3,
            action_vel_flu=imagined_vel_flu,
            action_flight_state=imagined_fs_01,
            action_past_poses_flu=imagined_past,
        )

        kp_xyz = self.kp_xyz.to(device=device, dtype=noisy_delta_se3.dtype)
        p_delta = transform_keypoints(noisy_delta_se3, kp_xyz)
        dp_t_in = dpos.unsqueeze(-2).expand(B, T, K, 3)
        dp_r_in = (p_delta - kp_xyz - dp_t_in) / self.arm_length
        delta_raw = torch.cat([dp_t_in, dp_r_in], dim=-1).to(dtype=dtype)

        t_emb = self.time_mlp(timesteps.to(dtype=dtype))
        h_emb = self.horizon_mlp(torch.arange(T, device=device, dtype=dtype))
        fs_emb = self.fs_mlp(noisy_fs_norm.to(dtype=dtype))
        delta_emb = self.delta_mlp(delta_raw)

        x_live_flat = self.live_in_norm(z_live + t_emb.unsqueeze(1)).reshape(
            B * K, self.d_model
        )
        x_act = self.act_in_norm(
            x_act_sigma
            + z_live.unsqueeze(1)
            + delta_emb
            + t_emb.view(B, 1, 1, self.d_model)
            + h_emb.view(1, T, 1, self.d_model)
            + fs_emb.view(B, T, 1, self.d_model)
        )
        x_act_flat = x_act.reshape(B * T * K, self.d_model)

        kp_act_local = kp_xyz.unsqueeze(0).expand(B * T, K, 3)
        b_for_act = torch.arange(B, device=device).unsqueeze(1).expand(B, T).reshape(-1)
        act_frames = torch.arange(B * T, device=device)
        p_live_in_act = transform_keypoints(invert_se3(noisy_cum_se3), kp_xyz).reshape(
            B * T, K, 3
        )
        edge_l2a, attr_l2a = build_body_pair_edges(
            src_frames=b_for_act,
            dst_frames=act_frames,
            p_src=p_live_in_act,
            p_dst=kp_act_local,
            pos_emb=self.pos_emb,
            dtype=dtype,
        )

        edge_intra, attr_intra = build_intra_body_edges(
            positions=kp_act_local,
            pos_emb=self.pos_emb,
            dtype=dtype,
        )

        if T > 1:
            b_t = torch.arange(B, device=device).unsqueeze(1).expand(B, T - 1)
            s_t = torch.arange(T - 1, device=device).unsqueeze(0).expand(B, T - 1)
            f_prev = (b_t * T + s_t).reshape(-1)
            f_next = (b_t * T + s_t + 1).reshape(-1)

            T_step = noisy_delta_se3[:, 1:].reshape(-1, 4, 4)
            p_prev_in_next = transform_keypoints(invert_se3(T_step), kp_xyz)
            p_next_in_prev = transform_keypoints(T_step, kp_xyz)

            src_temp = torch.cat([f_prev, f_next], dim=0)
            dst_temp = torch.cat([f_next, f_prev], dim=0)
            p_src_temp = torch.cat([p_prev_in_next, p_next_in_prev], dim=0)
            p_dst_temp = kp_xyz.unsqueeze(0).expand(src_temp.numel(), K, 3)
            edge_temp, attr_temp = build_body_pair_edges(
                src_temp, dst_temp, p_src_temp, p_dst_temp, self.pos_emb, dtype
            )
        else:
            edge_temp = torch.empty((2, 0), dtype=torch.long, device=device)
            attr_temp = torch.empty((0, self.edge_dim), dtype=dtype, device=device)

        for layer in self.layers:
            x_act_flat = layer(
                x_live_flat,
                x_act_flat,
                edge_l2a,
                attr_l2a,
                edge_intra,
                attr_intra,
                edge_temp,
                attr_temp,
            )

        x_act_out = x_act_flat.reshape(B, T, K, self.d_model)
        body_in = torch.cat(
            [
                x_act_out.reshape(B, T, K * self.d_model),
                dpos.to(dtype=dtype),
                dp_r_in.reshape(B, T, K * 3).to(dtype=dtype),
            ],
            dim=-1,
        )
        flow_vec = self.flow_head(body_in)
        pred_dp_t_norm = flow_vec[..., :3].unsqueeze(2).expand(B, T, K, 3)
        pred_dp_r_norm = flow_vec[..., 3:].reshape(B, T, K, 3)
        pred_fs_logits = self.fs_head(x_act_out.mean(dim=2))
        return pred_dp_t_norm, pred_dp_r_norm, pred_fs_logits


# ============================================================================
# 5. Subetapa 5B: Política Completa DDPM / DDIM + SVD 4-DoF (InstantPolicyNet)
# ============================================================================


def _cosine_alphas_cumprod(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Calendario coseno estándar de DDPM (Nichol & Dhariwal, 2021): retorna alpha_bar_t."""
    steps = torch.linspace(0, num_timesteps, num_timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / num_timesteps) + s) / (1.0 + s) * (math.pi * 0.5)) ** 2
    alphas_cumprod = f[1:] / f[0]
    return torch.clamp(alphas_cumprod, min=1e-4, max=0.9999).to(dtype=torch.float32)


class InstantPolicyNet(nn.Module):
    r"""Política completa In-Context Graph Diffusion: \phi_e -> \sigma -> \varphi -> \psi + DDPM/DDIM."""

    def __init__(
        self,
        scene_encoder: Optional[SceneEncoderPhi] = None,
        num_centroids: int = 32,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        horizon: int = 8,
        action_stride: int = 1,
        dt: float = 0.1,
        num_past_poses: int = 8,
        past_stride: int = 3,
        num_train_timesteps: int = 100,
        action_scale: Sequence[float] = (0.60, 0.60, 0.40, 0.50),
        demo_dropout_prob: float = 0.0,
        pos_scale: float = 0.1,
        num_freqs: int = 10,
    ) -> None:
        super().__init__()
        if scene_encoder is None:
            scene_encoder = SceneEncoderPhi(
                num_centroids=num_centroids,
                d_model=d_model,
                pos_scale=pos_scale,
                num_freqs=num_freqs,
            )
        else:
            num_centroids = scene_encoder.num_centroids
            d_model = scene_encoder.d_model
            pos_scale = scene_encoder.pos_scale
            num_freqs = scene_encoder.num_freqs

        self.scene_encoder = scene_encoder
        self.scene_encoder.eval()
        for param in self.scene_encoder.parameters():
            param.requires_grad = False

        self.num_centroids = int(num_centroids)
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.action_stride = max(1, int(action_stride))
        self.dt = float(dt)
        self.num_past_poses = max(0, int(num_past_poses))
        self.past_stride = max(1, int(past_stride))
        self.num_train_timesteps = int(num_train_timesteps)
        self.demo_dropout_prob = float(demo_dropout_prob)

        self.sigma = LocalStateEncoderSigma(
            d_model=self.d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            pos_scale=pos_scale,
            num_freqs=num_freqs,
            num_past_poses=self.num_past_poses,
        )
        self.phi = ContextGraphPhi(
            d_model=self.d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            horizon=self.horizon,
            action_scale=action_scale,
            pos_scale=pos_scale,
            num_freqs=num_freqs,
        )
        self.psi = ActionDenoisingGraphPsi(
            d_model=self.d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            action_stride=self.action_stride,
            dt=self.dt,
            num_past_poses=self.num_past_poses,
            past_stride=self.past_stride,
            pos_scale=pos_scale,
            num_freqs=num_freqs,
        )

        kp_xyz = get_uav_keypoints(
            DEFAULT_SCALE_FACTOR, DEFAULT_ARM_LENGTH_M, DEFAULT_Z_HEIGHT_M
        )
        act_scale = torch.tensor([float(v) for v in action_scale], dtype=torch.float32)
        flow_trans_scale = 2.0 * act_scale[:3]
        flow_rot_scale = torch.tensor(
            2.0 * DEFAULT_ARM_LENGTH_M * float(act_scale[3]), dtype=torch.float32
        )

        self.register_buffer("kp_xyz", kp_xyz, persistent=False)
        self.register_buffer("action_scale", act_scale)
        self.register_buffer("flow_trans_scale", flow_trans_scale)
        self.register_buffer("flow_rot_scale", flow_rot_scale)
        self.register_buffer(
            "alphas_cumprod", _cosine_alphas_cumprod(self.num_train_timesteps)
        )

    def train(self, mode: bool = True) -> "InstantPolicyNet":
        super().train(mode)
        self.scene_encoder.eval()
        return self

    def _sample_active_demo_mask(
        self,
        demo_mask: Optional[torch.Tensor],
        batch_size: int,
        num_demos: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if (not self.training) or (self.demo_dropout_prob <= 0.0) or (num_demos <= 1):
            return None

        active = torch.ones((batch_size, num_demos), dtype=torch.bool, device=device)
        for b in range(batch_size):
            valid_d = (
                torch.arange(num_demos, device=device)
                if demo_mask is None
                else demo_mask[b].any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
            )
            if (
                valid_d.numel() > 1
                and float(torch.rand(1, device=device).item()) < self.demo_dropout_prob
            ):
                n_keep = int(
                    torch.randint(1, valid_d.numel(), (1,), device=device).item()
                )
                keep_idx = valid_d[
                    torch.randperm(valid_d.numel(), device=device)[:n_keep]
                ]
                active[b].zero_()
                active[b, keep_idx] = True
        return active

    def encode_context(
        self,
        demo_clouds: Optional[torch.Tensor],
        demo_poses_se3: torch.Tensor,
        demo_vel_flu: torch.Tensor,
        demo_flight_state: torch.Tensor,
        demo_mask: Optional[torch.Tensor] = None,
        demo_past_poses_flu: Optional[torch.Tensor] = None,
        demo_actions: Optional[torch.Tensor] = None,
        demo_arc_progress: Optional[torch.Tensor] = None,
        demo_total_arc: Optional[torch.Tensor] = None,
        demo_centroids: Optional[torch.Tensor] = None,
        demo_scene_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Pre-calcula la representación de las demostraciones una sola vez por episodio."""
        demo_kp = self.sigma.encode_demo_sequence(
            scene_encoder=self.scene_encoder,
            demo_clouds=demo_clouds,
            demo_vel_flu=demo_vel_flu,
            demo_flight_state=demo_flight_state,
            demo_mask=demo_mask,
            demo_past_poses_flu=demo_past_poses_flu,
            demo_centroids=demo_centroids,
            demo_scene_feats=demo_scene_feats,
        )
        return self.phi.encode_context(
            demo_kp,
            demo_poses_se3,
            demo_mask=demo_mask,
            demo_actions=demo_actions,
            demo_arc_progress=demo_arc_progress,
            demo_total_arc=demo_total_arc,
        )

    def _compute_live_progress(
        self,
        batch: Dict[str, torch.Tensor],
        active_demos: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if ("live_arc_m" not in batch) or ("demo_total_arc" not in batch):
            return None
        live_arc = batch["live_arc_m"].reshape(-1).to(device=device, dtype=dtype)
        arcs = batch["demo_total_arc"].to(device=device, dtype=dtype).clamp(min=1.0)
        if active_demos is not None:
            w = active_demos.to(dtype=dtype)
            mean_arc = (arcs * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1.0)
        else:
            mean_arc = arcs.mean(dim=-1)
        tau = (live_arc / mean_arc.clamp(min=1.0)).clamp(0.0, 1.5)
        if self.training:
            # Jitter ±0.05 para no depender ciegamente de tau_live en detrimento del LiDAR 3D
            tau = (tau + torch.empty_like(tau).uniform_(-0.05, 0.05)).clamp(0.0, 1.5)
        return tau

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Paso de entrenamiento DDPM sobre un batch de InContextDataset."""
        gt_delta_se3 = batch["gt_delta_se3"]
        gt_fs = batch["gt_flight_state"]
        if gt_fs.ndim == 2:
            gt_fs = gt_fs.unsqueeze(-1)

        B, T, _, _ = gt_delta_se3.shape
        N_demos = batch["demo_poses_se3"].shape[1]
        device = gt_delta_se3.device
        dtype = gt_delta_se3.dtype
        demo_mask = batch.get("demo_mask")
        live_past = batch.get("live_past_poses_flu")

        live_kp, live_c, live_f = self.sigma.encode_observation(
            self.scene_encoder,
            batch["live_cloud"],
            batch["live_vel_flu"],
            batch["live_flight_state"],
            past_poses_flu=live_past,
        )
        demo_kp = self.sigma.encode_demo_sequence(
            self.scene_encoder,
            batch.get("demo_clouds"),
            batch["demo_vel_flu"],
            batch["demo_flight_state"],
            demo_mask=demo_mask,
            demo_past_poses_flu=batch.get("demo_past_poses_flu"),
            demo_centroids=batch.get("demo_centroids"),
            demo_scene_feats=batch.get("demo_scene_feats"),
        )
        active_demos = self._sample_active_demo_mask(demo_mask, B, N_demos, device)
        live_progress = self._compute_live_progress(batch, active_demos, device, dtype)

        z_live = self.phi(
            live_kp,
            demo_kp,
            batch["demo_poses_se3"],
            demo_mask=demo_mask,
            active_demo_mask=active_demos,
            demo_actions=batch.get("demo_actions"),
            demo_arc_progress=batch.get("demo_arc_progress"),
            demo_total_arc=batch.get("demo_total_arc"),
            live_progress=live_progress,
        )

        act_scale = self.action_scale.to(device=device, dtype=dtype)
        u_0 = (se3_to_vec4(gt_delta_se3) / act_scale).clamp(-1.0, 1.0)
        fs_0 = 2.0 * gt_fs.to(dtype=dtype) - 1.0

        bins = (
            torch.arange(B, device=device, dtype=torch.float32)
            + torch.rand(B, device=device)
        ) / B
        timesteps = (
            (bins * self.num_train_timesteps)
            .to(torch.long)
            .clamp(0, self.num_train_timesteps - 1)
        )
        timesteps = timesteps[torch.randperm(B, device=device)]

        ab = self.alphas_cumprod[timesteps].to(dtype=dtype).view(B, 1, 1)
        u_k = (
            torch.sqrt(ab) * u_0 + torch.sqrt(1.0 - ab) * torch.randn_like(u_0)
        ).clamp(-1.0, 1.0)
        fs_k = (
            torch.sqrt(ab) * fs_0 + torch.sqrt(1.0 - ab) * torch.randn_like(fs_0)
        ).clamp(-1.0, 1.0)
        noisy_delta_se3 = vec4_to_se3(u_k * act_scale)

        kp_xyz = self.kp_xyz.to(device=device, dtype=dtype)
        gt_flow = compute_keypoint_flow(noisy_delta_se3, gt_delta_se3, kp_xyz)
        gt_dp_t_norm = gt_flow[..., :3] / self.flow_trans_scale.to(
            device=device, dtype=dtype
        )
        gt_dp_r_norm = gt_flow[..., 3:6] / self.flow_rot_scale.to(
            device=device, dtype=dtype
        )

        pred_dp_t_norm, pred_dp_r_norm, pred_fs_logits = self.psi(
            z_live=z_live,
            live_centroids=live_c,
            live_scene_feats=live_f,
            sigma=self.sigma,
            noisy_delta_se3=noisy_delta_se3,
            noisy_fs_norm=fs_k,
            timesteps=timesteps,
            live_past_poses_flu=live_past,
        )

        valid = batch.get("action_valid_mask")
        valid_f = (
            torch.ones((B, T), device=device, dtype=dtype)
            if valid is None
            else valid.to(device=device, dtype=dtype)
        )
        denom = valid_f.sum().clamp(min=1.0)

        err_t = F.l1_loss(pred_dp_t_norm, gt_dp_t_norm, reduction="none").mean(
            dim=(-2, -1)
        )
        err_r = (
            F.l1_loss(pred_dp_r_norm, gt_dp_r_norm, reduction="none").sum(dim=(-2, -1))
            / 6.0
        )
        err_fs = F.binary_cross_entropy_with_logits(
            pred_fs_logits.squeeze(-1),
            gt_fs.to(dtype=dtype).squeeze(-1),
            reduction="none",
        )

        loss_trans = (err_t * valid_f).sum() / denom
        loss_rot = (err_r * valid_f).sum() / denom
        loss_fs = (err_fs * valid_f).sum() / denom
        loss = loss_trans + loss_rot + 0.2 * loss_fs

        return {
            "loss": loss,
            "loss_trans": loss_trans,
            "loss_rot": loss_rot,
            "loss_fs": loss_fs,
        }

    def _ddim_step(
        self,
        noisy_delta_se3: torch.Tensor,
        fs_curr_norm: torch.Tensor,
        pred_dp_t_norm: torch.Tensor,
        pred_dp_r_norm: torch.Tensor,
        pred_fs_logits: torch.Tensor,
        t_curr: int,
        t_prev: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = noisy_delta_se3.device
        dtype = noisy_delta_se3.dtype
        kp_xyz = self.kp_xyz.to(device=device, dtype=dtype)
        act_scale = self.action_scale.to(device=device, dtype=dtype)

        pred_dp_t = pred_dp_t_norm * self.flow_trans_scale.to(
            device=device, dtype=dtype
        )
        pred_dp_r = pred_dp_r_norm * self.flow_rot_scale.to(device=device, dtype=dtype)
        p_curr = transform_keypoints(noisy_delta_se3, kp_xyz)
        p_0_hat = p_curr + pred_dp_t + pred_dp_r

        delta_T_0_hat = align_keypoints_svd_4dof(kp_xyz, p_0_hat)
        fs_prob_0 = torch.sigmoid(pred_fs_logits)
        fs_0_hat = 2.0 * fs_prob_0 - 1.0
        u_0_hat = se3_to_vec4(delta_T_0_hat) / act_scale

        if t_prev < 0:
            return u_0_hat, fs_0_hat, delta_T_0_hat, fs_prob_0

        u_0_clipped = u_0_hat.clamp(-1.0, 1.0)
        u_curr = se3_to_vec4(noisy_delta_se3) / act_scale
        ab_curr = float(self.alphas_cumprod[t_curr].item())
        ab_prev = float(self.alphas_cumprod[t_prev].item())

        eps_u = (u_curr - math.sqrt(ab_curr) * u_0_clipped) / math.sqrt(1.0 - ab_curr)
        eps_fs = (fs_curr_norm - math.sqrt(ab_curr) * fs_0_hat) / math.sqrt(
            1.0 - ab_curr
        )

        u_prev = (
            math.sqrt(ab_prev) * u_0_clipped + math.sqrt(1.0 - ab_prev) * eps_u
        ).clamp(-1.0, 1.0)
        fs_prev = (
            math.sqrt(ab_prev) * fs_0_hat + math.sqrt(1.0 - ab_prev) * eps_fs
        ).clamp(-1.0, 1.0)
        return u_prev, fs_prev, delta_T_0_hat, fs_prob_0

    @torch.no_grad()
    def predict_actions(
        self,
        live_cloud: torch.Tensor,
        live_vel_flu: torch.Tensor,
        live_flight_state: torch.Tensor,
        ctx_cache: Optional[Dict[str, torch.Tensor]] = None,
        demo_clouds: Optional[torch.Tensor] = None,
        demo_poses_se3: Optional[torch.Tensor] = None,
        demo_vel_flu: Optional[torch.Tensor] = None,
        demo_flight_state: Optional[torch.Tensor] = None,
        demo_mask: Optional[torch.Tensor] = None,
        demo_past_poses_flu: Optional[torch.Tensor] = None,
        demo_actions: Optional[torch.Tensor] = None,
        demo_arc_progress: Optional[torch.Tensor] = None,
        demo_total_arc: Optional[torch.Tensor] = None,
        demo_centroids: Optional[torch.Tensor] = None,
        demo_scene_feats: Optional[torch.Tensor] = None,
        live_past_poses_flu: Optional[torch.Tensor] = None,
        live_progress: Optional[torch.Tensor] = None,
        num_ddim_steps: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inferencia DDIM en K pasos retornando `(pred_delta_se3, pred_flight_state_prob)`."""
        if ctx_cache is None:
            has_visual = (demo_clouds is not None) or (
                demo_centroids is not None and demo_scene_feats is not None
            )
            if (
                (not has_visual)
                or demo_poses_se3 is None
                or demo_vel_flu is None
                or demo_flight_state is None
            ):
                raise ValueError("Pase `ctx_cache` o todos los tensores `demo_*`.")
            ctx_cache = self.encode_context(
                demo_clouds,
                demo_poses_se3,
                demo_vel_flu,
                demo_flight_state,
                demo_mask=demo_mask,
                demo_past_poses_flu=demo_past_poses_flu,
                demo_actions=demo_actions,
                demo_arc_progress=demo_arc_progress,
                demo_total_arc=demo_total_arc,
                demo_centroids=demo_centroids,
                demo_scene_feats=demo_scene_feats,
            )

        live_kp, live_c, live_f = self.sigma.encode_observation(
            self.scene_encoder,
            live_cloud,
            live_vel_flu,
            live_flight_state,
            past_poses_flu=live_past_poses_flu,
        )
        z_live = self.phi.attend_to_live(
            live_kp, ctx_cache, live_progress=live_progress
        )

        B = live_cloud.shape[0]
        T = self.horizon
        device = live_cloud.device
        dtype = live_vel_flu.dtype
        act_scale = self.action_scale.to(device=device, dtype=dtype)

        k_steps = min(max(1, int(num_ddim_steps)), self.num_train_timesteps)
        schedule = (
            torch.linspace(
                self.num_train_timesteps - 1, 0, steps=k_steps, device=device
            )
            .round()
            .to(torch.long)
            .tolist()
        )

        u_norm = torch.randn((B, T, 4), device=device, dtype=dtype).clamp(-1.0, 1.0)
        fs_norm = torch.randn((B, T, 1), device=device, dtype=dtype).clamp(-1.0, 1.0)
        pred_delta_se3 = vec4_to_se3(u_norm * act_scale)
        pred_fs_prob = torch.full((B, T, 1), 0.5, device=device, dtype=dtype)

        for idx, t_curr in enumerate(schedule):
            t_prev = schedule[idx + 1] if (idx + 1 < len(schedule)) else -1
            noisy_delta_se3 = vec4_to_se3(u_norm * act_scale)
            t_batch = torch.full((B,), t_curr, device=device, dtype=torch.long)

            pred_dp_t_norm, pred_dp_r_norm, pred_fs_logits = self.psi(
                z_live=z_live,
                live_centroids=live_c,
                live_scene_feats=live_f,
                sigma=self.sigma,
                noisy_delta_se3=noisy_delta_se3,
                noisy_fs_norm=fs_norm,
                timesteps=t_batch,
                live_past_poses_flu=live_past_poses_flu,
            )
            u_norm, fs_norm, pred_delta_se3, pred_fs_prob = self._ddim_step(
                noisy_delta_se3,
                fs_norm,
                pred_dp_t_norm,
                pred_dp_r_norm,
                pred_fs_logits,
                t_curr,
                t_prev,
            )

        return pred_delta_se3, pred_fs_prob
