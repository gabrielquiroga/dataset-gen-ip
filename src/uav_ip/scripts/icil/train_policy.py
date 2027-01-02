#!/usr/bin/env python3
# src/uav_ip/scripts/icil/train_policy.py
"""
train_policy.py — Etapa 7A:
  - Fase 1 (`--phase kinematic`): Pre-entrenamiento sobre `datasets/kinematic` (`train` -> `val`).
  - Fase 2 (`--phase coft`): Co-Fine-Tuning 50/50 `kinematic` + `sitl` (`--init-from`).
  - Evaluación / Ablaciones (`--phase eval`): Rollout cerrado + latencia DDIM (`T_exec`, `K`, `N_demos`, `L`).
Compatible con ejecución local (`~/venv_ip`) y Google Colab (GPU CUDA / `--resume`).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = REPO_ROOT / "src" / "uav_ip"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from uav_ip.icil.dataset import InContextDataset, collate_icil_batch
from uav_ip.icil.policy_net import InstantPolicyNet
from uav_ip.icil.rollout_eval import evaluate_dataset_rollouts
from uav_ip.icil.scene_encoder import SceneEncoderPhi, load_pretrained_scene_encoder


def _parse_num_keyframes(val: str) -> Union[int, str]:
    text = val.strip().lower()
    return "adaptive" if text == "adaptive" else int(text)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Entrenamiento y evaluación cerrada de InstantPolicyNet (Etapa 7A)."
    )
    p.add_argument(
        "--phase", choices=("kinematic", "coft", "eval"), default="kinematic"
    )
    p.add_argument(
        "--kinematic-root", type=str, default=str(REPO_ROOT / "datasets" / "kinematic")
    )
    p.add_argument(
        "--sitl-root", type=str, default=str(REPO_ROOT / "datasets" / "sitl")
    )
    p.add_argument(
        "--scene-checkpoint",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "scene_encoder.pt"),
    )
    p.add_argument("--save-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    p.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Prefijo de salida (default: policy_<phase>).",
    )
    p.add_argument(
        "--init-from",
        type=str,
        default="",
        help="Checkpoint de política inicial (para coft o eval).",
    )
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="Checkpoint `_last.pt` para reanudar época/optimizador.",
    )

    # Arquitectura y contexto (parametrizables para grilla de ablaciones Tarea 4.5)
    p.add_argument(
        "--num-centroids",
        type=int,
        default=32,
        help="Tokens M de phi_e si no hay scene-checkpoint.",
    )
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-demos", type=int, default=2)
    p.add_argument(
        "--num-keyframes",
        type=_parse_num_keyframes,
        default=20,
        help="Entero L (ej. 20) o 'adaptive'.",
    )
    p.add_argument("--max-keyframes", type=int, default=24)
    p.add_argument("--num-past-poses", type=int, default=8)
    p.add_argument("--past-stride", type=int, default=3)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--action-stride", type=int, default=1)
    p.add_argument("--t-exec", type=int, default=4)
    p.add_argument("--ddim-steps", type=int, default=8)
    p.add_argument("--num-train-timesteps", type=int, default=100)
    p.add_argument("--demo-dropout-prob", type=float, default=0.20)
    p.add_argument("--flight-state-flip-prob", type=float, default=0.10)

    # Optimización y evaluación
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps-per-epoch", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument(
        "--val-episodes",
        type=int,
        default=30,
        help="Máx. episodios (1 por tarea) en validación cerrada.",
    )
    p.add_argument(
        "--eval-domain",
        choices=("kinematic", "sitl"),
        default="sitl",
        help="Dominio en --phase eval.",
    )
    p.add_argument(
        "--eval-split",
        choices=("val", "held_out"),
        default="val",
        help="Split en --phase eval.",
    )
    p.add_argument(
        "--eval-held-out",
        action="store_true",
        help="Evaluar held_out al finalizar entrenamiento.",
    )
    p.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="Limitar tareas (>0) para pruebas rápidas de humo.",
    )
    p.add_argument("--max-cached-episodes", type=int, default=750)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _next_batch(
    loader: DataLoader, it: Optional[Iterator]
) -> Tuple[Dict[str, torch.Tensor], Iterator]:
    if it is None:
        it = iter(loader)
    try:
        return next(it), it
    except StopIteration:
        it = iter(loader)
        return next(it), it


def build_or_load_policy(
    args: argparse.Namespace, device: torch.device
) -> Tuple[InstantPolicyNet, Optional[Dict[str, Any]]]:
    """Construye InstantPolicyNet desde `scene_encoder.pt` o restaura configuración/pesos previos."""
    ckpt_path = (
        Path(args.resume or args.init_from) if (args.resume or args.init_from) else None
    )
    loaded_ckpt: Optional[Dict[str, Any]] = None

    if ckpt_path is not None:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"No existe el checkpoint de política: {ckpt_path}")
        loaded_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = loaded_ckpt.get("config", {})
        scene_enc = SceneEncoderPhi(
            num_centroids=int(cfg.get("num_centroids", args.num_centroids)),
            d_model=int(cfg.get("d_model", args.d_model)),
            pos_scale=float(cfg.get("pos_scale", 0.1)),
            num_freqs=int(cfg.get("num_freqs", 10)),
        )
        model = InstantPolicyNet(
            scene_encoder=scene_enc,
            num_heads=int(cfg.get("num_heads", args.num_heads)),
            num_layers=int(cfg.get("num_layers", args.num_layers)),
            horizon=int(cfg.get("horizon", args.horizon)),
            action_stride=int(cfg.get("action_stride", args.action_stride)),
            dt=float(cfg.get("dt", 0.1)),
            num_past_poses=int(cfg.get("num_past_poses", args.num_past_poses)),
            past_stride=int(cfg.get("past_stride", args.past_stride)),
            num_train_timesteps=int(
                cfg.get("num_train_timesteps", args.num_train_timesteps)
            ),
            action_scale=cfg.get("action_scale", (0.60, 0.60, 0.40, 0.50)),
            demo_dropout_prob=float(args.demo_dropout_prob),
        ).to(device)
        state_key = (
            "raw_model_state_dict"
            if (args.resume and "raw_model_state_dict" in loaded_ckpt)
            else "model_state_dict"
        )
        model.load_state_dict(loaded_ckpt[state_key])
        return model, loaded_ckpt

    scene_ckpt = Path(args.scene_checkpoint)
    if scene_ckpt.is_file():
        scene_enc, _ = load_pretrained_scene_encoder(
            scene_ckpt, device=device, freeze=True
        )
    else:
        print(
            f"[WARN] No se encontró {scene_ckpt}; inicializando SceneEncoderPhi sin pre-entrenar.",
            flush=True,
        )
        scene_enc = SceneEncoderPhi(
            num_centroids=args.num_centroids, d_model=args.d_model
        ).to(device)

    model = InstantPolicyNet(
        scene_encoder=scene_enc,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        horizon=args.horizon,
        action_stride=args.action_stride,
        num_past_poses=args.num_past_poses,
        past_stride=args.past_stride,
        num_train_timesteps=args.num_train_timesteps,
        demo_dropout_prob=args.demo_dropout_prob,
    ).to(device)
    return model, None


def evaluate_with_latency(
    dataset: InContextDataset,
    model: InstantPolicyNet,
    device: torch.device,
    t_exec: int,
    ddim_steps: int,
    num_demos: int,
    max_episodes: Optional[int],
    seed: int = 42,
) -> Dict[str, Any]:
    """Ejecuta `evaluate_dataset_rollouts` midiendo además la latencia por llamada a `predict_actions`."""
    latencies_ms: list[float] = []
    orig_predict = model.predict_actions

    def _timed_predict(*p_args: Any, **p_kwargs: Any):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = orig_predict(*p_args, **p_kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    model.predict_actions = _timed_predict  # type: ignore[method-assign]
    try:
        summary = evaluate_dataset_rollouts(
            dataset=dataset,
            model=model,
            oracle=False,
            t_exec=t_exec,
            num_ddim_steps=ddim_steps,
            num_demos=num_demos,
            one_episode_per_task=True,
            max_episodes=max_episodes,
            seed=seed,
            device=device,
        )
    finally:
        model.predict_actions = orig_predict  # type: ignore[method-assign]

    summary["mean_latency_ms"] = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    summary["p95_latency_ms"] = (
        float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    )
    return summary


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    max_tasks: Optional[int] = int(args.max_tasks) if args.max_tasks > 0 else None
    max_val_eps: Optional[int] = (
        int(args.val_episodes) if args.val_episodes > 0 else None
    )

    model, loaded_ckpt = build_or_load_policy(args, device)

    # Modo evaluación pura / barrido de ablaciones en inferencia (Tarea 4.5)
    if args.phase == "eval":
        if loaded_ckpt is None:
            raise ValueError(
                "En `--phase eval` debe indicar `--init-from <checkpoint.pt>`."
            )
        ds_root = args.sitl_root if args.eval_domain == "sitl" else args.kinematic_root
        eval_ds = InContextDataset(
            dataset_root=ds_root,
            split=args.eval_split,
            num_demos=args.num_demos,
            num_keyframes=args.num_keyframes,
            max_keyframes=args.max_keyframes,
            num_past_poses=model.num_past_poses,  # Chequear
            past_stride=model.past_stride,  # Chequear
            horizon=model.horizon,
            action_stride=model.action_stride,
            include_aug=False,
            deterministic_demos=True,
            max_tasks=max_tasks,
            max_cached_episodes=8,
        )
        summary = evaluate_with_latency(
            eval_ds,
            model,
            device,
            args.t_exec,
            args.ddim_steps,
            args.num_demos,
            max_val_eps,
            args.seed,
        )
        print(
            f"[EVAL {args.eval_domain}/{args.eval_split}] "
            f"N_demos={args.num_demos} L={args.num_keyframes} T={model.horizon} T_exec={args.t_exec} K={args.ddim_steps} | "
            f"Success={summary['success_rate'] * 100:.1f}% ({summary['num_accepted']}/{summary['num_episodes']}) | "
            f"ADE={summary['mean_ade_m']:.3f} m | FDE={summary['mean_fde_m']:.3f} m | "
            f"Latency={summary['mean_latency_ms']:.1f} ms (p95={summary['p95_latency_ms']:.1f} ms)",
            flush=True,
        )
        return

    # Construcción de datasets de entrenamiento y validación
    common_ds_kwargs = dict(
        num_demos=args.num_demos,
        num_keyframes=args.num_keyframes,
        max_keyframes=args.max_keyframes,
        horizon=model.horizon,
        action_stride=model.action_stride,
        max_tasks=max_tasks,
        num_past_poses=model.num_past_poses,
        past_stride=model.past_stride,
    )
    kin_train_ds = InContextDataset(
        dataset_root=args.kinematic_root,
        split="train",
        include_aug=True,
        flight_state_flip_prob=args.flight_state_flip_prob,
        max_cached_episodes=args.max_cached_episodes,
        **common_ds_kwargs,
    )
    t_cache = kin_train_ds.precompute_demo_scene_tokens(
        model.scene_encoder, device, batch_size=128
    )
    print(
        f"[Cache phi_e demo] kinematic/train: {len(kin_train_ds.episodes)} eps en {t_cache:.1f}s",
        flush=True,
    )

    if args.phase == "kinematic":
        kin_loader = DataLoader(
            kin_train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_icil_batch,
            drop_last=False,
        )
        sitl_loader = None
        val_root = args.kinematic_root
    else:
        bs_kin = max(1, args.batch_size // 2)
        bs_sitl = max(1, args.batch_size - bs_kin)
        sitl_train_ds = InContextDataset(
            dataset_root=args.sitl_root,
            split="train",
            include_aug=True,
            flight_state_flip_prob=args.flight_state_flip_prob,
            max_cached_episodes=128,
            **common_ds_kwargs,
        )
        t_cache = sitl_train_ds.precompute_demo_scene_tokens(
            model.scene_encoder, device, batch_size=128
        )
        print(
            f"[Cache phi_e demo] sitl/train: {len(sitl_train_ds.episodes)} eps en {t_cache:.1f}s",
            flush=True,
        )
        kin_loader = DataLoader(
            kin_train_ds,
            batch_size=bs_kin,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_icil_batch,
            drop_last=False,
        )
        sitl_loader = DataLoader(
            sitl_train_ds,
            batch_size=bs_sitl,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_icil_batch,
            drop_last=False,
        )
        val_root = args.sitl_root

    val_ds = InContextDataset(
        dataset_root=val_root,
        split="val",
        include_aug=False,
        deterministic_demos=True,
        max_cached_episodes=8,
        **common_ds_kwargs,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_steps = max(1, args.epochs * args.steps_per_epoch)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = _make_warmup_cosine_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=args.warmup_steps
    )

    ema_weights: Dict[str, torch.Tensor] = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    start_epoch = 1
    global_step = 0
    best_success = -1.0
    best_ade = float("inf")

    if args.resume and loaded_ckpt is not None:
        if "optimizer_state_dict" in loaded_ckpt:
            optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in loaded_ckpt:
            scheduler.load_state_dict(loaded_ckpt["scheduler_state_dict"])
        if "model_state_dict" in loaded_ckpt:
            for name in ema_weights:
                if name in loaded_ckpt["model_state_dict"]:
                    ema_weights[name].copy_(
                        loaded_ckpt["model_state_dict"][name].to(device)
                    )
        start_epoch = int(loaded_ckpt.get("epoch", 0)) + 1
        global_step = int(loaded_ckpt.get("global_step", 0))
        best_success = float(loaded_ckpt.get("best_success_rate", -1.0))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.run_name.strip() or f"policy_{args.phase}"
    best_path = save_dir / f"{prefix}_best.pt"
    last_path = save_dir / f"{prefix}_last.pt"
    csv_path = save_dir / f"{prefix}_history.csv"

    print(
        f"[Train InstantPolicyNet] phase={args.phase} | device={device} | "
        f"M={model.num_centroids} L={args.num_keyframes} T={model.horizon} stride={model.action_stride} "
        f"N_demos={args.num_demos} | epochs={start_epoch}..{args.epochs} x {args.steps_per_epoch} steps",
        flush=True,
    )

    if not csv_path.is_file() or not args.resume:
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            csv.writer(cf).writerow(
                [
                    "epoch",
                    "global_step",
                    "train_loss",
                    "loss_trans",
                    "loss_rot",
                    "loss_fs",
                    "val_success_rate",
                    "val_ade_m",
                    "val_fde_m",
                    "latency_ms",
                    "elapsed_s",
                ]
            )

    kin_it: Optional[Iterator] = None
    sitl_it: Optional[Iterator] = None

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        sums = {"loss": 0.0, "loss_trans": 0.0, "loss_rot": 0.0, "loss_fs": 0.0}

        for _ in range(args.steps_per_epoch):
            if sitl_loader is None:
                raw_batch, kin_it = _next_batch(kin_loader, kin_it)
            else:
                b_kin, kin_it = _next_batch(kin_loader, kin_it)
                b_sitl, sitl_it = _next_batch(sitl_loader, sitl_it)
                raw_batch = {k: torch.cat([b_kin[k], b_sitl[k]], dim=0) for k in b_kin}

            batch = {k: v.to(device, non_blocking=True) for k, v in raw_batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model.compute_loss(batch)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        ema_weights[name].mul_(args.ema_decay).add_(
                            p.detach(), alpha=1.0 - args.ema_decay
                        )
                for k in sums:
                    sums[k] += float(out[k].item())

        avgs = {k: v / args.steps_per_epoch for k, v in sums.items()}
        val_sr, val_ade, val_fde, lat_ms = (
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        )
        val_summary: Dict[str, Any] = {}

        do_eval = (epoch % max(1, args.eval_every) == 0) or (epoch == args.epochs)
        raw_backup = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        try:
            for name, p in model.named_parameters():
                if name in ema_weights:
                    p.data.copy_(ema_weights[name])
            ema_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

            if do_eval:
                val_summary = evaluate_with_latency(
                    val_ds,
                    model,
                    device,
                    args.t_exec,
                    args.ddim_steps,
                    args.num_demos,
                    max_val_eps,
                    args.seed,
                )
                val_sr = float(val_summary["success_rate"])
                val_ade = float(val_summary["mean_ade_m"])
                val_fde = float(val_summary["mean_fde_m"])
                lat_ms = float(val_summary["mean_latency_ms"])
        finally:
            for name, p in model.named_parameters():
                if name in raw_backup:
                    p.data.copy_(raw_backup[name])

        ckpt_payload = {
            "model_state_dict": ema_state_dict,
            "raw_model_state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": {
                "num_centroids": model.num_centroids,
                "d_model": model.d_model,
                "num_heads": args.num_heads,
                "num_layers": args.num_layers,
                "horizon": model.horizon,
                "action_stride": model.action_stride,
                "dt": model.dt,
                "num_past_poses": model.num_past_poses,
                "past_stride": model.past_stride,
                "num_train_timesteps": model.num_train_timesteps,
                "action_scale": [
                    float(x) for x in model.action_scale.detach().cpu().tolist()
                ],
                "demo_dropout_prob": model.demo_dropout_prob,
                "pos_scale": model.scene_encoder.pos_scale,
                "num_freqs": model.scene_encoder.num_freqs,
                "num_keyframes": args.num_keyframes,
                "max_keyframes": args.max_keyframes,
                "num_demos": args.num_demos,
            },
            "phase": args.phase,
            "epoch": epoch,
            "global_step": global_step,
            "best_success_rate": max(
                best_success, val_sr if not math.isnan(val_sr) else best_success
            ),
            "val_metrics": {k: v for k, v in val_summary.items() if k != "results"},
        }
        torch.save(ckpt_payload, last_path)

        if do_eval and (
            val_sr > best_success or (val_sr == best_success and val_ade < best_ade)
        ):
            best_success = val_sr
            best_ade = val_ade
            ckpt_payload["best_success_rate"] = best_success
            torch.save(ckpt_payload, best_path)

        elapsed = time.time() - t0
        with open(csv_path, "a", newline="", encoding="utf-8") as cf:
            csv.writer(cf).writerow(
                [
                    epoch,
                    global_step,
                    f"{avgs['loss']:.5f}",
                    f"{avgs['loss_trans']:.5f}",
                    f"{avgs['loss_rot']:.5f}",
                    f"{avgs['loss_fs']:.5f}",
                    "" if math.isnan(val_sr) else f"{val_sr:.4f}",
                    "" if math.isnan(val_ade) else f"{val_ade:.4f}",
                    "" if math.isnan(val_fde) else f"{val_fde:.4f}",
                    "" if math.isnan(lat_ms) else f"{lat_ms:.2f}",
                    f"{elapsed:.1f}",
                ]
            )

        val_msg = (
            f" | val_success={val_sr * 100:.1f}% ADE={val_ade:.3f}m FDE={val_fde:.3f}m ({lat_ms:.1f}ms)"
            if do_eval
            else ""
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
            f"loss={avgs['loss']:.4f} (t={avgs['loss_trans']:.4f}, r={avgs['loss_rot']:.4f}, fs={avgs['loss_fs']:.4f})"
            f"{val_msg}",
            flush=True,
        )

    if args.eval_held_out and best_path.is_file():
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        for dom, root in (("sitl", args.sitl_root), ("kinematic", args.kinematic_root)):
            if not (Path(root) / "splits" / "held_out_tasks.json").is_file():
                continue
            ho_ds = InContextDataset(
                dataset_root=root,
                split="held_out",
                include_aug=False,
                deterministic_demos=True,
                max_cached_episodes=8,
                **common_ds_kwargs,
            )
            ho_res = evaluate_with_latency(
                ho_ds,
                model,
                device,
                args.t_exec,
                args.ddim_steps,
                args.num_demos,
                max_val_eps,
                args.seed,
            )
            print(
                f"[HELD-OUT {dom}] Success={ho_res['success_rate'] * 100:.1f}% "
                f"({ho_res['num_accepted']}/{ho_res['num_episodes']}) | "
                f"ADE={ho_res['mean_ade_m']:.3f} m | FDE={ho_res['mean_fde_m']:.3f} m",
                flush=True,
            )


if __name__ == "__main__":
    main()
