# Bitácora de Entrenamiento — `InstantPolicyNet` (Etapa 7, Hito 4)

## 1. Propósito y Convenciones de Registro

Este documento registra de forma cronológica y trazable todas las corridas de entrenamiento, pruebas de humo, ablaciones, auditorías en lazo cerrado y decisiones de ingeniería justificadas sobre `InstantPolicyNet` (Etapa 7 de [PLAN_ETAPAS_HITO4.md](/docs/PLAN_ETAPAS_HITO4.md)).

### Criterios de Evaluación
- **Métrica soberana:** `val_success_rate` auditada en lazo cerrado a 10 Hz → interpolación PCHIP 50 Hz → `uav_ip.validate_episode.validate_episode_data` (sin lectura de `waypoints.yaml["landing"]` por parte del controlador).
- **Métricas complementarias obligatorias:**
  - `ADE` (Average Displacement Error, m) y `FDE` (Final Displacement Error, m).
  - Tasa de episodios aterrizados (`landed`), desglosada por presencia de `orbit` cuando corresponda.
  - Latencia media y `p95` de `predict_actions` (`ms`) frente al presupuesto de replanificación `T_exec * dt = 400 ms` (`T_exec=4`, 10 Hz).
  - Tiempo por época (`s`) incluyendo el costo de validación cerrada.
- **Trazabilidad:** cada corrida registra hardware, commit/configuración, evolución por época, auditoría de fallos, causas raíz verificadas en código y decisión justificada hacia la siguiente corrida.

---

## 2. Corrida #0 — Pruebas de Humo Locales en CPU (Etapas 7A y 7B)

- **Fecha / Entorno:** CPU local (`~/venv_ip`, Python 3.12.3, sin GPU dedicada).
- **Commits de referencia:** `6aa2cf6` ([train_policy.py](/src/uav_ip/scripts/icil/train_policy.py)) y `93e4e33` ([instant_policy_pilot.py](/src/uav_ip/uav_ip/icil/instant_policy_pilot.py)).
- **Objetivo:** Verificar extremo a extremo el pipeline de pre-entrenamiento cinemático, Co-Fine-Tuning 50/50 y evaluación cerrada con medición de latencia DDIM.

### Resultados Medidos

| Modo | Configuración | `loss` (`t`, `r`, `fs`) | Latencia DDIM media (`p95`) | Tiempo |
| --- | --- | --- | --- | --- |
| `--phase kinematic` | `1 ep x 2 steps`, `bs=4`, `M=32`, `L=10`, `T=8`, `K=8` | `0.8822` (`0.2497`, `0.5050`, `0.6373`) | `190.7 ms` | `14.6 s` |
| `--phase coft` | `--init-from`, `1 ep x 2 steps`, `bs=4`, `lr=1e-4`, `K=8` | `0.9300` (`0.2633`, `0.5378`, `0.6446`) | `190.4 ms` | `18.5 s` |
| `--phase eval` | `sitl/val`, `N_demos=2`, `L=10`, `T=8`, `T_exec=4`, `K=4` | N/A | **`110.8 ms`** (`135.8 ms`) | N/A |

### Decisión Justificada
- En CPU local, la inferencia cerrada con `K=4` DDIM (`110.8 ms`, `p95=135.8 ms`) cumple holgadamente el presupuesto de replanificación de `400 ms`, confirmando que el nodo ROS 2 [instant_policy_pilot.py](/src/uav_ip/uav_ip/icil/instant_policy_pilot.py) puede ejecutarse localmente en tiempo real junto a Gazebo Harmonic + PX4 SITL.
- En cambio, los entrenamientos pesados (`kinematic` y `coft`) se ejecutan en **GPU CUDA de Google Colab** persistiendo checkpoints en Google Drive (`--resume`), reservando la máquina local para validación y vuelo cerrado.

---

## 3. Corrida #1 — Baseline Fase 1 (`--phase kinematic`) en Google Colab GPU (Épocas 01–15)

- **Entorno:** Google Colab GPU (`device=cuda`).
- **Configuración:**
  - Arquitectura: `M=32`, `d_model=128`, `num_heads=4`, `num_layers=2`, $\phi_e$ congelado ([scene_encoder.pt](/checkpoints/scene_encoder.pt)).
  - Contexto y acción: `N_demos=2`, `L=10` (selección heurística por picos de curvatura), `T=8`, `action_stride=1`, `T_exec=4`, `K=8` DDIM, `num_train_timesteps=100`.
  - Optimización: `epochs=40` (detenida manualmente tras Época 15), `steps_per_epoch=600`, `batch_size=64`, `lr=3e-4`, `weight_decay=1e-4`, `warmup_steps=200`, `ema_decay=0.995`, `demo_dropout_prob=0.20`, `flight_state_flip_prob=0.10`.
  - Validación: `eval_every=5`, `val_episodes=30` (1 episodio por tarea en `kinematic/val`).

### Evolución por Época (Épocas 01–15)

| Época | `loss` | `loss_trans` | `loss_rot` | `loss_fs` | `val_success` | `ADE` (m) | `FDE` (m) | `latency` (ms) | `elapsed` (s) | Notas |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 01 | `0.1859` | `0.0565` | `0.1057` | `0.1184` | — | — | — | — | `605.9` | Inicio |
| 02 | `0.0605` | `0.0254` | `0.0332` | `0.0095` | — | — | — | — | `602.9` | — |
| 03 | `0.0521` | `0.0231` | `0.0277` | `0.0063` | — | — | — | — | `607.6` | — |
| 04 | `0.0477` | `0.0223` | `0.0243` | `0.0056` | — | — | — | — | `603.9` | — |
| 05 | `0.0445` | `0.0215` | `0.0219` | `0.0051` | `0.0%` (`0/30`) | `3.999` | `0.914` | `212.5` | `986.7` | Val `~381 s` |
| 06 | `0.0418` | `0.0205` | `0.0203` | `0.0048` | — | — | — | — | `604.3` | — |
| 07 | `0.0391` | `0.0194` | `0.0187` | `0.0047` | — | — | — | — | `606.2` | — |
| 08 | `0.0377` | `0.0188` | `0.0180` | `0.0046` | — | — | — | — | `607.7` | — |
| 09 | `0.0355` | `0.0179` | `0.0168` | `0.0043` | — | — | — | — | `610.2` | Interrupción durante val Ep 10; reanudado con `python3 -u ... --resume` |
| 10 | `0.0340` | `0.0171` | `0.0162` | `0.0037` | `3.3%` (`1/30`) | `3.731` | `5.786` | `210.3` | `1150.3` | Val `~545 s` |
| 11 | `0.0326` | `0.0163` | `0.0154` | `0.0044` | — | — | — | — | `606.5` | — |
| 12 | `0.0307` | `0.0154` | `0.0145` | `0.0036` | — | — | — | — | `613.9` | — |
| 13 | `0.0289` | `0.0145` | `0.0137` | `0.0036` | — | — | — | — | `612.3` | — |
| 14 | `0.0278` | `0.0141` | `0.0130` | `0.0034` | — | — | — | — | `610.4` | — |
| 15 | `0.0268` | `0.0136` | `0.0125` | `0.0036` | `6.7%` (`2/30`) | `3.406` | `6.619` | `216.1` | `1175.9` | Val `~566 s` — **Detenida** |

> **Observación crítica de curva:** Mientras `loss` descendió consistentemente (`0.1859 -> 0.0268`) y `ADE` mejoró (`3.999 -> 3.406 m`), el `FDE` empeoró de forma monotónica (`0.914 -> 5.786 -> 6.619 m`) acoplado a un incremento de **`+185 s`** en el tiempo de validación (`~381 s -> ~566 s`), señal inequívoca de episodios que no terminan y agotan `max_steps`.

### Auditoría Desagregada en `kinematic/val` (Checkpoint Época 15, `30` tareas)

Con semillas de auditoría (`seed = 42 + idx * 1000`), el checkpoint `policy_kinematic_best.pt` alcanzó **`3/30 = 10.0%`** aceptadas (`task_0045`, `task_0109`, `task_0188`); adicionalmente `task_0132` falló por apenas **`1.7 mm`** de margen (`0.4340 m` vs `0.4357 m`).

| Subconjunto | Tareas | Aceptadas | Aterrizadas (`landed`) | `FDE` mediana | `FDE` media | Comportamiento dominante |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`SIN ORBIT`** | `13` | `3/13` (`23.1%`) | **`13/13` (`100%`)** | **`0.24 m`** | **`0.29 m`** | `xy_land` en `0.02–0.34 m` (umbral `0.614 m`). Fallos por colisión/desvío en obstáculos `#2/#3/#4`. |
| **`CON ORBIT`** | `17` (`57%`) | `0/17` (`0.0%`) | `4/17` (`23.5%`) | **`10.68 m`** | **`10.97 m`** | `9/17` atrapadas girando hasta `max_steps = 1.5 * T_ep`; `4/17` salen temprano en vuelta 1 y aterrizan limpiamente. |

**Hallazgos específicos por tipo de fallo:**
- **En `SIN ORBIT` (prueba de que $\phi_e \to \sigma \to \varphi \to \psi$, DDIM + SVD 4-DoF y aterrizaje honesto funcionan):**
  - El 100% aterriza dentro de la plataforma (`xy_land = 0.02–0.34 m`).
  - Rechazos concentrados en obstáculos intermedios: `collision_with_landmark_2` (4), `collision_with_landmark_3` (4), `collision_with_landmark_4` (3), `collision_with_landmark_1` (2), `overfly_landmark_3_excessive_lateral_offset` (2), `traverse_landmark_3_outside_gate_aperture` (1).
  - Evidencia de **aliasing de primitivas hacia `slalom`**: los fallos de `overfly` muestran desvío lateral `|y| = 1.415–1.581 m` y los de `traverse` rodean la compuerta lateralmente con `|y| = 1.273–2.125 m` y `|z| ≈ 0.00–0.09 m` — las distancias exactas de un `slalom`.
- **En `CON ORBIT`:**
  - **9 tareas atrapadas en órbita infinita** (`0034, 0051, 0096, 0112, 0122, 0172, 0173, 0189, 0193`): cumplen `orbit:OK` ($\ge 240^\circ$) pero permanecen girando hasta agotar `max_steps` (`477/318`, `334/223`, `333/222`, `314/209`, `501/334`, `510/340`, `411/274`), generando `landed=0`, `FDE = 9.3–22.1 m` y el sobrecosto de `+164–185 s` en validación.
  - **4 tareas con salida prematura** (`0012, 0106, 0157, 0194`): abandonan en la primera vuelta (`sweep = 187.1°–219.7° < 240°`, faltan `20°–53°`) y luego aterrizan con `xy_land = 0.03–0.20 m`.

### Causas Raíz Verificadas en Código

1. **Bifurcación markoviana en órbitas multivuelta (`ORBIT`):**
   - `kinematic_pseudo_generator.py` genera arcos de `420°–557°` (> 1 vuelta completa; en SITL `waypoint_controller.py` usa `270°`). Sin memoria de trayectoria reciente, la Vuelta 1 ("seguir orbitando") y la Vuelta 2 ("salir hacia el siguiente obstáculo") producen la misma observación instantánea `(live_cloud, live_vel_flu, live_flight_state)`.
2. **Aliasing de primitivas en circuitos multi-obstáculo:**
   - En [dataset.py](/src/uav_ip/uav_ip/icil/dataset.py) con `L=10` guiado por curvatura, 3 slots quedan fijos en `[0, t_land, T-1]`, dejando 7 slots para 4–5 obstáculos priorizados por curvatura. Tramos rectos de curvatura nula (`traverse`/`overfly`) quedan sin keyframe de entrada, generando huecos de `4.3–6.0 m` (`task_0078`, `task_0150`) donde $T_{l+1}^{-1} T_l$ colapsa a una cuerda recta.
   - Los nodos demo no reciben el vector explícito de acción experta futura `demo_actions` en [policy_net.py](/src/uav_ip/uav_ip/icil/policy_net.py).
   - `attend_to_live` solo codifica $\tau_{\text{demo}}$ y carece de progreso escalar en vivo $\hat{\tau}_{\text{live}}$ para alinear secuencialmente obstáculos `#1/#2/#3/#4` cuando las coordenadas `(y, z)` varían `±3 m`.
3. **Cuello de botella de cómputo en Colab (`~605 s/época`):**
   - `farthest_point_sample` ([scene_encoder.py](/src/uav_ip/uav_ip/icil/scene_encoder.py)) ejecuta un bucle secuencial Python (`128 + 32 = 160` iteraciones). En `InstantPolicyNet.compute_loss`, `sigma.encode_demo_sequence` re-evaluaba $\phi_e$ congelado sobre `B * N_demos * L = 64 * 2 * 10 = 1,280` nubes demo en cada paso (`768,000` inferencias demo por época = `97.5%` del total de llamadas a $\phi_e$).

### Decisión Justificada
Detener la Corrida #1 en la Época 15 (conservando el checkpoint baseline para comparación) e implementar **3 ajustes quirúrgicos estrictamente invariantes a $SE(3)$**, sin regenerar `heterodata.pt` ni re-entrenar `checkpoints/scene_encoder.pt`:

1. **Historial corto de poses relativas $SE(3)$-invariantes (`past_poses_flu`):** `H_p = 8`, `past_stride = 3` (`2.4 s` de lookback a 10 Hz, `32` floats `[dx, dy, dz, dyaw]` en marco Horizontal FLU actual vía $T_{WE}(t)^{-1} T_{WE}(t_m)$), propagado de forma consistente tanto en $\sigma$ como en las acciones imaginadas de $\psi$.
2. **Condicionamiento multi-obstáculo:**
   - Muestreo uniforme por longitud de arco con `L = 20` (`max_keyframes = 24`), preservando `[0, t_land, T-1]` y eliminando huecos en `traverse`/`overfly`.
   - Inclusión de la acción experta futura local `demo_actions` `(T, 5)` normalizada en cada keyframe demo dentro de `ContextGraphPhi.encode_context`.
   - Progreso escalar intrínseco $SE(3)$-invariante $\hat{\tau}_{\text{live}} = \text{clamp}(s_{\text{arc}}(t) / \bar{S}_{\text{demos}}, 0, 1.5)$ (con jitter `±0.05` en entrenamiento) en las aristas `demo -> live` (`[prog_emb(tau_demo), prog_emb(tau_demo - tau_live)]`).
3. **Pre-caché en RAM de tokens demo de $\phi_e$ congelado:** `dataset.precompute_demo_scene_tokens(...)` calcula `(demo_centroids, demo_scene_feats)` una sola vez al inicio (`~8 s` en GPU, `~235 MB` RAM para `700` episodios con `L=20`), eliminando el `97.5%` de llamadas redundantes a FPS (`~605 s/época -> ~90–120 s/época` proyectados).

---

## 4. Corrida #2 — Fase 1 (`--phase kinematic`) con los 3 Ajustes Quirúrgicos $SE(3)$ *(Pendiente)*

- **Entorno previsto:** Google Colab GPU (`device=cuda`) mediante [UAV_IP_Train_v2.ipynb](file:///home/gabrielq/ros2_ws/colab_notebooks/UAV_IP_Train_v2.ipynb).
- **Estado:** Código y notebook preparados; **ejecución aún pendiente**.
- **Configuración prevista:** `M=32`, `d_model=128`, `num_heads=4`, `num_layers=2`, `N_demos=2`, **`L=20` (uniforme en arco)**, `max_keyframes=24`, **`H_p=8`**, **`past_stride=3`**, `T=8`, `action_stride=1`, `T_exec=4`, `K=8` DDIM, `batch_size=64`, `steps_per_epoch=600`, `lr=3e-4`, `ema_decay=0.995`, `demo_dropout_prob=0.20`, `flight_state_flip_prob=0.10`, pre-caché $\phi_e$ demo activo, jitter $\hat{\tau}_{\text{live}} \in [-0.05, +0.05]$.
- **Comando Colab sugerido:**
  ```bash
  python3 -u src/uav_ip/scripts/icil/train_policy.py \
    --phase kinematic \
    --num-keyframes 20 --max-keyframes 24 \
    --num-past-poses 8 --past-stride 3 \
    --epochs 40 --steps-per-epoch 600 --batch-size 64 \
    --lr 3e-4 --eval-every 5 --val-episodes 30 \
    --run-name policy_kinematic_v2
  ```

### Tabla de Resultados *(Completar tras ejecutar)*

| Época | `loss` | `loss_trans` | `loss_rot` | `loss_fs` | `val_success` | `ADE` (m) | `FDE` (m) | `latency` (ms) | `elapsed` (s) | Notas |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| — | — | — | — | — | — | — | — | — | — | — |

### Criterios de Éxito Comparativos vs. Corrida #1
- Reducción drástica de tiempo por época (`~605 s` → objetivo `~90–150 s`).
- Eliminación de episodios atrapados en órbita infinita (`CON ORBIT`: `landed` `4/17` → objetivo `≥ 15/17`) y caída de `FDE` (`6.62 m` → objetivo `< 1.0 m`).
- Mejora de `val_success` en `SIN ORBIT` (`23.1%` en Ep 15 → objetivo `≥ 70%`) y global (`6.7–10.0%` en Ep 15 → objetivo para avanzar a `--phase coft`).
