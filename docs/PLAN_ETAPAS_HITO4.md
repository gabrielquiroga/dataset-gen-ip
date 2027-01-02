# Plan Paso a Paso de Implementación — Hito 4 (`uav_ip/icil`)

> **Documento fuente principal del Hito 4.** Diseñado para trabajar de forma secuencial, humana e incremental (etapa por etapa) y sobrevivir a compactaciones de contexto (`/compact`) sin perder decisiones, contratos de tensores ni criterios de verificación.

---

## 1. Metodología de Trabajo y Reglas del Proyecto

1. **Workflow humano e incremental:** Se avanza una etapa a la vez. Cada módulo debe ser compacto (~80–220 líneas por archivo), legible de arriba abajo y verificable de forma independiente antes de pasar a la etapa siguiente.
2. **Prioridad funcional primero, robustez después:** Primero aseguramos flujo extremo-a-extremo correcto y tests mínimos claros; mantenemos parametrización limpia en hiperparámetros clave (`L`, `T`, `action_stride`, `N_demos`, `M`, `K`, `T_exec`) sin sobre-ingeniería temprana.
3. **Rol de asistente vs. usuario:**
   - El asistente revisa el repositorio, diseña el código de la etapa actual, propone el código exacto y verifica resultados/errores.
   - **El asistente NO modifica archivos `.py` directamente** salvo pedido explícito: el usuario escribe o pega el código propuesto y ejecuta las pruebas en `~/venv_ip`.
   - El asistente sí mantiene actualizado este documento (`docs/PLAN_ETAPAS_HITO4.md`) al completar o ajustar una etapa.
4. **Protocolo para `/compact`:** Al terminar y verificar cada etapa:
   1. Actualizar la **Tabla Maestra de Progreso** (Sección 2) y anotar valores empíricos observados en la etapa recién terminada (por ejemplo: cotas del dataset, checkpoint generado, métricas de validación).
   2. Ejecutar `/compact`.
   3. En la nueva conversación, indicar simplemente: *"Leé `docs/PLAN_ETAPAS_HITO4.md` y sigamos con la Etapa N"*.
5. **Reglas arquitectónicas heredadas del repo:**
   - **Dependencia unidireccional:** Los módulos base de `uav_ip` nunca deben importar `torch`, `torch_geometric` ni `uav_ip.icil`. Todo el código ML vive en `src/uav_ip/uav_ip/icil/` y `src/uav_ip/scripts/icil/` y se ejecuta con `~/venv_ip/bin/python3`.
   - **Código exploratorio legado (`src/uav_ip/uav_ip/policy/`):** No importar ni reutilizar nada de `policy/`. La nueva implementación es 100% limpia en `icil/`. *(Nota de auditoría: en `policy/in_context_dataset.py` líneas 716–727 quedó un bug con extensiones `.txt` en `split_map` y una condición invertida `if split_file.is_file(): raise FileNotFoundError(...)`; evitarlo por completo en `icil/dataset.py`).*

---

## 2. Tabla Maestra de Progreso

| Etapa | Nombre | Archivos | Criterio de Verificación | Estado |
| :---: | :--- | :--- | :--- | :---: |
| **1** | Geometría $SE(3)$ 4-DoF, Keypoints, Flow y SVD | `src/uav_ip/uav_ip/icil/geometry.py`, `src/uav_ip/test/icil/test_geometry.py` | Round-trips `< 1e-5`, SVD 4-DoF exacto `< 1e-5`, invarianza $SE(3)$ | ✅ Completada |
| **2** | Cargador de Dataset, Splits JSON y Batching | `src/uav_ip/uav_ip/icil/dataset.py`, `src/uav_ip/test/icil/test_dataset.py` | Splits disjuntos JSON cargados, formas exactas, 0 NaNs, cotas medidas | ✅ Completada |
| **3** | Encoder de Escena $\phi_e$ + Pre-entrenamiento Ocupancia 3D | `src/uav_ip/uav_ip/icil/scene_encoder.py`, `src/uav_ip/scripts/icil/pretrain_scene_encoder.py`, `src/uav_ip/test/icil/test_scene_encoder.py` | Acc. validación > 90% + invarianza traslacional + `checkpoints/scene_encoder.pt` | ✅ Completada (`99.09% val_acc`) |
| **4** | Grafo Local Heterogéneo $\sigma$ (Escena Congelada + Estado UAV) | `src/uav_ip/uav_ip/icil/scene_encoder.py`, `src/uav_ip/test/icil/test_scene_encoder.py` | Forward/backward `(B, 6, d_model)` + acciones imaginadas; $\phi_e$ congelado, $\sigma$ con gradientes | ✅ Completada (`12 passed`) |
| **5** | Red de Política ($\varphi \to \psi$), Difusión DDPM/DDIM y Test Dorado | `src/uav_ip/uav_ip/icil/policy_net.py`, `src/uav_ip/test/icil/test_policy_net.py` | Overfit en 1 episodio + Test Context-Swap lateral invertido exitoso | ✅ Completada (`6 passed`) |
| **6** | Evaluador en Lazo Cerrado Cinemático + PCHIP 50 Hz | `src/uav_ip/uav_ip/icil/rollout_eval.py`, `src/uav_ip/test/icil/test_rollout_eval.py` | Oráculo `accepted` (`ADE=0.0`) + rollout del modelo overfiteado exitoso | ✅ Completada (`3 passed`) |
| **7** | Entrenamiento Completo (Kin + Co-FT SITL), Ablaciones y Piloto ROS 2 | `src/uav_ip/scripts/icil/train_policy.py`, `src/uav_ip/uav_ip/icil/instant_policy_pilot.py` | Val `Success >= 70%`, tabla de ablaciones (Tarea 4.5) y vuelo SITL | ⏳ Pendiente |

---

## 3. Mapa de Directorios y Módulos Objetivo

```text
src/uav_ip/
├── uav_ip/
│   └── icil/
│       ├── __init__.py
│       ├── geometry.py              # Etapa 1: Keypoints, SE(3) 4-DoF, incremental/acumulado, flow + SVD
│       ├── dataset.py               # Etapa 2: Splits JSON, L keyframes, horizonte T/stride, Tube Aug, collate
│       ├── scene_encoder.py         # Etapas 3-4: SinusoidalPosEmb3D, SceneEncoderPhi (phi_e), OccupancyDecoderPsi, LocalStateEncoderSigma (sigma)
│       ├── policy_net.py            # Etapa 5: ContextGraphPhi (varphi), ActionDenoisingGraphPsi (psi), DDPM loss, DDIM sampling
│       ├── rollout_eval.py          # Etapa 6: Lazo cerrado cinemático 10 Hz -> PCHIP 50 Hz -> validate_episode_data
│       └── instant_policy_pilot.py  # Etapa 7B: Nodo ROS 2 (hereda de BasePilot) para PX4 SITL + Gazebo
├── scripts/
│   └── icil/
│       ├── pretrain_scene_encoder.py # Etapa 3: Pre-entrenamiento de phi_e por ocupancia implícita 3D
│       ├── train_policy.py           # Etapa 7A: Pre-entrenamiento kinemático, co-fine-tuning SITL y ablaciones
│       └── eval_ablations.py         # Etapa 7A (opcional): Barrido de hiperparámetros M, L, T/T_exec, K, N_demos
└── test/
    └── icil/                         # Tests pytest por etapa (con pytest.importorskip("torch") para no romper suite ROS 2)
        ├── test_geometry.py          # Etapa 1
        ├── test_dataset.py           # Etapa 2
        ├── test_scene_encoder.py     # Etapas 3-4
        ├── test_policy_net.py        # Etapa 5 (Test Dorado + Context-Swap)
        └── test_rollout_eval.py      # Etapa 6
```

---

## 4. Decisiones Arquitectónicas Críticas y Errores a Evitar

1. **Backbone geométrico $\phi_e$ pre-entrenado y congelado (Tarea 4.2):**
   - La nube sintética de 2048 puntos (Horizontal FLU, unidades métricas físicas $s=1.0$) pasa por FPS + $k$-NN (PointNet++ / Set Abstraction) para producir $M$ tokens locales `(B, M, d_model)` con coordenadas centroides `(B, M, 3)`, aplicando el preescalado `scale=0.1` únicamente dentro de `SinusoidalPosEmb3D`.
   - Se pre-entrena con un decodificador residual $\psi_e$ mediante clasificación binaria de **ocupancia implícita 3D** sobre primitivas sintéticas del dominio UAV (`pole`, `square_gate`, `circular_gate`, `landing_pad`), y luego se congelan todos los pesos de $\phi_e$ (`requires_grad=False`, `eval()`). Evita intentar aprender geometría 3D desde cero usando solo la señal de difusión en pocas tareas.
2. **Nube completa sin filtrado de suelo ($Z$):**
   - **No** descartar puntos con `z_flu > -1.1` m (antes `-0.11` en escala `0.1`). El UAV necesita ver el suelo y el `landing_pad` en todo momento para descender y alinear aterrizaje.
3. **Splits estrictos desde JSON oficiales:**
   - Leer `datasets/<tipo>/splits/{train,val,held_out}_tasks.json` (mapeando `"test"` a `"held_out"`). Exigir existencia explícita (`if not split_file.is_file(): raise FileNotFoundError(...)`) para impedir fuga entre train/val/held_out.
4. **Invarianza $SE(3)$ estricta en entradas de red:**
   - **Nunca** pasar `live_pose_se3` global como entrada a $\sigma$, $\varphi$ o $\psi$, ni restar features manualmente (`ctx_x - live_x`).
   - Todas las observaciones locales viven en el marco Horizontal FLU del instante correspondiente, y la relación espacial entre nodos se expresa mediante coordenadas/aristas relativas codificadas con `SinusoidalPosEmb3D` (`Fourier(p_dst - p_src)`).
5. **Acciones incrementales $\delta T_k$, difusión desacoplada $[\Delta\mathbf{p}_t, \Delta\mathbf{p}_r]$ y sin parches ad-hoc:**
   - Representamos cada paso del horizonte $k=1\dots T$ como transformación incremental paso-a-paso $\delta T_k \in SE(3)$ 4-DoF ($T_k = T_{k-1} \cdot \delta T_k$).
   - **No** introducir multiplicadores `flow_scale=10` ni recortes duros `ActionBounds4DoF` en la salida. En su lugar, normalizar explícitamente las acciones en el espacio geométrico $[\Delta x, \Delta y, \Delta z, \Delta \psi]$ usando cotas físicas medidas en Etapa 2 antes de inyectar ruido DDPM, y decodificar flujo traslacional/rotacional con SVD 4-DoF exacto.
6. **Grafos heterogéneos reales con `TransformerConv`:**
   - Tanto $\sigma$ como $\varphi$ y $\psi$ usan `torch_geometric.nn.TransformerConv` con `edge_attr` Fourier de desplazamientos 3D entre nodos conectados, sin splits manuales `Key/Value`.
7. **Aterrizaje honesto en evaluación (`rollout_eval.py`):**
   - Cuando $\hat{s}_k < 0.5$ (`flight_state`), fijar comando horizontal en la posición actual `(curr_x, curr_y)` mientras se desciende verticalmente, sin leer nunca `landing` de `waypoints.yaml` para corregir $(x, y)$.
8. **Generalización limpia de hiperparámetros y búsqueda de grilla:**
   - Parametrizar todos los hiperparámetros de arquitectura y entrenamiento sin valores cableados, usando como configuración base por defecto: `M=32`, `L=10` (también compatible con `'adaptive'`), `T=8`, `action_stride=1`, `T_exec=4`, `N_demos=2` y `K=8` pasos DDIM, de modo que sea directo variar dimensiones o ejecutar búsqueda de grilla en Etapa 7.
9. **Escala física SI ($s=1.0$) en geometría/datos y factor `0.1` encapsulado en `SinusoidalPosEmb3D`:**
   - **Completado antes de Etapa 2:** Se migró todo el pipeline de datos, `HeteroData`, sensores, evaluación y `geometry.py` a unidades físicas reales en metros (`DEFAULT_SCALE_FACTOR = 1.0`), encapsulando el factor `0.1` exclusivamente dentro de las representaciones de frecuencia de Fourier (`SinusoidalPosEmb3D(dim, scale=0.1)` en Etapa 3) para evitar aliasing periódico sin deformar coordenadas métricas, radios $k$-NN ni keypoints.
10. **Pruebas unitarias separadas en `src/uav_ip/test/icil/`:**
    - Las verificaciones de cada etapa se escriben en módulos dedicados `src/uav_ip/test/icil/test_*.py` ejecutables con `pytest` en `~/venv_ip`, evitando dejar bloques `if __name__ == "__main__":` dentro de los módulos productivos de `uav_ip/icil/` y protegiendo la importación de `torch` con `pytest.importorskip("torch")`.

---

## 5. Detalle de Etapas

### Etapa 1 — Geometría $SE(3)$ 4-DoF, Keypoints, Flow y SVD (`geometry.py`)

**Objetivo:** Implementar en PyTorch puro (sin NumPy, sin `torch_geometric`, sin dependencias de dataset) toda la aritmética rígida 4-DoF en unidades físicas reales (metros y radianes, `DEFAULT_SCALE_FACTOR = 1.0`), las transformaciones entre pose acumulada e incremental, el flujo desacoplado $[\Delta\mathbf{p}_t, \Delta\mathbf{p}_r]$ y el alineamiento cerrado SVD/Kabsch 4-DoF.

**Estado actual en código:** Implementado y verificado mediante tests unitarios en `src/uav_ip/uav_ip/icil/geometry.py` y `src/uav_ip/test/icil/test_geometry.py` (`DEFAULT_SCALE_FACTOR = 1.0`).

**Contrato de funciones implementado (`src/uav_ip/uav_ip/icil/geometry.py`):**
- Constantes: `DEFAULT_SCALE_FACTOR = 1.0`, `DEFAULT_ARM_LENGTH_M = 0.25`, `DEFAULT_Z_HEIGHT_M = 0.15`.
- `get_uav_keypoints(scale_factor, arm_length, z_height, device, dtype) -> (6, 3)`: 6 keypoints canónicos en Horizontal FLU `[Centro, +X, -X, +Y, -Y, +Z]` escalados por `scale_factor`.
- `wrap_angle(angle) -> Tensor`: envuelve ángulos en radianes mediante `atan2(sin, cos)`.
- `vec4_to_se3(vec4) -> (..., 4, 4)` y `se3_to_vec4(T) -> (..., 4)`: conversión exacta entre `[dx, dy, dz, yaw]` y matrices homogéneas 4-DoF $R_z(\psi)$.
- `invert_se3(T) -> (..., 4, 4)`: inversa analítica rígida $\begin{bmatrix}R^T & -R^T t \\ 0 & 1\end{bmatrix}$.
- `cumulative_to_incremental(action_se3)` y `incremental_to_cumulative(delta_se3)` sobre eje `-3` (`H`):
  - $T_{EA}^{(t, 0)} = I_4$, $T_{EA}^{(t, k)} = \delta T_1 \cdots \delta T_k$ y $\delta T_k = (T_{EA}^{k-1})^{-1} T_{EA}^k$.
- `transform_keypoints(T, keypoints=None) -> (..., 6, 3)`: transforma `keypoints` con matrices $T$ de forma `(..., 4, 4)`.
- `compute_keypoint_flow(T_curr, T_target, keypoints=None) -> (..., 6, 6)`: retorna `[dp_t, dp_r]` concatenados en el último eje:
  - $\Delta\mathbf{p}_t = t_{\text{target}} - t_{\text{curr}}$ (expandido a los 6 puntos).
  - $\Delta\mathbf{p}_r = (R_{\text{target}} - R_{\text{curr}}) p_g^i$ (rotación alrededor del CoM).
- `align_keypoints_svd_4dof(p_src, p_dst) -> (..., 4, 4)`: proyección cerrada Kabsch/Procrustes en `float64` restringida a 4-DoF ($R_z(\psi), \mathbf{t}$).
- `apply_flow_and_svd(T_curr, flow, keypoints=None, step_scale=1.0) -> (..., 4, 4)`: suma $\Delta\mathbf{p}_t + \Delta\mathbf{p}_r$ escalado por `step_scale` sobre `transform_keypoints(T_curr, keypoints)` y recupera la matriz destino mediante `align_keypoints_svd_4dof(keypoints, p_dst)`.

**Test unitario separado (`src/uav_ip/test/icil/test_geometry.py`):**

```python
"""Pruebas unitarias de Etapa 1: geometria SE(3) 4-DoF, flujo desacoplado y SVD."""

from pathlib import Path
import sys

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = PKG_ROOT.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

torch = pytest.importorskip("torch")

from uav_ip.icil.geometry import (  # noqa: E402
    DEFAULT_ARM_LENGTH_M,
    DEFAULT_SCALE_FACTOR,
    DEFAULT_Z_HEIGHT_M,
    align_keypoints_svd_4dof,
    apply_flow_and_svd,
    compute_keypoint_flow,
    cumulative_to_incremental,
    get_uav_keypoints,
    incremental_to_cumulative,
    invert_se3,
    se3_to_vec4,
    transform_keypoints,
    vec4_to_se3,
    wrap_angle,
)


def test_canonical_keypoints_shape_and_values() -> None:
    kp = get_uav_keypoints()
    assert kp.shape == (6, 3)
    arm = DEFAULT_ARM_LENGTH_M * DEFAULT_SCALE_FACTOR
    z_up = DEFAULT_Z_HEIGHT_M * DEFAULT_SCALE_FACTOR
    assert torch.allclose(kp[0], torch.zeros(3))
    assert torch.isclose(kp[1, 0], torch.tensor(arm))
    assert torch.isclose(kp[2, 0], torch.tensor(-arm))
    assert torch.isclose(kp[3, 1], torch.tensor(arm))
    assert torch.isclose(kp[4, 1], torch.tensor(-arm))
    assert torch.isclose(kp[5, 2], torch.tensor(z_up))


def test_vec4_se3_and_inverse_roundtrip() -> None:
    torch.manual_seed(42)
    vec = torch.empty((16, 8, 4)).uniform_(-5.0, 5.0)
    vec[..., 3] = torch.empty((16, 8)).uniform_(-torch.pi, torch.pi)
    T = vec4_to_se3(vec)
    vec_rec = se3_to_vec4(T)

    assert (vec[..., :3] - vec_rec[..., :3]).abs().max().item() < 1e-6
    assert wrap_angle(vec[..., 3] - vec_rec[..., 3]).abs().max().item() < 1e-6
    assert (torch.matmul(T, invert_se3(T)) - torch.eye(4)).abs().max().item() < 1e-6


def test_cumulative_incremental_roundtrip() -> None:
    pt_file = REPO_ROOT / "datasets/kinematic/task_0000/episode_00/heterodata.pt"
    if pt_file.is_file():
        data = torch.load(pt_file, map_location="cpu", weights_only=False)
        action_se3 = data["agent"].action_se3.to(torch.float32)
    else:
        torch.manual_seed(7)
        action_se3 = vec4_to_se3(torch.randn(50, 8, 4) * 0.05)

    deltas = cumulative_to_incremental(action_se3)
    reconstructed = incremental_to_cumulative(deltas)
    err_cum_m = (reconstructed[..., :3, 3] - action_se3[..., :3, 3]).abs().max().item() / DEFAULT_SCALE_FACTOR
    assert err_cum_m < 1e-5


def test_decoupled_flow_and_svd_4dof() -> None:
    torch.manual_seed(123)
    kp = get_uav_keypoints()
    T_curr = vec4_to_se3(torch.randn(32, 8, 4) * torch.tensor([3.0, 3.0, 1.5, 2.5]))
    T_target = vec4_to_se3(torch.randn(32, 8, 4) * torch.tensor([3.0, 3.0, 1.5, 2.5]))

    flow = compute_keypoint_flow(T_curr, T_target, kp)
    assert flow.shape == (32, 8, 6, 6)
    T_svd = apply_flow_and_svd(T_curr, flow, kp, step_scale=1.0)

    v_orig = se3_to_vec4(T_target)
    v_svd = se3_to_vec4(T_svd)
    err_pos_m = (v_svd[..., :3] - v_orig[..., :3]).abs().max().item() / DEFAULT_SCALE_FACTOR
    err_yaw_rad = wrap_angle(v_svd[..., 3] - v_orig[..., 3]).abs().max().item()
    assert err_pos_m < 1e-5
    assert err_yaw_rad < 1e-5


def test_svd_4dof_se3_equivariance() -> None:
    torch.manual_seed(99)
    kp = get_uav_keypoints()
    T_0 = vec4_to_se3(torch.randn(16, 4) * torch.tensor([2.0, 2.0, 1.0, 2.0]))
    T_1 = vec4_to_se3(torch.randn(16, 4) * torch.tensor([2.0, 2.0, 1.0, 2.0]))
    p0 = transform_keypoints(T_0, kp)
    p1 = transform_keypoints(T_1, kp)

    T_corr = align_keypoints_svd_4dof(p0, p1)
    G = vec4_to_se3(torch.tensor([1.2, -0.7, 0.3, 2.1]))
    T_corr_G = align_keypoints_svd_4dof(transform_keypoints(G, p0), transform_keypoints(G, p1))
    expected = torch.matmul(G, torch.matmul(T_corr, invert_se3(G)))
    assert (T_corr_G - expected).abs().max().item() < 1e-5
```

**Verificación rápida Etapa 1:**
```bash
~/venv_ip/bin/pytest src/uav_ip/test/icil/test_geometry.py -v
```
**Criterio de éxito:** Todos los tests en verde (`5 passed`) con errores geométricos `< 1e-5`.

---

### Etapa 2 — Dataset, Splits JSON, Keyframes y Horizonte (`dataset.py`)

**Objetivo:** Cargar episodios `heterodata.pt` de `datasets/kinematic/` y `datasets/sitl/` respetando estrictamente los splits JSON, seleccionar `L` keyframes (fijo o `'adaptive'`), recomputar horizontes con `(T, action_stride)` en formato incremental $\delta T_k$, y producir batches listos para el entrenamiento e inferencia.

**Estado actual en código:** Implementado y verificado por el usuario en `~/venv_ip` en `src/uav_ip/uav_ip/icil/dataset.py` y `src/uav_ip/test/icil/test_dataset.py`.

**Esquema de splits verificado:**
- Ubicación: `datasets/<kinematic|sitl>/splits/{train,val,held_out}_tasks.json` (mapear `"test"` $\to$ `"held_out"`).
- Estructura JSON observada: `{"tasks": [...], "signatures": [...]}`.
- Datasets actuales en disco: `datasets/kinematic/` (200 tareas, 1000 episodios: 140 train, 30 val, 30 held_out) y `datasets/sitl/` (12 tareas, 60 episodios).

**Funcionalidad a implementar:**
1. Lectura estricta de `splits/{split}_tasks.json` (error explícito si falta el archivo; cero fallback silencioso).
2. Al empezar Etapa 2: inspeccionar la estructura exacta de campos dentro de `datasets/kinematic/task_0000/episode_00/heterodata.pt` (generada en `bag_to_heterodata.py` líneas 1581–1672) para confirmar cada clave del `HeteroData` sin suposiciones.
3. Selector de keyframes parametrizado:
   - `num_keyframes: int | str = 10` (si es entero, re-muestrea/selecciona $L$ frames clave; si es `'adaptive'`, usa extracción adaptativa y devuelve `demo_mask` para padding hasta $L_{\max}$).
4. Recomputación del horizonte futuro a partir de la trayectoria de poses y estados de vuelo:
   - Parametrizable por `horizon: int = 8` (`T`) y `action_stride: int = 1`.
   - Convierte acciones a pasos incrementales $\delta T_k \in SE(3)$ 4-DoF usando `geometry.py`.
   - Soporte uniforme para muestras nominales y muestras de `Tube Augmentation` ($\gamma = 0.70$).
5. `InContextDataset` + `collate_icil_batch`:
   - Muestrea $N_{\text{demos}}$ demostraciones aceptadas del mismo task (excluyendo la trayectoria query cuando sea posible o evitando fuga de índice).
   - Contrato de salida por batch (`dict[str, Tensor]`):
     - `live_cloud`: `(B, 2048, 3)`
     - `live_vel_flu`: `(B, 3)`
     - `live_flight_state`: `(B, 1)`
     - `demo_clouds`: `(B, N_demos, L, 2048, 3)`
     - `demo_poses_se3`: `(B, N_demos, L, 4, 4)` (en marco del episodio demo para obtener transformaciones relativas entre keyframes de esa demo; nunca mezcladas en marco global con `live`)
     - `demo_vel_flu`: `(B, N_demos, L, 3)`
     - `demo_flight_state`: `(B, N_demos, L, 1)`
     - `demo_mask`: `(B, N_demos, L)` booleana (`True` en keyframes válidos)
     - `gt_delta_se3`: `(B, T, 4, 4)` (acciones incrementales $\delta T_k$)
     - `gt_flight_state`: `(B, T, 1)`
     - `action_valid_mask`: `(B, T)` booleana

**Verificación rápida Etapa 2:**
- Verificar 0 intersección entre `train`, `val` y `held_out` task IDs.
- Medir y registrar en este documento los percentiles (99%, max) de $\|\Delta\mathbf{p}\|_t$ y $|\Delta\psi|$ de $\delta T_k$ en `kinematic` y `sitl` para calibrar las escalas de ruido DDPM en Etapa 5.
- Confirmar 0 `NaN`/`Inf` y formas exactas tras `DataLoader(..., collate_fn=collate_icil_batch)`.

**Estadísticas físicas medidas de $\delta T_k$ (`split='train'`, `stride=1`, `T=8`, `include_aug=True`, unidades SI $s=1.0$):**

| Dominio | Pasos válidos | $\|\Delta\mathbf{p}_t\|_2$ p99 / max | $|\Delta x|$ p99 / max | $|\Delta y|$ p99 / max | $|\Delta z|$ p99 / max | $|\Delta\psi|$ p99 / max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sitl`** | 78,723 | 0.4481 m / 0.5939 m | 0.3796 m / 0.5925 m | 0.3301 m / 0.5267 m | 0.1826 m / 0.3688 m | 0.2718 rad / 0.3435 rad |
| **`kinematic`** | 1,926,108 | 0.2374 m / 0.3969 m | 0.2068 m / 0.3653 m | 0.1832 m / 0.3659 m | 0.1440 m / 0.3588 m | 0.1902 rad / 0.9855 rad |

- **Calibración derivada para Etapa 5 (DDPM):** A partir de estos rangos reales ($\Delta t = 0.1\text{ s}$ con Tube Augmentation incluido), las acciones incrementales $[\Delta x, \Delta y, \Delta z, \Delta\psi]$ quedan acotadas de forma natural dentro de $\approx [-0.60, 0.60]\text{ m}$ en XY, $\approx [-0.40, 0.40]\text{ m}$ en Z y $\approx [-0.50, 0.50]\text{ rad}$ en el percentil 99–100%, permitiendo definir una escala de normalización parametrizable por eje (p. ej. `[0.60, 0.60, 0.40, 0.50]`) antes de inyectar ruido gaussiano $\mathcal{N}(0, I)$.

---

### Etapa 3 — Encoder de Escena $\phi_e$ y Pre-entrenamiento por Ocupancia 3D

**Objetivo (Tarea 4.2 de `PLAN_IMPLEMENTACION.md`):** Construir la primera mitad de `src/uav_ip/uav_ip/icil/scene_encoder.py` junto con `src/uav_ip/scripts/icil/pretrain_scene_encoder.py`, pre-entrenar el extractor local 3D $\phi_e$ mediante predicción de ocupancia implícita sobre geometrías sintéticas del dominio UAV, y guardar un checkpoint listo para cargarse congelado.

**Estado actual en código:** Implementado y verificado por el usuario en `~/venv_ip` en `src/uav_ip/uav_ip/icil/scene_encoder.py`, `src/uav_ip/scripts/icil/pretrain_scene_encoder.py` y `src/uav_ip/test/icil/test_scene_encoder.py`.

**Componentes:**
1. `SinusoidalPosEmb3D(dim=None, scale=0.1, num_freqs=10)`: codificación de Fourier 3D diádica estilo NeRF / *Instant Policy* (§3.2 y Apéndice A): $[\sin(2^k \pi \cdot s_{\text{emb}} \Delta\mathbf{p}), \cos(2^k \pi \cdot s_{\text{emb}} \Delta\mathbf{p})]_{k=0}^{9}$ (`60` dims puras si `dim=None`, o proyectadas a `dim`), cubriendo desde semiperíodo $10.0\text{ m}$ ($k=0$, sin aliasing en el alcance LiDAR) hasta $1.95\text{ cm}$ ($k=9$, alta resolución sub-métrica).
2. Utilidades FPS (*Farthest Point Sampling*) + $k$-NN local en PyTorch puro sobre la **nube completa** de 2048 puntos (sin recorte en $Z$).
3. `SceneEncoderPhi` ($\phi_e$, **estrictamente invariante a traslación**):
   - Arquitectura tipo PointNet++ Set Abstraction (2 niveles jerárquicos de agrupación local FPS + MLP + max-pooling sin inyectar coordenadas absolutas de centroides):
     - Entrada: nube `(B, 2048, 3)`.
     - Salida: `centroids` `(B, M, 3)` y descriptores puramente locales `features` `(B, M, d_model)` (con $M \in \{16, 32, 64\}$ configurable).
4. `OccupancyDecoderPsi` ($\psi_e$, solo para pre-entrenamiento):
   - Recibe `centroids`, `features` y puntos query 3D `q_pts` `(B, Q, 3)`.
   - Interpola / agrega features de los $k$ centroides más cercanos ponderados por `SinusoidalPosEmb3D(q_pts - c_j)` y pasa por un MLP residual para predecir probabilidad de ocupancia `logit` `(B, Q, 1)`.
5. Generador de primitivas 3D sintéticas (`pole`, `square_gate`, `circular_gate`, `landing_pad` muestreado en cara superior y 4 laterales; combinaciones de 1–4 objetos en radio $\le 8.5\text{ m}$ y $z \in [-2.4, 2.0]\text{ m}$ en escala física $s=1.0$) + muestreo balanceado de puntos query (`BCEWithLogitsLoss`).

**Verificación rápida Etapa 3:**
- Entrenar $\phi_e + \psi_e$ en `pretrain_scene_encoder.py` hasta superar **90% de accuracy** en validación de ocupancia y verificar invarianza traslacional estricta de $\phi_e$ (`< 1e-4`).
- Guardar `checkpoints/scene_encoder.pt` incluyendo hiperparámetros (`M`, `d_model`, `pos_scale`, `num_freqs`) y su historial en `checkpoints/scene_encoder_history.csv`.
- **Métricas empíricas medidas (`epochs=25`, `steps_per_epoch=40`, `CPU`, `M=32`, `d_model=128`, `pos_scale=0.1`, `num_freqs=10`):**
  - Tras alinear el espectro a Fourier NeRF diádico y eliminar `centroid_pos_emb` (commit `b266786`), el desempeño saltó de `92.79%` (`val_loss=0.1791`) a **`best_val_acc = 99.09%`** y **`best_val_loss = 0.0264`** (épocas 23–25, con `train_acc = 98.95%` vs `val_acc = 99.08%`, sin sobreajuste).

---

### Etapa 4 — Grafo Local Heterogéneo $\sigma$: Fusión Escena Congelada + Estado UAV

**Objetivo:** Completar la segunda mitad de `src/uav_ip/uav_ip/icil/scene_encoder.py` implementando `_HeteroSigmaLayer` y `LocalStateEncoderSigma` ($\sigma$), que conecta los $M$ centroides geométricos congelados de $\phi_e$ con los 6 keypoints canónicos del UAV mediante un grafo heterogéneo con pesos separados por tipo de arista (*Instant Policy*, Fig. 2 izq., Apéndices C y H).

**Estado actual en código:** Implementado y verificado por el usuario en `~/venv_ip` en `src/uav_ip/uav_ip/icil/scene_encoder.py` y `src/uav_ip/test/icil/test_scene_encoder.py` (`12 passed`).

**Contrato de `LocalStateEncoderSigma`:**
- Entradas de `forward`:
  - `scene_centroids`: `(B, M, 3)` y `scene_feats`: `(B, M, d_model)` (de $\phi_e$ congelado en `eval()` y `torch.no_grad()`).
  - `vel_flu`: `(B, 3)` y `flight_state`: `(B, 1)`.
- Arquitectura (`_HeteroSigmaLayer`, 2 capas con `torch_geometric.nn.TransformerConv`, `beta=True`, `edge_dim=60`):
  1. Inicializa los 6 keypoints canónicos combinando `kp_id_emb` (`nn.Embedding(6, d_model)`), `kp_pos_proj(SinusoidalPosEmb3D(kp_xyz))` y `state_mlp([vel_flu, flight_state])`.
  2. Paso de mensajes heterogéneo con pesos independientes y atributos de arista `SinusoidalPosEmb3D(p_dst - p_src)` (`60` dims NeRF):
     - `('scene', 'to', 'scene')`: $k$-NN espacial ($k=8$) en capas intermedias (`update_scene=True` salvo en la capa final para no dejar pesos sin gradiente).
     - `('scene', 'to', 'uav')`: grafo bipartito completo $M \to 6$.
     - `('uav', 'to', 'uav')`: grafo completo dirigido $6 \to 6$ sin auto-lazos ($30$ aristas).
  3. Suma de mensajes hacia `uav` + residual + `LayerNorm` + FFN $\to$ salida `(B, 6, d_model)`.
- Helpers integrados:
  - `encode_observation(scene_encoder, cloud, vel_flu, flight_state) -> (kp_feats, centroids, scene_feats)`.
  - `encode_demo_sequence(scene_encoder, demo_clouds, demo_vel_flu, demo_flight_state, demo_mask=None, chunk_size=64) -> (B, N_demos, L, 6, d_model)` (saltea padding `False` dejando ceros exactos).
  - `encode_imagined_actions(scene_centroids, scene_feats, action_cum_se3, action_vel_flu, action_flight_state) -> (B, T, 6, d_model)` (proyecta centroides al marco Horizontal FLU de cada pose futura candidata mediante $T_{EA}^{-1} \mathbf{c}_i$, preparando $\sigma(\mathcal{G}_l^a)$ según Ec. 6 de *Instant Policy*).

**Verificación rápida Etapa 4:**
- Tests unitarios e integración con batch real de `InContextDataset` + `checkpoints/scene_encoder.pt` (`test_scene_encoder.py`, `12 passed`).
- Verificado que el 100% de parámetros de $\phi_e$ mantienen `requires_grad == False` y `.grad is None`, mientras el 100% de parámetros de $\sigma$ (`conv_s2s`, `conv_s2u`, `conv_u2u`, etc.) reciben gradientes finitos no nulos.

---

### Etapa 5 — Red de Política ($\varphi \to \psi$), Difusión DDPM/DDIM y Test Dorado (`policy_net.py`)

**Objetivo:** Implementar el núcleo In-Context Graph Diffusion siguiendo el paper *Instant Policy* (§3.2–3.4, Apéndices B, C, E y H): grafo de contexto heterogéneo $\varphi$, grafo de denoising de acción $\psi$ con acciones imaginadas $\sigma(\mathcal{G}_l^a)$ (Ec. 6), entrenamiento DDPM con normalización independiente de flujo traslacional/rotacional y muestreo rápido DDIM en $K$ pasos.

**Estado actual en código:** Implementado y verificado en `~/venv_ip` en `src/uav_ip/uav_ip/icil/policy_net.py` y `src/uav_ip/test/icil/test_policy_net.py` (`6 passed`, `27/27 passed` en `src/uav_ip/test/icil/`). Incluye clamping `[-1, 1]` de acciones ruidosas DDPM/DDIM (Apéndice E), aristas `demo -> live` 1-a-1 homólogas (`k -> k`) en $\varphi$ (§3.2), aristas en marco local FLU + salto incremental `delta_raw` en $\psi$, decodificación de flujo sobre los 6 slots canónicos ordenados del cuerpo rígido (traslación pura CoM `(B, T, 1, 3)` + rotación `(B, T, 6, 3)`) y pérdida L1 balanceada 4-DoF.

**Componentes:**
1. **`ContextGraphPhi` ($\varphi$):**
   - Toma las $N_{\text{demos}} \times L$ observaciones pasadas por $\sigma$ (`(B, N_demos, L, 6, d_model)`), sus poses dentro de cada demostración y `demo_mask`.
   - Usa capas heterogéneas con **pesos separados por tipo de arista** (`TransformerConv`, Apéndice H):
     - Aristas temporales intra-demo (`l <-> l+1`) e intra-frame (`6 <-> 6`) con posiciones relativas invariantes $SE(3)$ mediante `T_rel = inv(T_l) @ T_{l'}` y `SinusoidalPosEmb3D`.
     - Aristas de atención cruzada `demo -> live` (sin restar coordenadas globales entre mundos distintos, emparejando puramente los embeddings $\sigma$ contextualizados hacia los 6 nodos `live` como cuello de botella).
   - Método `encode_context(...)` desacoplado para cachear las representaciones de las demos durante el rollout cerrado (Etapas 6 y 7).
2. **`ActionDenoisingGraphPsi` ($\psi$):**
   - Nodos: los 6 nodos `live` (cuello de botella $\sigma + \varphi$) + los $T \times 6$ nodos de acciones futuras ruidosas inicializados mediante **`sigma.encode_imagined_actions(...)`** ($\sigma(\mathcal{G}_l^a)$, Ec. 6 del paper) para que cada pose candidata $T_{\text{noisy}, k}$ perciba directamente la escena 3D a su alrededor.
   - Condicionamiento en paso de difusión $t_{\text{diff}}$ (embedding sinusoidal) y en estado de vuelo ruidoso.
   - Aristas heterogéneas con pesos separados (`live -> action`, `action_k <-> action_{k+1}`, `action_intra`) con `SinusoidalPosEmb3D(p_dst - p_src)` en el marco `live` actual.
   - Cabeza MLP con GELU prediciendo:
     - Flujo traslacional normalizado $\Delta\hat{\mathbf{p}}_t$ `(B, T, 6, 3)`
     - Flujo rotacional normalizado $\Delta\hat{\mathbf{p}}_r$ `(B, T, 6, 3)`
     - Logit de estado de vuelo $\hat{s}$ `(B, T, 1)` (promedio sobre los 6 nodos de cada paso $k$).
3. **Difusión DDPM (entrenamiento) y DDIM (inferencia):**
   - Perturbación controlada de acciones incrementales $\delta T_k$ en espacio 4-DoF normalizado usando las cotas empíricas medidas en Etapa 2 (escala parametrizable por eje, base `[0.60, 0.60, 0.40, 0.50]` acorde a `sitl`/`kinematic` p99–max) $\to$ cálculo del flujo objetivo exacto mediante `geometry.compute_keypoint_flow`.
   - **Normalización independiente** de $\Delta\mathbf{p}_t$ y $\Delta\mathbf{p}_r$ a $[-1, 1]$ (Apéndice E, p. 17) antes de la pérdida L1/MSE para evitar que la traslación ($\sim 0.60\text{ m}$) opaque a la rotación ($\sim 0.12\text{ m}$ en punta de brazo de $0.25\text{ m}$), más BCE en `flight_state` respetando `action_valid_mask`.
   - Muestreo DDIM en $K \in \{4, 8, 10\}$ pasos aplicando Ec. (4)–(5) y `geometry.align_keypoints_svd_4dof` sin clipping artificial.
   - En entrenamiento: `AdamW` conservador + warmup + `clip_grad_norm` y soporte para dropout aleatorio de demos en `demo_mask` (Sec. 4, p. 6).

**Verificación rápida Etapa 5 ("Test Dorado"):**
1. **Overfit 1 episodio (~150–300 pasos):** Entrenar `policy_net` sobre las muestras de un solo episodio (`batch_size` pequeño en `~/venv_ip`) verificando caída limpia de loss y error de trayectoria predicha vs GT cercano a 0.
2. **Test Context-Swap (signo lateral):** Pasar exactamente el mismo `live_cloud` + `live_state`, cambiando únicamente las demos de contexto entre una tarea de "rodear por izquierda" y su tarea espejada "rodear por derecha". Verificar que $\Delta y$ / $\Delta \psi$ predichos invierten su signo coherentemente.

---

### Etapa 6 — Evaluador en Lazo Cerrado Cinemático (`rollout_eval.py`)

**Objetivo:** Validar la política prediciendo en lazo cerrado a $10\text{ Hz}$ sin acceso privilegiado a la referencia ni a `waypoints.yaml`.

**Estado actual en código:** Implementado y verificado en `~/venv_ip` en `src/uav_ip/uav_ip/icil/rollout_eval.py` y `src/uav_ip/test/icil/test_rollout_eval.py` (`3 passed`, suite ICIL `30/30 passed`).

**Flujo del simulador cinemático:**
1. Inicializar en pose inicial del episodio; pre-calcular contexto `encode_context(demos)` una única vez al comienzo del episodio.
2. En cada ciclo de inferencia (cada `T_exec` pasos de $0.1\text{ s}$):
   - Generar nube sintética actual con `SyntheticLidarGenerator(r_max=10.0, scale_factor=1.0, target_points=2048)` en la pose actual.
   - Ejecutar `predict_actions(..., num_ddim_steps=K)` para obtener $T$ pasos incrementales $\delta T_1 \dots \delta T_T$ y estados $\hat{s}_1 \dots \hat{s}_T$.
   - Avanzar ejecutando los primeros `T_exec` pasos (`T_exec <= T`), acumulando pose en mundo ENU en metros (`scale_factor=1.0`) y estimando `vel_flu`.
   - **Aterrizaje honesto:** Si $\hat{s}_k < 0.5$, mantener $(x, y)$ en la posición actual `(curr_x, curr_y)` mientras desciende hacia $z \le z_{\text{landing}}$; detener al detectar aterrizaje o alcanzar tiempo máximo.
3. Interpolar la trayectoria cerrada resultante a $50\text{ Hz}$ mediante PCHIP y evaluar con `uav_ip.validate_episode.validate_episode_data(...)`.

**Verificación rápida Etapa 6:**
- Modo Oráculo (reemplazando la red por la trayectoria GT): `ADE = 0.0` y `validation_status == 'accepted'`.
- Rollout cerrado del checkpoint sobre-ajustado en el Test Dorado de Etapa 5: episodio `accepted` en su tarea correspondiente.

---

### Etapa 7 — Entrenamiento Real, Ablaciones (Tarea 4.5) y Piloto ROS 2

#### Subetapa 7A — `scripts/icil/train_policy.py` (y `eval_ablations.py`)
1. **Fase 1 (Pre-entrenamiento Kinemático):** Entrenar sobre `datasets/kinematic/splits/train_tasks.json` (con `Tube Augmentation`), evaluando periódicamente con `rollout_eval.py` sobre `val_tasks.json` (objetivo: `Success >= 70%`).
2. **Fase 2 (Co-Fine-Tuning Sim2Real 50/50):** Combinar batches 50% `kinematic` / 50% `sitl` (`splits/train_tasks.json`), midiendo generalización en `datasets/sitl/splits/held_out_tasks.json` y `datasets/kinematic/splits/held_out_tasks.json`.
3. **Grilla de ablaciones (Tarea 4.5 de `PLAN_IMPLEMENTACION.md`):**
   - Densidad de tokens $\phi_e$: `M` $\in \{16, 32, 64\}$
   - Keyframes de contexto: `L=10` fijo vs `'adaptive'`
   - Horizonte / chunk ejecutado: `(T=8, T_exec=4)` vs variantes
   - Pasos DDIM y latencia CPU: `K` $\in \{4, 8, 10\}$
   - Número de demostraciones en contexto: `N_demos` $\in \{1, 2, 4\}$

#### Subetapa 7B — `uav_ip/icil/instant_policy_pilot.py`
- Nodo ROS 2 que hereda de `uav_ip.base_pilot.BasePilot`.
- Carga `scene_encoder.pt` congelado + checkpoint de política entrenada.
- Mantiene buffer de odometría/nube sintética (o LiDAR en vivo cuando corresponda), ejecuta `encode_context()` al inicializar la misión y corre `predict_actions()` en lazo cerrado contra PX4 SITL + Gazebo (`gz_x500`) enviando setpoints en tiempo real.

---

## 6. Registro de Avances y Hallazgos por Etapa

*(Se irá completando al finalizar y verificar cada etapa, antes de ejecutar `/compact`.)*

- **Etapa 1:** `src/uav_ip/uav_ip/icil/geometry.py` y `src/uav_ip/test/icil/test_geometry.py` implementados y verificados (`DEFAULT_SCALE_FACTOR = 1.0`, metros reales).
  - **Decisiones confirmadas:**
    1. Tests unitarios separados por etapa en `src/uav_ip/test/icil/test_*.py` (`pytest.importorskip("torch")`).
    2. Hiperparámetros por defecto acordados y parametrizables para futura búsqueda de grilla: `M=32`, `L=10`, `T=8`, `action_stride=1`, `T_exec=4`, `N_demos=2`, `K=8`.
    3. Factor de escala `0.1` encapsulado exclusivamente dentro de `SinusoidalPosEmb3D(scale=0.1)` (Etapa 3); todo el pipeline de datos (`HeteroData`), sensores, `geometry.py` y evaluación operan en unidades físicas SI (`scale_factor=1.0`, metros y radianes).
- **Etapa 2:** `src/uav_ip/uav_ip/icil/dataset.py` y `src/uav_ip/test/icil/test_dataset.py` implementados y verificados en `~/venv_ip` (con estadísticas de `sitl` y `kinematic` reportadas abajo). En commit `b266786` se añadió `flight_state_flip_prob` (Apéndice E de *Instant Policy*) para evitar sobreajuste del estado binario de vuelo.
  - Cotas físicas medidas de $\delta T_k$ (`train`, `stride=1`, `T=8`, `include_aug=True`, unidades SI $s=1.0$):
    - `sitl` (`78,723` pasos): `trans_norm` p99=`0.4481 m` / max=`0.5939 m` (`dx_max=0.5925 m`, `dy_max=0.5267 m`, `dz_max=0.3688 m`); `|dyaw|` p99=`0.2718 rad` ($\approx 15.57^\circ$) / max=`0.3435 rad` ($\approx 19.68^\circ$).
    - `kinematic` (`1,926,108` pasos): `trans_norm` p99=`0.2374 m` / max=`0.3969 m` (`dx_max=0.3653 m`, `dy_max=0.3659 m`, `dz_max=0.3588 m`); `|dyaw|` p99=`0.1902 rad` ($\approx 10.90^\circ$) / max=`0.9855 rad` ($\approx 56.47^\circ$).
- **Etapa 3:** Primera mitad de `src/uav_ip/uav_ip/icil/scene_encoder.py` (`SinusoidalPosEmb3D` diádico NeRF con 10 octavas y `scale=0.1`, FPS/$k$-NN, `SceneEncoderPhi` estrictamente invariante a traslación, `OccupancyDecoderPsi`, `load_pretrained_scene_encoder`) y `src/uav_ip/scripts/icil/pretrain_scene_encoder.py`.
  - Checkpoint `checkpoints/scene_encoder.pt` re-entrenado tras la auditoría (commit `b266786`, `M=32`, `d_model=128`, `pos_scale=0.1`, `num_freqs=10`, 25 épocas CPU): **`best_val_acc = 99.09%`**, **`best_val_loss = 0.0264`** (historial guardado en `checkpoints/scene_encoder_history.csv`).
- **Etapa 4:** Segunda mitad de `src/uav_ip/uav_ip/icil/scene_encoder.py` (`_HeteroSigmaLayer` y `LocalStateEncoderSigma`: grafo local heterogéneo `scene->scene` + `scene->uav` + `uav->uav`, `encode_observation`, `encode_demo_sequence` con máscara y `encode_imagined_actions` según Ec. 6) y suite completa en `src/uav_ip/test/icil/test_scene_encoder.py` (`12 passed` en `~/venv_ip`).
- **Etapa 5:** Implementación completa de la red de política *In-Context Graph Diffusion* de extremo a extremo ($\phi_e\text{ congelado} \to \sigma \to \varphi \to \psi$) en `src/uav_ip/uav_ip/icil/policy_net.py` y su suite de verificación en `src/uav_ip/test/icil/test_policy_net.py` (`6 passed`, total suite ICIL `27/27 passed` sin regresiones):
  - **Logros principales de la etapa:**
    - Grafo de contexto heterogéneo `ContextGraphPhi` ($\varphi$): propaga geometría relativa invariante $SE(3)$ entre los $L$ keyframes de cada demostración (`T_dst^{-1} T_src`), permite pre-calcular y cachear el contexto una sola vez por episodio (`encode_context`) aislando el padding (`demo_mask`), y condiciona los 6 keypoints actuales mediante atención cruzada 1-a-1 entre keypoints homólogos (`demo -> live`, $k \to k$) ponderada por progreso temporal $\tau$.
    - Grafo de denoising de acciones `ActionDenoisingGraphPsi` ($\psi$): evalúa la percepción geométrica imaginada $\sigma(\mathcal{G}_l^a)$ en cada pose futura candidata del horizonte $T$, propaga mensajes en marco Horizontal FLU local condicionados en el paso de difusión y el salto incremental local, y decodifica desde los 6 keypoints ordenados del cuerpo rígido el flujo traslacional puro del CoM, el flujo rotacional por brazo y el logit de `flight_state`.
    - Política completa `InstantPolicyNet`: integra entrenamiento DDPM sobre acciones incrementales 4-DoF normalizadas (con muestreo estratificado de tiempos, `clamp(-1, 1)` según Apéndice E, normalización independiente de flujo traslacional/rotacional, pérdida L1 balanceada + BCE con `action_valid_mask` y dropout opcional de demos) e inferencia rápida determinista DDIM en $K$ pasos proyectando cada iteración a la variedad rígida 4-DoF mediante `align_keypoints_svd_4dof`.
  - **Tests estructurales y algebraicos (4/4):** gradientes completos en $\sigma/\varphi/\psi$ con $\phi_e$ congelado, equivalencia de `encode_context` y aislamiento total de padding (`demo_mask=False`), invarianza $SE(3)$ global por demo y reconstrucción DDIM + SVD 4-DoF exacta con flujo oráculo (`< 1e-5`).
  - **Test Dorado #1 — Overfit en episodio real (`kinematic`, `num_steps=300`, `lr=8e-4`, warmup+cosine, `K=8` DDIM):** `flow=0.6218 -> 0.0518`, `loss=0.7433 -> 0.0523`, **`trans_err=0.0355 m`**, **`yaw_err=0.0079 rad`** ($\approx 0.45^\circ$), **`fs_acc=100.00%`**.
  - **Test Dorado #2 — Context-Swap (poste frontal idéntico en `live`, GT `dy=±0.10 m`, `dyaw=±0.07 rad`):** `left=(dy=+0.0935, dyaw=+0.0712, y_end=+1.0587)` vs `right=(dy=-0.1093, dyaw=-0.0668, y_end=-1.1764)`.
  - **Problemas detectados gracias a los tests de Etapa 5 e implicancias evitadas a futuro:**
    1. *Falta de `clamp(-1, 1)` sobre acciones ruidosas en DDPM/DDIM (Apéndice E):* el muestreo gaussiano inicial generaba pasos de $2\sigma\text{--}3\sigma$ ($\sim 1.2\text{ m}$ en $0.1\text{ s}$) que saturaban `imagined_vel_flu` y llevaban las poses acumuladas `noisy_cum_se3` fuera del rango de entrenamiento (`trans_err > 1.0 m`). Sin corregirlo, en evaluación en lazo cerrado (Etapas 6–7) el modelo habría producido saltos bruscos dependientes de la semilla aleatoria.
    2. *Desacople de marco de referencia y condicionamiento en $\psi$ (`ActionDenoisingGraphPsi`):* la pérdida de entrenamiento bajaba igualmente por `flight_state` y pasos de bajo ruido, pero DDIM partiendo de ruido puro no limpiaba la acción porque cada nodo no recibía directamente su propio salto incremental local en el marco $s-1$, sus aristas temporales estaban rotadas por el yaw ruidoso acumulado y `z_live` solo entraba a través de aristas ruidosas. Sin el test end-to-end de muestreo DDIM, una curva de `loss` decreciente en Etapa 7 habría ocultado predicciones ruidosas al inferir.
    3. *Torque espurio de $\Delta\hat{\mathbf{p}}_t$ en SVD 4-DoF y dilución del gradiente de `yaw`:* predecir $\Delta\hat{\mathbf{p}}_t$ por separado en cada keypoint (escala `1.20 m` vs `0.25 m` en rotación) introducía rotación falsa al centrar los puntos en `align_keypoints_svd_4dof`, y promediar `err_r` sobre las 18 componentes (cuando en 4-DoF la mayoría son cero) reducía el peso efectivo de `yaw` (`yaw_err ≈ 0.22 rad`). Se resolvió emitiendo $\Delta\hat{\mathbf{p}}_t$ único del CoM `(B, T, 1, 3)` expandido a los 6 puntos y balanceando la pérdida L1 (`err_r = sum / 6.0`). A futuro evitó trayectorias con posición correcta pero orientación `yaw` imprecisa que desalinearían el LiDAR frontal en giros y puertas.
    4. *Simetría de permutación izquierda-derecha (`Babor <-> Estribor`) en *Context-Swap*:* incluso después de pasar el Test Dorado #1, conectar todos los keypoints demo contra todos los keypoints `live` (`6 -> 6`) promediaba ambos lados en la atención, y aplicar una cabeza compartida seguida de `.mean(dim=2)` hacía la salida insensible al intercambio entre Babor (`k=3`) y Estribor (`k=4`) ante una observación `live` simétrica. Pasar a aristas homólogas `k -> k` (§3.2) y decodificar sobre el vector ordenado de los 6 slots canónicos resolvió el colapso al promedio (además de detectar que `lr` alto sin *warmup* o demos cinemáticamente inconsistentes en guiñada también degradaban la respuesta contextual). A futuro evitó que el dron tendiera a avanzar recto hacia un obstáculo frontal cuando existían desvíos válidos por izquierda o derecha.
- **Etapa 6:** Implementación y verificación del evaluador cinemático en lazo cerrado (`10 Hz` $\to$ PCHIP `50 Hz` $\to$ `validate_episode_data`) en `src/uav_ip/uav_ip/icil/rollout_eval.py` y `src/uav_ip/test/icil/test_rollout_eval.py` (`3 passed`, suite ICIL `30/30 passed`):
  - Pre-cálculo único de contexto (`encode_context`), generación de nubes `SyntheticLidarGenerator` en vivo (`s=1.0`, `2048` pts) y aterrizaje honesto ($\hat{s}_k < 0.5$: descenso vertical manteniendo `(curr_x, curr_y)` hasta `z_landing=0.08 m` sin leer `waypoints.yaml`, con ventana de reposo solo cuando `landed=True`).
  - Verificación empírica: Oráculo `accepted` con `ADE = 0.000000 m` en `kinematic` y `sitl`; rechazo honesto fuera del pad (`landing_off_pad`); y rollout cerrado con modelo sobre-ajustado en `kinematic/task_0020/episode_01` (`steps_train=450`, `loss: 0.7013 -> 0.0417`) aprobado por `validate_episode_data` (`status=accepted`, `reasons=[]`, `FDE=0.4876 m`, `ADE=0.6250 m`).
- **Etapa 7A y 7B (Implementación y Pruebas de Humo Locales):** Implementados [train_policy.py](file:///home/gabrielq/ros2_ws/src/uav_ip/scripts/icil/train_policy.py) (Fase 1 `kinematic`, Fase 2 `coft` 50/50 y `--phase eval`) e [instant_policy_pilot.py](file:///home/gabrielq/ros2_ws/src/uav_ip/uav_ip/icil/instant_policy_pilot.py) (nodo ROS 2 sobre `BasePilot` con hilo asíncrono de inferencia DDIM y spline PCHIP 50 Hz). Pruebas de humo locales en CPU exitosas (`K=4`: latencia media `110.8 ms`, `p95=135.8 ms` frente a presupuesto de `400 ms`).
- **Corrida #1 (Baseline Colab GPU, Épocas 01–15) y Ajustes Quirúrgicos $SE(3)$ para Corrida #2:**
  - Registro completo, auditoría desagregada sobre `kinematic/val` (`SIN ORBIT` `13` tareas: `100%` aterrizaje, `FDE_med=0.24 m`, `3/13` aceptadas; `CON ORBIT` `17` tareas: `9/17` atrapadas en órbita infinita por bifurcación markoviana) y diagnóstico en [BITACORA_ENTRENAMIENTO.md](file:///home/gabrielq/ros2_ws/docs/BITACORA_ENTRENAMIENTO.md).
  - Aplicados en código los 3 ajustes quirúrgicos invariantes $SE(3)$ (sin regenerar `heterodata.pt` ni re-entrenar `scene_encoder.pt`): (1) historial corto de poses relativas `past_poses_flu` (`H_p=8`, `past_stride=3`) en $\sigma$ y $\psi$; (2) keyframes uniformes en longitud de arco (`L=20`, `max_keyframes=24`), `demo_actions` en $\varphi$ y progreso escalar intrínseco $\hat{\tau}_{\text{live}}$ (con jitter `±0.05` en train); (3) pre-caché en RAM de tokens demo de $\phi_e$ congelado (`precompute_demo_scene_tokens`).
  - Notebook de entrenamiento/reanudación/verificación preparado en [UAV_IP_Train_v2.ipynb](file:///home/gabrielq/ros2_ws/colab_notebooks/UAV_IP_Train_v2.ipynb) (**Corrida #2 aún pendiente de ejecución**).

---

## 7. Ideas y Aportes para la Memoria Técnica

*(Registro de ideas, figuras y análisis conceptuales que surgen a medida que avanza el desarrollo. No aportan directamente al rendimiento del modelo, pero servirán como material de respaldo al elaborar la memoria técnica del trabajo.)*

1. **Visualización de escena y salida del *Scene Encoder* (Etapa 3):** Mostrar una escena 3D sintética generada junto con los puntos del LiDAR sintético y lo que devuelve el decoder de ocupancia, para ilustrar conceptualmente la capacidad del encoder de preservar la geometría de la escena.
2. **Evolución de métricas del pre-entrenamiento del *Scene Encoder* (Etapa 3):** Mostrar la evolución a lo largo de las épocas de las métricas de entrenamiento y validación (pérdida, exactitud, mejor exactitud alcanzada y tiempos por época), a partir del historial guardado en `checkpoints/scene_encoder_history.csv`.
