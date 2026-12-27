# Análisis Técnico: Fronteras de Despegue (`takeoff`) y Aterrizaje (`land`) entre Piloto Experto SITL y Demostraciones `HeteroData`

> **Propósito:** Verificar las diferencias estructurales al inicio y al final de las trayectorias entre el piloto experto en PX4 SITL (`WaypointController`) y los tensores procesados (`heterodata.pt`), y diagnosticar la complejidad de adaptar el pipeline para que la red aprenda **exclusivamente** el tramo de vuelo entre las maniobras estándar de despegue y aterrizaje de PX4.

---

## 1. Verificación de la Deducción contra el Código y los Datos en Disco

Tu deducción general sobre el desacople entre lo que hace PX4/Gazebo y lo que queda en `heterodata.pt` es **correcta en esencia**, pero tiene **tres precisiones técnicas importantes** al contrastarla con el código fuente y los archivos `.pt`:

### 1.1. Inicio de la misión (Despegue)
- **Qué hace el piloto experto (`src/uav_ip/uav_ip/waypoint_controller.py` + `base_pilot.py`):**
  - El dron spawnea quieto en el suelo (`0, 0, 0.15`), se arma y entra en modo `OFFBOARD` (`handle_arming()` en `base_pilot.py` L124–L137).
  - **Precisión #1:** `WaypointController` **no envía `commander takeoff` (`VEHICLE_CMD_NAV_TAKEOFF`)**. El ascenso vertical hasta `start_z` (`~1.5–1.8 m`) se ejecuta en modo `OFFBOARD` publicando un `TrajectorySetpoint` de posición (`nav_state == 1`, L264–L275). Al llegar a `< 0.20 m` de la altitud objetivo pasa a `nav_state = 2` (yendo primero a `start_pose` si tiene desplazamiento XY `> 0.05 m`, y luego al primer landmark).
- **Qué hay en `heterodata.pt` (`src/uav_ip/scripts/bag_to_heterodata.py` L408–L459):**
  - `find_flight_trim_indices(..., trim_start="takeoff_exit")` busca el primer instante con `z >= 1.0 m` y luego avanza hasta que `dist_xy >= 0.25 m`.
  - **Precisión #2 (muy relevante):** En las demos procesadas, el dron **no empieza estático en el aire (`|v| = 0`), sino ya acelerado en movimiento (`|v| ≈ 1.45–2.13 m/s`)**:
    - `datasets/sitl/task_0000/episode_00` (`t=0`): `pos=[0.201, -0.165, 1.572]`, `vel_flu=[1.055, -0.964, 0.448]` (`|v| = 1.50 m/s`).
    - `datasets/sitl/task_0001/episode_00` (`t=0`): `pos=[0.250, 0.056, 1.553]`, `vel_flu=[1.371, 0.451, 0.146]` (`|v| = 1.45 m/s`).
    - `datasets/kinematic/task_0000/episode_00` (`t=0`): `pos=[0.281, 0.000, 1.800]`, `vel_flu=[2.134, 0.000, 0.000]` (`|v| = 2.13 m/s`).
  - **Conclusión de inicio:** Al transferir a PX4 SITL (Etapa 7B), si el piloto neuronal toma el control tras un despegue que deja al dron en hover (`vel_flu ≈ [0, 0, 0]`), ese primer instante tendrá velocidad inicial ligeramente fuera de la distribución de `t=0` de las demos actuales.

### 1.2. Fin de la misión (Aterrizaje)
- **Qué hace el piloto experto (`src/uav_ip/uav_ip/waypoint_controller.py` L253–L254, L301–L307, L367–L420):**
  - **Precisión #3 (corrección clave):** En realidad, el descenso desde la altura de crucero (`1.5 m`) hasta `~0.30–0.55 m` **NO lo realiza `commander land` (`VEHICLE_CMD_NAV_LAND`), sino el propio piloto experto en modo `OFFBOARD`**:
    1. Waypoint `landing_hover`: `[lx, ly, 1.5 m]` (alcanzado si `dist_xy < 0.40 m` y `alt_err < 0.40 m`).
    2. Waypoint `landing_touchdown`: `[lx, ly, 0.30 m]` — descenso controlado por `TrajectorySetpoint` en `OFFBOARD` hasta `dist_xy < 0.25 m` y `|z - 0.30| < 0.25 m` (`z <= 0.55 m`).
    3. Recién ahí (`nav_state = 3`), `WaypointController` envía `VehicleCommand.VEHICLE_CMD_NAV_LAND` (`AUTO_LAND`) para los últimos `~30–40 cm` hasta apoyar en la plataforma, y espera `3.0 s` de persistencia en `VehicleLandDetected.landed == True` (`nav_state = 4`).
- **Qué hay en `heterodata.pt` (`src/uav_ip/scripts/bag_to_heterodata.py` L464–L470 y L510–L543):**
  - `find_flight_trim_indices` recorta el final `10` muestras (`0.20 s` a 50 Hz) después de cruzar `touchdown_alt = 0.38 m`. Por eso las demos terminan en `z ≈ 0.28–0.37 m` (casi toda la fase de `VEHICLE_CMD_NAV_LAND` por debajo de `0.30 m` ya está recortada, mientras que el descenso `OFFBOARD` de `1.5 m -> 0.35 m` sí quedó incluido).
  - `compute_flight_state` asigna `flight_state = 0.0` cuando `dist_xy_pad <= 1.2 m` y `z <= 0.85 m` (aproximadamente los últimos `9` pasos en `kinematic` y `12–13` pasos en `sitl`).
  - **Observación de arquitectura:** La red (`InstantPolicyNet`) y el evaluador (`rollout_eval.py`) **ya usan `flight_state < 0.5` como señal binaria para disparar aterrizaje vertical autónomo** (sin leer `waypoints.yaml`). En el esquema actual esa señal se dispara a mitad del descenso (`z ≈ 0.80 m`); en el esquema propuesto simplemente se adelantaría para dispararse en hover sobre la plataforma (`z ≈ 1.4–1.5 m`), delegando el 100% del descenso a `VEHICLE_CMD_NAV_LAND`.

---

## 2. Comparativa: Esquema Actual vs. Esquema Propuesto ("Solo entre `takeoff` y `land`")

| Aspecto | Esquema Actual | Esquema Propuesto (entre `takeoff` y `land`) |
| :--- | :--- | :--- |
| **Inicio de demo (`t = 0`)** | En el aire ya acelerado (`z ≥ 1.0 m`, `dist_xy ≥ 0.25 m`, `\|v\| ≈ 1.5–2.1 m/s`). | En el aire en hover post-despegue (`z ≈ start_z`, `\|v\| ≈ 0`), antes de iniciar el avance. |
| **Fin de demo (`t = T - 1`)** | A `z ≈ 0.28–0.37 m` tras descender desde `1.5 m`. | En hover estable sobre el pad (`z ≈ 1.4–1.5 m`, `dist_xy ≤ 0.40 m`), sin descenso. |
| **Semántica de `flight_state = 0`** | "Ya estoy bajando cerca del pad (`z ≤ 0.85 m, r ≤ 1.2 m`)". | "Estoy centrado sobre el pad (`r ≤ 0.45 m`) $\to$ disparar `VEHICLE_CMD_NAV_LAND`". |
| **Ejecución en SITL (Etapa 7B)** | Despega $\to$ red vuela circuito y baja hasta `~0.80 m` $\to$ `s < 0.5` dispara `NAV_LAND`. | `NAV_TAKEOFF` (o hover) $\to$ red vuela circuito hasta centrarse sobre pad $\to$ `s < 0.5` dispara `NAV_LAND`. |
| **Necesidad de re-grabar Gazebo** | Ninguna. | **Ninguna** (los `.mcap` existentes en `datasets/sitl` ya contienen el vuelo completo). |

---

## 3. Diagnóstico de Complejidad para Adaptar el Código Actual

### Veredicto general: **Complejidad Baja–Media** (~3–5 h de ingeniería + ~5 min de reprocesamiento CPU)

Lo más importante del diagnóstico es que **el núcleo ML (Etapas 1, 3, 4 y 5) y el validador geométrico NO requieren cambios arquitectónicos**.

### 3.1. Módulos sin cambios (0 impacto)
- `src/uav_ip/uav_ip/icil/geometry.py` (Etapa 1).
- `src/uav_ip/uav_ip/icil/scene_encoder.py` y `checkpoints/scene_encoder.pt` (Etapas 3 y 4): el `landing_pad` sigue plenamente visible a `1.5 m` debajo del dron dentro de `r_max = 10.0 m` y dentro del dominio pre-entrenado `z ∈ [-2.4, 2.0] m` en FLU.
- `src/uav_ip/uav_ip/icil/policy_net.py` (Etapa 5): la cabeza de `flight_state`, BCE y `action_valid_mask` ya soportan la nueva semántica sin tocar una línea.
- `src/uav_ip/uav_ip/icil/dataset.py` (Etapa 2): lee `pos_enu`, `flight_state`, `action_se3` y keyframes desde `heterodata.pt` sin asumir alturas de aterrizaje.
- `src/uav_ip/uav_ip/synthetic_lidar.py` y `src/uav_ip/uav_ip/validate_episode.py`: sin cambios (el validador sigue exigiendo aterrizaje completo, que en evaluación cinemática y en SITL ejecuta el descenso vertical tras `s < 0.5`).
- Grabaciones crudas `datasets/sitl/task_*/episode_*/rosbag/*.mcap`: **no hace falta re-simular Gazebo**.

### 3.2. Módulos que SÍ requieren cambios

1. **`src/uav_ip/scripts/bag_to_heterodata.py` — Complejidad: Baja–Media (~50–80 líneas)**
   - **`find_flight_trim_indices` (L408–L475):**
     - *Inicio:* Recortar cuando el dron alcanza la altura de crucero en hover (`z >= min_takeoff_alt` y `|vz| < 0.25 m/s`, o retroceder ~`0.5 s` antes de `dist_xy >= 0.25 m`) para incluir los frames con `|vel_flu| ≈ 0` del arranque.
     - *Fin:* Pasar `landing` (de `waypoints.yaml`) a `find_flight_trim_indices` y recortar al llegar en hover sobre la plataforma (`dist_xy_pad <= 0.45 m`, antes de descender por debajo de `1.20 m`), conservando una cola breve de `~5–8` muestras (`0.5–0.8 s`) de estabilización sobre el pad.
   - **`compute_flight_state` (L510–L543):**
     - Reemplazar `(dist_xy <= 1.2) & (z <= 0.85)` por alineación horizontal estricta sobre la plataforma en altura de vuelo: p. ej. `(dist_xy <= 0.45 m)` (y opcionalmente `|v_xy| <= 0.6 m/s`).
     - **Punto crítico de diseño:** El radio debe ser `< LANDING_MAX_XY_ERR_M` (`0.6143 m`) con margen (p. ej. `0.40–0.45 m`). Si se mantuviera `1.2 m` sin restricción de `z`, el dron dispararía `NAV_LAND` fuera de la plataforma y fallaría `landing_off_pad`.
   - **`compute_tube_augmentation` (L869–L1163):**
     - Verificar la interacción en los últimos frames sobre el pad: si una perturbación de `Tube Augmentation` desplaza al dron `0.55 m` fuera del centro del pad, su objetivo `s_target` en los pasos `k` donde aún está fuera de `r <= 0.45 m` debe permanecer en `1.0` (recuperar centro del pad) y pasar a `0.0` al volver dentro del radio, en lugar de copiar `s_flat[tk] = 0.0` directamente.

2. **`src/uav_ip/scripts/kinematic_pseudo_generator.py` — Complejidad: Baja (~15–25 líneas)**
   - En `build_kinematic_control_points` (L114–L190):
     - Mantener el despegue y el descenso final dentro de `synthesize_kinematic_telemetry` para que `validate_episode_data()` siga aprobando cada episodio antes de empaquetarlo.
     - Agregar `~0.6–0.8 s` de hover estacionario en `(land_x, land_y, 1.4)` antes de bajar (y opcionalmente un arranque suave desde `start_pose` con `|v| ≈ 0`), de modo que tras el nuevo recorte de `bag_to_heterodata.py` queden `6–8` pasos limpios con `flight_state = 0.0` al final y hover inicial al principio.
   - Reprocesar ambos datasets en CPU sin cambiar `waypoints.yaml` ni `splits/`:
     - `datasets/sitl`: re-correr `bag_to_heterodata.py` sobre los 60 `.mcap` (~1–2 min).
     - `datasets/kinematic`: correr `reprocess_existing_kinematic_dataset` (~2–4 min).

3. **`src/uav_ip/uav_ip/icil/rollout_eval.py` — Complejidad: Muy Baja (~5–10 líneas)**
   - El evaluador **ya simula un descenso vertical honesto** (`honest_descent`, L286–L294) a `0.50 m/s` manteniendo `(curr_x, curr_y)` fijo hasta `z_landing = 0.08 m`.
   - **Cambio indispensable (2–4 líneas):** Agregar un **enclavamiento (*latch*)** cuando la red dispara `s_hat < 0.5` (`landing_triggered = True`), dejando de consultar la red durante el descenso vertical hasta tocar `z_landing`.
     - *Motivo:* Si la red nunca ve alturas `z < 1.2 m` en entrenamiento, volver a inferir a `z = 0.7 m` en el siguiente ciclo `T_exec` sería estrictamente fuera de distribución. Enclavar el aterrizaje hace además que `rollout_eval.py` sea **100% equivalente** a enviar `VEHICLE_CMD_NAV_LAND` en PX4.

4. **`src/uav_ip/uav_ip/icil/instant_policy_pilot.py` (Etapa 7B, aún no implementado) — Complejidad: Menor que con el esquema actual**
   - Máquina de estados limpia heredando de `BasePilot`:
     1. Armado + despegue a altura inicial en hover (`OFFBOARD` o `VEHICLE_CMD_NAV_TAKEOFF`).
     2. Bucle de política neuronal a `10 Hz` (`predict_actions`) enviando `TrajectorySetpoint` mientras `s_hat >= 0.5`.
     3. Al dispararse `s_hat < 0.5` (con breve histéresis, p. ej. 2 pasos consecutivos para robustez), **enclavar** y enviar `VehicleCommand.VEHICLE_CMD_NAV_LAND` dejando de publicar setpoints.
     4. Esperar confirmación de `VehicleLandDetected.landed == True` (misma lógica de `WaypointController` L371–L420).

5. **Tests y estadísticas (`test_dataset.py`, `test_rollout_eval.py`, `PLAN_ETAPAS_HITO4.md`) — Complejidad: Muy Baja**
   - Re-medir cotas físicas de acciones (`compute_action_statistics`) en Etapa 2 tras reprocesar `heterodata.pt` y verificar que `test_dataset.py` y `test_rollout_eval.py` pasen con el *latch* de aterrizaje.

---

## 4. Riesgos, Trade-offs y Recomendación de Timing

1. **Riesgo principal del esquema propuesto (`r ≤ 0.45 m` a `z = 1.5 m`):**
   - Si en los `.mcap` originales de SITL el dron pasa por `landing_hover` (`[lx, ly, 1.5]`) sin detenerse del todo (recordar que `WaypointController` avanza a `landing_touchdown` en cuanto `dist_xy < 0.40 m` y `alt_err < 0.40 m`, sin pausa explícita), entonces en SITL habrá pocos frames (`~2–4` pasos a 10 Hz) con `dist_xy <= 0.45 m` antes de empezar a bajar. Conviene auditar cuántos frames quedan con `flight_state == 0.0` en los 60 episodios de SITL (y si son muy pocos, permitir `z >= 1.0 m` y `dist_xy <= 0.45 m`, o añadir una cola estacionaria de ~5 frames al final del clip).
2. **¿Conviene hacerlo ANTES o DESPUÉS de la Etapa 7A (entrenamiento completo)?**
   - **Si decidís adoptarlo, conviene hacerlo ANTES de lanzar el entrenamiento completo y la grilla de ablaciones de Etapa 7A:** cambiar el recorte de `heterodata.pt` cambia la distribución de `t=0` y la condición espacial de `flight_state = 0`, lo que obligaría a re-entrenar todos los checkpoints si se cambiara después.
   - **Si preferís NO tocarlo ahora y avanzar directo a Etapa 7A/7B:** el esquema actual **es totalmente viable** en Gazebo + PX4 siempre que `instant_policy_pilot.py` use el mismo patrón que `rollout_eval.py`: despegar a `start_pose`, ceder el control a la red (incluyendo el descenso hasta `z ≈ 0.80 m`), y al detectar `s_hat < 0.5` disparar y enclavar `VEHICLE_CMD_NAV_LAND` para los últimos `~80 cm`. El único punto a vigilar en Etapa 7B sería el arranque desde hover (`vel_flu = 0`) en el primer paso `t = 0`.