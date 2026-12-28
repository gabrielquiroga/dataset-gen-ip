# Análisis Técnico: Fronteras de Despegue (`takeoff`) y Aterrizaje (`land`) entre Piloto Experto SITL y Demostraciones `HeteroData`

> **Propósito:** Verificar las diferencias estructurales al inicio y al final de las trayectorias entre el piloto experto en PX4 SITL (`WaypointController`) y los tensores procesados (`heterodata.pt`), y diagnosticar la complejidad de adaptar el pipeline para que la red aprenda **exclusivamente** el tramo de vuelo entre las maniobras estándar de despegue y aterrizaje de PX4.

---
## Consulta inicial:
Actualmente, las demostraciones tienen la siguiente estructura: el drone inicia en el aire estático, procede con moverse entre los objetos siguiendo las directivas configuradas para la tarea, llega a un punto verticalmente encima de la plataforma de aterrizaje, y finalmente desciende lentamente hasta apoyarse en la plataforma.
Cuando ejecuté el piloto que generó estas demostraciones, estructuralmente realiza algo un poco distinto: inicia quieto apoyado en el suelo, se arma (empiezan a girar las hélices), se eleva lentamente hasta una altura configurada en PX4 (commander takeoff), se detiene en el aire, inicia el circuito, llega al punto encima de la plataforma y comienza el descenso suave (commander land) hasta apoyarse. La diferencia conceptual entre ambos están al inicio y al final:
- INICIO: En demo, empieza listo en el aire, mientras que con piloto, empieza en el suelo y realiza todo el protocolo de ascenso para llegar a estar listo.
- FIN: En ambos es igual, pero lo que no se ve en la demo es que el descenso es realizado por la maniobra estándar de PX4 "commander land", en vez de ser realizado por un piloto.
Esto se debe a cómo se procesó la información extraída de las simulaciones, tal que se trucó el inicio, y quizás produzca inconsistencias al llevar una trayectoria generada por la red hacia una simulación real con Gazebo + ROS2 + PX4. No sé si vamos a abordar este problema de inmediato, o seguiremos avanzando de tal manera que la trayectoria generada incluirá el descenso. Lo que quiero que hagas ahora es:
- Verifica que lo que te estoy comentado es cierto o si hay algún error en mi deducción
- Diagnostica la complejidad de adaptar el código actual para que las trayectorias de las demos solo sean el movimiento entre los dos comandos estándar de PX4: commander takeoff y commander land, es decir que no se encargaría del despegue (como está ahora) ni del aterrizaje.
Devolveme un reporte tal que yo pueda copiarlo en alguna parte de mi repositorio para abordarlo más tarde, en caso de querer hacerlo

## 1. Verificación de la Deducción contra el Código y los Datos en Disco

Tu deducción general sobre el desacople entre lo que hace PX4/Gazebo y lo que queda en `heterodata.pt` es **correcta en esencia**, pero tiene **tres precisiones técnicas importantes** al contrastarla con el código fuente y los archivos `.pt`:

### 1.1. Inicio de la misión (Despegue)
- **Qué hace el piloto experto (`src/uav_ip/uav_ip/waypoint_controller.py` + `base_pilot.py`):**
  - El dron spawnea quieto en el suelo (`0, 0, 0.15`), se arma y entra en modo `OFFBOARD` (`handle_arming()` en `base_pilot.py` L124–L137).
  - **Precisión #1:** `WaypointController` **no envía `commander takeoff` (`VEHICLE_CMD_NAV_TAKEOFF`)**. El ascenso vertical hasta `start_z` (`~1.5–1.8 m`) se ejecuta en modo `OFFBOARD` publicando un `TrajectorySetpoint` de posición (`nav_state == 1`, L317–L327). Al llegar a `< 0.20 m` de la altitud objetivo pasa a `nav_state = 2` (yendo primero a `start_pose` si tiene desplazamiento XY `> 0.05 m`, y luego al primer landmark).
- **Qué hay en `heterodata.pt` (`src/uav_ip/scripts/bag_to_heterodata.py` L408–L459):**
  - `find_flight_trim_indices(..., trim_start="takeoff_exit")` busca el primer instante con `z >= 1.0 m` y luego avanza hasta que `dist_xy >= 0.25 m`.
  - **Precisión #2 (muy relevante):** En las demos procesadas, el dron **no empieza estático en el aire (`|v| = 0`), sino ya acelerado en movimiento (`|v| ≈ 1.45–2.13 m/s`)**:
    - `datasets/sitl/task_0000/episode_00` (`t=0`): `pos=[0.201, -0.165, 1.572]`, `vel_flu=[1.055, -0.964, 0.448]` (`|v| = 1.50 m/s`).
    - `datasets/sitl/task_0001/episode_00` (`t=0`): `pos=[0.250, 0.056, 1.553]`, `vel_flu=[1.371, 0.451, 0.146]` (`|v| = 1.45 m/s`).
    - `datasets/kinematic/task_0000/episode_00` (`t=0`): `pos=[0.281, 0.000, 1.800]`, `vel_flu=[2.134, 0.000, 0.000]` (`|v| = 2.13 m/s`).
    - *Matiz `sitl` vs `kinematic`:* En `sitl`, 55/60 episodios tienen offset XY en `start_pose` (`hypot(x, y) > 0.05 m`), por lo que al cortar en `dist_xy >= 0.25 m` desde `(0, 0)` el dron está yendo hacia `start_pose` (`WaypointController` L102–L109); en `kinematic` (`kinematic_pseudo_generator.py` L115–L118) el ascenso parte siempre de `(0, 0)` recto hacia `+X`.
  - **Conclusión de inicio:** Al transferir a PX4 SITL (Etapa 7B), si el piloto neuronal toma el control tras un despegue que deja al dron en hover (`vel_flu ≈ [0, 0, 0]`), ese primer instante tendrá velocidad inicial ligeramente fuera de la distribución de `t=0` de las demos actuales.

### 1.2. Fin de la misión (Aterrizaje)
- **Qué hace el piloto experto (`src/uav_ip/uav_ip/waypoint_controller.py` L302–L303, L355–L360, L421–L482):**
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
| **Fin de demo (`t = T - 1`)** | A `z ≈ 0.28–0.37 m` tras frenar y descender desde `1.5 m`. | Idealmente en hover sobre el pad (`z ≈ 1.4–1.5 m`, `dist_xy ≤ 0.40 m`), **pero dicho hover NO existe en los `.mcap` actuales de SITL** (ver §4.1). |
| **Semántica de `flight_state = 0`** | "Ya estoy bajando cerca del pad (`z ≤ 0.85 m, r ≤ 1.2 m`)". | "Estoy centrado sobre el pad (`r ≤ 0.45 m`) $\to$ disparar `VEHICLE_CMD_NAV_LAND`". |
| **Ejecución en SITL (Etapa 7B)** | Despega $\to$ red vuela circuito y baja hasta `~0.80 m` $\to$ `s < 0.5` dispara `NAV_LAND`. | `NAV_TAKEOFF` (o hover) $\to$ red vuela circuito hasta centrarse sobre pad $\to$ `s < 0.5` dispara `NAV_LAND`. |
| **Necesidad de re-grabar Gazebo** | Ninguna. | **Sí para hover real a `1.5 m`** (en los 60 `.mcap` actuales el dron cruza `z ≥ 1.20 m` a `\|v_xy\| ≈ 1.13 m/s` sin detenerse; ver §4.1). |

---

## 3. Diagnóstico de Complejidad para Adaptar el Código Actual

### Veredicto general: **Complejidad Media–Alta si se exige hover real en SITL** (~3–5 h de código + **re-grabación de 60 vuelos Gazebo SITL ~1.5–2 h**; recortar `.mcap` sin re-simular deja al dron sin frenar a `~1.1–1.6 m/s`)

Lo más importante del diagnóstico es que **el núcleo ML (Etapas 1, 3, 4 y 5) y el validador geométrico NO requieren cambios arquitectónicos**.

### 3.1. Módulos sin cambios (0 impacto)
- `src/uav_ip/uav_ip/icil/geometry.py` (Etapa 1).
- `src/uav_ip/uav_ip/icil/scene_encoder.py` y `checkpoints/scene_encoder.pt` (Etapas 3 y 4): el `landing_pad` sigue plenamente visible a `1.5 m` debajo del dron dentro de `r_max = 10.0 m` y dentro del dominio pre-entrenado `z ∈ [-2.4, 2.0] m` en FLU.
- `src/uav_ip/uav_ip/icil/policy_net.py` (Etapa 5): sin cambios de firma, aunque recortar antes del descenso reduce los frames positivos de `flight_state = 0` en `loss_fs` (mayor desbalance de clase frente a `flight_state_flip_prob`).
- `src/uav_ip/uav_ip/icil/dataset.py` (Etapa 2): compatible en firmas, pero `select_keyframe_indices` (L115–L120) fuerza siempre `[0, t_land, T - 1]`; si `t_land` y `T - 1` quedan separados por pocos pasos a `z ≈ 1.4 m`, dos de los $L$ keyframes colapsan casi en el mismo punto y se pierde el par vertical de descenso sobre el pad.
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
   - El evaluador **ya simula un descenso vertical honesto** (`honest_descent`, L296–L306) a `0.50 m/s` manteniendo `(curr_x, curr_y)` fijo hasta `z_landing = 0.08 m`.
   - **Cambio indispensable (2–4 líneas):** Agregar un **enclavamiento (*latch*)** cuando la red dispara `s_hat < 0.5` (`landing_triggered = True`), dejando de consultar la red durante el descenso vertical hasta tocar `z_landing`.
     - *Motivo:* Si la red nunca ve alturas `z < 1.2 m` en entrenamiento, volver a inferir a `z = 0.7 m` en el siguiente ciclo `T_exec` sería estrictamente fuera de distribución. Enclavar el aterrizaje hace además que `rollout_eval.py` sea **100% equivalente** a enviar `VEHICLE_CMD_NAV_LAND` en PX4.

4. **`src/uav_ip/uav_ip/icil/instant_policy_pilot.py` (Etapa 7B, aún no implementado) — Complejidad: Menor que con el esquema actual**
   - Máquina de estados limpia heredando de `BasePilot`:
     1. Armado + despegue a altura inicial en hover (`OFFBOARD` o `VEHICLE_CMD_NAV_TAKEOFF`).
     2. Bucle de política neuronal a `10 Hz` (`predict_actions`) enviando `TrajectorySetpoint` mientras `s_hat >= 0.5`.
     3. Al dispararse `s_hat < 0.5` (con breve histéresis, p. ej. 2 pasos consecutivos para robustez), **enclavar** y enviar `VehicleCommand.VEHICLE_CMD_NAV_LAND` dejando de publicar setpoints.
     4. Esperar confirmación de `VehicleLandDetected.landed == True` (misma lógica de `WaypointController` L425–L482).

5. **Tests y estadísticas (`test_dataset.py`, `test_rollout_eval.py`, `PLAN_ETAPAS_HITO4.md`) — Complejidad: Muy Baja**
   - Re-medir cotas físicas de acciones (`compute_action_statistics`) en Etapa 2 tras reprocesar `heterodata.pt` y verificar que `test_dataset.py` y `test_rollout_eval.py` pasen con el *latch* de aterrizaje.

---

## 4. Auditoría Empírica sobre los 60 `.mcap` de SITL y Decisión Arquitectónica

### 4.1. Verificación empírica en `datasets/sitl` (por qué NO existe hover a `z = 1.5 m` en los `.mcap` actuales)
Al auditar los **60 episodios aceptados de `datasets/sitl`** reconstruyendo el reloj con `reconstruct_simulation_clock`:
1. **Cero episodios en hover a `z >= 1.20 m`:** Como `WaypointController` conmuta de `landing_hover` (`[lx, ly, 1.5]`) a `landing_touchdown` (`[lx, ly, 0.30]`) en el mismo ciclo en que entra a `dist_xy < 0.40 m` (`alt_err < 0.40 m`, L359), el dron entra a `dist_xy <= 0.45 m` con **`|v_xy|` mediana = `1.97 m/s`** (`p90 = 2.30 m/s`, máx = `2.47 m/s`).
2. **Velocidad durante toda la ventana `(dist_xy <= 0.45 m, z >= 1.20 m)`:** Solo existen `4–7` muestras a `10 Hz` (mediana `5`), y en **59 de 60 episodios (`98.3%`) `|v_xy|` nunca baja de `0.60 m/s`** (`min |v_xy|` mediana = **`1.131 m/s`**, `p90 = 1.437 m/s`, máx = **`1.607 m/s`**), con velocidad vertical ya en descenso (**`vz` mediana = `-1.09 m/s`**).
3. **Altitud real donde ocurre el frenado horizontal:** El primer instante con `(dist_xy <= 0.45 m, |v_xy| <= 0.40 m/s)` ocurre a **mediana `z = 0.861 m`** (rango `0.613–1.122 m`), lo que valida empíricamente el umbral actual **`landing_z_threshold = 0.85 m`** de `compute_flight_state` en `bag_to_heterodata.py`.
4. **Consecuencia física:** Recortar los `.mcap` existentes en `z >= 1.20 m` enseñaría a la red a cruzar sobre el pad a `~1.1–1.6 m/s` sin frenar; disparar `VEHICLE_CMD_NAV_LAND` a esa velocidad provocaría *overshoot* inercial fuera del radio admisible (`0.6143 m`, `landing_off_pad`). Además, el descenso `1.5 m -> 0.35 m` aporta una señal geométrica 3D clara (el `landing_pad` sube de `z_flu = -1.45 m` a `-0.30 m` en Horizontal FLU y en las poses imaginadas $\sigma(\mathcal{G}_l^a)$).

### 4.2. Conclusión y estrategia adoptada para Etapa 7
- **Se mantiene sin cambios la formulación conceptual actual** (`heterodata.pt`, `bag_to_heterodata.py`, `dataset.py`, `policy_net.py` y `rollout_eval.py`): la política aprende la navegación del circuito **más la desaceleración horizontal y el tramo inicial de descenso centrado sobre la plataforma** hasta activar `flight_state < 0.5` en torno a `z ≈ 0.85 m` (donde `err_xy <= 0.506 m < 0.6143 m` en los 60 episodios SITL).
- **Integración limpia en `instant_policy_pilot.py` (Etapa 7B) sin inconsistencias con PX4:**
  1. *Inicio:* `BasePilot` arma y despega en `OFFBOARD` hasta `start_pose` antes de habilitar el lazo neuronal a `10 Hz` (en el primer ciclo de `0.4 s` la red ya comanda aceleración hacia el primer obstáculo).
  2. *Fin:* Cuando la red —tras frenar sobre el pad e iniciar el descenso— predice `s_hat < 0.5` de forma sostenida (p. ej. *latch* con 2 pasos consecutivos), el nodo **enclava el modo aterrizaje y envía `VEHICLE_CMD_NAV_LAND`**, delegando a PX4 los últimos centímetros de contacto y la confirmación de `VehicleLandDetected.landed == True` tal como hace `WaypointController`.