# Wheeled-Legged RL — Bípedo con Ruedas (MuJoCo + PPO)

Simulación y control por aprendizaje por refuerzo (PPO + `VecNormalize`) de un robot bípedo con ruedas de 6 GDL (híbrido **servos + motores DC**) con control de velocidad, giro y altura variable.

## Hardware y actuadores

| Articulaciones | Actuador | Tipo de control | Límite |
|---|---|---|---|
| `hip_L/R`, `knee_L/R` (4×) | **MG996R** | Posición (`kp=17.5, kv=1.14`) | `±1.08 N·m` |
| `wheel_L/R` (2×) | **DC JGA25-370** | Torque directo (`gear=0.30`) | `±0.30 N·m` |

## Etapas y resultados (`stages/`)

- **`stage1_balance`:** equilibrio estático sobre ruedas.
- **`stage2_variable_height`:** seguimiento de altura variable del chasis.
- **`stage3_cmd_drive` / `stage3b_cmd_drive_smooth`:** comandos `[vx, yaw_rate, height]` con `0` caídas.
- **`stage10_soft_kp`:** ajuste suave de los 4 servos de piernas → saturación **`82.55% → 0.00%`**, torque RMS **`-73.6%`**, suavidad `mean |Δa|` **`-95.0%`** y `yaw_rate MAE -87.4%`.

## Instalación rápida

```bash
git clone https://github.com/etronic85/wheeled_legged_rl.git
cd wheeled_legged_rl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
