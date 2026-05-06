# Entrenamiento en Hardware Cuántico Real

Script: [`train_real_hardware.py`](train_real_hardware.py)

Entrena un modelo híbrido **clásico-cuántico** directamente sobre un procesador
cuántico real de **IBM Quantum** (no simulador). Cada forward y backward pass
durante el entrenamiento ejecuta el circuito en el QPU.

> ⚠️ **Aviso**: el entrenamiento en hardware real es lento (∼10–30 min por época
> con la config por defecto) y consume tiempo de tu plan de IBM Quantum.

---

## 1. Arquitectura del modelo

```
Imagen (224×224×3)
    │
    ▼
┌────────────────────────┐
│  Backbone clásico      │   MobileNetV2 / ResNet18 /
│  (preentrenado, frozen)│   EfficientNet-B0 / RegNet-X-400MF
└────────────────────────┘
    │ features (in_features-dim)
    ▼
┌────────────────────────┐
│  pre_net: Linear       │   in_features → n_qubits
│  + tanh · π/2          │
└────────────────────────┘
    │ ángulos de entrada
    ▼
┌────────────────────────┐
│  Quantum head (QNN)    │   • Hadamard en cada qubit
│  Ejecutado en QPU real │   • RY(θ_i) feature encoding
│                        │   • brick-wall CX + RY (depth capas)
│                        │   • measure_all + interpret
└────────────────────────┘
    │ probabilidades
    ▼
   Softmax → clase
```

Componentes clave en el código:

| Función / clase | Qué hace |
|---|---|
| `build_quantum_circuit` | Construye el circuito variacional con encoding de features y capas brick-wall. |
| `prepare_real_hardware_circuit` | Conecta a IBM Cloud y transpila el circuito una sola vez (fuera de la sesión). Devuelve un dict con el circuito ISA, parámetros y la función `interpret`. |
| `configure_sampler_options` | Aplica al `SamplerV2` los flags de mitigación: `default_shots`, Dynamical Decoupling y Pauli twirling. |
| `build_qnn_from_sampler` | Crea el `SamplerQNN` + `TorchConnector` a partir del circuito preparado y el sampler ya configurado. |
| `QuantumNetTorchReal` | `nn.Module` que une `pre_net` clásica + capa cuántica. |
| `_safe_load_model`, `replace_classifier` | Cargan el backbone preentrenado y sustituyen el clasificador por la cabeza cuántica. |
| `train_on_real_hardware` | Orquesta: prep clásica → abre `Session`/`Batch`/Job → training + test → cierra → save + plots. |
| `set_seed` | Fija seed en `random`, `numpy` y `torch` para reproducibilidad. |

### Detalles cuánticos

- **Encoding**: `RY(θ_i)` con `θ_i = tanh(pre_net(x)_i) · π/2`.
- **Variational ansatz**: capas `depth` veces de CX en patrón brick-wall + `RY(φ)` por qubit.
- **Medida**: `measure_all`. La función `interpret_index` mapea el bitstring a clase
  (binaria → bit menos significativo; multiclase → módulo).
- **Transpilación**: `generate_preset_pass_manager(optimization_level=3)` una única vez
  contra el `backend.target`.
- **Mitigación de error** (vía primitive, no PassManager manual):
  - `Dynamical Decoupling` con secuencia configurable (`XX`, `XpXm`, `XY4`).
  - `Pauli twirling` de gates 2-qubit y de medida (`num_randomizations="auto"`).

---

## 2. Reproducibilidad y checkpoints

El script soporta **seed determinista** y **checkpoint por época con auto-resume**.

### Seed
La seed se fija con `set_seed(seed)` y se usa además para:
- `random_split` (división train/val).
- `DataLoader` de train (orden de batches).

### Checkpoints
Se guarda **un checkpoint al final de cada época** en:

```
{checkpoint_dir}/ckpt_{backend}_{backbone}_q{n_qubits}_d{depth}_seed{seed}.pth
```

Contenido del checkpoint:

| Campo | Descripción |
|---|---|
| `epoch` | Última época completada. |
| `model_state` | Pesos del modelo híbrido. |
| `optimizer_state` | Estado del optimizador (Adam). |
| `scheduler_state` | Estado del `StepLR`. |
| `best_val_acc` | Mejor accuracy de validación hasta ahora. |
| `best_weights` | Pesos del mejor modelo (val acc). |
| `train_losses`, `val_accs` | Histórico para reanudar gráficas. |
| `seed`, `config` | Metadatos para auditar la corrida. |

### Auto-resume
Al lanzar **el mismo comando** otra vez:
- Si existe el checkpoint, se carga y reanuda desde la siguiente época.
- Si el checkpoint ya alcanzó las épocas pedidas, salta directo al test.
- Para ignorarlo y empezar de cero: `--no-resume`.

> Esto es importante en hardware real: si el job se cae a mitad, no pierdes el
> progreso ni el tiempo de cómputo ya facturado.

---

## 3. Modos de ejecución en IBM Quantum Runtime

El script soporta los modos del Runtime — controlado por `--execution-mode`:

| Modo | Cuándo conviene | Comportamiento de cola |
|---|---|---|
| `auto` (default) | **Detección automática**: prueba si tu plan permite Session; si no, cae a Job. | Lo que mejor encaje |
| `session` | Training loops iterativos: cada paso depende del anterior. **Acceso exclusivo al QPU**. | Reservado |
| `batch` | Muchos jobs **independientes**. El runtime paraleliza el preprocesado clásico. | Compartido pero agrupado |
| `job` | Una llamada suelta. Cada `sampler.run` entra en la cola general. | Cola estándar |

### Cómo funciona `auto`

Antes del entrenamiento, el script lanza un **probe** muy pequeño (1 qubit, 1 shot)
dentro de una `Session`. Si IBM responde con error de plan (típicamente código 1352
en Open Plan: *"You are not authorized to run a session when using the open plan"*),
el script registra el aviso y cae a Job mode automáticamente. El probe tarda ~2-3 s
y solo se ejecuta una vez al inicio.

Recomendación: deja `--execution-mode auto` (default). Si sabes que tu plan soporta
Session, puedes saltarte el probe con `--execution-mode session`.

> ⚠️ **Plan Open NO permite `session`** (error 1352). Con `auto` no es problema:
> el script detecta y usa Job. Si fuerzas `--execution-mode session` en Open Plan,
> el script fallará al primer job real.

### Límites de Session

- `--max-session-time` controla la duración máxima (default `"2h"`). Acepta strings tipo
  `"30m"`, `"2h"`, `"7200"` (segundos).
- En Premium estándar, el máximo del sistema es ~8 h.
- Hay un **interactive TTL** corto (∼60 s) entre jobs consecutivos: si tardas más entre
  llamadas al sampler dentro de la sesión, la sesión pasa a inactiva. Para training
  esto rara vez es un problema porque cada step encadena.

### Mitigación de error (vía primitive)

| Flag | Default | Notas |
|---|---|---|
| `--no-dd` | DD activado | Desactiva Dynamical Decoupling. |
| `--dd-sequence {XX,XpXm,XY4}` | `XY4` | `XY4` es la más robusta cuando hay muchos qubits ociosos. |
| `--no-twirling` | Twirling activado | Desactiva Pauli twirling de gates 2-qubit + medida. |

> ❗ `SamplerV2` **no expone `resilience_level`** (eso es solo de `EstimatorV2`). El
> control fino se hace con los flags de arriba. Si necesitas ZNE o measure mitigation
> integrada, sería una migración a `EstimatorQNN` + `EstimatorV2` (no implementada).

---

## 4. Instalación

```bash
pip install -r requirements.txt
```

Dependencias clave:
- `torch`, `torchvision`
- `qiskit`, `qiskit-ibm-runtime`, `qiskit-machine-learning`
- `scikit-learn`, `matplotlib`, `numpy`

---

## 5. Credenciales IBM Quantum

Actualmente las credenciales están **hardcodeadas** en el script:

```python
IBM_TOKEN = "..."
IBM_INSTANCE = "..."
```

> 🔐 **Recomendado**: muévelas a variables de entorno antes de versionar el repo.

Para obtener las tuyas: <https://quantum.cloud.ibm.com/>.

---

## 6. Estructura de datos

El script espera un dataset organizado como `ImageFolder`:

```
datasets/
└── <nombre_dataset>/
    ├── train/
    │   ├── clase_a/
    │   └── clase_b/
    └── test/
        ├── clase_a/
        └── clase_b/
```

Por defecto usa `hymenoptera`. La búsqueda se hace en `./datasets/<name>`
(relativo al script y al cwd).

---

## 7. Cómo ejecutar

### Ejecución básica (defaults: Session + DD + twirling + 1024 shots)

```bash
python real_hardware/train_real_hardware.py
```

### Ejecución con parámetros recomendados

```bash
python real_hardware/train_real_hardware.py \
    --epochs 2 \
    --max-train 260 --max-test 160 \
    --shots 1024 \
    --n-qubits 4 --depth 3 \
    --seed 42 \
    --execution-mode session --max-session-time 2h \
    --dd-sequence XY4
```

### Lanzar 2 seeds distintas (reproducibilidad)

```bash
# Seed 1
python real_hardware/train_real_hardware.py \
    --epochs 2 --max-train 260 --max-test 160 \
    --shots 1024 --n-qubits 4 --depth 3 \
    --seed 42

# Seed 2
python real_hardware/train_real_hardware.py \
    --epochs 2 --max-train 260 --max-test 160 \
    --shots 1024 --n-qubits 4 --depth 3 \
    --seed 123
```

### Plan Open (sin sessions)

```bash
python real_hardware/train_real_hardware.py --execution-mode job --shots 512
```

### Smoke-test rápido (validar pipeline antes de quemar tiempo de QPU)

```bash
python real_hardware/train_real_hardware.py \
    --epochs 1 --max-train 16 --max-test 8 \
    --shots 256 --execution-mode job
```

Cada seed genera su propio checkpoint y sus propios artefactos (no se pisan).

### Los 4 backbones preentrenados con hymenoptera

Cada comando lanza una corrida independiente con un backbone distinto. Usan
seeds diferentes para que los checkpoints/artefactos no se pisen, y
`--execution-mode auto` (probará Session, caerá a Job si tu plan no la permite).

> Antes: `export IBM_QUANTUM_TOKEN=...` y `export IBM_QUANTUM_CRN=...`
> (o `$env:IBM_QUANTUM_TOKEN=...` en PowerShell). En Windows añade
> `set PYTHONIOENCODING=utf-8` para evitar errores de encoding.

```bash
# 1) MobileNetV2 (default, más rápido)
python real_hardware/train_real_hardware.py \
    --backbone mobilenetv2 \
    --dataset hymenoptera \
    --backend ibm_kingston \
    --epochs 2 --batch-size 4 \
    --max-train 16 --max-test 8 \
    --shots 1024 --n-qubits 4 --depth 3 \
    --execution-mode auto \
    --seed 11

# 2) ResNet18
python real_hardware/train_real_hardware.py \
    --backbone resnet18 \
    --dataset hymenoptera \
    --backend ibm_kingston \
    --epochs 2 --batch-size 4 \
    --max-train 16 --max-test 8 \
    --shots 1024 --n-qubits 4 --depth 3 \
    --execution-mode auto \
    --seed 22

# 3) EfficientNet-B0
python real_hardware/train_real_hardware.py \
    --backbone efficientnet_b0 \
    --dataset hymenoptera \
    --backend ibm_kingston \
    --epochs 2 --batch-size 4 \
    --max-train 16 --max-test 8 \
    --shots 1024 --n-qubits 4 --depth 3 \
    --execution-mode auto \
    --seed 33

# 4) RegNet-X-400MF
python real_hardware/train_real_hardware.py \
    --backbone regnet_x_400mf \
    --dataset hymenoptera \
    --backend ibm_kingston \
    --epochs 2 --batch-size 4 \
    --max-train 16 --max-test 8 \
    --shots 1024 --n-qubits 4 --depth 3 \
    --execution-mode auto \
    --seed 44
```

#### Versión Open Plan (más conservadora con el QPU)

Si tu cuenta es Open (auto detectará y caerá a Job), reduce el coste con menos
shots y muestras. Ojo: en Job mode cada `sampler.run` interno (forward + parameter
shift del backward) entra como job separado en la cola.

```bash
for seed in 11 22 33 44; do :; done  # solo a modo de tabla mental

# 1) MobileNetV2
python real_hardware/train_real_hardware.py \
    --backbone mobilenetv2 --dataset hymenoptera --backend ibm_kingston \
    --epochs 1 --batch-size 4 --max-train 4 --max-test 2 \
    --shots 256 --n-qubits 4 --depth 3 \
    --execution-mode auto --seed 11

# 2) ResNet18
python real_hardware/train_real_hardware.py \
    --backbone resnet18 --dataset hymenoptera --backend ibm_kingston \
    --epochs 1 --batch-size 4 --max-train 4 --max-test 2 \
    --shots 256 --n-qubits 4 --depth 3 \
    --execution-mode auto --seed 22

# 3) EfficientNet-B0
python real_hardware/train_real_hardware.py \
    --backbone efficientnet_b0 --dataset hymenoptera --backend ibm_kingston \
    --epochs 1 --batch-size 4 --max-train 4 --max-test 2 \
    --shots 256 --n-qubits 4 --depth 3 \
    --execution-mode auto --seed 33

# 4) RegNet-X-400MF
python real_hardware/train_real_hardware.py \
    --backbone regnet_x_400mf --dataset hymenoptera --backend ibm_kingston \
    --epochs 1 --batch-size 4 --max-train 4 --max-test 2 \
    --shots 256 --n-qubits 4 --depth 3 \
    --execution-mode auto --seed 44
```

#### Lanzar las 4 en secuencia (Bash / Linux / macOS)

```bash
for bb in mobilenetv2 resnet18 efficientnet_b0 regnet_x_400mf; do
    case $bb in
        mobilenetv2)      seed=11 ;;
        resnet18)         seed=22 ;;
        efficientnet_b0)  seed=33 ;;
        regnet_x_400mf)   seed=44 ;;
    esac
    python real_hardware/train_real_hardware.py \
        --backbone "$bb" --dataset hymenoptera --backend ibm_kingston \
        --epochs 2 --batch-size 4 --max-train 16 --max-test 8 \
        --shots 1024 --n-qubits 4 --depth 3 \
        --execution-mode auto --seed "$seed"
done
```

#### Lanzar las 4 en secuencia (PowerShell)

```powershell
$env:PYTHONIOENCODING = "utf-8"
$runs = @(
    @{ bb = "mobilenetv2";     seed = 11 },
    @{ bb = "resnet18";        seed = 22 },
    @{ bb = "efficientnet_b0"; seed = 33 },
    @{ bb = "regnet_x_400mf";  seed = 44 }
)
foreach ($r in $runs) {
    python real_hardware/train_real_hardware.py `
        --backbone $r.bb --dataset hymenoptera --backend ibm_kingston `
        --epochs 2 --batch-size 4 --max-train 16 --max-test 8 `
        --shots 1024 --n-qubits 4 --depth 3 `
        --execution-mode auto --seed $r.seed
}
```

> Si una corrida cae a mitad, vuelve a lanzar **el mismo comando** (con la misma seed):
> el script reanudará desde el último checkpoint.

### Reanudar tras una caída

```bash
# Misma línea de comando que la corrida que se cayó:
python real_hardware/train_real_hardware.py \
    --epochs 2 --max-train 260 --max-test 160 \
    --shots 10 --n-qubits 4 --depth 3 \
    --seed 42
```

El log mostrará:
```
[RESUME] Checkpoint encontrado: checkpoints_real_hw/ckpt_ibm_torino_mobilenetv2_q4_d3_seed42.pth
[RESUME] Reanudando desde epoch 2/2 (best_val_acc=0.7500)
```

### Forzar empezar de cero

```bash
python real_hardware/train_real_hardware.py --seed 42 --no-resume
```

---

## 8. Argumentos CLI

### Modelo y datos

| Flag | Tipo | Default | Descripción |
|---|---|---|---|
| `--backbone` | str | `mobilenetv2` | `mobilenetv2`, `resnet18`, `efficientnet_b0`, `regnet_x_400mf`. |
| `--dataset` | str | `hymenoptera` | Nombre del dataset bajo `datasets/`. |
| `--n-qubits` | int | `4` | Nº de qubits del circuito. |
| `--depth` | int | `3` | Capas variacionales. |
| `--epochs` | int | `10` | Épocas de entrenamiento. |
| `--batch-size` | int | `8` | Batch (pequeño en HW real). |
| `--lr` | float | `0.001` | Learning rate de Adam. |
| `--max-train` | int | `50` | Tope de muestras de entrenamiento (importante en HW real). |
| `--max-test` | int | `30` | Tope de muestras de test. |

### Hardware y mitigación

| Flag | Tipo | Default | Descripción |
|---|---|---|---|
| `--backend` | str | `ibm_kingston` | Backend IBM (Heron, 156 qubits). Alternativas según tu cuenta: `ibm_fez`, `ibm_marrakesh`. |
| `--shots` | int | `1024` | Shots por medida. Más shots ⇒ menos ruido y más lento. |
| `--execution-mode` | str | `auto` | `auto` (probe + fallback) / `session` / `batch` / `job`. |
| `--max-session-time` | str | `2h` | Duración máxima de la Session/Batch. Ej: `30m`, `2h`, `7200`. |
| `--dd-sequence` | str | `XY4` | `XX` / `XpXm` / `XY4`. |
| `--no-dd` | flag | off | Desactiva Dynamical Decoupling. |
| `--no-twirling` | flag | off | Desactiva Pauli twirling de gates + medida. |

### Reproducibilidad y checkpoints

| Flag | Tipo | Default | Descripción |
|---|---|---|---|
| `--seed` | int | `42` | Random seed para reproducibilidad. |
| `--checkpoint-dir` | str | `checkpoints_real_hw` | Carpeta de checkpoints. |
| `--no-resume` | flag | off | Ignora checkpoint existente. |

---

## 9. Salidas

Tras una corrida con seed `S` se generan:

| Ruta | Contenido |
|---|---|
| `TRAINED_REAL_HW_{backend}_{backbone}_seed{S}_{timestamp}.pth` | Pesos finales del modelo. |
| `checkpoints_real_hw/ckpt_{backend}_{backbone}_q{n}_d{d}_seed{S}.pth` | Checkpoint de la última época. |
| `static/real_hardware_training/TRAIN_REAL_{backend}_seed{S}_{ts}_confusion_matrix.png` | Matriz de confusión. |
| `static/real_hardware_training/TRAIN_REAL_{backend}_seed{S}_{ts}_roc_curve.png` | Curva ROC (binario). |
| `static/real_hardware_training/TRAIN_REAL_{backend}_seed{S}_{ts}_learning_curves.png` | Loss + val acc. |
| `static/real_hardware_training/TRAIN_REAL_{backend}_seed{S}_{ts}_summary_figure.png` | Figura combinada (4 paneles). |
| `static/real_hardware_training/TRAIN_REAL_{backend}_seed{S}_{ts}_summary.txt` | Resumen textual + histórico de épocas. |

---

## 10. Métricas calculadas

Sobre el conjunto de **test**:
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-score (weighted)
- AUC-ROC (solo clasificación binaria)
- Confusion matrix

---

## 11. Buenas prácticas para hardware real

- **Smoke-test primero**: `--epochs 1 --max-train 16 --shots 256 --execution-mode job`
  para validar el pipeline antes de quemar tiempo de QPU.
- **Shots**: <512 da gradientes muy ruidosos. El default 1024 es el mínimo razonable;
  si tienes presupuesto, sube a 2048–4096.
- **Modo `session`** salvo que estés en Open Plan. Reduce drásticamente la latencia
  entre forward passes consecutivos.
- **No combines DD manual + primitive DD**: este script ya delega DD al primitive
  vía `sampler.options.dynamical_decoupling`. No vuelvas a aplicar
  `PadDynamicalDecoupling` en un PassManager — duplicarlo degrada el resultado.
- **Twirling** mejora resultados en backends ruidosos a coste de algo más de tiempo;
  desactívalo solo si quieres comparar contra baseline.
- **Guarda siempre la seed** que usas — la necesitas para reproducir resultados
  y para que el auto-resume funcione (busca el checkpoint por seed).
- Si vas a comparar seeds, mantén **idénticos** todos los demás flags.
- Vigila la cola del backend en <https://quantum.cloud.ibm.com/services>; un
  backend muy ocupado puede multiplicar el tiempo por época.
- Si cambias de backend o de `n_qubits`/`depth`, el checkpoint **no es
  compatible** — usa `--no-resume` o un `--checkpoint-dir` distinto.

---

## 12. Referencias

- [Execution modes — IBM Quantum Docs](https://quantum.cloud.ibm.com/docs/guides/execution-modes)
- [SamplerOptions API](https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/options-sampler-options)
- [DynamicalDecouplingOptions API](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/options-dynamical-decoupling-options)
- [TwirlingOptions API](https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/options-twirling-options)
- [Migrate to V2 primitives](https://quantum.cloud.ibm.com/docs/en/guides/v2-primitives)
