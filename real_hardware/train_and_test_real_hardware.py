"""train_and_test_real_hardware.py - Entrenamiento y test completo en hardware real IBM Quantum.

Este script realiza el flujo completo:
1. Entrena un modelo híbrido clásico-cuántico en simulador
2. Ejecuta el test en hardware cuántico real IBM

Optimizado para velocidad:
- Backbone: MobileNetV2 (más rápido que ResNet18)
- Dataset: hymenoptera (el más pequeño)
- 10 épocas de entrenamiento
- 10 shots para hardware real

Uso:
    python train_and_test_real_hardware.py
    
    # Con parámetros personalizados:
    python train_and_test_real_hardware.py --epochs 5 --shots 50 --backend ibm_brussels
"""

import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, transforms
import torchvision
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score,
    roc_curve, auc
)
import copy
import time
import os
import numpy as np
import argparse
from datetime import datetime

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import Sampler

# Qiskit Runtime para hardware real
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling
from qiskit.circuit.library import XGate

# Qiskit Machine Learning
try:
    from qiskit_machine_learning.neural_networks import SamplerQNN
    from qiskit_machine_learning.connectors import TorchConnector
except ImportError as e:
    raise ImportError(f"Requiere qiskit-machine-learning: {e}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# CONFIGURACIÓN POR DEFECTO - OPTIMIZADA PARA VELOCIDAD
# =============================================================================
DEFAULT_CONFIG = {
    'backbone': 'mobilenetv2',      # Más rápido que resnet18
    'dataset': 'hymenoptera',        # Dataset más pequeño
    'n_qubits': 4,
    'depth': 3,
    'epochs': 10,
    'batch_size': 32,
    'learning_rate': 0.001,
    'shots_train': 1024,             # Shots para entrenamiento (simulador)
    'shots_test': 10,                # Shots para test en hardware real
    'backend': 'ibm_strasbourg',     # Backend por defecto
}


# =============================================================================
# FUNCIONES DE CARGA DE MODELOS
# =============================================================================
def _safe_load_model(model_name: str):
    """Carga modelo clásico con API compatible."""
    name = model_name.lower()
    try:
        if name == "resnet18":
            return torchvision.models.resnet18(
                weights=torchvision.models.ResNet18_Weights.DEFAULT
            )
        if name == "mobilenetv2":
            return torchvision.models.mobilenet_v2(
                weights=torchvision.models.MobileNet_V2_Weights.DEFAULT
            )
        if name == "efficientnet_b0":
            return torchvision.models.efficientnet_b0(
                weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT
            )
        raise ValueError(f"Modelo no soportado: {name}")
    except (TypeError, AttributeError):
        if name == "resnet18":
            return torchvision.models.resnet18(pretrained=True)
        if name == "mobilenetv2":
            return torchvision.models.mobilenet_v2(pretrained=True)
        if name == "efficientnet_b0":
            return torchvision.models.efficientnet_b0(pretrained=True)
        raise


def get_in_features(model, model_name: str):
    """Extrae dimensión de features del backbone."""
    name = model_name.lower()
    if name == "resnet18":
        return model.fc.in_features
    if name == "mobilenetv2":
        return model.classifier[1].in_features
    if name == "efficientnet_b0":
        return model.classifier[1].in_features
    raise ValueError(f"Modelo no soportado: {name}")


def replace_classifier(model, model_name: str, quantum_head: nn.Module):
    """Reemplaza clasificador con cabeza cuántica."""
    name = model_name.lower()
    if name == "resnet18":
        model.fc = quantum_head
    elif name in ("mobilenetv2", "efficientnet_b0"):
        model.classifier[1] = quantum_head
    else:
        raise ValueError(f"Modelo no soportado: {name}")
    return model


# =============================================================================
# CIRCUITO CUÁNTICO
# =============================================================================
def build_quantum_circuit(n_qubits: int, quantum_depth: int):
    """Construye el circuito cuántico variacional."""
    qc = QuantumCircuit(n_qubits)
    
    # Hadamard initialization
    for i in range(n_qubits):
        qc.h(i)
    
    # Feature encoding parameters
    feature_params = [Parameter(f"θ_{i}") for i in range(n_qubits)]
    for i in range(n_qubits):
        qc.ry(feature_params[i], i)
    
    # Variational layers con brick-wall pattern
    var_params = []
    for layer in range(quantum_depth):
        # Even CNOTs
        for i in range(0, n_qubits - 1, 2):
            qc.cx(i, i + 1)
        # Odd CNOTs
        for i in range(1, n_qubits - 1, 2):
            qc.cx(i, i + 1)
        
        # Parameterized rotations
        layer_params = [Parameter(f"φ_{layer}_{i}") for i in range(n_qubits)]
        var_params.append(layer_params)
        for i in range(n_qubits):
            qc.ry(layer_params[i], i)
    
    return qc, feature_params, var_params


# =============================================================================
# QNN PARA ENTRENAMIENTO (SIMULADOR)
# =============================================================================
def build_quantum_qnn_simulator(n_qubits: int, quantum_depth: int, num_classes: int = 2, shots: int = 1024):
    """Construye QNN con simulador para entrenamiento."""
    qc, feature_params, var_params = build_quantum_circuit(n_qubits, quantum_depth)
    weight_params = [p for sub in var_params for p in sub]
    
    def interpret_index(bit_int: int) -> int:
        return bin(bit_int).count("1") % num_classes
    
    # Usar AerSampler si está disponible
    try:
        from qiskit_aer.primitives import Sampler as AerSampler
        sampler = AerSampler()
        sampler.set_options(shots=shots)
        print(f"[INFO] Usando AerSampler con {shots} shots")
    except ImportError:
        sampler = Sampler()
        print("[INFO] Usando Sampler básico")
    
    # Gradiente
    try:
        from qiskit_machine_learning.gradients import ParamShiftSamplerGradient
        gradient = ParamShiftSamplerGradient(sampler=sampler)
    except Exception:
        gradient = None
    
    qnn = SamplerQNN(
        circuit=qc,
        sampler=sampler,
        input_params=feature_params,
        weight_params=weight_params,
        interpret=interpret_index,
        output_shape=num_classes,
        gradient=gradient,
        input_gradients=True
    )
    
    return TorchConnector(qnn)


# =============================================================================
# QNN PARA TEST EN HARDWARE REAL
# =============================================================================
def build_quantum_qnn_real_hardware(
    n_qubits: int,
    quantum_depth: int,
    backend_name: str,
    num_classes: int = 2,
    shots: int = 10,
    apply_dd: bool = True
):
    """Construye QNN con hardware real IBM."""
    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    backend = service.backend(backend_name)
    
    print(f"[INFO] Backend: {backend.name}")
    print(f"[INFO] Qubits: {backend.num_qubits}")
    
    # Construir circuito
    qc, feature_params, var_params = build_quantum_circuit(n_qubits, quantum_depth)
    weight_params = [p for sub in var_params for p in sub]
    
    # Añadir mediciones
    qc.measure_all()
    
    # Transpilación
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    qc_transpiled = pm.run(qc)
    print(f"[INFO] Circuito transpilado: {qc_transpiled.depth()} profundidad")
    
    # Dynamical Decoupling
    if apply_dd:
        try:
            dd_sequence = [XGate(), XGate()]
            scheduling_pm = PassManager([
                ALAPScheduleAnalysis(target=backend.target),
                PadDynamicalDecoupling(target=backend.target, dd_sequence=dd_sequence),
            ])
            qc_transpiled = scheduling_pm.run(qc_transpiled)
            print("[INFO] Dynamical Decoupling habilitado")
        except Exception as e:
            print(f"[WARN] DD no aplicado: {e}")
    
    # Sampler
    sampler = SamplerV2(backend)
    sampler.options.default_shots = shots
    
    def interpret_index(bit_int: int) -> int:
        return bin(bit_int).count("1") % num_classes
    
    qnn = SamplerQNN(
        circuit=qc_transpiled,
        sampler=sampler,
        input_params=feature_params,
        weight_params=weight_params,
        interpret=interpret_index,
        output_shape=num_classes,
        input_gradients=False
    )
    
    return TorchConnector(qnn), pm


# =============================================================================
# MODELO HÍBRIDO
# =============================================================================
class QuantumNetTorch(nn.Module):
    """Red híbrida clásica-cuántica."""
    def __init__(self, in_features: int, n_qubits: int, q_layer: nn.Module):
        super().__init__()
        self.pre_net = nn.Linear(in_features, n_qubits)
        self.q_layer = q_layer
    
    def forward(self, x: torch.Tensor):
        z = self.pre_net(x)
        q_input = torch.tanh(z) * (np.pi / 2.0)
        return self.q_layer(q_input)


# =============================================================================
# DATASET
# =============================================================================
def _resolve_dataset_dir(name: str):
    """Encuentra directorio del dataset."""
    script_root = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    candidates = [
        os.path.join(script_root, 'datasets', name),
        os.path.join(cwd, 'datasets', name),
        os.path.join(script_root, 'Resultados', 'datasets', name),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, 'train')) and os.path.isdir(os.path.join(c, 'test')):
            return c
    raise FileNotFoundError(f"Dataset '{name}' no encontrado")


# =============================================================================
# ENTRENAMIENTO
# =============================================================================
def train_model(
    dataset_name: str,
    backbone_name: str,
    n_qubits: int,
    depth: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    shots: int
):
    """Entrena el modelo híbrido en simulador."""
    print("\n" + "="*80)
    print("FASE 1: ENTRENAMIENTO EN SIMULADOR")
    print("="*80)
    print(f"Backbone: {backbone_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Configuración: {n_qubits} qubits, depth={depth}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    print("="*80 + "\n")
    
    # Cargar dataset
    data_dir = _resolve_dataset_dir(dataset_name)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    full_train = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
    test_ds = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
    
    train_size = int(0.8 * len(full_train))
    val_size = len(full_train) - train_size
    train_ds, val_ds = random_split(full_train, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    num_classes = len(full_train.classes)
    print(f"[INFO] Classes: {full_train.classes}")
    print(f"[INFO] Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Construir modelo
    print("\n[INFO] Construyendo modelo híbrido...")
    base_model = _safe_load_model(backbone_name).to(device)
    for p in base_model.parameters():
        p.requires_grad = False
    
    in_features = get_in_features(base_model, backbone_name)
    q_layer = build_quantum_qnn_simulator(n_qubits, depth, num_classes, shots)
    q_head = QuantumNetTorch(in_features, n_qubits, q_layer).to(device)
    hybrid = replace_classifier(base_model, backbone_name, q_head)
    
    # Training setup
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam([p for p in hybrid.parameters() if p.requires_grad], lr=learning_rate)
    sched = lr_scheduler.StepLR(opt, step_size=5, gamma=0.9)
    
    def eval_loader(loader):
        hybrid.eval()
        correct = total = 0
        with torch.no_grad():
            for xi, yi in loader:
                xi, yi = xi.to(device), yi.to(device)
                out = hybrid(xi)
                _, pr = torch.max(out, 1)
                total += yi.size(0)
                correct += (pr == yi).sum().item()
        return correct / total if total else 0.0
    
    # Training loop
    best_val_acc = 0.0
    best_weights = None
    train_losses = []
    val_accs = []
    
    t0 = time.time()
    
    for epoch in range(epochs):
        hybrid.train()
        running_loss = 0.0
        n_batches = 0
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = hybrid(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            running_loss += loss.item()
            n_batches += 1
        
        sched.step()
        avg_loss = running_loss / n_batches
        val_acc = eval_loader(val_loader)
        
        train_losses.append(avg_loss)
        val_accs.append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, val_acc={val_acc:.2%}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(hybrid.state_dict())
    
    train_time = time.time() - t0
    
    # Cargar mejores pesos
    if best_weights:
        hybrid.load_state_dict(best_weights)
    
    # Test en simulador
    test_acc = eval_loader(test_loader)
    
    print(f"\n[RESULTADO] Train time: {train_time:.1f}s")
    print(f"[RESULTADO] Best val acc: {best_val_acc:.2%}")
    print(f"[RESULTADO] Test acc (simulador): {test_acc:.2%}")
    
    # Guardar modelo
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"REAL_HW_{backbone_name}_{dataset_name}_{timestamp}.pth"
    torch.save(hybrid.state_dict(), model_path)
    print(f"[INFO] Modelo guardado: {model_path}")
    
    return hybrid, model_path, test_loader, full_train.classes


# =============================================================================
# TEST EN HARDWARE REAL
# =============================================================================
def test_on_real_hardware(
    hybrid_model: nn.Module,
    model_path: str,
    test_loader: DataLoader,
    classes: list,
    backbone_name: str,
    n_qubits: int,
    depth: int,
    backend_name: str,
    shots: int
):
    """Ejecuta test en hardware cuántico real."""
    print("\n" + "="*80)
    print("FASE 2: TEST EN HARDWARE REAL IBM QUANTUM")
    print("="*80)
    print(f"Backend: {backend_name}")
    print(f"Shots: {shots}")
    print(f"Configuración: {n_qubits} qubits, depth={depth}")
    print("="*80 + "\n")
    
    # Reconstruir modelo con hardware real
    print("[INFO] Construyendo modelo con hardware real...")
    base_model = _safe_load_model(backbone_name).to(device)
    for p in base_model.parameters():
        p.requires_grad = False
    
    in_features = get_in_features(base_model, backbone_name)
    q_layer_real, _ = build_quantum_qnn_real_hardware(
        n_qubits=n_qubits,
        quantum_depth=depth,
        backend_name=backend_name,
        num_classes=len(classes),
        shots=shots
    )
    
    q_head_real = QuantumNetTorch(in_features, n_qubits, q_layer_real).to(device)
    hybrid_real = replace_classifier(base_model, backbone_name, q_head_real)
    
    # Cargar pesos entrenados
    print(f"[INFO] Cargando pesos desde {model_path}...")
    state_dict = torch.load(model_path, map_location=device)
    hybrid_real.load_state_dict(state_dict, strict=False)
    print("[SUCCESS] Pesos cargados correctamente")
    
    hybrid_real.eval()
    
    # Evaluación
    print("\n[INFO] Iniciando evaluación en hardware real...")
    print("[WARN] Esto puede tardar varios minutos.\n")
    
    y_true, y_pred, y_scores = [], [], []
    correct = total = 0
    
    t0 = time.time()
    
    with torch.no_grad():
        for batch_idx, (xb, yb) in enumerate(test_loader):
            batch_start = time.time()
            xb = xb.to(device)
            
            out = hybrid_real(xb)
            probs = torch.softmax(out, dim=1)
            _, pr = torch.max(out, 1)
            
            y_true.extend(yb.tolist())
            y_pred.extend(pr.cpu().tolist())
            if len(classes) == 2:
                y_scores.extend(probs[:, 1].cpu().tolist())
            
            total += yb.size(0)
            correct += (pr.cpu() == yb).sum().item()
            
            batch_time = time.time() - batch_start
            print(f"Batch {batch_idx+1}/{len(test_loader)}: "
                  f"acc={correct/total:.2%}, time={batch_time:.1f}s")
    
    test_time = time.time() - t0
    test_acc = correct / total
    
    # Métricas
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{'='*80}")
    print("RESULTADOS FINALES - HARDWARE REAL")
    print(f"{'='*80}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Test Time: {test_time:.1f}s")
    print(f"Samples: {total}")
    
    if len(classes) == 2 and y_scores:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        print(f"AUC-ROC: {roc_auc:.4f}")
    
    print(f"{'='*80}\n")
    
    # Guardar métricas
    metrics_dir = os.path.join("static", "real_hardware_metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    run_id = f"COMPLETE_{backend_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    plt.figure(figsize=(8, 6))
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix - Real Hardware\n{backend_name}')
    plt.savefig(os.path.join(metrics_dir, f"{run_id}_confmat.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Summary
    summary_path = os.path.join(metrics_dir, f"{run_id}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write(f"COMPLETE TRAIN + REAL HARDWARE TEST\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Backbone: {backbone_name}\n")
        f.write(f"Backend: {backend_name}\n")
        f.write(f"Qubits: {n_qubits}, Depth: {depth}\n")
        f.write(f"Shots: {shots}\n\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"Test Time: {test_time:.1f}s\n")
    
    print(f"[INFO] Métricas guardadas en {metrics_dir}/")
    
    return {
        'accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'test_time': test_time
    }


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Entrenamiento y test completo en hardware real IBM Quantum",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
    # Ejecución con valores por defecto (más rápido):
    python train_and_test_real_hardware.py
    
    # Personalizar épocas y shots:
    python train_and_test_real_hardware.py --epochs 5 --shots 50
    
    # Usar otro backend:
    python train_and_test_real_hardware.py --backend ibm_brussels
    
    # Usar ResNet18 en lugar de MobileNetV2:
    python train_and_test_real_hardware.py --backbone resnet18
        """
    )
    
    parser.add_argument('--backbone', type=str, default=DEFAULT_CONFIG['backbone'],
                        choices=['mobilenetv2', 'resnet18', 'efficientnet_b0'],
                        help=f"Backbone (default: {DEFAULT_CONFIG['backbone']})")
    parser.add_argument('--dataset', type=str, default=DEFAULT_CONFIG['dataset'],
                        help=f"Dataset (default: {DEFAULT_CONFIG['dataset']})")
    parser.add_argument('--n-qubits', type=int, default=DEFAULT_CONFIG['n_qubits'],
                        help=f"Número de qubits (default: {DEFAULT_CONFIG['n_qubits']})")
    parser.add_argument('--depth', type=int, default=DEFAULT_CONFIG['depth'],
                        help=f"Profundidad del circuito (default: {DEFAULT_CONFIG['depth']})")
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG['epochs'],
                        help=f"Épocas de entrenamiento (default: {DEFAULT_CONFIG['epochs']})")
    parser.add_argument('--batch-size', type=int, default=DEFAULT_CONFIG['batch_size'],
                        help=f"Batch size (default: {DEFAULT_CONFIG['batch_size']})")
    parser.add_argument('--lr', type=float, default=DEFAULT_CONFIG['learning_rate'],
                        help=f"Learning rate (default: {DEFAULT_CONFIG['learning_rate']})")
    parser.add_argument('--shots', type=int, default=DEFAULT_CONFIG['shots_test'],
                        help=f"Shots para hardware real (default: {DEFAULT_CONFIG['shots_test']})")
    parser.add_argument('--backend', type=str, default=DEFAULT_CONFIG['backend'],
                        help=f"Backend IBM (default: {DEFAULT_CONFIG['backend']})")
    parser.add_argument('--train-only', action='store_true',
                        help="Solo entrenar, sin test en hardware real")
    parser.add_argument('--test-only', type=str, metavar='MODEL_PATH',
                        help="Solo test en hardware real con modelo existente")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("QUANTUM TRANSFER LEARNING - ENTRENAMIENTO Y TEST EN HARDWARE REAL")
    print("="*80)
    print(f"Configuración:")
    print(f"  Backbone: {args.backbone}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Qubits: {args.n_qubits}, Depth: {args.depth}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Shots (hardware real): {args.shots}")
    print(f"  Backend: {args.backend}")
    print("="*80 + "\n")
    
    if args.test_only:
        # Solo test con modelo existente
        print(f"[INFO] Modo test-only con modelo: {args.test_only}")
        
        data_dir = _resolve_dataset_dir(args.dataset)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        test_ds = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
        test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
        
        test_on_real_hardware(
            hybrid_model=None,
            model_path=args.test_only,
            test_loader=test_loader,
            classes=test_ds.classes,
            backbone_name=args.backbone,
            n_qubits=args.n_qubits,
            depth=args.depth,
            backend_name=args.backend,
            shots=args.shots
        )
    else:
        # Flujo completo: entrenar + test
        t_total = time.time()
        
        # Fase 1: Entrenamiento
        hybrid, model_path, test_loader, classes = train_model(
            dataset_name=args.dataset,
            backbone_name=args.backbone,
            n_qubits=args.n_qubits,
            depth=args.depth,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            shots=DEFAULT_CONFIG['shots_train']
        )
        
        if not args.train_only:
            # Fase 2: Test en hardware real
            results = test_on_real_hardware(
                hybrid_model=hybrid,
                model_path=model_path,
                test_loader=test_loader,
                classes=list(classes),
                backbone_name=args.backbone,
                n_qubits=args.n_qubits,
                depth=args.depth,
                backend_name=args.backend,
                shots=args.shots
            )
        
        total_time = time.time() - t_total
        print(f"\n[SUCCESS] Proceso completo finalizado en {total_time:.1f}s ({total_time/60:.1f} min)")
    
    return 0


if __name__ == '__main__':
    exit(main())
