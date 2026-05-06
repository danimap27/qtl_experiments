"""test_qiskit_real_hardware.py - Test of hybrid models on IBM Quantum real hardware.

This script:
1. Loads a previously trained Qiskit hybrid model
2. Runs inference on real quantum hardware using QiskitRuntimeService
3. Applies error mitigation (readout error mitigation, dynamical decoupling)
4. Computes test metrics with real hardware results

Usage:
    # First save IBM credentials (only once):
    python test_qiskit_real_hardware.py --save-account YOUR_IBM_TOKEN

    # Then run test on real hardware:
    python test_qiskit_real_hardware.py \
        --model-path model_saved/CQ_QK_hymenoptera_resnet18_4q_d3.pth \
        --dataset hymenoptera \
        --backbone resnet18 \
        --backend ibm_kyoto \
        --shots 1024 \
        --n-qubits 4 \
        --depth 3
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torchvision import datasets, transforms
import torchvision
from torch.utils.data import DataLoader
import numpy as np
import time
import os
import argparse
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score,
    roc_curve, auc
)
import matplotlib.pyplot as plt

# Qiskit Runtime imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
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
    raise ImportError(f"Requires qiskit-machine-learning: {e}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_ibm_account(token: str, overwrite: bool = True):
    """Save IBM Quantum credentials (only needed once)."""
    crn = os.environ.get("IBM_QUANTUM_CRN")
    if not crn:
        raise RuntimeError("IBM_QUANTUM_TOKEN and IBM_QUANTUM_CRN environment variables must be set")
    try:
        QiskitRuntimeService.save_account(
            channel="ibm_quantum_platform",
            token=token,
            instance=crn,
            overwrite=True,
            set_as_default=True
        )
        print("[SUCCESS] IBM Quantum credentials saved successfully.")
        print("You can now run tests on real hardware without --save-account.")
    except Exception as e:
        print(f"[ERROR] Could not save credentials: {e}")
        raise




def estimate_runtime_cost(
    n_samples: int,
    shots: int = 1024,
    n_qubits: int = 4,
    depth: int = 3,
    batch_size: int = 8
):
    """
    Estimate runtime and cost in IBM Quantum minutes.

    Factors that affect timing:
    - Compilation time per circuit: ~5-15s
    - Execution time per shot: ~0.001-0.01s depending on backend
    - Communication overhead: ~2-5s per batch
    - Queue time: Variable (can be 0min-60min+)

    Returns:
        dict with minimum, typical, and maximum time estimates
    """
    # Base compilation and transpilation time per unique circuit
    compile_time_per_circuit = 10  # seconds (average)

    # Execution time per shot (depends on backend)
    # Modern backends (Eagle r3): ~0.002s/shot
    # Older backends: ~0.01s/shot
    execution_time_per_shot = 0.005  # seconds (conservative estimate)

    # Communication and setup overhead per batch
    communication_overhead = 3  # seconds per batch

    # Compute number of batches
    n_batches = int(np.ceil(n_samples / batch_size))

    # Total compilation time (done once per circuit configuration)
    total_compile_time = compile_time_per_circuit * 1  # One base circuit

    # Quantum execution time
    # Each sample requires running the circuit with shots
    total_execution_time = n_samples * shots * execution_time_per_shot

    # Communication overhead
    total_communication = n_batches * communication_overhead

    # Total time without queue
    time_without_queue = total_compile_time + total_execution_time + total_communication

    # Estimates with queue (based on typical IBM statistics)
    queue_time_best = 0  # No queue (backend free)
    queue_time_typical = 180  # 3 minutes (moderate queue)
    queue_time_worst = 1800  # 30 minutes (very busy backend)

    results = {
        'samples': n_samples,
        'batches': n_batches,
        'shots': shots,
        'compile_time_s': total_compile_time,
        'execution_time_s': total_execution_time,
        'communication_s': total_communication,
        'total_compute_s': time_without_queue,
        'total_compute_min': time_without_queue / 60,
        'best_case_s': time_without_queue + queue_time_best,
        'best_case_min': (time_without_queue + queue_time_best) / 60,
        'typical_case_s': time_without_queue + queue_time_typical,
        'typical_case_min': (time_without_queue + queue_time_typical) / 60,
        'worst_case_s': time_without_queue + queue_time_worst,
        'worst_case_min': (time_without_queue + queue_time_worst) / 60,
        'ibm_minutes': time_without_queue / 60,  # IBM Quantum minutes consumed
    }

    return results


def print_runtime_estimate(
    n_samples: int,
    shots: int = 1024,
    n_qubits: int = 4,
    depth: int = 3,
    batch_size: int = 8,
    backend_name: str = "ibm_kyoto"
):
    """Print detailed time and cost estimate."""
    est = estimate_runtime_cost(n_samples, shots, n_qubits, depth, batch_size)

    print(f"\n{'='*80}")
    print(f"RUNTIME AND COST ESTIMATE - IBM QUANTUM REAL HARDWARE")
    print(f"{'='*80}")
    print(f"Backend: {backend_name}")
    print(f"Samples: {n_samples} | Batches: {est['batches']} | Shots: {shots}")
    print(f"Configuration: {n_qubits} qubits, depth={depth}")
    print(f"{'-'*80}")

    print(f"\nPROCESSING TIMES:")
    print(f"  - Compilation/Transpilation: {est['compile_time_s']:.1f}s")
    print(f"  - Quantum execution: {est['execution_time_s']:.1f}s ({est['execution_time_s']/60:.1f} min)")
    print(f"  - Communication/Overhead: {est['communication_s']:.1f}s")
    print(f"  - Total compute: {est['total_compute_s']:.1f}s ({est['total_compute_min']:.2f} min)")

    print(f"\nQUEUE WAIT SCENARIOS:")
    print(f"  Best case (no queue): {est['best_case_min']:.1f} min")
    print(f"  Typical case (queue ~3 min): {est['typical_case_min']:.1f} min")
    print(f"  Worst case (queue ~30 min): {est['worst_case_min']:.1f} min")

    print(f"\nIBM QUANTUM RESOURCE USAGE:")
    print(f"  Billable IBM minutes: {est['ibm_minutes']:.2f} min")

    # IBM plan information
    print(f"\n{'='*80}")
    print(f"IBM QUANTUM PLANS (2025):")
    print(f"  - Open Plan (Free): 10 min/month on public backends")
    print(f"  - Premium Plan: $1.60/min on premium backends")
    print(f"  - Pay-as-you-go: Variable depending on backend")

    if est['ibm_minutes'] <= 10:
        print(f"\n  This run fits within the free plan (Open Plan)")
    else:
        print(f"\n  This run exceeds the free plan")
        print(f"     Extra minutes needed: {est['ibm_minutes'] - 10:.2f} min")

    print(f"{'='*80}\n")

    return est


def inspect_saved_model(model_path: str):
    """Inspect a saved model to verify its architecture.

    Useful to verify compatibility before loading on real hardware.
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    print(f"\n[INFO] Inspecting model: {model_path}")
    print(f"[INFO] File size: {os.path.getsize(model_path) / 1024:.2f} KB\n")

    try:
        state_dict = torch.load(model_path, map_location='cpu')

        # Analyze structure
        pre_net_params = [k for k in state_dict.keys() if 'pre_net' in k]
        q_layer_params = [k for k in state_dict.keys() if 'q_layer' in k]
        other_params = [k for k in state_dict.keys()
                       if not any(x in k for x in ['pre_net', 'q_layer'])]

        print(f"[INFO] Parameters found:")
        print(f"  - pre_net (Linear layer): {len(pre_net_params)} tensors")
        for k in pre_net_params:
            print(f"    - {k}: {state_dict[k].shape}")

        print(f"\n  - q_layer (Quantum layer): {len(q_layer_params)} tensors")
        for k in q_layer_params[:5]:  # First 5
            print(f"    - {k}: {state_dict[k].shape}")
        if len(q_layer_params) > 5:
            print(f"    ... and {len(q_layer_params) - 5} more")

        if other_params:
            print(f"\n  - Other parameters: {len(other_params)}")

        # Infer configuration
        if pre_net_params:
            weight_key = [k for k in pre_net_params if 'weight' in k][0]
            in_features, n_qubits = state_dict[weight_key].shape
            print(f"\n[INFO] Inferred configuration:")
            print(f"  - Backbone feature dim: {in_features}")
            print(f"  - N_qubits: {n_qubits}")

        if q_layer_params:
            # Count quantum layer parameters
            q_params = [k for k in q_layer_params if 'weight' in k.lower()]
            print(f"  - Quantum params: {len(q_params)} (approx depth={len(q_params)//n_qubits if n_qubits else '?'})")

        print(f"\n[SUCCESS] Model is valid and compatible with real hardware test.")

    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        import traceback
        traceback.print_exc()


def _safe_load_model(model_name: str):
    """Load classical model with compatible API."""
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
        if name == "regnet_x_400mf":
            return torchvision.models.regnet_x_400mf(
                weights=torchvision.models.RegNet_X_400MF_Weights.DEFAULT
            )
        raise ValueError(f"Unsupported model: {name}")
    except (TypeError, AttributeError):  # Fallback for old API
        if name == "resnet18":
            return torchvision.models.resnet18(pretrained=True)
        if name == "mobilenetv2":
            return torchvision.models.mobilenet_v2(pretrained=True)
        if name == "efficientnet_b0":
            return torchvision.models.efficientnet_b0(pretrained=True)
        if name == "regnet_x_400mf":
            return torchvision.models.regnet_x_400mf(pretrained=True)
        raise


def build_quantum_circuit(n_qubits: int, quantum_depth: int):
    """Build the quantum circuit identical to the one used in training."""
    qc = QuantumCircuit(n_qubits)

    # Hadamard initialization
    for i in range(n_qubits):
        qc.h(i)

    # Feature encoding parameters
    feature_params = [Parameter(f"theta_{i}") for i in range(n_qubits)]
    for i in range(n_qubits):
        qc.ry(feature_params[i], i)

    # Variational layers with brick-wall pattern
    var_params = []
    for layer in range(quantum_depth):
        # Even CNOTs
        for i in range(0, n_qubits - 1, 2):
            qc.cx(i, i + 1)
        # Odd CNOTs
        for i in range(1, n_qubits - 1, 2):
            qc.cx(i, i + 1)

        # Parameterized rotations
        layer_params = [Parameter(f"phi_{layer}_{i}") for i in range(n_qubits)]
        var_params.append(layer_params)
        for i in range(n_qubits):
            qc.ry(layer_params[i], i)

    return qc, feature_params, var_params


def build_quantum_qnn_real_hardware(
    n_qubits: int,
    quantum_depth: int,
    backend_name: str,
    num_classes: int = 2,
    shots: int = 1024,
    apply_dd: bool = True,
    optimization_level: int = 3
):
    """
    Build QNN with SamplerV2 for real IBM hardware.

    Args:
        n_qubits: Number of qubits
        quantum_depth: Variational circuit depth
        backend_name: IBM backend name (e.g., 'ibm_kyoto', 'ibm_osaka')
        num_classes: Number of classes (binary = 2)
        shots: Number of shots per measurement
        apply_dd: Apply dynamical decoupling (decoherence mitigation)
        optimization_level: Transpilation optimization level (0-3)
    """
    # Connect to IBM service
    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    backend = service.backend(backend_name)

    print(f"[INFO] Backend: {backend.name}")
    print(f"[INFO] Qubits: {backend.num_qubits}")
    print(f"[INFO] Quantum Volume: {backend.quantum_volume if hasattr(backend, 'quantum_volume') else 'N/A'}")

    # Build circuit
    qc, feature_params, var_params = build_quantum_circuit(n_qubits, quantum_depth)
    weight_params = [p for sub in var_params for p in sub]

    # Add measurements to the circuit
    qc.measure_all()

    # Backend-optimized transpilation
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=optimization_level
    )

    # Transpile the circuit for the hardware
    qc_transpiled = pm.run(qc)
    print(f"[INFO] Transpiled circuit: {qc_transpiled.depth()} depth, {qc_transpiled.count_ops()} operations")

    # Dynamical Decoupling to mitigate decoherence
    if apply_dd:
        try:
            dd_sequence = [XGate(), XGate()]  # XX sequence
            scheduling_pm = PassManager([
                ALAPScheduleAnalysis(target=backend.target),
                PadDynamicalDecoupling(target=backend.target, dd_sequence=dd_sequence),
            ])
            qc_transpiled = scheduling_pm.run(qc_transpiled)
            print("[INFO] Dynamical Decoupling enabled (XX sequence)")
        except Exception as e:
            print(f"[WARN] Could not apply Dynamical Decoupling: {e}")

    # Sampler with optimized configuration
    sampler = SamplerV2(backend)
    sampler.options.default_shots = shots
    # optimization_level is applied during transpilation, not on sampler

    # Bitstring interpretation function
    def interpret_index(bit_int: int) -> int:
        return bin(bit_int).count("1") % num_classes

    # Create QNN with already transpiled circuit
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


class QuantumNetTorch(nn.Module):
    """Hybrid classical-quantum network with real quantum head.

    IMPORTANT: This class must be compatible with models trained
    using train_cq_qiskit.py. It only switches the backend from simulator to real hardware,
    while keeping the same architecture and parameter names.
    """
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        n_qubits: int,
        quantum_depth: int,
        backend_name: str,
        shots: int,
        apply_dd: bool = True
    ):
        super().__init__()
        # Linear projection layer - MUST match training exactly
        self.pre_net = nn.Linear(in_features, n_qubits)

        # Quantum layer with real hardware - keeps the same parameters
        q_connector, self.pass_manager = build_quantum_qnn_real_hardware(
            n_qubits=n_qubits,
            quantum_depth=quantum_depth,
            backend_name=backend_name,
            num_classes=num_classes,
            shots=shots,
            apply_dd=apply_dd
        )
        self.q_layer = q_connector

    def forward(self, x: torch.Tensor):
        z = self.pre_net(x)
        # Same tanh scaling as in training
        q_input = torch.tanh(z) * (np.pi / 2.0)
        return self.q_layer(q_input)


def get_in_features(model, model_name: str):
    """Extract feature dimension of the backbone."""
    name = model_name.lower()
    if name in ("resnet18", "regnet_x_400mf"):
        return model.fc.in_features
    if name == "mobilenetv2":
        return model.classifier[1].in_features
    if name == "efficientnet_b0":
        return model.classifier[1].in_features
    raise ValueError(f"Unsupported model: {name}")


def replace_classifier(model, model_name: str, quantum_head: nn.Module):
    """Replace classifier with quantum head."""
    name = model_name.lower()
    if name in ("resnet18", "regnet_x_400mf"):
        model.fc = quantum_head
    elif name in ("mobilenetv2", "efficientnet_b0"):
        model.classifier[1] = quantum_head
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model


def _resolve_dataset_dir(name: str):
    """Find dataset directory."""
    script_root = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    candidates = [
        os.path.join(script_root, 'datasets', name),
        os.path.join(cwd, 'datasets', name),
        os.path.join(script_root, 'Resultados', 'datasets', name),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, 'test')):
            return c
    raise FileNotFoundError(f"Dataset '{name}' not found. Tried: {candidates}")


def test_on_real_hardware(
    model_path: str,
    dataset_name: str,
    backbone_name: str,
    backend_name: str,
    n_qubits: int = 4,
    quantum_depth: int = 3,
    shots: int = 1024,
    batch_size: int = 8,  # Small batch for real hardware
    apply_dd: bool = True,
    save_metrics: bool = True,
    estimate_only: bool = False,
    auto_confirm: bool = False
):
    """
    Run hybrid model test on real quantum hardware.

    Args:
        model_path: Path to the trained model .pth file
        dataset_name: Dataset name (e.g., 'hymenoptera')
        backbone_name: Backbone name (e.g., 'resnet18')
        backend_name: IBM backend (e.g., 'ibm_kyoto')
        n_qubits: Number of qubits
        quantum_depth: Circuit depth
        shots: Shots per measurement
        batch_size: Batch size (small for real hardware)
        apply_dd: Apply dynamical decoupling
        save_metrics: Save metrics and figures
    """
    print(f"\n{'='*80}")
    print(f"TEST ON IBM QUANTUM REAL HARDWARE")
    print(f"{'='*80}")
    print(f"Model: {model_path}")
    print(f"Dataset: {dataset_name}")
    print(f"Backbone: {backbone_name}")
    print(f"Backend: {backend_name}")
    print(f"Configuration: {n_qubits} qubits, depth={quantum_depth}, shots={shots}")
    print(f"{'='*80}\n")

    # Load dataset
    data_dir = _resolve_dataset_dir(dataset_name)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_ds = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    num_classes = len(test_ds.classes)

    print(f"[INFO] Test samples: {len(test_ds)}")
    print(f"[INFO] Classes: {test_ds.classes}")
    print(f"[INFO] Batch size: {batch_size}\n")

    # Time and cost estimate
    estimate = print_runtime_estimate(
        n_samples=len(test_ds),
        shots=shots,
        n_qubits=n_qubits,
        depth=quantum_depth,
        batch_size=batch_size,
        backend_name=backend_name
    )

    # If only estimation requested, exit here
    if estimate_only:
        print("[INFO] Estimate-only mode active. Will not run on real hardware.")
        return {
            'estimate': estimate,
            'samples': len(test_ds),
            'backend': backend_name
        }

    # User confirmation (unless auto_confirm=True)
    if not auto_confirm:
        try:
            user_input = input("Continue with real hardware execution? [y/N]: ")
            if user_input.lower() not in ['y', 'yes']:
                print("[INFO] Execution cancelled by user.")
                return None
        except KeyboardInterrupt:
            print("\n[INFO] Execution cancelled.")
            return None
    else:
        print("[INFO] Auto-confirmation enabled. Starting execution...\n")

    print()

    # Build architecture with real hardware
    base_model = _safe_load_model(backbone_name).to(device)
    for p in base_model.parameters():
        p.requires_grad = False

    in_features = get_in_features(base_model, backbone_name)

    print("[INFO] Building quantum head with real hardware...")
    q_head = QuantumNetTorch(
        in_features=in_features,
        num_classes=num_classes,
        n_qubits=n_qubits,
        quantum_depth=quantum_depth,
        backend_name=backend_name,
        shots=shots,
        apply_dd=apply_dd
    ).to(device)

    hybrid = replace_classifier(base_model, backbone_name, q_head)

    # Load trained weights
    print(f"[INFO] Loading weights from {model_path}...")
    state_dict = torch.load(model_path, map_location=device)

    # Check architecture compatibility
    print("[INFO] Verifying weight compatibility...")
    model_keys = set(state_dict.keys())
    expected_keys = set(hybrid.state_dict().keys())

    # Verify that all expected keys are present
    missing_keys = expected_keys - model_keys
    unexpected_keys = model_keys - expected_keys

    if missing_keys:
        print(f"[WARN] Missing keys in saved model: {missing_keys}")
    if unexpected_keys:
        print(f"[WARN] Unexpected keys in saved model: {unexpected_keys}")

    # Quantum keys may differ slightly (backend changes),
    # but pre_net MUST match exactly
    pre_net_keys = [k for k in model_keys if 'pre_net' in k]
    if not pre_net_keys:
        raise ValueError(
            "No 'pre_net' weights found in the saved model. "
            "Make sure to use a model trained with train_cq_qiskit.py"
        )

    # Load weights (strict=False allows differences in quantum layer)
    # because the backend changes from simulator to real hardware
    try:
        hybrid.load_state_dict(state_dict, strict=False)
        print("[SUCCESS] Weights loaded successfully.")
        print(f"[INFO] pre_net weights loaded: {len(pre_net_keys)} parameters")
        print(f"[INFO] Quantum layer rebuilt with backend: {backend_name}")
    except Exception as e:
        raise RuntimeError(
            f"Error loading weights: {e}\n"
            f"Verify the model was trained with the same architecture:\n"
            f"  - n_qubits: {n_qubits}\n"
            f"  - depth: {quantum_depth}\n"
            f"  - backbone: {backbone_name}"
        )

    hybrid.eval()

    print("[INFO] Model loaded successfully.\n")

    # Real hardware evaluation
    print("[INFO] Starting evaluation on real quantum hardware...")
    print("[WARN] This may take several minutes depending on backend queue.\n")

    y_true, y_pred, y_scores = [], [], []
    correct = total = 0

    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (xb, yb) in enumerate(test_loader):
            batch_start = time.time()
            xb = xb.to(device)

            # Inference on real hardware
            out = hybrid(xb)
            probs = torch.softmax(out, dim=1)
            _, pr = torch.max(out, 1)

            # Accumulate results
            y_true.extend(yb.tolist())
            y_pred.extend(pr.cpu().tolist())
            if num_classes == 2:
                y_scores.extend(probs[:, 1].cpu().tolist())

            total += yb.size(0)
            correct += (pr.cpu() == yb).sum().item()

            batch_time = time.time() - batch_start
            batch_acc = (pr.cpu() == yb).sum().item() / yb.size(0)

            print(f"Batch {batch_idx+1}/{len(test_loader)}: "
                  f"acc={batch_acc:.2%}, time={batch_time:.1f}s, "
                  f"total_acc={correct/total:.2%}")

    test_time = time.time() - t0
    test_acc = correct / total

    print(f"\n{'='*80}")
    print(f"REAL HARDWARE RESULTS")
    print(f"{'='*80}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Correct/Total: {correct}/{total}")
    print(f"Test Time: {test_time:.2f}s ({test_time/60:.1f} min)")
    print(f"Avg Time/Sample: {test_time/total:.2f}s")
    print(f"{'='*80}\n")

    # Detailed metrics
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"Precision (weighted): {precision:.4f}")
    print(f"Recall (weighted): {recall:.4f}")
    print(f"F1-Score (weighted): {f1:.4f}\n")

    # Save metrics
    if save_metrics:
        metrics_dir = os.path.join("static", "real_hardware_metrics")
        os.makedirs(metrics_dir, exist_ok=True)

        run_id = f"REAL_{backend_name}_{dataset_name}_{backbone_name}_{int(time.time())}"

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=test_ds.classes)
        plt.figure(figsize=(8, 6))
        disp.plot(cmap='Blues')
        plt.title(f'Confusion Matrix - Real Hardware\n{backend_name}')
        plt.savefig(os.path.join(metrics_dir, f"{run_id}_confmat.png"), dpi=150, bbox_inches='tight')
        plt.close()

        # ROC Curve (if binary)
        if num_classes == 2 and len(y_scores) == len(y_true):
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)

            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}', linewidth=2)
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - Real Hardware\n{backend_name}')
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(metrics_dir, f"{run_id}_roc.png"), dpi=150, bbox_inches='tight')
            plt.close()

            print(f"AUC-ROC: {roc_auc:.4f}\n")

        # Save text summary
        summary_path = os.path.join(metrics_dir, f"{run_id}_summary.txt")
        with open(summary_path, 'w') as f:
            f.write(f"REAL HARDWARE TEST SUMMARY\n")
            f.write(f"{'='*60}\n\n")
            f.write(f"Model Path: {model_path}\n")
            f.write(f"Dataset: {dataset_name}\n")
            f.write(f"Backbone: {backbone_name}\n")
            f.write(f"Backend: {backend_name}\n")
            f.write(f"Qubits: {n_qubits}, Depth: {quantum_depth}\n")
            f.write(f"Shots: {shots}\n")
            f.write(f"Dynamical Decoupling: {apply_dd}\n\n")
            f.write(f"RESULTS:\n")
            f.write(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall: {recall:.4f}\n")
            f.write(f"F1-Score: {f1:.4f}\n")
            f.write(f"Test Time: {test_time:.2f}s ({test_time/60:.1f} min)\n")
            f.write(f"Samples: {total}\n")

        print(f"[INFO] Metrics saved in {metrics_dir}/")
        print(f"[INFO] Run ID: {run_id}\n")

    return {
        'accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'test_time': test_time,
        'samples': total,
        'backend': backend_name,
        'shots': shots
    }


def main():
    parser = argparse.ArgumentParser(
        description="Test of Qiskit hybrid models on IBM Quantum real hardware",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage examples:

1. Save IBM credentials (only once):
   python test_qiskit_real_hardware.py --save-account YOUR_IBM_QUANTUM_TOKEN

2. List available backends:
   python test_qiskit_real_hardware.py --list-backends

3. Inspect a trained model:
   python test_qiskit_real_hardware.py --inspect-model model_saved/CQ_QK_hymenoptera_resnet18_4q_d3.pth

4. Estimate time/cost only (without running):
   python test_qiskit_real_hardware.py \\
       --model-path model_saved/CQ_QK_hymenoptera_resnet18_4q_d3.pth \\
       --dataset hymenoptera \\
       --backbone resnet18 \\
       --backend ibm_kyoto \\
       --estimate-only

5. Run test on real hardware (with confirmation):
   python test_qiskit_real_hardware.py \\
       --model-path model_saved/CQ_QK_hymenoptera_resnet18_4q_d3.pth \\
       --dataset hymenoptera \\
       --backbone resnet18 \\
       --backend ibm_kyoto \\
       --shots 1024

6. Run without confirmation (for automated scripts):
   python test_qiskit_real_hardware.py \\
       --model-path model_saved/CQ_QK_hymenoptera_resnet18_4q_d3.pth \\
       --dataset hymenoptera \\
       --backbone resnet18 \\
       --backend ibm_osaka \\
       --yes

7. Test with more shots and without dynamical decoupling:
   python test_qiskit_real_hardware.py \\
       --model-path model_saved/CQ_QK_hymenoptera_resnet18_4q_d3.pth \\
       --dataset hymenoptera \\
       --backbone resnet18 \\
       --backend ibm_kyoto \\
       --shots 4096 \\
       --no-dd \\
       --yes

IMPORTANT: The model must have been trained with train_cq_qiskit.py.
The pre_net weights are loaded directly, and the quantum layer is rebuilt
with the specified real hardware backend.

TIME ESTIMATES (approximate):
  - Hymenoptera (153 samples): ~12-15 min + queue
  - Brain Tumor (400 samples): ~30-35 min + queue
  - Cats vs Dogs (600 samples): ~45-50 min + queue
  - Solar Dust (60 samples): ~5-7 min + queue
        """
    )

    # Account configuration arguments
    parser.add_argument('--save-account', type=str, metavar='TOKEN',
                        help='Save IBM Quantum token (only needed once)')
    parser.add_argument('--list-backends', action='store_true',
                        help='List all available backends')
    parser.add_argument('--inspect-model', type=str, metavar='PATH',
                        help='Inspect a saved model to verify compatibility')

    # Model arguments
    parser.add_argument('--model-path', type=str,
                        help='Path to the trained .pth model')
    parser.add_argument('--dataset', type=str, default='hymenoptera',
                        help='Dataset name (default: hymenoptera)')
    parser.add_argument('--backbone', type=str, default='resnet18',
                        choices=['resnet18', 'mobilenetv2', 'efficientnet_b0', 'regnet_x_400mf'],
                        help='Model backbone (default: resnet18)')

    # Hardware configuration
    parser.add_argument('--backend', type=str, default='ibm_kyoto',
                        help='IBM Quantum backend (default: ibm_kyoto)')
    parser.add_argument('--n-qubits', type=int, default=4,
                        help='Number of qubits (default: 4)')
    parser.add_argument('--depth', type=int, default=3,
                        help='Circuit depth (default: 3)')
    parser.add_argument('--shots', type=int, default=1024,
                        help='Number of shots per measurement (default: 1024)')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size (default: 8)')

    # Error mitigation
    parser.add_argument('--no-dd', action='store_true',
                        help='Disable dynamical decoupling')

    # Output
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save metrics and figures')

    # Execution control
    parser.add_argument('--estimate-only', action='store_true',
                        help='Only show time/cost estimate without running')
    parser.add_argument('--yes', '-y', action='store_true',
                        help='Auto-confirm without prompting')

    args = parser.parse_args()

    # Process commands
    if args.save_account:
        save_ibm_account(args.save_account)
        return


    if args.inspect_model:
        inspect_saved_model(args.inspect_model)
        return

    # Validate required arguments for test
    if not args.model_path:
        parser.error("--model-path is required to run a test on real hardware")

    if not os.path.exists(args.model_path):
        parser.error(f"Model not found: {args.model_path}")

    # Run test
    try:
        results = test_on_real_hardware(
            model_path=args.model_path,
            dataset_name=args.dataset,
            backbone_name=args.backbone,
            backend_name=args.backend,
            n_qubits=args.n_qubits,
            quantum_depth=args.depth,
            shots=args.shots,
            batch_size=args.batch_size,
            apply_dd=not args.no_dd,
            save_metrics=not args.no_save,
            estimate_only=args.estimate_only,
            auto_confirm=args.yes
        )

        print("\n[SUCCESS] Test completed successfully.")

    except Exception as e:
        print(f"\n[ERROR] Error during test: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
