"""train_real_hardware.py - Train the hybrid model on real IBM Quantum hardware.

Every forward pass during training runs on a real IBM Quantum processor
(not a simulator). Expect each epoch to take several minutes of QPU time.

Required environment variables:
    IBM_QUANTUM_TOKEN - your IBM Quantum API token
    IBM_QUANTUM_CRN   - the IBM Cloud CRN of your quantum instance

Usage:
    python train_real_hardware.py
    python train_real_hardware.py --epochs 5 --shots 10 --backend ibm_strasbourg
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
from torch.utils.data import DataLoader, random_split, Subset
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score,
    roc_curve, auc
)
import copy
import time
import os
import random
import numpy as np
import argparse
from datetime import datetime


def set_seed(seed: int):
    """Set seeds in torch, numpy and random for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

# Qiskit Runtime for real hardware
from contextlib import nullcontext
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session, Batch
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# Qiskit Machine Learning
try:
    from qiskit_machine_learning.neural_networks import SamplerQNN
    from qiskit_machine_learning.connectors import TorchConnector
except ImportError as e:
    raise ImportError(f"Requires qiskit-machine-learning: {e}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# IBM Cloud credentials are read from environment variables at the point
# they are first needed (see _get_ibm_credentials below). We deliberately do
# not hardcode any token here.
IBM_TOKEN = None
IBM_INSTANCE = None


def _get_ibm_credentials():
    """Read IBM Quantum credentials from environment, raising if missing."""
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("IBM_QUANTUM_CRN")
    if not token or not instance:
        raise RuntimeError(
            "IBM_QUANTUM_TOKEN and IBM_QUANTUM_CRN environment variables must be set"
        )
    return token, instance


# Default config tuned for real hardware (small batch, modest shots).
DEFAULT_CONFIG = {
    'backbone': 'mobilenetv2',
    'dataset': 'hymenoptera',
    'n_qubits': 4,
    'depth': 3,
    'epochs': 10,
    'batch_size': 8,
    'learning_rate': 0.001,
    'shots': 1024,
    'backend': 'ibm_kingston',
    'max_train_samples': 50,
    'max_test_samples': 30,
    'seed': 42,
    'checkpoint_dir': 'checkpoints_real_hw',
    'execution_mode': 'auto',        # 'auto' | 'session' | 'batch' | 'job'
    'max_session_time': '2h',
    'enable_dd': True,               # Dynamical Decoupling via primitive
    'dd_sequence': 'XY4',            # 'XX' | 'XpXm' | 'XY4'
    'enable_twirling': True,         # Pauli twirling on gates + measure
}


# Model loading helpers
def _safe_load_model(model_name: str):
    """Load a torchvision backbone with weights, falling back to legacy API."""
    name = model_name.lower().replace("-", "_")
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
    except (TypeError, AttributeError):
        if name == "resnet18":
            return torchvision.models.resnet18(pretrained=True)
        if name == "mobilenetv2":
            return torchvision.models.mobilenet_v2(pretrained=True)
        if name == "efficientnet_b0":
            return torchvision.models.efficientnet_b0(pretrained=True)
        if name == "regnet_x_400mf":
            return torchvision.models.regnet_x_400mf(pretrained=True)
        raise


def get_in_features(model, model_name: str):
    """Return the feature dimension of the backbone's classifier input."""
    name = model_name.lower().replace("-", "_")
    if name == "resnet18":
        return model.fc.in_features
    if name == "mobilenetv2":
        return model.classifier[1].in_features
    if name == "efficientnet_b0":
        return model.classifier[1].in_features
    if name == "regnet_x_400mf":
        return model.fc.in_features
    raise ValueError(f"Unsupported model: {name}")


def replace_classifier(model, model_name: str, quantum_head: nn.Module):
    """Replace the backbone's classifier with the quantum head."""
    name = model_name.lower().replace("-", "_")
    if name == "resnet18":
        model.fc = quantum_head
    elif name == "mobilenetv2":
        model.classifier[1] = quantum_head
    elif name == "efficientnet_b0":
        model.classifier[1] = quantum_head
    elif name == "regnet_x_400mf":
        model.fc = quantum_head
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model


# Quantum circuit
def build_quantum_circuit(n_qubits: int, quantum_depth: int):
    """Build the variational quantum circuit."""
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
        for i in range(0, n_qubits - 1, 2):
            qc.cx(i, i + 1)
        for i in range(1, n_qubits - 1, 2):
            qc.cx(i, i + 1)

        layer_params = [Parameter(f"phi_{layer}_{i}") for i in range(n_qubits)]
        var_params.append(layer_params)
        for i in range(n_qubits):
            qc.ry(layer_params[i], i)

    return qc, feature_params, var_params


# Real-hardware circuit preparation
def prepare_real_hardware_circuit(
    n_qubits: int,
    quantum_depth: int,
    backend_name: str,
    num_classes: int = 2,
):
    """Connect to IBM Quantum, build and transpile the circuit.

    Returns a dict with everything needed to create the QNN once we have
    a sampler bound to the Session/Batch.
    """
    token, instance = _get_ibm_credentials()
    print(f"\n[INFO] Connecting to IBM Quantum (IBM Cloud)...")
    service = QiskitRuntimeService(
        channel="ibm_cloud",
        instance=instance,
        token=token
    )
    backend = service.backend(backend_name)

    print(f"[INFO] Backend: {backend.name}")
    print(f"[INFO] Available qubits: {backend.num_qubits}")

    qc, feature_params, var_params = build_quantum_circuit(n_qubits, quantum_depth)
    weight_params = [p for sub in var_params for p in sub]
    qc.measure_all()

    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    qc_transpiled = pm.run(qc)
    print(f"[INFO] Transpiled circuit depth: {qc_transpiled.depth()}")

    def interpret_index(bit_int: int) -> int:
        # Binary: LSB (more noise-robust than summing all 1s).
        # Multiclass: parity modulo num_classes.
        if num_classes == 2:
            return bit_int & 1
        else:
            return bit_int % num_classes

    return {
        'service': service,
        'backend': backend,
        'circuit': qc_transpiled,
        'feature_params': feature_params,
        'weight_params': weight_params,
        'interpret': interpret_index,
        'num_classes': num_classes,
    }


def configure_sampler_options(
    sampler: SamplerV2,
    *,
    shots: int,
    enable_dd: bool,
    dd_sequence: str,
    enable_twirling: bool,
):
    """Apply error mitigation/suppression options to the SamplerV2."""
    sampler.options.default_shots = shots

    if enable_dd:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = dd_sequence
        print(f"[INFO] Dynamical Decoupling enabled (sequence={dd_sequence})")
    else:
        print("[INFO] Dynamical Decoupling DISABLED")

    if enable_twirling:
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.enable_measure = True
        sampler.options.twirling.num_randomizations = "auto"
        sampler.options.twirling.shots_per_randomization = "auto"
        print("[INFO] Pauli twirling enabled (gates + measure, num_randomizations=auto)")
    else:
        print("[INFO] Pauli twirling DISABLED")


def build_qnn_from_sampler(prep: dict, sampler: SamplerV2) -> nn.Module:
    """Build the TorchConnector(QNN) using the already-configured sampler."""
    qnn = SamplerQNN(
        circuit=prep['circuit'],
        sampler=sampler,
        input_params=prep['feature_params'],
        weight_params=prep['weight_params'],
        interpret=prep['interpret'],
        output_shape=prep['num_classes'],
        input_gradients=True,
    )
    return TorchConnector(qnn)


def _probe_session_supported(backend, max_session_time: str) -> bool:
    """Check whether the IBM plan allows Session by submitting a tiny job.

    Opens a Session, runs a single 1-qubit, 1-shot circuit. If IBM rejects
    due to plan permissions (Open Plan, etc.) returns False. Any other
    error is propagated.
    """
    # Credentials must be loadable before we can probe.
    _get_ibm_credentials()
    probe_qc = QuantumCircuit(1)
    probe_qc.h(0)
    probe_qc.measure_all()
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    probe_t = pm.run(probe_qc)
    try:
        with Session(backend=backend, max_time=max_session_time) as sess:
            s = SamplerV2(mode=sess)
            s.options.default_shots = 1
            job = s.run([probe_t])
            _ = job.result()
        return True
    except Exception as e:
        msg = str(e).lower()
        # Typical patterns when the plan does not allow sessions
        forbidden_patterns = [
            "session", "not authorized", "forbidden", "open plan",
            "not allowed", "permission", "unauthorized", "403",
            "not supported", "premium", "pay-as-you-go",
        ]
        if any(p in msg for p in forbidden_patterns):
            print(f"[PROBE] Session NOT supported by plan: {e}")
            return False
        # Other errors are not plan-related — propagate
        raise


# Hybrid model for real hardware
class QuantumNetTorchReal(nn.Module):
    """Hybrid network that runs on real hardware."""
    def __init__(self, in_features: int, n_qubits: int, q_layer: nn.Module):
        super().__init__()
        self.pre_net = nn.Linear(in_features, n_qubits)
        self.q_layer = q_layer

    def forward(self, x: torch.Tensor):
        z = self.pre_net(x)
        q_input = torch.tanh(z) * (np.pi / 2.0)
        return self.q_layer(q_input)


# Dataset
def _resolve_dataset_dir(name: str):
    """Locate the dataset directory across common layouts."""
    script_root = os.path.dirname(os.path.abspath(__file__))
    parent_root = os.path.dirname(script_root)
    cwd = os.getcwd()
    candidates = [
        os.path.join(script_root, 'datasets', name),
        os.path.join(cwd, 'datasets', name),
        os.path.join(script_root, 'data', 'datasets', name),
        os.path.join(parent_root, 'data', 'datasets', name),
        os.path.join(cwd, 'data', 'datasets', name),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, 'train')) and os.path.isdir(os.path.join(c, 'test')):
            return c
    raise FileNotFoundError(
        f"Dataset '{name}' not found. Searched in:\n  - " + "\n  - ".join(candidates)
    )


# Training on real hardware
def train_on_real_hardware(
    dataset_name: str,
    backbone_name: str,
    n_qubits: int,
    depth: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    shots: int,
    backend_name: str,
    max_train_samples: int,
    max_test_samples: int,
    seed: int = 42,
    checkpoint_dir: str = "checkpoints_real_hw",
    resume: bool = True,
    execution_mode: str = "auto",
    max_session_time: str = "2h",
    enable_dd: bool = True,
    dd_sequence: str = "XY4",
    enable_twirling: bool = True,
):
    """Train the hybrid model directly on real quantum hardware."""

    set_seed(seed)

    print("\n" + "="*80)
    print("REAL HARDWARE TRAINING - IBM QUANTUM")
    print("="*80)
    print(f"Backend: {backend_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Backbone: {backbone_name}")
    print(f"Configuration: {n_qubits} qubits, depth={depth}, shots={shots}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    print(f"Max train samples: {max_train_samples}")
    print(f"Max test samples: {max_test_samples}")
    print(f"Seed: {seed}")
    print(f"Execution mode: {execution_mode} (max_session_time={max_session_time})")
    print(f"DD: {enable_dd} ({dd_sequence}) | Twirling: {enable_twirling}")
    print("="*80)
    print("\nWARNING: every forward/backward pass runs on REAL quantum hardware")
    print("Training will be slow but uses the actual QPU\n")

    # Load dataset
    data_dir = _resolve_dataset_dir(dataset_name)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_train = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
    full_test = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)

    # Cap samples for real hardware (very important!)
    train_indices = list(range(min(max_train_samples, len(full_train))))
    test_indices = list(range(min(max_test_samples, len(full_test))))

    train_ds = Subset(full_train, train_indices)
    test_ds = Subset(full_test, test_indices)

    # Train/val split with seeded generator for reproducibility
    train_size = int(0.8 * len(train_ds))
    val_size = len(train_ds) - train_size
    split_generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(train_ds, [train_size, val_size], generator=split_generator)

    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, generator=loader_generator)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    num_classes = len(full_train.classes)

    print(f"[INFO] Classes: {full_train.classes}")
    print(f"[INFO] Train: {len(train_subset)}, Val: {len(val_subset)}, Test: {len(test_ds)}")
    print(f"[INFO] Batches per epoch: {len(train_loader)}")

    # Time estimate
    samples_per_epoch = len(train_subset)
    est_time_per_sample = 2  # ~2 seconds per sample on real hardware
    est_time_per_epoch = samples_per_epoch * est_time_per_sample
    est_total_time = est_time_per_epoch * epochs

    print(f"\n[ESTIMATE] Time per epoch: ~{est_time_per_epoch/60:.1f} min")
    print(f"[ESTIMATE] Total time: ~{est_total_time/60:.1f} min ({est_total_time/3600:.1f} hours)")
    print()

    # Build classical backbone (no QPU needed)
    print("[INFO] Building model with REAL HARDWARE backend...")
    base_model = _safe_load_model(backbone_name).to(device)
    for p in base_model.parameters():
        p.requires_grad = False

    in_features = get_in_features(base_model, backbone_name)

    # Backend connection + transpilation (outside the context manager — done once)
    prep = prepare_real_hardware_circuit(
        n_qubits=n_qubits,
        quantum_depth=depth,
        backend_name=backend_name,
        num_classes=num_classes,
    )
    backend = prep['backend']

    # Pick context manager based on execution_mode (auto: try session, fall back to job)
    mode_lc = execution_mode.lower()
    if mode_lc == "auto":
        print("[INFO] execution-mode=auto: probing whether the plan supports Session...")
        if _probe_session_supported(backend, max_session_time):
            print("[INFO] Session supported - using Session.")
            mode_lc = "session"
        else:
            print("[INFO] Plan without Session - falling back to Job mode.")
            mode_lc = "job"

    if mode_lc == "session":
        runtime_ctx = Session(backend=backend, max_time=max_session_time)
        print(f"[INFO] Opening Session (max_time={max_session_time}) - exclusive QPU access")
    elif mode_lc == "batch":
        runtime_ctx = Batch(backend=backend, max_time=max_session_time)
        print(f"[INFO] Opening Batch (max_time={max_session_time})")
    elif mode_lc == "job":
        runtime_ctx = nullcontext()
        print("[INFO] Job mode: each sampler call enters the general queue")
    else:
        raise ValueError(f"execution_mode must be 'auto', 'session', 'batch' or 'job' (got: {execution_mode})")

    with runtime_ctx as runtime_mode:
        # Bind the sampler to the execution mode (Session/Batch) or directly to the backend (Job)
        if runtime_mode is not None:
            sampler = SamplerV2(mode=runtime_mode)
        else:
            sampler = SamplerV2(mode=backend)

        configure_sampler_options(
            sampler,
            shots=shots,
            enable_dd=enable_dd,
            dd_sequence=dd_sequence,
            enable_twirling=enable_twirling,
        )

        q_layer = build_qnn_from_sampler(prep, sampler)
        q_head = QuantumNetTorchReal(in_features, n_qubits, q_layer).to(device)
        hybrid = replace_classifier(base_model, backbone_name, q_head)

        print(f"\n[SUCCESS] Model connected to {backend_name} (real hardware)")
        print("[INFO] Each forward pass will execute the circuit on the real QPU\n")

        # Training setup
        crit = nn.CrossEntropyLoss()
        opt = optim.Adam([p for p in hybrid.parameters() if p.requires_grad], lr=learning_rate)
        sched = lr_scheduler.StepLR(opt, step_size=5, gamma=0.9)

        def eval_loader(loader, name=""):
            hybrid.eval()
            correct = total = 0
            eval_start = time.time()
            with torch.no_grad():
                for batch_idx, (xi, yi) in enumerate(loader):
                    xi, yi = xi.to(device), yi.to(device)
                    out = hybrid(xi)
                    _, pr = torch.max(out, 1)
                    total += yi.size(0)
                    correct += (pr == yi).sum().item()
                    print(f"  {name} batch {batch_idx+1}/{len(loader)}: "
                          f"acc={correct/total:.2%}, time={time.time()-eval_start:.1f}s")
            return correct / total if total else 0.0

        # Training loop on REAL HARDWARE
        best_val_acc = 0.0
        best_weights = None
        train_losses = []
        val_accs = []
        start_epoch = 0

        # Checkpointing - one file per (backend, backbone, seed, n_qubits, depth)
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(
            checkpoint_dir,
            f"ckpt_{backend_name}_{backbone_name}_q{n_qubits}_d{depth}_seed{seed}.pth"
        )

        if resume and os.path.isfile(ckpt_path):
            print(f"\n[RESUME] Checkpoint found: {ckpt_path}")
            try:
                ckpt = torch.load(ckpt_path, map_location=device)
                hybrid.load_state_dict(ckpt['model_state'])
                opt.load_state_dict(ckpt['optimizer_state'])
                sched.load_state_dict(ckpt['scheduler_state'])
                start_epoch = ckpt['epoch']
                best_val_acc = ckpt.get('best_val_acc', 0.0)
                best_weights = ckpt.get('best_weights', None)
                train_losses = ckpt.get('train_losses', [])
                val_accs = ckpt.get('val_accs', [])
                print(f"[RESUME] Resuming from epoch {start_epoch + 1}/{epochs} "
                      f"(best_val_acc={best_val_acc:.4f})")
                if start_epoch >= epochs:
                    print("[RESUME] Checkpoint already reached the requested number of epochs. "
                          "Skipping training, will only run test.")
            except Exception as e:
                print(f"[RESUME][WARN] Could not load checkpoint ({e}). Starting from scratch.")
                start_epoch = 0

        total_start = time.time()

        print("STARTING TRAINING ON REAL QUANTUM HARDWARE")

        for epoch in range(start_epoch, epochs):
            epoch_start = time.time()
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch+1}/{epochs} - Real hardware: {backend_name}")
            print(f"{'='*60}")

            hybrid.train()
            running_loss = 0.0
            n_batches = 0

            for batch_idx, (xb, yb) in enumerate(train_loader):
                batch_start = time.time()
                xb, yb = xb.to(device), yb.to(device)

                opt.zero_grad()

                # Forward pass on REAL HARDWARE
                out = hybrid(xb)
                loss = crit(out, yb)

                # Backward pass (gradients via parameter-shift on real hardware)
                loss.backward()
                opt.step()

                running_loss += loss.item()
                n_batches += 1

                batch_time = time.time() - batch_start
                _, pred = torch.max(out, 1)
                batch_acc = (pred == yb).sum().item() / yb.size(0)

                print(f"  Batch {batch_idx+1}/{len(train_loader)}: "
                      f"loss={loss.item():.4f}, acc={batch_acc:.2%}, "
                      f"time={batch_time:.1f}s (REAL HARDWARE)")

            sched.step()
            avg_loss = running_loss / n_batches

            # Validation on real hardware
            print(f"\n  [Validation on real hardware...]")
            val_acc = eval_loader(val_loader, "Val")

            epoch_time = time.time() - epoch_start
            train_losses.append(avg_loss)
            val_accs.append(val_acc)

            print(f"\n  Epoch {epoch+1} complete:")
            print(f"     Loss: {avg_loss:.4f}")
            print(f"     Val Acc: {val_acc:.2%}")
            print(f"     Time: {epoch_time:.1f}s ({epoch_time/60:.1f} min)")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_weights = copy.deepcopy(hybrid.state_dict())
                print(f"     New best model!")

            # Save per-epoch checkpoint (resilience to real-hardware failures)
            try:
                torch.save({
                    'epoch': epoch + 1,
                    'seed': seed,
                    'model_state': hybrid.state_dict(),
                    'optimizer_state': opt.state_dict(),
                    'scheduler_state': sched.state_dict(),
                    'best_val_acc': best_val_acc,
                    'best_weights': best_weights,
                    'train_losses': train_losses,
                    'val_accs': val_accs,
                    'config': {
                        'backbone': backbone_name,
                        'dataset': dataset_name,
                        'n_qubits': n_qubits,
                        'depth': depth,
                        'shots': shots,
                        'backend': backend_name,
                        'execution_mode': execution_mode,
                        'enable_dd': enable_dd,
                        'dd_sequence': dd_sequence,
                        'enable_twirling': enable_twirling,
                    },
                }, ckpt_path)
                print(f"     Checkpoint saved: {ckpt_path}")
            except Exception as e:
                print(f"     [WARN] Could not save checkpoint: {e}")

        total_train_time = time.time() - total_start

        # Load best weights
        if best_weights:
            hybrid.load_state_dict(best_weights)

        # Final test on real hardware (still inside the session)
        print(f"\n")
        print("FINAL TEST ON REAL HARDWARE")

        test_start = time.time()

        hybrid.eval()
        y_true, y_pred, y_scores = [], [], []
        correct = total = 0

        with torch.no_grad():
            for batch_idx, (xb, yb) in enumerate(test_loader):
                batch_start = time.time()
                xb = xb.to(device)

                out = hybrid(xb)
                probs = torch.softmax(out, dim=1)
                _, pr = torch.max(out, 1)

                y_true.extend(yb.tolist())
                y_pred.extend(pr.cpu().tolist())
                if num_classes == 2:
                    y_scores.extend(probs[:, 1].cpu().tolist())

                total += yb.size(0)
                correct += (pr.cpu() == yb).sum().item()

                batch_time = time.time() - batch_start
                print(f"  Test batch {batch_idx+1}/{len(test_loader)}: "
                      f"acc={correct/total:.2%}, time={batch_time:.1f}s")

        test_time = time.time() - test_start
        test_acc = correct / total

        # Snapshot the state_dict so we can save it after closing the session
        final_state_dict = copy.deepcopy(hybrid.state_dict())
        # End of QPU-bound work. Exit the context manager.

    print("[INFO] Session/Batch closed. The remaining computation is classical.")

    # Metrics
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"\n")
    print("FINAL RESULTS - REAL HARDWARE TRAINING")
    print(f"Backend: {backend_name}")
    print(f"Shots: {shots}")
    print(f"Epochs: {epochs}")
    print(f"{'='*80}")
    print(f"Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"{'='*80}")
    print(f"Training time: {total_train_time:.1f}s ({total_train_time/60:.1f} min)")
    print(f"Test time: {test_time:.1f}s")
    print(f"Total time: {(total_train_time + test_time)/60:.1f} min")

    if num_classes == 2 and y_scores:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        print(f"AUC-ROC: {roc_auc:.4f}")

    print(f"{'='*80}\n")

    # Save model (state_dict captured inside the session)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"TRAINED_REAL_HW_{backend_name}_{backbone_name}_seed{seed}_{timestamp}.pth"
    torch.save(final_state_dict, model_path)
    print(f"[INFO] Model saved: {model_path}")

    # Save metrics and plots
    metrics_dir = os.path.join("static", "real_hardware_training")
    os.makedirs(metrics_dir, exist_ok=True)

    run_id = f"TRAIN_REAL_{backend_name}_seed{seed}_{timestamp}"

    # 1. Confusion matrix
    print("\n[INFO] Generating plots...")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=full_train.classes)
    disp.plot(ax=ax_cm, cmap='Blues', values_format='d')
    ax_cm.set_title(f'Confusion Matrix - Real Hardware Training\n{backend_name} | {shots} shots | {epochs} epochs', fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(metrics_dir, f"{run_id}_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [ok] Confusion Matrix: {cm_path}")

    # 2. ROC curve
    if num_classes == 2 and y_scores and len(set(y_true)) > 1:
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_scores)
            roc_auc_val = auc(fpr, tpr)

            fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
            ax_roc.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {roc_auc_val:.3f})')
            ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
            ax_roc.fill_between(fpr, tpr, alpha=0.3)
            ax_roc.set_xlabel('False Positive Rate', fontsize=11)
            ax_roc.set_ylabel('True Positive Rate', fontsize=11)
            ax_roc.set_title(f'ROC Curve - Real Hardware Training\n{backend_name} | {shots} shots', fontsize=12)
            ax_roc.legend(loc='lower right')
            ax_roc.grid(True, alpha=0.3)
            ax_roc.set_xlim([0, 1])
            ax_roc.set_ylim([0, 1.05])
            plt.tight_layout()
            roc_path = os.path.join(metrics_dir, f"{run_id}_roc_curve.png")
            plt.savefig(roc_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [ok] ROC Curve: {roc_path}")
        except Exception as e:
            print(f"  [!] ROC Curve not generated: {e}")
            roc_auc_val = float('nan')
    else:
        roc_auc_val = float('nan')
        print("  ROC Curve: not applicable (perfect classification or insufficient data)")

    # 3. Learning curves
    fig_lc, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    epochs_range = range(1, len(train_losses) + 1)
    axes[0].plot(epochs_range, train_losses, 'b-o', linewidth=2, markersize=6, label='Training Loss')
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title(f'Training Loss - Real Hardware\n{backend_name}', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(list(epochs_range))

    # Accuracy curve
    axes[1].plot(epochs_range, [v * 100 for v in val_accs], 'g-o', linewidth=2, markersize=6, label='Validation Accuracy')
    axes[1].axhline(y=test_acc * 100, color='r', linestyle='--', linewidth=2, label=f'Test Accuracy ({test_acc*100:.1f}%)')
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[1].set_title(f'Validation Accuracy - Real Hardware\n{backend_name}', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(list(epochs_range))
    axes[1].set_ylim([0, 105])

    plt.tight_layout()
    lc_path = os.path.join(metrics_dir, f"{run_id}_learning_curves.png")
    plt.savefig(lc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Learning Curves: {lc_path}")

    # 4. Combined summary figure
    fig_summary = plt.figure(figsize=(16, 12))

    # Subplot 1: Confusion Matrix
    ax1 = fig_summary.add_subplot(2, 2, 1)
    disp2 = ConfusionMatrixDisplay(cm, display_labels=full_train.classes)
    disp2.plot(ax=ax1, cmap='Blues', values_format='d')
    ax1.set_title('Confusion Matrix', fontsize=12)

    # Subplot 2: Learning Curves
    ax2 = fig_summary.add_subplot(2, 2, 2)
    ax2.plot(epochs_range, train_losses, 'b-o', linewidth=2, label='Training Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss', color='b')
    ax2.tick_params(axis='y', labelcolor='b')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2_twin = ax2.twinx()
    ax2_twin.plot(epochs_range, [v * 100 for v in val_accs], 'g-s', linewidth=2, label='Val Accuracy')
    ax2_twin.set_ylabel('Accuracy (%)', color='g')
    ax2_twin.tick_params(axis='y', labelcolor='g')
    ax2_twin.legend(loc='upper right')
    ax2.set_title('Learning Curves', fontsize=12)

    # Subplot 3: Metrics bar chart
    ax3 = fig_summary.add_subplot(2, 2, 3)
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_values = [test_acc, precision, recall, f1]
    bars = ax3.bar(metrics_names, metrics_values, color=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c'])
    ax3.set_ylim([0, 1.1])
    ax3.set_ylabel('Score')
    ax3.set_title('Test Metrics', fontsize=12)
    for bar, val in zip(bars, metrics_values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    ax3.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)

    # Subplot 4: Execution info
    ax4 = fig_summary.add_subplot(2, 2, 4)
    ax4.axis('off')
    info_text = f"""
    REAL QUANTUM HARDWARE EXECUTION
    ------------------------------------

    Backend: {backend_name}
    Qubits Used: {n_qubits}
    Circuit Depth: {depth}
    Shots per Measurement: {shots}

    Dataset: {dataset_name}
    Train Samples: {len(train_subset)}
    Test Samples: {len(test_ds)}

    Training Epochs: {epochs}
    Batch Size: {batch_size}

    ------------------------------------
    TIMING
    ------------------------------------
    Training Time: {total_train_time:.1f}s ({total_train_time/60:.1f} min)
    Test Time: {test_time:.1f}s
    Total Time: {(total_train_time + test_time)/60:.1f} min
    Avg Time/Sample: {total_train_time/len(train_subset):.1f}s

    ------------------------------------
    RESULTS
    ------------------------------------
    Test Accuracy: {test_acc*100:.2f}%
    F1-Score: {f1:.4f}
    """
    ax4.text(0.1, 0.95, info_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig_summary.suptitle(f'Quantum Transfer Learning - Real Hardware Training Summary\n{backbone_name} + {n_qubits}-qubit Quantum Head on {backend_name}',
                         fontsize=14, fontweight='bold')
    plt.tight_layout()
    summary_fig_path = os.path.join(metrics_dir, f"{run_id}_summary_figure.png")
    plt.savefig(summary_fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Summary Figure: {summary_fig_path}")

    # Summary text file
    summary_path = os.path.join(metrics_dir, f"{run_id}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write(f"REAL HARDWARE TRAINING SUMMARY\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Backend: {backend_name}\n")
        f.write(f"Backbone: {backbone_name}\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Qubits: {n_qubits}, Depth: {depth}\n")
        f.write(f"Shots: {shots}\n")
        f.write(f"Epochs: {epochs}\n")
        f.write(f"Train samples: {len(train_subset)}\n")
        f.write(f"Test samples: {len(test_ds)}\n\n")
        f.write(f"RESULTS:\n")
        f.write(f"Best Val Accuracy: {best_val_acc:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"Training Time: {total_train_time:.1f}s\n")
        f.write(f"Test Time: {test_time:.1f}s\n")
        f.write(f"\nLearning History:\n")
        for i, (loss, vacc) in enumerate(zip(train_losses, val_accs)):
            f.write(f"  Epoch {i+1}: loss={loss:.4f}, val_acc={vacc:.4f}\n")

    print(f"[INFO] Metrics saved in {metrics_dir}/")

    return {
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'train_time': total_train_time,
        'test_time': test_time,
        'model_path': model_path
    }


# Main
def main():
    parser = argparse.ArgumentParser(
        description="Train a hybrid quantum-classical model on real IBM Quantum hardware",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Defaults: Session + DD(XY4) + twirling + 1024 shots
    python train_real_hardware.py

    # Two seeds (auto-resumes from checkpoint if interrupted):
    python train_real_hardware.py --seed 42
    python train_real_hardware.py --seed 123

    # Open Plan (no sessions):
    python train_real_hardware.py --execution-mode job --shots 512

    # Quick smoke-test of the pipeline:
    python train_real_hardware.py --epochs 1 --max-train 16 --shots 256 --execution-mode job

    # Disable mitigation (noisy baseline):
    python train_real_hardware.py --no-dd --no-twirling
        """
    )

    parser.add_argument('--backbone', type=str, default=DEFAULT_CONFIG['backbone'],
                        choices=['mobilenetv2', 'resnet18', 'efficientnet_b0', 'regnet_x_400mf'],
                        help=f"Backbone (default: {DEFAULT_CONFIG['backbone']})")
    parser.add_argument('--dataset', type=str, default=DEFAULT_CONFIG['dataset'],
                        help=f"Dataset (default: {DEFAULT_CONFIG['dataset']})")
    parser.add_argument('--n-qubits', type=int, default=DEFAULT_CONFIG['n_qubits'])
    parser.add_argument('--depth', type=int, default=DEFAULT_CONFIG['depth'])
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG['epochs'])
    parser.add_argument('--batch-size', type=int, default=DEFAULT_CONFIG['batch_size'])
    parser.add_argument('--lr', type=float, default=DEFAULT_CONFIG['learning_rate'])
    parser.add_argument('--shots', type=int, default=DEFAULT_CONFIG['shots'])
    parser.add_argument('--backend', type=str, default=DEFAULT_CONFIG['backend'])
    parser.add_argument('--max-train', type=int, default=DEFAULT_CONFIG['max_train_samples'],
                        help="Maximum number of training samples")
    parser.add_argument('--max-test', type=int, default=DEFAULT_CONFIG['max_test_samples'],
                        help="Maximum number of test samples")
    parser.add_argument('--seed', type=int, default=DEFAULT_CONFIG['seed'],
                        help=f"Random seed (default: {DEFAULT_CONFIG['seed']})")
    parser.add_argument('--checkpoint-dir', type=str, default=DEFAULT_CONFIG['checkpoint_dir'],
                        help=f"Checkpoint directory (default: {DEFAULT_CONFIG['checkpoint_dir']})")
    parser.add_argument('--no-resume', action='store_true',
                        help="Do not resume from checkpoint even if one exists")
    parser.add_argument('--execution-mode', type=str, default=DEFAULT_CONFIG['execution_mode'],
                        choices=['auto', 'session', 'batch', 'job'],
                        help=f"IBM Quantum Runtime execution mode "
                             f"(default: {DEFAULT_CONFIG['execution_mode']}). "
                             f"'auto' tries session and falls back to job if the plan disallows it. "
                             f"'session' requires Premium/Pay-as-you-go plan.")
    parser.add_argument('--max-session-time', type=str, default=DEFAULT_CONFIG['max_session_time'],
                        help=f"Maximum Session/Batch time, e.g. '2h' or '7200' "
                             f"(default: {DEFAULT_CONFIG['max_session_time']})")
    parser.add_argument('--no-dd', action='store_true',
                        help="Disable Dynamical Decoupling")
    parser.add_argument('--dd-sequence', type=str, default=DEFAULT_CONFIG['dd_sequence'],
                        choices=['XX', 'XpXm', 'XY4'],
                        help=f"DD sequence (default: {DEFAULT_CONFIG['dd_sequence']})")
    parser.add_argument('--no-twirling', action='store_true',
                        help="Disable Pauli twirling on gates and measurement")

    args = parser.parse_args()

    print("  QUANTUM TRANSFER LEARNING - REAL HARDWARE TRAINING")

    results = train_on_real_hardware(
        dataset_name=args.dataset,
        backbone_name=args.backbone,
        n_qubits=args.n_qubits,
        depth=args.depth,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        shots=args.shots,
        backend_name=args.backend,
        max_train_samples=args.max_train,
        max_test_samples=args.max_test,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
        execution_mode=args.execution_mode,
        max_session_time=args.max_session_time,
        enable_dd=not args.no_dd,
        dd_sequence=args.dd_sequence,
        enable_twirling=not args.no_twirling,
    )

    print("\n[SUCCESS] Real-hardware training complete!")

    return 0


if __name__ == '__main__':
    exit(main())

# Typical examples:
#   # Two different seeds (Session + DD + twirling + automatic checkpoints):
#   python real_hardware/train_real_hardware.py --epochs 2 --max-train 260 --max-test 160 --shots 1024 --n-qubits 4 --depth 3 --seed 42
#   python real_hardware/train_real_hardware.py --epochs 2 --max-train 260 --max-test 160 --shots 1024 --n-qubits 4 --depth 3 --seed 123
#
# If a run is interrupted, re-run the same command: it resumes from the last saved epoch.
# To force a fresh start: add --no-resume.
# On Open Plan (no sessions): add --execution-mode job.
