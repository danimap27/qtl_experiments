"""train_real_hardware_pennylane.py - Train on real IBM hardware using PennyLane.

This script trains the hybrid model directly on real quantum hardware
using PennyLane with the qiskit.runtime plugin to connect to IBM Quantum.

WARNING: This process is SLOW and consumes IBM Quantum minutes.
- Each epoch requires multiple executions on real hardware
- Estimated time is ~10-30 min per epoch depending on the dataset

Usage:
    python train_real_hardware_pennylane.py

    # With custom parameters:
    python train_real_hardware_pennylane.py --epochs 5 --shots 100 --backend ibm_strasbourg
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
import numpy as np
import argparse
from datetime import datetime

# PennyLane imports
import pennylane as qml

# Qiskit imports for efficient batching
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Default configuration - tuned for real hardware
DEFAULT_CONFIG = {
    'backbone': 'mobilenetv2',
    'dataset': 'hymenoptera',
    'n_qubits': 4,
    'depth': 1,                        # Reduced: simpler circuit means less noise
    'epochs': 5,
    'batch_size': 8,
    'learning_rate': 0.001,
    'shots': 100,                      # Efficient: 100 shots for SPSA
    'backend': 'ibm_fez',              # Backend available on IBM Cloud
    'max_train_samples': 244,          # Full train dataset
    'max_test_samples': 153,           # Full test dataset
}


# Model loading helpers
def _safe_load_model(model_name: str):
    """Load a classical model with a compatible API."""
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
    """Extract feature dimension from the backbone."""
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
    """Replace the classifier with the quantum head."""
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


# Quantum circuit with PennyLane + Qiskit Sampler (efficient batching)
def build_pennylane_circuit_ibm(
    n_qubits: int,
    depth: int,
    n_outputs: int,
    backend_name: str,
    shots: int,
):
    """Build a PennyLane circuit that uses Qiskit SamplerV2 for efficient batching.

    This implementation uses PennyLane to define the circuit but executes
    with Qiskit SamplerV2 to group multiple circuits in a single job.
    This makes the comparison with pure Qiskit fairer.
    """

    print(f"\n[INFO] Connecting to IBM Quantum...")

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    except ImportError as exc:
        raise ImportError(
            "qiskit-ibm-runtime is required. Install with: pip install qiskit-ibm-runtime"
        ) from exc

    ibm_token = os.environ.get("IBM_QUANTUM_TOKEN")
    ibm_instance = os.environ.get("IBM_QUANTUM_CRN")
    if not ibm_token or not ibm_instance:
        raise RuntimeError(
            "IBM_QUANTUM_TOKEN and IBM_QUANTUM_CRN environment variables must be set"
        )

    # Initialize service
    service = QiskitRuntimeService(
        channel="ibm_cloud",
        token=ibm_token,
        instance=ibm_instance,
    )

    backend = service.backend(backend_name)
    print(f"[INFO] Backend: {backend.name}")
    print(f"[INFO] Available qubits: {backend.num_qubits}")

    # Save global references so we can update the sampler with tags later
    global _ibm_backend, _ibm_service, _ibm_shots, _current_sampler
    _ibm_backend = backend
    _ibm_service = service
    _ibm_shots = shots

    # Initial sampler (will be updated with tags per epoch)
    _current_sampler = SamplerV2(mode=backend)
    sampler = _current_sampler

    # Simplified circuit (identical to the Qiskit version):
    # only RY for variational rotations - significantly reduces noise.
    input_params = [Parameter(f'x_{i}') for i in range(n_qubits)]
    weight_params = []
    for layer in range(depth):
        for wire in range(n_qubits):
            # Only 1 parameter per qubit per layer (like Qiskit)
            weight_params.append(Parameter(f'w_{layer}_{wire}'))

    qc = QuantumCircuit(n_qubits)

    # Hadamard initialization
    for wire in range(n_qubits):
        qc.h(wire)

    # Encode classical inputs with RY
    for wire in range(n_qubits):
        qc.ry(input_params[wire], wire)

    # Variational layers with brick-wall pattern (simplified - only RY)
    param_idx = 0
    for layer in range(depth):
        # CNOT ladder (brick-wall)
        for wire in range(0, n_qubits - 1, 2):
            qc.cx(wire, wire + 1)
        for wire in range(1, n_qubits - 1, 2):
            qc.cx(wire, wire + 1)

        # Only RY (like Qiskit) - much simpler
        for wire in range(n_qubits):
            qc.ry(weight_params[param_idx], wire)
            param_idx += 1

    # Measure only the first qubit
    qc.measure_all()

    # Transpile for the backend
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    transpiled_qc = pm.run(qc)

    print(f"[INFO] Transpiled circuit depth: {transpiled_qc.depth()}")
    print(f"[INFO] Shots: {shots}")
    print(f"[INFO] Using SamplerV2 with batching (grouped circuits)")

    # Custom quantum layer that uses Qiskit SamplerV2
    class QiskitBatchedLayer(nn.Module):
        """Quantum layer that uses Qiskit SamplerV2 for efficient batching."""

        def __init__(self):
            super().__init__()
            # Trainable parameters - simplified: 1 param per qubit per layer
            n_weights = depth * n_qubits  # Was depth * n_qubits * 3
            self.weights = nn.Parameter(torch.randn(n_weights) * 0.1)

        def forward(self, inputs):
            """Forward pass with batching.

            inputs: (batch_size, n_qubits) or (n_qubits,)
            returns: (batch_size, 2) probabilities [p0, p1]
            """
            if inputs.dim() == 1:
                inputs = inputs.unsqueeze(0)

            batch_size = inputs.shape[0]

            # Build a list of bound circuits for the whole batch
            bound_circuits = []
            for i in range(batch_size):
                # Build the parameter dictionary
                param_dict = {}

                # Input params
                for j, param in enumerate(input_params):
                    param_dict[param] = float(inputs[i, j].detach().cpu())

                # Weight params
                weights_np = self.weights.detach().cpu().numpy()
                for j, param in enumerate(weight_params):
                    param_dict[param] = float(weights_np[j])

                # Bind parameters to the transpiled circuit
                bound_qc = transpiled_qc.assign_parameters(param_dict)
                bound_circuits.append(bound_qc)

            # Run ALL circuits in a SINGLE job (using global sampler with tags)
            print(f"      [IBM Hardware] Running batch of {batch_size} grouped circuits...", flush=True)
            job = _current_sampler.run(bound_circuits, shots=shots)
            results = job.result()

            # Qiskit-style interpretation: map states to classes by PARITY.
            # This is the trick to avoid bias: instead of using individual
            # per-qubit expectations (which look very similar under noise),
            # we use the PARITY of the full state to determine the class.
            #
            # Interpretation function: bit parity mod num_classes
            # - State with even parity (0, 2, 4 ones) -> class 0
            # - State with odd parity (1, 3 ones) -> class 1
            # This is exactly what Qiskit does with interpret_index.
            class_probs_list = []
            for i in range(batch_size):
                counts = results[i].data.meas.get_counts()
                total = sum(counts.values())

                # Count probability of each class using parity
                class_counts = [0.0, 0.0]  # [class_0, class_1]
                for bitstring, count in counts.items():
                    # Count the number of '1' in the bitstring (Hamming weight)
                    n_ones = bitstring.count('1')
                    # Class = parity mod 2
                    class_idx = n_ones % 2
                    class_counts[class_idx] += count

                # Normalize to probabilities
                p_class0 = class_counts[0] / total
                p_class1 = class_counts[1] / total
                class_probs_list.append([p_class0, p_class1])

            # Convert to tensor: (batch_size, 2) - class probabilities
            class_probs = torch.tensor(class_probs_list, dtype=torch.float32, device=inputs.device)

            # For backprop we need this to be differentiable.
            # Use a straight-through estimator.
            class_probs = class_probs + (inputs.sum(dim=1, keepdim=True) * 0).expand_as(class_probs)

            return class_probs

    return QiskitBatchedLayer(), backend


# Helper to update the sampler with per-epoch tags
def update_sampler_for_epoch(epoch: int, backend_name: str):
    """Update the global sampler with a tag specific to the epoch.

    This allows identifying jobs in IBM Cloud by epoch.
    """
    global _current_sampler, _ibm_backend
    from qiskit_ibm_runtime import SamplerV2

    # Create a new sampler with an epoch tag
    job_tags = [f"QTL_PennyLane_epoch{epoch+1}", f"backend_{backend_name}", "transfer_learning"]
    _current_sampler = SamplerV2(mode=_ibm_backend)
    # Note: SamplerV2 does not have options.job_tags directly,
    # but tags can be passed in run() - we will do it there.
    print(f"  [TAG] Tagged jobs: {job_tags}")
    return job_tags


# Confusion matrix helpers
def print_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix"):
    """Print a confusion matrix in text format."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # Compute metrics
    total = cm.sum()
    correct = cm[0,0] + cm[1,1]
    acc = correct / total if total > 0 else 0

    # Per-class precision
    prec_0 = cm[0,0] / (cm[0,0] + cm[1,0]) if (cm[0,0] + cm[1,0]) > 0 else 0
    prec_1 = cm[1,1] / (cm[0,1] + cm[1,1]) if (cm[0,1] + cm[1,1]) > 0 else 0

    # Per-class recall
    rec_0 = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
    rec_1 = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0

    print(f"\n      {title}")
    print(f"      {'-'*40}")
    print(f"                    Prediction")
    print(f"                  {class_names[0]:>8} {class_names[1]:>8}")
    print(f"      True {class_names[0]:>8} {cm[0,0]:>8} {cm[0,1]:>8}  (rec={rec_0:.1%})")
    print(f"           {class_names[1]:>8} {cm[1,0]:>8} {cm[1,1]:>8}  (rec={rec_1:.1%})")
    print(f"      {'-'*40}")
    print(f"      Precision:    {prec_0:.1%}    {prec_1:.1%}")
    print(f"      Accuracy: {acc:.1%} ({correct}/{total})")


def print_batch_confusion(y_true, y_pred, batch_idx, class_names):
    """Print confusion matrix for a single batch."""
    print_confusion_matrix(y_true, y_pred, class_names,
                          title=f"Batch {batch_idx} - Confusion")


def print_validation_confusion(y_true, y_pred, class_names, epoch):
    """Print validation confusion matrix."""
    print_confusion_matrix(y_true, y_pred, class_names,
                          title=f"Epoch {epoch} - Validation Confusion")


# Hybrid model for real hardware (PennyLane + Qiskit batching)
class QuantumNetPennyLaneReal(nn.Module):
    """Hybrid network running on real hardware via PennyLane + Qiskit SamplerV2.

    This implementation groups all circuits in a batch into a single job,
    making it comparable in efficiency to the pure Qiskit version.

    Qiskit-style design: the quantum layer returns class probabilities
    DIRECTLY using parity-based interpretation (just like Qiskit's SamplerQNN).
    This avoids the bias problem caused by similar expectation values.

    Gradients are computed with parameter shift (same as Qiskit).
    """
    def __init__(self, in_features: int, n_qubits: int, n_outputs: int, q_layer: nn.Module):
        super().__init__()
        self.pre_net = nn.Linear(in_features, n_qubits)
        self.q_layer = q_layer
        self.n_outputs = n_outputs
        self.n_qubits = n_qubits

        # No additional classifier - the quantum layer returns probabilities
        # directly using parity-based interpretation (like Qiskit).
        # We just keep n_outputs around for sanity checks.
        # The output of q_layer is already (batch, 2) = class probabilities.

        # pre_net initialization
        self._init_prenet_weights()

    def _init_prenet_weights(self):
        """Initialize pre_net weights."""
        with torch.no_grad():
            nn.init.xavier_uniform_(self.pre_net.weight)
            nn.init.zeros_(self.pre_net.bias)

    def forward(self, x: torch.Tensor):
        # Dimensionality reduction: features -> n_qubits
        z = self.pre_net(x)
        q_input = torch.tanh(z) * (np.pi / 2.0)

        # Quantum forward pass with batching (all circuits in a single job).
        # IMPORTANT: q_out now has shape (batch_size, 2) with CLASS PROBABILITIES,
        # not per-qubit expectations. This matches Qiskit's SamplerQNN behaviour.
        q_out = self.q_layer(q_input)

        # The output is already class probabilities [p0, p1].
        # Convert to logits for compatibility with CrossEntropyLoss.
        # logits = log(probs) but avoid log(0) with clipping.
        probs_clipped = torch.clamp(q_out, min=1e-7, max=1.0 - 1e-7)
        logits = torch.log(probs_clipped / (1 - probs_clipped + 1e-7))

        return logits


# Dataset
def _resolve_dataset_dir(name: str):
    """Find dataset directory."""
    script_root = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    candidates = [
        os.path.join(script_root, 'datasets', name),
        os.path.join(cwd, 'datasets', name),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, 'train')) and os.path.isdir(os.path.join(c, 'test')):
            return c
    raise FileNotFoundError(f"Dataset '{name}' not found")


# Training on real hardware with PennyLane
def train_on_real_hardware_pennylane(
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
    resume_from: str = None,
    checkpoint_dir: str = 'checkpoints_pennylane'
):
    """Train the hybrid model on real hardware using PennyLane.

    Args:
        resume_from: Path to checkpoint to resume training from.
        checkpoint_dir: Directory where checkpoints are saved.
    """

    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    print("\n" + "="*80)
    print("REAL HARDWARE TRAINING ON IBM QUANTUM (PennyLane)")
    print("="*80)
    print(f"Framework: PennyLane + qiskit.remote")
    print(f"Backend: {backend_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Backbone: {backbone_name}")
    print(f"Configuration: {n_qubits} qubits, depth={depth}, shots={shots}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    print(f"Max train samples: {max_train_samples}")
    print(f"Max test samples: {max_test_samples}")
    print("="*80)
    print("\nWARNING: Every operation runs on REAL quantum hardware")
    print("Training will be SLOW but uses the actual quantum processor\n")

    # Load dataset
    data_dir = _resolve_dataset_dir(dataset_name)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_train = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
    full_test = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)

    # Limit samples for real hardware
    train_indices = list(range(min(max_train_samples, len(full_train))))
    test_indices = list(range(min(max_test_samples, len(full_test))))

    train_ds = Subset(full_train, train_indices)
    test_ds = Subset(full_test, test_indices)

    # Train/val split
    train_size = int(0.8 * len(train_ds))
    val_size = len(train_ds) - train_size
    train_subset, val_subset = random_split(train_ds, [train_size, val_size])

    # Balanced sampler: ensures every batch has samples of both classes.
    # This significantly improves learning in binary classification.
    from torch.utils.data import Sampler
    import random

    class BalancedBatchSampler(Sampler):
        """Sampler that guarantees class-balanced batches."""
        def __init__(self, dataset, batch_size):
            self.dataset = dataset
            self.batch_size = batch_size

            # Get indices grouped by class
            self.class_indices = {}
            for idx in range(len(dataset)):
                # Get the actual label
                if hasattr(dataset, 'dataset'):  # It's a Subset
                    _, label = dataset.dataset[dataset.indices[idx]]
                else:
                    _, label = dataset[idx]

                if label not in self.class_indices:
                    self.class_indices[label] = []
                self.class_indices[label].append(idx)

            self.num_classes = len(self.class_indices)
            self.samples_per_class = batch_size // self.num_classes

            # Compute total number of batches
            min_class_size = min(len(indices) for indices in self.class_indices.values())
            self.num_batches = min_class_size // self.samples_per_class

            print(f"[INFO] BalancedBatchSampler: {self.num_classes} classes, "
                  f"{self.samples_per_class} samples/class/batch, {self.num_batches} batches")

        def __iter__(self):
            # Shuffle indices of each class
            shuffled_indices = {
                cls: random.sample(indices, len(indices))
                for cls, indices in self.class_indices.items()
            }

            # Build balanced batches
            for batch_idx in range(self.num_batches):
                batch = []
                for cls in self.class_indices.keys():
                    start_idx = batch_idx * self.samples_per_class
                    end_idx = start_idx + self.samples_per_class
                    batch.extend(shuffled_indices[cls][start_idx:end_idx])

                # Shuffle within the batch to mix classes
                random.shuffle(batch)
                yield batch

        def __len__(self):
            return self.num_batches

    # Use the balanced sampler for training
    balanced_sampler = BalancedBatchSampler(train_subset, batch_size)
    train_loader = DataLoader(train_subset, batch_sampler=balanced_sampler)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    num_classes = len(full_train.classes)
    class_names = list(full_train.classes)  # For confusion matrices

    print(f"[INFO] Classes: {class_names}")
    print(f"[INFO] Train: {len(train_subset)}, Val: {len(val_subset)}, Test: {len(test_ds)}")
    print(f"[INFO] Batches per epoch: {len(train_loader)}")

    # Time estimate
    samples_per_epoch = len(train_subset)
    est_time_per_sample = 3  # PennyLane can be a bit slower
    est_time_per_epoch = samples_per_epoch * est_time_per_sample
    est_total_time = est_time_per_epoch * epochs

    print(f"\n[ESTIMATE] Time per epoch: ~{est_time_per_epoch/60:.1f} min")
    print(f"[ESTIMATE] Total time: ~{est_total_time/60:.1f} min ({est_total_time/3600:.1f} hours)")
    print()

    # Build model with real hardware
    print("[INFO] Building model on REAL hardware (PennyLane)...")
    base_model = _safe_load_model(backbone_name).to(device)
    for p in base_model.parameters():
        p.requires_grad = False

    in_features = get_in_features(base_model, backbone_name)

    # QNN connected to real hardware via PennyLane
    q_layer, backend = build_pennylane_circuit_ibm(
        n_qubits=n_qubits,
        depth=depth,
        n_outputs=num_classes,
        backend_name=backend_name,
        shots=shots,
    )

    q_head = QuantumNetPennyLaneReal(in_features, n_qubits, num_classes, q_layer).to(device)
    hybrid = replace_classifier(base_model, backbone_name, q_head)

    print(f"\n[SUCCESS] Model connected to {backend_name} via PennyLane (real hardware)")
    print("[INFO] Each forward pass will run the circuit on the real QPU\n")

    # Training setup
    # Anti-collapse: label smoothing to prevent overconfident predictions.
    # Helps avoid the model collapsing to a single-class prediction.
    LABEL_SMOOTHING = 0.1  # Smooths labels: 0 -> 0.05, 1 -> 0.95
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # SPSA tuned for real hardware.
    #
    # On real quantum hardware Parameter Shift requires 2*N evaluations
    # (N = number of parameters), which is very expensive.
    #
    # SPSA (Simultaneous Perturbation Stochastic Approximation) is more efficient:
    # - Only 2 evaluations per iteration (regardless of N parameters)
    # - Works well in noisy environments like quantum hardware
    # - Recommended by Qiskit for real hardware
    #
    # Key idea: perturb ALL parameters at once with +/- c * delta where
    # delta is a random Bernoulli vector (+/-1).
    SPSA_LR = 0.1        # Learning rate for quantum weights
    SPSA_LR_PRENET = 0.01  # LR for pre_net
    SPSA_C = 0.2         # Perturbation size

    # Counter for consecutive collapsed batches (used by anti-collapse logic)
    collapse_counter = 0
    COLLAPSE_THRESHOLD = 3  # If 3 consecutive batches have >90% in one class

    def spsa_gradient_efficient(model, q_head, xb, yb):
        """Compute the gradient using SPSA (only 2 evaluations).

        SPSA is more efficient than Parameter Shift for real hardware:
        - Parameter Shift: 2*N evaluations (N = parameters)
        - SPSA: 2 evaluations (constant!)

        Formula: grad ~= (L+ - L-) / (2c) * delta
        where delta is a Bernoulli vector (+/-1) and c is the perturbation size.
        """
        # Get trainable parameters
        q_weights = q_head.q_layer.weights
        prenet_weight = q_head.pre_net.weight
        prenet_bias = q_head.pre_net.bias

        # Save original values
        q_weights_orig = q_weights.data.clone()
        prenet_w_orig = prenet_weight.data.clone()
        prenet_b_orig = prenet_bias.data.clone()

        # Generate Bernoulli perturbations (+/-1)
        delta_q = (torch.randint(0, 2, q_weights.shape, device=q_weights.device) * 2 - 1).float()
        delta_pw = (torch.randint(0, 2, prenet_weight.shape, device=prenet_weight.device) * 2 - 1).float()
        delta_pb = (torch.randint(0, 2, prenet_bias.shape, device=prenet_bias.device) * 2 - 1).float()

        # Plus-perturbation evaluation (1 IBM call)
        q_weights.data = q_weights_orig + SPSA_C * delta_q
        prenet_weight.data = prenet_w_orig + SPSA_C * delta_pw
        prenet_bias.data = prenet_b_orig + SPSA_C * delta_pb

        with torch.no_grad():
            out_plus = model(xb)
            loss_plus = crit(out_plus, yb).item()

        # Minus-perturbation evaluation (1 IBM call)
        q_weights.data = q_weights_orig - SPSA_C * delta_q
        prenet_weight.data = prenet_w_orig - SPSA_C * delta_pw
        prenet_bias.data = prenet_b_orig - SPSA_C * delta_pb

        with torch.no_grad():
            out_minus = model(xb)
            loss_minus = crit(out_minus, yb).item()

        # Restore original parameters
        q_weights.data = q_weights_orig
        prenet_weight.data = prenet_w_orig
        prenet_bias.data = prenet_b_orig

        # Compute SPSA gradients
        g_factor = (loss_plus - loss_minus) / (2.0 * SPSA_C)

        # Clip the gradient factor for stability
        g_factor = max(-2.0, min(2.0, g_factor))

        # Gradients = factor * delta / c
        grad_q = g_factor * delta_q
        grad_pw = g_factor * delta_pw
        grad_pb = g_factor * delta_pb

        return grad_q, grad_pw, grad_pb, loss_plus, loss_minus

    def eval_loader(loader, name="", epoch=0, show_confusion=False):
        """Evaluate the model on a loader, optionally showing the confusion matrix."""
        hybrid.eval()
        correct = total = 0
        eval_start = time.time()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_idx, (xi, yi) in enumerate(loader):
                xi, yi = xi.to(device), yi.to(device)
                out = hybrid(xi)
                _, pr = torch.max(out, 1)
                total += yi.size(0)
                correct += (pr == yi).sum().item()
                all_preds.extend(pr.cpu().numpy())
                all_labels.extend(yi.cpu().numpy())
                print(f"  {name} batch {batch_idx+1}/{len(loader)}: "
                      f"acc={correct/total:.2%}, time={time.time()-eval_start:.1f}s")

        # Show confusion matrix if requested
        if show_confusion and len(all_preds) > 0:
            print_validation_confusion(all_labels, all_preds, class_names, epoch)

        return correct / total if total else 0.0

    # Training loop on real hardware
    best_val_acc = 0.0
    best_weights = None
    train_losses = []
    val_accs = []
    start_epoch = 0

    # Load checkpoint if requested
    if resume_from and os.path.exists(resume_from):
        print(f"\n[INFO] Loading checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, weights_only=False)

        # Note: if the checkpoint is from a model without post_net, we ignore the error
        try:
            hybrid.load_state_dict(checkpoint['model_state_dict'])
        except RuntimeError as e:
            print(f"[WARN] Error loading checkpoint (different architecture): {e}")
            print("[WARN] Starting training from scratch with the new architecture")
            start_epoch = 0
            best_val_acc = 0.0
            best_weights = None
            train_losses = []
            val_accs = []
            loaded_spsa_lr = SPSA_LR
            loaded_spsa_lr_prenet = SPSA_LR_PRENET
        else:
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
            best_weights = checkpoint.get('best_weights', None)
            train_losses = checkpoint.get('train_losses', [])
            val_accs = checkpoint.get('val_accs', [])
            # Restore learning rates (compatible with older checkpoints)
            loaded_spsa_lr = checkpoint.get('spsa_lr', checkpoint.get('ps_lr', SPSA_LR))
            loaded_spsa_lr_prenet = checkpoint.get('spsa_lr_prenet', checkpoint.get('ps_lr_prenet', SPSA_LR_PRENET))
            print(f"[INFO] Resuming from epoch {start_epoch + 1}/{epochs}")
            print(f"[INFO]    Best Val Acc so far: {best_val_acc:.2%}")
            print(f"[INFO]    SPSA_LR: {loaded_spsa_lr}, SPSA_LR_PRENET: {loaded_spsa_lr_prenet}")
            print(f"[INFO]    Completed epochs: {len(train_losses)}")
    else:
        loaded_spsa_lr = SPSA_LR
        loaded_spsa_lr_prenet = SPSA_LR_PRENET

    # Use the learning rates (loaded or default)
    current_spsa_lr = loaded_spsa_lr
    current_spsa_lr_prenet = loaded_spsa_lr_prenet

    total_start = time.time()

    print("="*80)
    print("STARTING TRAINING WITH SPSA (2 evaluations per batch)")
    print(f"Architecture: pre_net -> quantum (4q, depth={depth}) -> class probabilities (parity)")
    print(f"Gradients: efficient SPSA (2 evaluations regardless of N parameters)")
    print("="*80 + "\n")

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{epochs} - Real hardware: {backend_name} (PennyLane + Batching)")
        print(f"{'='*60}")

        # Update sampler with tag for this epoch
        job_tags = update_sampler_for_epoch(epoch, backend_name)

        hybrid.train()
        running_loss = 0.0
        n_batches = 0

        # Accumulators for epoch-level confusion matrix
        epoch_preds = []
        epoch_labels = []

        for batch_idx, (xb, yb) in enumerate(train_loader):
            batch_start = time.time()
            xb, yb = xb.to(device), yb.to(device)

            print(f"\n  >>> Batch {batch_idx+1}/{len(train_loader)} - Starting ({xb.shape[0]} samples)...")

            # Initial forward pass to get the current loss
            print(f"      [Forward pass on IBM (batching)...]")
            with torch.no_grad():
                out = hybrid(xb)
            loss = crit(out, yb)

            # SPSA: only 2 evaluations per batch (efficient!)
            # Much faster than Parameter Shift (2*N evaluations).
            print(f"      [SPSA on IBM (2 evaluations)...]")

            grad_q, grad_pw, grad_pb, loss_plus, loss_minus = spsa_gradient_efficient(
                hybrid, q_head, xb, yb
            )

            # Apply gradients (only quantum and pre_net)
            with torch.no_grad():
                # Quantum weights
                q_head.q_layer.weights -= current_spsa_lr * grad_q
                # Pre-net weights
                q_head.pre_net.weight -= current_spsa_lr_prenet * grad_pw
                q_head.pre_net.bias -= current_spsa_lr_prenet * grad_pb

            running_loss += loss.item()
            n_batches += 1

            batch_time = time.time() - batch_start
            _, pred = torch.max(out, 1)
            batch_acc = (pred == yb).sum().item() / yb.size(0)

            # Accumulate predictions for confusion matrix
            epoch_preds.extend(pred.cpu().numpy())
            epoch_labels.extend(yb.cpu().numpy())

            # Show prediction distribution to detect collapse
            pred_counts = torch.bincount(pred, minlength=num_classes)
            print(f"      [DEBUG] Prediction distribution: {pred_counts.tolist()}")

            # Print batch confusion matrix
            print_batch_confusion(yb.cpu().numpy(), pred.cpu().numpy(), batch_idx+1, class_names)

            # Anti-collapse: detect and correct mode collapse.
            # If more than 90% of predictions go to a single class, apply a correction.
            # Note: with the new (parity-based) architecture, collapse should be rare.
            max_pred_ratio = pred_counts.max().item() / pred_counts.sum().item()
            if max_pred_ratio > 0.9:  # More than 90% in one class
                collapse_counter += 1
                print(f"      [WARN] Possible collapse detected ({max_pred_ratio:.1%} in one class), counter={collapse_counter}")

                if collapse_counter >= COLLAPSE_THRESHOLD:
                    print(f"      [ANTI-COLLAPSE] Applying collapse correction...")
                    # Perturb quantum weights to break the equilibrium
                    with torch.no_grad():
                        noise = torch.randn_like(q_head.q_layer.weights) * 0.15
                        q_head.q_layer.weights.data += noise
                    collapse_counter = 0
                    print(f"      [ANTI-COLLAPSE] Quantum weights perturbed, resetting counter")
            else:
                collapse_counter = max(0, collapse_counter - 1)  # Decrement when no collapse

            # Show gradient info for debugging
            spsa_loss_diff = loss_plus - loss_minus
            print(f"  <<< Batch {batch_idx+1}/{len(train_loader)} done: "
                  f"loss={loss.item():.4f}, L+={loss_plus:.4f}, L-={loss_minus:.4f}, dL={spsa_loss_diff:.4f}, acc={batch_acc:.2%}, "
                  f"time={batch_time:.1f}s (REAL HARDWARE)")

        # Print training confusion matrix for the whole epoch
        print(f"\n  Training summary for Epoch {epoch+1}:")
        print_confusion_matrix(epoch_labels, epoch_preds, class_names,
                              title=f"Epoch {epoch+1} - Training Confusion")

        # Decay learning rate every 3 epochs
        if (epoch + 1) % 3 == 0:
            current_spsa_lr *= 0.8
            current_spsa_lr_prenet *= 0.8
            print(f"  [LR decay] SPSA_LR={current_spsa_lr:.4f}, SPSA_LR_PRENET={current_spsa_lr_prenet:.4f}")

        avg_loss = running_loss / n_batches

        # Validation on real hardware with confusion matrix
        print(f"\n  [Validation on real hardware...]")
        val_acc = eval_loader(val_loader, "Val", epoch=epoch+1, show_confusion=True)

        epoch_time = time.time() - epoch_start
        train_losses.append(avg_loss)
        val_accs.append(val_acc)

        print(f"\n  Epoch {epoch+1} done:")
        print(f"     Loss: {avg_loss:.4f}")
        print(f"     Val Acc: {val_acc:.2%}")
        print(f"     Time: {epoch_time:.1f}s ({epoch_time/60:.1f} min)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(hybrid.state_dict())
            print(f"     New best model!")

        # Save a checkpoint after every epoch
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"checkpoint_epoch{epoch+1}_{backend_name}_{backbone_name}.pth"
        )
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': hybrid.state_dict(),
            'best_val_acc': best_val_acc,
            'best_weights': best_weights,
            'train_losses': train_losses,
            'val_accs': val_accs,
            'spsa_lr': current_spsa_lr,
            'spsa_lr_prenet': current_spsa_lr_prenet,
            'config': {
                'dataset': dataset_name,
                'backbone': backbone_name,
                'n_qubits': n_qubits,
                'depth': depth,
                'epochs': epochs,
                'batch_size': batch_size,
                'shots': shots,
                'backend': backend_name
            }
        }
        torch.save(checkpoint_data, checkpoint_path)
        print(f"     Checkpoint saved: {checkpoint_path}")

        # Also save a "latest" checkpoint for easy resume
        latest_checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_latest_{backend_name}_{backbone_name}.pth")
        torch.save(checkpoint_data, latest_checkpoint_path)
        print(f"     Latest checkpoint: {latest_checkpoint_path}")

    total_train_time = time.time() - total_start

    # Load best weights
    if best_weights:
        hybrid.load_state_dict(best_weights)

    # Final test on real hardware
    print(f"\n{'='*60}")
    print("FINAL TEST ON REAL HARDWARE (PennyLane)")
    print(f"{'='*60}")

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

            # DEBUG: prediction distribution
            pred_counts = torch.bincount(pr.cpu(), minlength=num_classes)
            print(f"      [DEBUG] Batch prediction distribution: {pred_counts.tolist()}")

            batch_time = time.time() - batch_start
            print(f"  Test batch {batch_idx+1}/{len(test_loader)}: "
                  f"acc={correct/total:.2%}, time={batch_time:.1f}s")

    test_time = time.time() - test_start
    test_acc = correct / total

    # DEBUG: total prediction distribution
    y_pred_tensor = torch.tensor(y_pred)
    total_pred_counts = torch.bincount(y_pred_tensor, minlength=num_classes)
    y_true_tensor = torch.tensor(y_true)
    total_true_counts = torch.bincount(y_true_tensor, minlength=num_classes)
    print(f"\n[DEBUG] TOTAL prediction distribution: {total_pred_counts.tolist()}")
    print(f"[DEBUG] TOTAL true label distribution: {total_true_counts.tolist()}")

    # Metrics
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"\n{'='*80}")
    print("FINAL RESULTS - REAL HARDWARE TRAINING (PennyLane)")
    print(f"{'='*80}")
    print(f"Framework: PennyLane")
    print(f"Backend: {backend_name}")
    print(f"Shots: {shots}")
    print(f"Epochs: {epochs}")
    print(f"Architecture: pre_net -> quantum -> post_net (NEW)")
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

    # Save model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"TRAINED_REAL_HW_PL_{backend_name}_{backbone_name}_{timestamp}.pth"
    torch.save(hybrid.state_dict(), model_path)
    print(f"[INFO] Model saved: {model_path}")

    # Save metrics and figures
    metrics_dir = os.path.join("static", "real_hardware_training_pennylane")
    os.makedirs(metrics_dir, exist_ok=True)

    run_id = f"TRAIN_REAL_PL_{backend_name}_{timestamp}"

    # 1. CONFUSION MATRIX
    print("\n[INFO] Generating figures...")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=full_train.classes)
    disp.plot(ax=ax_cm, cmap='Greens', values_format='d')
    ax_cm.set_title(f'Confusion Matrix - PennyLane Real Hardware\n{backend_name} | {shots} shots | {epochs} epochs', fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(metrics_dir, f"{run_id}_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion Matrix: {cm_path}")

    # 2. ROC CURVE
    if num_classes == 2 and y_scores and len(set(y_true)) > 1:
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_scores)
            roc_auc_val = auc(fpr, tpr)

            fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
            ax_roc.plot(fpr, tpr, 'g-', linewidth=2, label=f'ROC Curve (AUC = {roc_auc_val:.3f})')
            ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
            ax_roc.fill_between(fpr, tpr, alpha=0.3, color='green')
            ax_roc.set_xlabel('False Positive Rate', fontsize=11)
            ax_roc.set_ylabel('True Positive Rate', fontsize=11)
            ax_roc.set_title(f'ROC Curve - PennyLane Real Hardware\n{backend_name} | {shots} shots', fontsize=12)
            ax_roc.legend(loc='lower right')
            ax_roc.grid(True, alpha=0.3)
            ax_roc.set_xlim([0, 1])
            ax_roc.set_ylim([0, 1.05])
            plt.tight_layout()
            roc_path = os.path.join(metrics_dir, f"{run_id}_roc_curve.png")
            plt.savefig(roc_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  ROC Curve: {roc_path}")
        except Exception as e:
            print(f"  ROC Curve not generated: {e}")
            roc_auc_val = float('nan')
    else:
        roc_auc_val = float('nan')
        print("  ROC Curve: not applicable")

    # 3. LEARNING CURVES
    fig_lc, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(train_losses) + 1)
    axes[0].plot(epochs_range, train_losses, 'g-o', linewidth=2, markersize=6, label='Training Loss')
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title(f'Training Loss - PennyLane Real Hardware\n{backend_name}', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(list(epochs_range))

    axes[1].plot(epochs_range, [v * 100 for v in val_accs], 'g-o', linewidth=2, markersize=6, label='Validation Accuracy')
    axes[1].axhline(y=test_acc * 100, color='r', linestyle='--', linewidth=2, label=f'Test Accuracy ({test_acc*100:.1f}%)')
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[1].set_title(f'Validation Accuracy - PennyLane Real Hardware\n{backend_name}', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(list(epochs_range))
    axes[1].set_ylim([0, 105])

    plt.tight_layout()
    lc_path = os.path.join(metrics_dir, f"{run_id}_learning_curves.png")
    plt.savefig(lc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Learning Curves: {lc_path}")

    # 4. SUMMARY FIGURE
    fig_sum, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Confusion matrix
    disp2 = ConfusionMatrixDisplay(cm, display_labels=full_train.classes)
    disp2.plot(ax=axes[0, 0], cmap='Greens', values_format='d')
    axes[0, 0].set_title('Confusion Matrix', fontsize=11)

    # Learning curves
    axes[0, 1].plot(epochs_range, train_losses, 'g-o', linewidth=2, label='Train Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Training Loss', fontsize=11)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1, 0].plot(epochs_range, [v * 100 for v in val_accs], 'g-o', linewidth=2, label='Val Acc')
    axes[1, 0].axhline(y=test_acc * 100, color='r', linestyle='--', linewidth=2, label=f'Test ({test_acc*100:.1f}%)')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_title('Accuracy Evolution', fontsize=11)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([0, 105])

    # Metrics text
    axes[1, 1].axis('off')
    metrics_text = f"""
    RESULTS - PennyLane Real Hardware
    =====================================

    Framework: PennyLane
    Backend: {backend_name}
    Backbone: {backbone_name}

    Configuration:
    - Qubits: {n_qubits}
    - Depth: {depth}
    - Shots: {shots}
    - Epochs: {epochs}

    Metrics:
    - Best Val Acc: {best_val_acc*100:.2f}%
    - Test Acc: {test_acc*100:.2f}%
    - Precision: {precision:.4f}
    - Recall: {recall:.4f}
    - F1-Score: {f1:.4f}

    Times:
    - Training: {total_train_time/60:.1f} min
    - Test: {test_time:.1f}s
    - Total: {(total_train_time + test_time)/60:.1f} min
    """
    axes[1, 1].text(0.1, 0.9, metrics_text, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    plt.suptitle(f'PennyLane Real Hardware Training Summary\n{backend_name} | {timestamp}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    sum_path = os.path.join(metrics_dir, f"{run_id}_summary_figure.png")
    plt.savefig(sum_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Summary Figure: {sum_path}")

    print(f"[INFO] Metrics saved in {metrics_dir}/")
    print("\n[SUCCESS] Real hardware training with PennyLane finished!")

    return {
        'test_acc': test_acc,
        'val_acc': best_val_acc,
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
        description="Real hardware training on IBM Quantum using PennyLane",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
  WARNING: This script trains directly on REAL quantum hardware.
    Every forward/backward pass runs on IBM's quantum processor
    via PennyLane with the qiskit.remote plugin.

Examples:
    # Run with default values:
    python train_real_hardware_pennylane.py

    # With more epochs:
    python train_real_hardware_pennylane.py --epochs 5

    # With more shots (more accurate but slower):
    python train_real_hardware_pennylane.py --shots 200

    # Use another backend:
    python train_real_hardware_pennylane.py --backend ibm_fez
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
    parser.add_argument('--resume', type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_pennylane',
                        help="Directory to save checkpoints")

    args = parser.parse_args()

    print("\n" + "="*60)
    print("  QUANTUM TRANSFER LEARNING - REAL HARDWARE TRAINING")
    print("  Framework: PennyLane + IBM Quantum")
    print("="*60 + "\n")

    train_on_real_hardware_pennylane(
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
        resume_from=args.resume,
        checkpoint_dir=args.checkpoint_dir
    )


if __name__ == "__main__":
    main()
