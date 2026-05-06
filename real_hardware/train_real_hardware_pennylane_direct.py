"""train_real_hardware_pennylane_direct.py - PennyLane directo en IBM Quantum.

Este script usa PennyLane con el plugin qiskit.remote para ejecutar
directamente en hardware IBM Quantum sin capas intermedias de batching.

Uso:
    python train_real_hardware_pennylane_direct.py --epochs 5 --shots 100 --backend ibm_torino
"""

import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import torchvision
from torch.utils.data import DataLoader, Subset
import numpy as np
import argparse
import time
import os
from datetime import datetime

# PennyLane
import pennylane as qml

device = torch.device("cpu")

# =============================================================================
# CONFIGURACIÓN IBM QUANTUM
# =============================================================================
IBM_TOKEN = os.environ.get(
    "IBM_QUANTUM_TOKEN",
    "A_ZAYR8P088iBQ5GqBIGi3dCaYq7XeTh1Rw8COlkfGz-",
)
IBM_INSTANCE = os.environ.get(
    "IBM_QUANTUM_CRN",
    "crn:v1:bluemix:public:quantum-computing:us-east:a/c476ad392b374798b73266a20a5d664e:df58beec-52ea-4629-afb1-d4bcc094e209::",
)

DEFAULT_CONFIG = {
    'backbone': 'mobilenetv2',
    'dataset': 'hymenoptera',
    'n_qubits': 4,
    'depth': 3,
    'epochs': 5,
    'batch_size': 8,
    'learning_rate': 0.01,
    'shots': 100,
    'backend': 'ibm_torino',
    'max_train_samples': 244,
    'max_test_samples': 153,
}


# =============================================================================
# CARGA DE MODELOS CLÁSICOS
# =============================================================================
def load_backbone(model_name: str):
    """Carga backbone preentrenado."""
    name = model_name.lower().replace("-", "_")
    
    if name == "resnet18":
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        num_features = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "mobilenetv2":
        model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
        num_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
    elif name == "efficientnet_b0":
        model = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT)
        num_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
    else:
        raise ValueError(f"Backbone no soportado: {model_name}")
    
    # Congelar pesos
    for param in model.parameters():
        param.requires_grad = False
    
    return model, num_features


# =============================================================================
# CIRCUITO CUÁNTICO PENNYLANE DIRECTO
# =============================================================================
def create_quantum_circuit_ibm(n_qubits, depth, backend_name, shots):
    """Crea circuito PennyLane conectado a IBM Quantum."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    
    print(f"[INFO] Conectando a IBM Quantum ({backend_name})...")
    
    # Conectar al servicio
    service = QiskitRuntimeService(
        channel="ibm_cloud",
        token=IBM_TOKEN,
        instance=IBM_INSTANCE
    )
    
    backend = service.backend(backend_name)
    print(f"[INFO] Backend: {backend.name}, Qubits: {backend.num_qubits}")
    
    # Crear device PennyLane con qiskit.remote
    dev = qml.device(
        "qiskit.remote",
        wires=n_qubits,
        backend=backend,
        shots=shots
    )
    
    print(f"[INFO] Device PennyLane creado: {dev.name}")
    print(f"[INFO] Shots: {shots}")
    
    # Definir el circuito cuántico
    @qml.qnode(dev, interface="torch", diff_method="spsa")
    def quantum_circuit(inputs, weights):
        """Circuito variacional para clasificación."""
        # Angle embedding
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation='Y')
        
        # Capas variacionales con entanglement circular
        for layer in range(depth):
            # CNOT circular
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
            # Rotaciones parametrizadas
            for i in range(n_qubits):
                qml.RY(weights[layer, i], wires=i)
        
        # Medir expectation values de Z en todos los qubits
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    
    return quantum_circuit, dev, backend


# =============================================================================
# MODELO HÍBRIDO
# =============================================================================
class HybridModel(nn.Module):
    """Modelo híbrido clásico-cuántico."""
    
    def __init__(self, backbone, num_features, n_qubits, depth, quantum_circuit):
        super().__init__()
        self.backbone = backbone
        self.pre_quantum = nn.Linear(num_features, n_qubits)
        self.quantum_circuit = quantum_circuit
        self.n_qubits = n_qubits
        self.depth = depth
        
        # Pesos cuánticos entrenables
        self.quantum_weights = nn.Parameter(
            0.01 * torch.randn(depth, n_qubits)
        )
        
        # Clasificador post-cuántico
        self.post_quantum = nn.Linear(n_qubits, 2)
    
    def forward(self, x):
        # Extraer features clásicas
        with torch.no_grad():
            features = self.backbone(x)
        
        # Proyectar a n_qubits dimensiones
        q_input = torch.tanh(self.pre_quantum(features)) * np.pi
        
        batch_size = x.shape[0]
        q_outputs = []
        
        # Procesar cada muestra (el circuito cuántico no soporta batching nativo)
        for i in range(batch_size):
            sample_input = q_input[i]
            q_out = self.quantum_circuit(sample_input, self.quantum_weights)
            # Convertir lista de expectation values a tensor
            q_out_tensor = torch.stack([o if isinstance(o, torch.Tensor) else torch.tensor(o) for o in q_out])
            q_outputs.append(q_out_tensor)
        
        q_output = torch.stack(q_outputs)
        
        # Clasificación final
        logits = self.post_quantum(q_output)
        return logits


# =============================================================================
# CARGA DE DATOS
# =============================================================================
def load_data(dataset_name, max_train, max_test, batch_size):
    """Carga dataset para entrenamiento."""
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    # Buscar dataset en varios candidatos (igual que train_real_hardware.py)
    script_root = os.path.dirname(os.path.abspath(__file__))
    parent_root = os.path.dirname(script_root)
    cwd = os.getcwd()
    candidates = [
        os.path.join(cwd, 'datasets', dataset_name),
        os.path.join(script_root, 'datasets', dataset_name),
        os.path.join(parent_root, 'data', 'datasets', dataset_name),
        os.path.join(cwd, 'data', 'datasets', dataset_name),
        os.path.join(script_root, 'data', 'datasets', dataset_name),
    ]
    data_dir = next(
        (c for c in candidates
         if os.path.isdir(os.path.join(c, 'train')) and os.path.isdir(os.path.join(c, 'test'))),
        None,
    )
    if data_dir is None:
        raise FileNotFoundError(
            f"Dataset '{dataset_name}' no encontrado. Buscado en:\n  - "
            + "\n  - ".join(candidates)
        )
    print(f"[INFO] Dataset: {data_dir}")

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), data_transforms['train'])
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), data_transforms['val'])
    
    # Limitar muestras
    train_indices = list(range(min(max_train, len(train_dataset))))
    val_indices = list(range(min(max_test, len(val_dataset))))
    
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    
    print(f"[INFO] Classes: {train_dataset.classes}")
    print(f"[INFO] Train: {len(train_subset)}, Val: {len(val_subset)}")
    
    return train_loader, val_loader, train_dataset.classes


# =============================================================================
# ENTRENAMIENTO
# =============================================================================
def train_model(model, train_loader, val_loader, epochs, lr):
    """Entrena el modelo híbrido."""
    criterion = nn.CrossEntropyLoss()
    
    # Solo optimizar parámetros entrenables
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=lr)
    
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{epochs}")
        print(f"{'='*60}")
        
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        epoch_start = time.time()
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            batch_start = time.time()
            print(f"\n  Batch {batch_idx+1}/{len(train_loader)} ({inputs.shape[0]} muestras)...")
            
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass (ejecuta en hardware cuántico)
            print(f"    [Forward en IBM Quantum...]")
            outputs = model(inputs)
            
            loss = criterion(outputs, labels)
            
            # Backward pass (usa SPSA para gradientes)
            print(f"    [Backward con SPSA...]")
            loss.backward()
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            batch_time = time.time() - batch_start
            print(f"    Loss: {loss.item():.4f}, Acc: {100.*correct/total:.2f}%, Time: {batch_time:.1f}s")
        
        epoch_time = time.time() - epoch_start
        train_acc = 100. * correct / total
        train_loss = running_loss / len(train_loader)
        
        # Validación
        print(f"\n  [Validación...]")
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        print(f"\n  EPOCH {epoch+1} RESUMEN:")
        print(f"    Train Loss: {train_loss:.4f}")
        print(f"    Train Acc:  {train_acc:.2f}%")
        print(f"    Val Acc:    {val_acc:.2f}%")
        print(f"    Time:       {epoch_time:.1f}s")
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            print(f"    *** Nuevo mejor modelo! ***")
    
    return model, history, best_acc


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='PennyLane Direct - IBM Quantum Hardware')
    parser.add_argument('--backbone', type=str, default=DEFAULT_CONFIG['backbone'])
    parser.add_argument('--dataset', type=str, default=DEFAULT_CONFIG['dataset'])
    parser.add_argument('--n-qubits', type=int, default=DEFAULT_CONFIG['n_qubits'])
    parser.add_argument('--depth', type=int, default=DEFAULT_CONFIG['depth'])
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG['epochs'])
    parser.add_argument('--batch-size', type=int, default=DEFAULT_CONFIG['batch_size'])
    parser.add_argument('--lr', type=float, default=DEFAULT_CONFIG['learning_rate'])
    parser.add_argument('--shots', type=int, default=DEFAULT_CONFIG['shots'])
    parser.add_argument('--backend', type=str, default=DEFAULT_CONFIG['backend'])
    parser.add_argument('--max-train', type=int, default=DEFAULT_CONFIG['max_train_samples'])
    parser.add_argument('--max-test', type=int, default=DEFAULT_CONFIG['max_test_samples'])
    
    args = parser.parse_args()
    
    print("="*70)
    print("  PENNYLANE DIRECT - IBM QUANTUM HARDWARE")
    print("="*70)
    print(f"Backend: {args.backend}")
    print(f"Dataset: {args.dataset}")
    print(f"Backbone: {args.backbone}")
    print(f"Config: {args.n_qubits} qubits, depth={args.depth}, shots={args.shots}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print(f"Max train: {args.max_train}, Max test: {args.max_test}")
    print("="*70)
    
    # Cargar datos
    train_loader, val_loader, classes = load_data(
        args.dataset, args.max_train, args.max_test, args.batch_size
    )
    
    # Cargar backbone
    print(f"\n[INFO] Cargando backbone {args.backbone}...")
    backbone, num_features = load_backbone(args.backbone)
    
    # Crear circuito cuántico
    quantum_circuit, dev, backend = create_quantum_circuit_ibm(
        args.n_qubits, args.depth, args.backend, args.shots
    )
    
    # Crear modelo híbrido
    print(f"\n[INFO] Creando modelo híbrido...")
    model = HybridModel(
        backbone, num_features, args.n_qubits, args.depth, quantum_circuit
    )
    model.to(device)
    
    # Entrenar
    print(f"\n[INFO] Iniciando entrenamiento en {args.backend}...")
    start_time = time.time()
    
    model, history, best_acc = train_model(
        model, train_loader, val_loader, args.epochs, args.lr
    )
    
    total_time = time.time() - start_time
    
    # Resumen final
    print("\n" + "="*70)
    print("  RESULTADOS FINALES")
    print("="*70)
    print(f"Mejor Val Accuracy: {best_acc:.2f}%")
    print(f"Tiempo total: {total_time/60:.1f} minutos")
    print("="*70)
    
    # Guardar modelo
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"TRAINED_REAL_HW_PL_DIRECT_{args.backend}_{args.backbone}_{timestamp}.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'best_acc': best_acc,
        'config': vars(args)
    }, save_path)
    print(f"[INFO] Modelo guardado: {save_path}")


if __name__ == "__main__":
    main()
