"""Smoke-test de conexión a IBM Quantum + pipeline cuántico.

Este script NO usa el dataset. Solo verifica:
  1. Que las credenciales (IBM_QUANTUM_TOKEN, IBM_QUANTUM_CRN) conectan.
  2. Que el backend está operativo y se puede transpilar.
  3. (Opcional, con --submit-job) que el SamplerV2 funciona contra el QPU real
     con las opciones de DD + twirling activas.

Uso (PowerShell):
    $env:IBM_QUANTUM_TOKEN="..."
    $env:IBM_QUANTUM_CRN="..."
    python real_hardware/test_connection.py
    python real_hardware/test_connection.py --submit-job   # consume ~256 shots
"""
import argparse
import os
import sys
import time
import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


def build_test_circuit(n_qubits: int = 4, depth: int = 3):
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.h(i)
    fp = [Parameter(f"theta_{i}") for i in range(n_qubits)]
    for i in range(n_qubits):
        qc.ry(fp[i], i)
    vp = []
    for layer in range(depth):
        for i in range(0, n_qubits - 1, 2):
            qc.cx(i, i + 1)
        for i in range(1, n_qubits - 1, 2):
            qc.cx(i, i + 1)
        lp = [Parameter(f"phi_{layer}_{i}") for i in range(n_qubits)]
        vp.append(lp)
        for i in range(n_qubits):
            qc.ry(lp[i], i)
    qc.measure_all()
    return qc, fp, [p for sub in vp for p in sub]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default=None,
                        help="Backend específico (default: least_busy)")
    parser.add_argument("--submit-job", action="store_true",
                        help="Enviar un job real al QPU (consume tiempo del plan)")
    parser.add_argument("--shots", type=int, default=256)
    args = parser.parse_args()

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    crn = os.environ.get("IBM_QUANTUM_CRN")
    if not token or not crn:
        print("ERROR: define IBM_QUANTUM_TOKEN y IBM_QUANTUM_CRN como variables de entorno.")
        sys.exit(1)

    print("=" * 70)
    print("FASE 1 — Conexión a IBM Quantum")
    print("=" * 70)
    t0 = time.time()
    service = QiskitRuntimeService(channel="ibm_cloud", instance=crn, token=token)
    print(f"OK ({time.time() - t0:.1f}s)")

    print("\nBackends operativos disponibles:")
    backends = service.backends(operational=True, simulator=False)
    for b in backends:
        try:
            st = b.status()
            print(f"  - {b.name:25s}  qubits={b.num_qubits:>3}  queue={st.pending_jobs:>4}")
        except Exception as e:
            print(f"  - {b.name}: error status ({e})")

    if args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=4)
    print(f"\nUsando backend: {backend.name} ({backend.num_qubits} qubits)")

    print("\n" + "=" * 70)
    print("FASE 2 — Construcción y transpilación del circuito")
    print("=" * 70)
    qc, fp, wp = build_test_circuit(n_qubits=4, depth=3)
    print(f"Circuito original: {qc.num_qubits} qubits, depth={qc.depth()}, "
          f"params={len(fp) + len(wp)} ({len(fp)} input + {len(wp)} weight)")

    print("Transpilando con optimization_level=3...")
    t0 = time.time()
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    qc_t = pm.run(qc)
    print(f"OK ({time.time() - t0:.1f}s)")
    print(f"Transpilado: {qc_t.num_qubits} qubits físicos, depth={qc_t.depth()}")
    print(f"Operaciones: {dict(qc_t.count_ops())}")

    if not args.submit_job:
        print("\n" + "=" * 70)
        print("OK — credenciales y pipeline funcionan. Sin enviar job real.")
        print("    Para enviar un job de prueba: python test_connection.py --submit-job")
        print("=" * 70)
        return 0

    print("\n" + "=" * 70)
    print("FASE 3 — Submit de UN job al QPU real (job mode, sin Session)")
    print("=" * 70)
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = args.shots
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.dynamical_decoupling.sequence_type = "XY4"
    sampler.options.twirling.enable_gates = True
    sampler.options.twirling.enable_measure = True
    sampler.options.twirling.num_randomizations = "auto"
    print(f"Sampler config: shots={args.shots}, DD=XY4, twirling=on")

    rng = np.random.default_rng(42)
    params = rng.uniform(-np.pi, np.pi, size=len(fp) + len(wp))

    print(f"\nEnviando job ({len(params)} params)...")
    t0 = time.time()
    job = sampler.run([(qc_t, params)])
    print(f"Job ID: {job.job_id()}")
    print(f"Estado: {job.status()}")
    print("Esperando resultado... (puede tardar según la cola)")

    result = job.result()
    elapsed = time.time() - t0

    pub_result = result[0]
    counts = pub_result.data.meas.get_counts()
    top = sorted(counts.items(), key=lambda x: -x[1])[:5]
    print(f"\nResultado en {elapsed:.1f}s")
    print(f"Total bitstrings distintos: {len(counts)}")
    print("Top 5:")
    for bs, c in top:
        print(f"  {bs}: {c}  ({c / args.shots:.1%})")

    print("\n" + "=" * 70)
    print("OK — Job ejecutado correctamente en hardware real")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
