"""Quantum Fourier Transform (QFT) and inverse QFT circuit builders."""
from .circuit import QuantumCircuit
from .gates import h_gate, rk_gate, swap_gate


def build_qft(circuit: QuantumCircuit, qubits: list[int], inverse: bool = False) -> None:
    """Apply QFT (or IQFT) to the given qubits in-place on the circuit.

    QFT decomposition:
    For each qubit i (MSB first):
        1. Apply H to qubit i.
        2. For j = i+1 .. n-1: apply CR_{j-i+1} (controlled phase) with qubit j as control.
    Then apply bit-reversal SWAPs.

    IQFT: reversed gate order, conjugate phases.

    Args:
        circuit: QuantumCircuit to append gates to.
        qubits: Ordered list of qubit indices for the QFT register.
                qubits[0] is the most significant qubit (highest-order frequency).
        inverse: If True, build IQFT instead.
    """
    n = len(qubits)
    if n == 0:
        return

    if not inverse:
        # Forward QFT
        for i in range(n):
            circuit.apply_gate(h_gate(), [qubits[i]], f"H[{qubits[i]}]")
            for j in range(i + 1, n):
                k = j - i + 1
                rk = rk_gate(k, inverse=False)
                # Controlled-R_k: qubit j is control, qubit i is target
                from .gates import controlled
                crk = controlled(rk, n_ctrl=1)
                circuit.apply_gate(crk, [qubits[j], qubits[i]], f"CR{k}[{qubits[j]},{qubits[i]}]")
        # Bit-reversal SWAPs
        for i in range(n // 2):
            circuit.apply_gate(swap_gate(), [qubits[i], qubits[n - 1 - i]],
                               f"SWAP[{qubits[i]},{qubits[n-1-i]}]")
    else:
        # Inverse QFT: reverse the forward QFT gate sequence
        # 1. Undo bit-reversal SWAPs (SWAPs are self-inverse)
        for i in range(n // 2 - 1, -1, -1):
            circuit.apply_gate(swap_gate(), [qubits[i], qubits[n - 1 - i]],
                               f"SWAP[{qubits[i]},{qubits[n-1-i]}]")
        # 2. Undo phase gates and H in reverse order
        for i in range(n - 1, -1, -1):
            for j in range(n - 1, i, -1):
                k = j - i + 1
                rk = rk_gate(k, inverse=True)
                from .gates import controlled
                crk = controlled(rk, n_ctrl=1)
                circuit.apply_gate(crk, [qubits[j], qubits[i]], f"CR{k}†[{qubits[j]},{qubits[i]}]")
            circuit.apply_gate(h_gate(), [qubits[i]], f"H[{qubits[i]}]")


def build_iqft(circuit: QuantumCircuit, qubits: list[int]) -> None:
    """Apply Inverse QFT to the given qubits. Convenience alias for build_qft(..., inverse=True)."""
    build_qft(circuit, qubits, inverse=True)
