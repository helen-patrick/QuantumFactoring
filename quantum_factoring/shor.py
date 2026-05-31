"""Shor's algorithm: entry point for building the tensor network."""
import math
import torch
from .circuit import QuantumCircuit
from .gates import h_gate
from .modexp import build_modexp_oracle
from .qft import build_iqft
from .tensor_network import TensorNetwork
from .utils import validate_inputs, num_qubits_for, int_to_bits


def shor_register_layout(N: int) -> dict:
    """Return the qubit index ranges for Shor's algorithm on N.

    Register layout (n = ceil(log2(N))):
      counting : indices [0,       2n-1]     (n_count = 2n qubits)
      x_reg    : indices [2n,      3n-1]     (n qubits)
      y_reg    : indices [3n,      4n-1]     (n qubits)
      carry    : index   4n                  (1 qubit)
      overflow : index   4n+1               (1 qubit)
      total    : 4n+2 qubits

    Args:
        N: Integer to factor (must be >= 4, odd, composite).

    Returns:
        Dict with keys: 'n', 'n_count', 'n_qubits', 'counting', 'x_reg',
        'y_reg', 'carry', 'overflow'.
    """
    n = num_qubits_for(N)
    n_count = 2 * n
    counting = list(range(0, n_count))
    x_reg = list(range(n_count, n_count + n))
    y_reg = list(range(n_count + n, n_count + 2 * n))
    carry = n_count + 2 * n
    overflow = n_count + 2 * n + 1
    n_qubits = 4 * n + 2
    return {
        "n": n,
        "n_count": n_count,
        "n_qubits": n_qubits,
        "counting": counting,
        "x_reg": x_reg,
        "y_reg": y_reg,
        "carry": carry,
        "overflow": overflow,
    }


def shors_circuit(N: int, a: int) -> TensorNetwork:
    """Build the tensor network for Shor's algorithm on N with base a.

    Circuit structure:
    1. H gates on each counting qubit (n_count = 2n gates).
    2. Modular exponentiation oracle: controlled-U_{a^{2^j}} for j = 0..2n-1.
    3. Inverse QFT (IQFT) on counting register.

    Initial state: |0>^{2n} |1> |0>^{n} |0> |0>
                   counting  x    y      carry overflow

    Args:
        N: Integer to factor. Must satisfy N >= 4, N odd, N not prime.
        a: Base for modular exponentiation. Must satisfy 1 < a < N, gcd(a,N)=1.

    Returns:
        TensorNetwork ready for contraction with opt_einsum:
          opt_einsum.contract(*tn.as_interleaved())
        Contracting yields a state tensor of shape (2,)*n_count representing
        the counting register measurement distribution (after tracing out
        x_reg, y_reg, carry, overflow which remain in |0> states after
        measurement in computational basis).

    Raises:
        ValueError: If N or a fail validation.
    """
    validate_inputs(N, a)
    layout = shor_register_layout(N)

    n = layout["n"]
    n_qubits = layout["n_qubits"]
    counting = layout["counting"]
    x_reg = layout["x_reg"]
    y_reg = layout["y_reg"]
    carry = layout["carry"]
    overflow = layout["overflow"]

    # Build initial state: |0...0 1 0...0 0 0>
    # x_reg[0] = 1 (LSB of x_reg = 1 means |x_reg> = |1>)
    bit_string = [0] * n_qubits
    bit_string[x_reg[0]] = 1  # x_reg starts at |1>
    initial_state = torch.zeros([2] * n_qubits, dtype=torch.complex128)
    initial_state[tuple(bit_string)] = 1.0 + 0j

    # Build the circuit
    circuit = QuantumCircuit(n_qubits)

    # Step 1: Hadamard on counting register
    for q in counting:
        circuit.apply_gate(h_gate(), [q], f"H[{q}]")

    # Step 2: Modular exponentiation oracle
    build_modexp_oracle(circuit, a, N, counting, x_reg, y_reg, carry, overflow)

    # Step 3: Inverse QFT on counting register.
    # The oracle accumulates phase on qubit j proportional to 2^j (qubit 0 = LSB).
    # The QFT convention uses qubits[0] as MSB, so we pass counting in reverse
    # order so that qubit n_count-1 (highest power) becomes qubits[0] (MSB).
    build_iqft(circuit, counting[::-1])

    # Assemble tensor network
    metadata = {
        "N": N,
        "a": a,
        "n": n,
        "n_count": layout["n_count"],
        "n_qubits": n_qubits,
        "register_layout": layout,
        "description": f"Shor's algorithm tensor network for N={N}, a={a}",
    }
    tn = circuit.to_tensor_network(initial_state=initial_state, metadata=metadata)
    return tn
