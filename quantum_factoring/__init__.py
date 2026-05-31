"""quantum_factoring: Shor's algorithm as a PyTorch tensor network.

Public API:
  shors_circuit(N, a) -> TensorNetwork   # main entry point
  shor_register_layout(N) -> dict        # qubit index ranges
  TensorNetwork                          # dataclass with as_interleaved()
  QuantumCircuit                         # gate accumulator
"""
from .shor import shors_circuit, shor_register_layout
from .tensor_network import TensorNetwork
from .circuit import QuantumCircuit
from .utils import (
    validate_inputs,
    num_qubits_for,
    extended_gcd,
    mod_inverse,
    int_to_bits,
    bits_to_int,
    computational_basis_state,
)
from .gates import (
    h_gate, x_gate, identity_gate, phase_gate, rk_gate,
    swap_gate, cnot_gate, toffoli_gate, cswap_gate, controlled,
)
from .qft import build_qft, build_iqft
from .modexp import (
    build_modexp_oracle,
    apply_controlled_ua,
    apply_controlled_cmult,
    apply_cswap_register,
    apply_controlled_adder,
    apply_maj,
    apply_uma,
    build_cuccaro_adder,
)

__all__ = [
    "shors_circuit",
    "shor_register_layout",
    "TensorNetwork",
    "QuantumCircuit",
    "validate_inputs",
    "num_qubits_for",
    "extended_gcd",
    "mod_inverse",
    "int_to_bits",
    "bits_to_int",
    "computational_basis_state",
    "h_gate",
    "x_gate",
    "identity_gate",
    "phase_gate",
    "rk_gate",
    "swap_gate",
    "cnot_gate",
    "toffoli_gate",
    "cswap_gate",
    "controlled",
    "build_qft",
    "build_iqft",
    "build_modexp_oracle",
    "apply_controlled_ua",
    "apply_controlled_cmult",
    "apply_cswap_register",
    "apply_controlled_adder",
    "apply_maj",
    "apply_uma",
    "build_cuccaro_adder",
]
