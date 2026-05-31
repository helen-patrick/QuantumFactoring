"""Tests for adder circuits in modexp.py."""
import pytest
import torch
import opt_einsum
from quantum_factoring.circuit import QuantumCircuit
from quantum_factoring.modexp import (
    apply_maj, apply_uma, build_cuccaro_adder, apply_controlled_adder,
)
from quantum_factoring.utils import computational_basis_state, int_to_bits


def int_to_state(x: int, n: int) -> torch.Tensor:
    """Create computational basis state |x> for n qubits (LSB first)."""
    bits = int_to_bits(x, n, lsb_first=True)
    return computational_basis_state(bits)


def state_to_int(state: torch.Tensor, n: int) -> dict[int, float]:
    """Return a probability distribution over flat indices from a quantum state."""
    probs = {}
    vec = state.reshape(-1)
    for i, amp in enumerate(vec):
        p = abs(amp.item()) ** 2
        if p > 1e-9:
            probs[i] = p
    return probs


def extract_qubit_value(flat_idx: int, qubit: int, n_qubits: int) -> int:
    """Extract the value of qubit `qubit` from a tensor flat index.

    For a state tensor of shape (2,)*n_qubits (C-order / MSB-first):
      state[b0, b1, ..., b_{n-1}] has flat_idx = b0*2^{n-1} + b1*2^{n-2} + ... + b_{n-1}
    So qubit i (axis i) has value (flat_idx >> (n_qubits-1-i)) & 1.
    """
    return (flat_idx >> (n_qubits - 1 - qubit)) & 1


def extract_register_value(flat_idx: int, qubits: list[int], n_qubits: int) -> int:
    """Extract the integer value of a register (LSB first) from a tensor flat index."""
    return sum(extract_qubit_value(flat_idx, q, n_qubits) << i
               for i, q in enumerate(qubits))


def contract_circuit_with_state(n_qubits, initial_bits, circuit_builder) -> torch.Tensor:
    """Build and contract a circuit.

    Args:
        n_qubits: Total number of qubits.
        initial_bits: List of bits for initial state.
        circuit_builder: Callable(circuit) that adds gates.
    """
    init = computational_basis_state(initial_bits)
    circuit = QuantumCircuit(n_qubits)
    circuit_builder(circuit)
    tn = circuit.to_tensor_network(initial_state=init)
    return opt_einsum.contract(*tn.as_interleaved())


class TestMAJUMA:
    """Tests for the MAJ/UMA primitives using the Cuccaro adder."""

    def test_cuccaro_add_5_plus_3(self):
        """add_cuccaro: |3> + 5 -> |8> mod 2^4 (with overflow)."""
        # n=4 data bits + 1 carry bit = 5 qubits
        # carry = qubit 4
        # a_reg = [0,1,2,3] (addend = 5 = 0101)
        # b_reg = [0,1,2,3] - wait, a_reg and b_reg must be different qubits!
        # Let's use: a_reg = [0,1,2,3], b_reg = [4,5,6,7], carry = 8
        n = 4
        a_reg = list(range(0, n))      # qubits 0-3 (a = 5 = 0101 in LSB)
        b_reg = list(range(n, 2 * n))  # qubits 4-7 (b = 3 = 0011 in LSB)
        carry = 2 * n                  # qubit 8

        n_qubits = 2 * n + 1

        # Initial bits: a=5 in LSB first at [0..3], b=3 in LSB first at [4..7], carry=0
        a_bits = int_to_bits(5, n, lsb_first=True)  # [1,0,1,0]
        b_bits = int_to_bits(3, n, lsb_first=True)  # [1,1,0,0]
        initial_bits = a_bits + b_bits + [0]

        def build(circuit):
            build_cuccaro_adder(circuit, a_reg, b_reg, carry)

        result = contract_circuit_with_state(n_qubits, initial_bits, build)

        # After addition: b_reg should hold 5+3=8=1000 (LSB first: [0,0,0,1])
        # a_reg should be restored to 5=0101 (LSB: [1,0,1,0])
        # carry should hold overflow = 0 (since 8 < 16)
        # Extract b_reg probabilities
        probs = state_to_int(result, n_qubits)
        assert len(probs) == 1, f"Expected pure state, got {probs}"

        # The one nonzero state should correspond to a=5, b=8, carry=0
        idx = list(probs.keys())[0]
        a_out = extract_register_value(idx, a_reg, n_qubits)
        b_out = extract_register_value(idx, b_reg, n_qubits)
        carry_out = extract_qubit_value(idx, carry, n_qubits)

        assert a_out == 5, f"a_reg not restored: got {a_out}, expected 5"
        assert b_out == 8, f"b_reg wrong: got {b_out}, expected 8"
        assert carry_out == 0, f"carry wrong: got {carry_out}, expected 0"

    def test_cuccaro_add_recover_subtract(self):
        """Add 5 to |3>, then subtract 5: should recover |3>."""
        n = 4
        a_reg = list(range(0, n))
        b_reg = list(range(n, 2 * n))
        carry = 2 * n
        n_qubits = 2 * n + 1

        a_bits = int_to_bits(5, n, lsb_first=True)
        b_bits = int_to_bits(3, n, lsb_first=True)
        initial_bits = a_bits + b_bits + [0]

        def build(circuit):
            build_cuccaro_adder(circuit, a_reg, b_reg, carry, subtract=False)
            build_cuccaro_adder(circuit, a_reg, b_reg, carry, subtract=True)

        result = contract_circuit_with_state(n_qubits, initial_bits, build)
        init = computational_basis_state(initial_bits)
        assert torch.allclose(result, init, atol=1e-9), \
            "Add then subtract did not recover original state"


class TestModularAdder:
    """Tests for apply_controlled_adder (modular addition)."""

    def test_mod_add_3_to_5_mod_15(self):
        """Add 3 to |5> mod 15 -> |8>."""
        n = 4  # enough bits for N=15
        N = 15
        b = 3

        y_reg = list(range(n))
        carry = n
        overflow = n + 1
        n_qubits = n + 2

        initial_bits = int_to_bits(5, n, lsb_first=True) + [0, 0]

        def build(circuit):
            apply_controlled_adder(circuit, [], b, N, y_reg, carry, overflow)

        result = contract_circuit_with_state(n_qubits, initial_bits, build)

        probs = state_to_int(result, n_qubits)
        assert len(probs) == 1
        idx = list(probs.keys())[0]
        y_out = extract_register_value(idx, y_reg, n_qubits)
        assert y_out == 8, f"5 + 3 mod 15 = {y_out}, expected 8"

    def test_mod_add_wraps_around(self):
        """Add 3 to |13> mod 15 -> |1>."""
        n = 4
        N = 15
        b = 3

        y_reg = list(range(n))
        carry = n
        overflow = n + 1
        n_qubits = n + 2

        initial_bits = int_to_bits(13, n, lsb_first=True) + [0, 0]

        def build(circuit):
            apply_controlled_adder(circuit, [], b, N, y_reg, carry, overflow)

        result = contract_circuit_with_state(n_qubits, initial_bits, build)

        probs = state_to_int(result, n_qubits)
        assert len(probs) == 1
        idx = list(probs.keys())[0]
        y_out = extract_register_value(idx, y_reg, n_qubits)
        assert y_out == 1, f"13 + 3 mod 15 = {y_out}, expected 1"

    def test_mod_subtract_recovers_original(self):
        """Add 5 to |7> mod 15, then subtract 5: should recover |7>."""
        n = 4
        N = 15
        b = 5

        y_reg = list(range(n))
        carry = n
        overflow = n + 1
        n_qubits = n + 2

        initial_bits = int_to_bits(7, n, lsb_first=True) + [0, 0]

        def build(circuit):
            apply_controlled_adder(circuit, [], b, N, y_reg, carry, overflow)
            apply_controlled_adder(circuit, [], b, N, y_reg, carry, overflow, subtract=True)

        result = contract_circuit_with_state(n_qubits, initial_bits, build)
        init = computational_basis_state(initial_bits)
        assert torch.allclose(result, init, atol=1e-9)

    def test_controlled_mod_add(self):
        """Controlled add: only acts when control is |1>."""
        n = 4
        N = 15
        b = 4

        ctrl = 0
        y_reg = list(range(1, n + 1))
        carry = n + 1
        overflow = n + 2
        n_qubits = n + 3

        # ctrl=1: should add
        initial_bits_ctrl1 = [1] + int_to_bits(5, n, lsb_first=True) + [0, 0]

        def build_ctrl1(circuit):
            apply_controlled_adder(circuit, [ctrl], b, N, y_reg, carry, overflow)

        result1 = contract_circuit_with_state(n_qubits, initial_bits_ctrl1, build_ctrl1)
        probs1 = state_to_int(result1, n_qubits)
        assert len(probs1) == 1
        idx1 = list(probs1.keys())[0]
        y_out1 = extract_register_value(idx1, y_reg, n_qubits)
        assert y_out1 == 9, f"ctrl=1: 5+4 mod 15 = {y_out1}, expected 9"

        # ctrl=0: should not add
        initial_bits_ctrl0 = [0] + int_to_bits(5, n, lsb_first=True) + [0, 0]

        def build_ctrl0(circuit):
            apply_controlled_adder(circuit, [ctrl], b, N, y_reg, carry, overflow)

        result0 = contract_circuit_with_state(n_qubits, initial_bits_ctrl0, build_ctrl0)
        init0 = computational_basis_state(initial_bits_ctrl0)
        assert torch.allclose(result0, init0, atol=1e-9), "ctrl=0 should leave state unchanged"
