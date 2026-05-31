"""Tests for modular exponentiation oracle."""
import pytest
import torch
import opt_einsum
from quantum_factoring.circuit import QuantumCircuit
from quantum_factoring.modexp import apply_controlled_ua, build_modexp_oracle
from quantum_factoring.utils import computational_basis_state, int_to_bits, mod_inverse


def bits_lsb(x: int, n: int) -> list[int]:
    return int_to_bits(x, n, lsb_first=True)


def contract_and_extract_x(circuit, init_bits, n_count, n, layout):
    """Contract a circuit and extract x_reg probabilities."""
    init = computational_basis_state(init_bits)
    tn = circuit.to_tensor_network(initial_state=init)
    result = opt_einsum.contract(*tn.as_interleaved())

    x_reg = layout["x_reg"]
    probs = {}
    # Marginalise over all except x_reg
    # Flatten full state
    n_qubits = len(init_bits)
    vec = result.reshape(-1)
    for idx in range(2 ** n_qubits):
        amp = vec[idx].item()
        if abs(amp) ** 2 > 1e-9:
            # qubit q (axis q) value = (idx >> (n_qubits-1-q)) & 1 in C-order flat index
            x_val = sum(((idx >> (n_qubits - 1 - x_reg[i])) & 1) << i for i in range(n))
            probs[x_val] = probs.get(x_val, 0) + abs(amp) ** 2
    return probs


def make_layout(n_count, n):
    x_reg = list(range(n_count, n_count + n))
    y_reg = list(range(n_count + n, n_count + 2 * n))
    carry = n_count + 2 * n
    overflow = n_count + 2 * n + 1
    n_qubits = n_count + 2 * n + 2
    return {
        "n": n, "n_count": n_count, "n_qubits": n_qubits,
        "counting": list(range(n_count)),
        "x_reg": x_reg, "y_reg": y_reg, "carry": carry, "overflow": overflow,
    }


class TestControlledUA:
    """Tests for apply_controlled_ua (single controlled multiply)."""

    def test_u7_on_1_mod15(self):
        """U_7 |1> = |7> (mod 15): ctrl=1 maps x=1 -> a*x=7."""
        N = 15
        a = 7
        n = 4  # ceil(log2(15)) = 4
        n_count = 1  # single counting qubit as control

        layout = make_layout(n_count, n)
        n_qubits = layout["n_qubits"]

        # Initial state: ctrl=1, x_reg=|1>, y_reg=|0>, carry=0, overflow=0
        init_bits = (
            [1]                              # ctrl (counting[0])
            + bits_lsb(1, n)                # x_reg = |1>
            + [0] * n                       # y_reg = |0>
            + [0, 0]                        # carry, overflow
        )

        circuit = QuantumCircuit(n_qubits)
        apply_controlled_ua(
            circuit,
            ctrl=layout["counting"][0],
            a_pow=a,
            a_pow_inv=mod_inverse(a, N),
            N=N,
            x_reg=layout["x_reg"],
            y_reg=layout["y_reg"],
            carry=layout["carry"],
            overflow=layout["overflow"],
        )

        probs = contract_and_extract_x(circuit, init_bits, n_count, n, layout)
        assert probs == {7: pytest.approx(1.0, abs=1e-8)}, \
            f"U_7|1> should give |7>, got {probs}"

    def test_u7_four_times_identity_mod15(self):
        """Applying U_7 four times maps |1> -> |7> -> |4> -> |13> -> |1>.

        The period of 7 mod 15 is r=4, so (U_7)^4 = identity.
        We use 4 separate control qubits (all set to |1>) and apply U_7 each time.
        """
        N = 15
        a = 7
        n = 4
        a_inv = mod_inverse(a, N)  # = 13 (7*13=91=6*15+1)
        n_count = 4

        layout = make_layout(n_count, n)
        n_qubits = layout["n_qubits"]

        # ctrl qubits all set to 1
        init_bits = (
            [1] * n_count
            + bits_lsb(1, n)
            + [0] * n
            + [0, 0]
        )

        circuit = QuantumCircuit(n_qubits)
        for ctrl in layout["counting"]:
            # Each ctrl is |1>, apply U_7 (multiply by 7)
            apply_controlled_ua(
                circuit, ctrl, a, a_inv, N,
                layout["x_reg"], layout["y_reg"], layout["carry"], layout["overflow"],
            )

        probs = contract_and_extract_x(circuit, init_bits, n_count, n, layout)
        assert probs == {1: pytest.approx(1.0, abs=1e-8)}, \
            f"(U_7)^4 |1> should give |1> (period=4), got {probs}"

    def test_ctrl_zero_no_change(self):
        """U_7 with ctrl=0 should leave x_reg unchanged."""
        N = 15
        a = 7
        n = 4
        n_count = 1

        layout = make_layout(n_count, n)
        n_qubits = layout["n_qubits"]

        init_bits = (
            [0]              # ctrl = 0
            + bits_lsb(5, n)
            + [0] * n
            + [0, 0]
        )

        circuit = QuantumCircuit(n_qubits)
        apply_controlled_ua(
            circuit,
            ctrl=layout["counting"][0],
            a_pow=a,
            a_pow_inv=mod_inverse(a, N),
            N=N,
            x_reg=layout["x_reg"],
            y_reg=layout["y_reg"],
            carry=layout["carry"],
            overflow=layout["overflow"],
        )

        probs = contract_and_extract_x(circuit, init_bits, n_count, n, layout)
        assert probs == {5: pytest.approx(1.0, abs=1e-8)}, \
            f"ctrl=0: x should stay 5, got {probs}"


class TestModexpOracle:
    """Tests for the full modular exponentiation oracle."""

    def test_oracle_on_x1_a7_n15(self):
        """Full oracle with counting register in superposition."""
        from quantum_factoring.gates import h_gate
        N = 15
        a = 7
        n = 4
        n_count = 2 * n  # = 8

        layout = make_layout(n_count, n)
        n_qubits = layout["n_qubits"]

        # Start with counting in |0> (will add H later)
        # x_reg = |1>, rest = |0>
        init_bits = (
            [0] * n_count
            + bits_lsb(1, n)
            + [0] * n
            + [0, 0]
        )

        circuit = QuantumCircuit(n_qubits)
        # Apply H to counting register
        for q in layout["counting"]:
            circuit.apply_gate(h_gate(), [q], f"H[{q}]")

        # Apply modexp oracle
        build_modexp_oracle(
            circuit, a, N, layout["counting"],
            layout["x_reg"], layout["y_reg"], layout["carry"], layout["overflow"],
        )

        init = computational_basis_state(init_bits)
        tn = circuit.to_tensor_network(initial_state=init)
        result = opt_einsum.contract(*tn.as_interleaved())

        # x_reg should only be in states {1, 7, 4, 13} (the orbit of a=7 mod 15)
        vec = result.reshape(-1)
        n_qubits_total = layout["n_qubits"]
        x_reg = layout["x_reg"]
        n_x = n

        orbit = {1, 7, 4, 13}  # orbit of 7^j mod 15
        for idx in range(2 ** n_qubits_total):
            amp = vec[idx].item()
            if abs(amp) ** 2 > 1e-9:
                x_val = sum(((idx >> (n_qubits_total - 1 - x_reg[i])) & 1) << i
                            for i in range(n_x))
                assert x_val in orbit, \
                    f"x_reg={x_val} not in orbit {orbit} (amplitude {amp})"
