"""Tests for quantum gate tensors in gates.py."""
import math
import pytest
import torch
from quantum_factoring.gates import (
    h_gate, x_gate, identity_gate, phase_gate, rk_gate,
    swap_gate, cnot_gate, toffoli_gate, cswap_gate, controlled,
)


def matrix_of(gate: torch.Tensor) -> torch.Tensor:
    """Reshape a k-qubit gate tensor to a 2^k × 2^k matrix.

    Shape convention: first half of axes = output, second half = input.
    """
    ndim = len(gate.shape)
    k = ndim // 2
    dim = 2 ** k
    return gate.reshape(dim, dim)


def is_unitary(gate: torch.Tensor, atol: float = 1e-10) -> bool:
    """Check U @ U† = I."""
    mat = matrix_of(gate)
    prod = mat @ mat.conj().T
    iden = torch.eye(mat.shape[0], dtype=torch.complex128)
    return torch.allclose(prod, iden, atol=atol)


class TestSingleQubitGates:
    def test_identity_unitary(self):
        assert is_unitary(identity_gate())

    def test_identity_values(self):
        I = matrix_of(identity_gate())
        assert torch.allclose(I, torch.eye(2, dtype=torch.complex128))

    def test_x_unitary(self):
        assert is_unitary(x_gate())

    def test_x_values(self):
        X = matrix_of(x_gate())
        expected = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
        assert torch.allclose(X, expected)

    def test_x_self_inverse(self):
        X = matrix_of(x_gate())
        assert torch.allclose(X @ X, torch.eye(2, dtype=torch.complex128))

    def test_h_unitary(self):
        assert is_unitary(h_gate())

    def test_h_self_inverse(self):
        H = matrix_of(h_gate())
        assert torch.allclose(H @ H, torch.eye(2, dtype=torch.complex128), atol=1e-10)

    def test_h_values(self):
        H = matrix_of(h_gate())
        s = 1.0 / math.sqrt(2)
        expected = torch.tensor([[s, s], [s, -s]], dtype=torch.complex128)
        assert torch.allclose(H, expected, atol=1e-10)

    def test_phase_gate_unitary(self):
        for phi in [0.0, math.pi / 4, math.pi / 2, math.pi]:
            assert is_unitary(phase_gate(phi))

    def test_phase_gate_diagonal(self):
        phi = math.pi / 3
        P = matrix_of(phase_gate(phi))
        assert torch.allclose(P[0, 0], torch.tensor(1.0 + 0j, dtype=torch.complex128))
        expected_11 = torch.tensor(complex(math.cos(phi), math.sin(phi)), dtype=torch.complex128)
        assert torch.allclose(P[1, 1], expected_11)
        assert torch.allclose(P[0, 1], torch.tensor(0.0 + 0j, dtype=torch.complex128))
        assert torch.allclose(P[1, 0], torch.tensor(0.0 + 0j, dtype=torch.complex128))

    def test_rk_gate_unitary(self):
        for k in [1, 2, 3, 4]:
            assert is_unitary(rk_gate(k))
            assert is_unitary(rk_gate(k, inverse=True))

    def test_rk_inverse(self):
        for k in [2, 3, 4, 5]:
            Rk = matrix_of(rk_gate(k))
            Rk_inv = matrix_of(rk_gate(k, inverse=True))
            assert torch.allclose(Rk @ Rk_inv, torch.eye(2, dtype=torch.complex128), atol=1e-10)


class TestTwoQubitGates:
    def test_cnot_unitary(self):
        assert is_unitary(cnot_gate())

    def test_cnot_self_inverse(self):
        CX = matrix_of(cnot_gate())
        assert torch.allclose(CX @ CX, torch.eye(4, dtype=torch.complex128), atol=1e-10)

    def test_cnot_action(self):
        """CNOT flips target when control is |1>."""
        CX = matrix_of(cnot_gate())
        # Basis order: |00>=0, |01>=1, |10>=2, |11>=3 (ctrl=MSB, tgt=LSB)
        # |10> -> |11>
        state = torch.zeros(4, dtype=torch.complex128)
        state[2] = 1.0  # |10>
        result = CX @ state
        expected = torch.zeros(4, dtype=torch.complex128)
        expected[3] = 1.0  # |11>
        assert torch.allclose(result, expected)

    def test_cnot_no_flip_control_0(self):
        """CNOT does not flip target when control is |0>."""
        CX = matrix_of(cnot_gate())
        state = torch.zeros(4, dtype=torch.complex128)
        state[1] = 1.0  # |01>
        result = CX @ state
        assert torch.allclose(result, state)

    def test_swap_unitary(self):
        assert is_unitary(swap_gate())

    def test_swap_self_inverse(self):
        SW = matrix_of(swap_gate())
        assert torch.allclose(SW @ SW, torch.eye(4, dtype=torch.complex128), atol=1e-10)

    def test_swap_action(self):
        """SWAP exchanges the two qubits."""
        SW = matrix_of(swap_gate())
        # |01> -> |10>
        state = torch.zeros(4, dtype=torch.complex128)
        state[1] = 1.0  # |01>
        result = SW @ state
        expected = torch.zeros(4, dtype=torch.complex128)
        expected[2] = 1.0  # |10>
        assert torch.allclose(result, expected)


class TestThreeQubitGates:
    def test_toffoli_unitary(self):
        assert is_unitary(toffoli_gate())

    def test_toffoli_self_inverse(self):
        TOF = matrix_of(toffoli_gate())
        assert torch.allclose(TOF @ TOF, torch.eye(8, dtype=torch.complex128), atol=1e-10)

    def test_toffoli_action(self):
        """Toffoli flips target when both controls are |1>."""
        TOF = matrix_of(toffoli_gate())
        # |110> -> |111>  (ctrl0=1, ctrl1=1, tgt=0 -> tgt=1)
        state = torch.zeros(8, dtype=torch.complex128)
        state[6] = 1.0  # |110>
        result = TOF @ state
        expected = torch.zeros(8, dtype=torch.complex128)
        expected[7] = 1.0  # |111>
        assert torch.allclose(result, expected)

    def test_cswap_unitary(self):
        assert is_unitary(cswap_gate())

    def test_cswap_self_inverse(self):
        CSWAP = matrix_of(cswap_gate())
        assert torch.allclose(CSWAP @ CSWAP, torch.eye(8, dtype=torch.complex128), atol=1e-10)

    def test_cswap_action(self):
        """CSWAP swaps targets when control is |1>."""
        CSWAP = matrix_of(cswap_gate())
        # |101> -> |110>  (ctrl=1, tgt0=0, tgt1=1 -> tgt0=1, tgt1=0)
        state = torch.zeros(8, dtype=torch.complex128)
        state[5] = 1.0  # |101> = 5
        result = CSWAP @ state
        expected = torch.zeros(8, dtype=torch.complex128)
        expected[6] = 1.0  # |110> = 6
        assert torch.allclose(result, expected)


class TestControlled:
    def test_ch_unitary(self):
        """Controlled-H should be unitary."""
        CH = controlled(h_gate(), n_ctrl=1)
        assert is_unitary(CH)

    def test_ch_acts_on_target_when_ctrl_1(self):
        """Controlled-H applies H to target when ctrl=1."""
        CH = matrix_of(controlled(h_gate(), n_ctrl=1))
        s = 1.0 / math.sqrt(2)
        # |10> -> superposition
        state = torch.zeros(4, dtype=torch.complex128)
        state[2] = 1.0  # |10>
        result = CH @ state
        # H|0> = s(|0>+|1>), so ctrl=1,tgt=0 -> s(|10>+|11>)
        expected = torch.zeros(4, dtype=torch.complex128)
        expected[2] = s  # |10>
        expected[3] = s  # |11>
        assert torch.allclose(result, expected, atol=1e-10)

    def test_ch_identity_when_ctrl_0(self):
        """Controlled-H does nothing when ctrl=0."""
        CH = matrix_of(controlled(h_gate(), n_ctrl=1))
        state = torch.zeros(4, dtype=torch.complex128)
        state[1] = 1.0  # |01>
        result = CH @ state
        assert torch.allclose(result, state, atol=1e-10)

    def test_controlled_cnot_is_toffoli(self):
        """controlled(CNOT) should equal the Toffoli gate."""
        CC_X = controlled(cnot_gate(), n_ctrl=1)
        TOF = toffoli_gate()
        assert torch.allclose(matrix_of(CC_X), matrix_of(TOF), atol=1e-10)

    def test_two_ctrl_x_is_toffoli(self):
        """controlled(X, 2) should equal the Toffoli gate."""
        CC_X = controlled(x_gate(), n_ctrl=2)
        TOF = toffoli_gate()
        assert torch.allclose(matrix_of(CC_X), matrix_of(TOF), atol=1e-10)

    def test_controlled_swap_is_cswap(self):
        """controlled(SWAP) should equal the CSWAP gate."""
        C_SW = controlled(swap_gate(), n_ctrl=1)
        CSWAP = cswap_gate()
        assert torch.allclose(matrix_of(C_SW), matrix_of(CSWAP), atol=1e-10)
