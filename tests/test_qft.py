"""Tests for QFT and IQFT circuit builders."""
import math
import pytest
import torch
import opt_einsum
from quantum_factoring.circuit import QuantumCircuit
from quantum_factoring.qft import build_qft, build_iqft
from quantum_factoring.utils import computational_basis_state


def contract_circuit(circuit: QuantumCircuit, initial_state: torch.Tensor) -> torch.Tensor:
    """Contract a circuit's tensor network with the given initial state."""
    tn = circuit.to_tensor_network(initial_state=initial_state)
    interleaved = tn.as_interleaved()
    return opt_einsum.contract(*interleaved)


def state_to_vector(state: torch.Tensor) -> torch.Tensor:
    """Flatten a multi-qubit state tensor to a vector."""
    return state.reshape(-1)


class TestQFT:
    def test_qft_on_zero_state_3qubits(self):
        """QFT|000> should be (1/sqrt(8)) * [1,1,1,1,1,1,1,1]."""
        n = 3
        qubits = list(range(n))
        circuit = QuantumCircuit(n)
        build_qft(circuit, qubits)

        init = computational_basis_state([0] * n)
        result = contract_circuit(circuit, init)
        vec = state_to_vector(result)

        expected_val = 1.0 / math.sqrt(8)
        expected = torch.full((8,), expected_val, dtype=torch.complex128)
        assert torch.allclose(vec, expected, atol=1e-10), \
            f"QFT|000> mismatch: got {vec}, expected {expected}"

    def test_qft_normalization(self):
        """QFT output should be normalized."""
        n = 3
        qubits = list(range(n))
        circuit = QuantumCircuit(n)
        build_qft(circuit, qubits)

        init = computational_basis_state([1, 0, 1])
        result = contract_circuit(circuit, init)
        norm = result.abs().pow(2).sum()
        assert torch.allclose(norm, torch.tensor(1.0, dtype=torch.float64), atol=1e-10)

    def test_iqft_inverts_qft(self):
        """QFT ∘ IQFT = identity on all 8 basis states."""
        n = 3
        for bits in range(8):
            bit_string = [(bits >> i) & 1 for i in range(n)]
            init = computational_basis_state(bit_string)

            # Build QFT then IQFT
            circuit = QuantumCircuit(n)
            build_qft(circuit, list(range(n)))
            build_iqft(circuit, list(range(n)))

            result = contract_circuit(circuit, init)
            assert torch.allclose(result, init, atol=1e-9), \
                f"QFT∘IQFT != I for bits={bit_string}"

    def test_iqft_inverts_qft_2qubits(self):
        """QFT ∘ IQFT = identity for 2 qubits."""
        n = 2
        for bits in range(4):
            bit_string = [(bits >> i) & 1 for i in range(n)]
            init = computational_basis_state(bit_string)

            circuit = QuantumCircuit(n)
            build_qft(circuit, list(range(n)))
            build_iqft(circuit, list(range(n)))

            result = contract_circuit(circuit, init)
            assert torch.allclose(result, init, atol=1e-9)

    def test_qft_1qubit_is_hadamard(self):
        """QFT on 1 qubit is just Hadamard."""
        circuit = QuantumCircuit(1)
        build_qft(circuit, [0])

        init = computational_basis_state([0])
        result = contract_circuit(circuit, init)

        s = 1.0 / math.sqrt(2)
        expected = torch.tensor([s, s], dtype=torch.complex128)
        assert torch.allclose(state_to_vector(result), expected, atol=1e-10)

        init1 = computational_basis_state([1])
        result1 = contract_circuit(
            QuantumCircuit(1).__class__(1), init1
        )
        # Fresh circuit
        c2 = QuantumCircuit(1)
        build_qft(c2, [0])
        result1 = contract_circuit(c2, init1)
        expected1 = torch.tensor([s, -s], dtype=torch.complex128)
        assert torch.allclose(state_to_vector(result1), expected1, atol=1e-10)

    def test_qft_4qubit_on_zero(self):
        """QFT|0000> should give uniform superposition 1/4 * [1,...,1]."""
        n = 4
        circuit = QuantumCircuit(n)
        build_qft(circuit, list(range(n)))

        init = computational_basis_state([0] * n)
        result = contract_circuit(circuit, init)
        vec = state_to_vector(result)

        expected_val = 1.0 / math.sqrt(16)
        for amp in vec:
            assert abs(amp.item() - expected_val) < 1e-10, \
                f"Amplitude {amp} != {expected_val}"

    def test_qft_unitarity(self):
        """QFT should be unitary: contracting with all basis inputs and
        checking orthonormality of outputs."""
        n = 2
        states = []
        for bits in range(4):
            bit_string = [(bits >> i) & 1 for i in range(n)]
            init = computational_basis_state(bit_string)
            circuit = QuantumCircuit(n)
            build_qft(circuit, list(range(n)))
            result = contract_circuit(circuit, init)
            states.append(state_to_vector(result))

        # Check orthonormality
        for i in range(4):
            for j in range(4):
                inner = torch.dot(states[i].conj(), states[j])
                if i == j:
                    assert abs(inner.item() - 1.0) < 1e-9
                else:
                    assert abs(inner.item()) < 1e-9
