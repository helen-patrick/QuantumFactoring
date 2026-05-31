"""Tests for the full Shor's algorithm tensor network."""
import math
import pytest
import torch
import opt_einsum
from quantum_factoring import shors_circuit, shor_register_layout


class TestShorRegisterLayout:
    def test_n15_layout(self):
        """Verify register layout for N=15 (n=4)."""
        layout = shor_register_layout(15)
        assert layout["n"] == 4
        assert layout["n_count"] == 8
        assert layout["n_qubits"] == 18
        assert layout["counting"] == list(range(8))
        assert layout["x_reg"] == list(range(8, 12))
        assert layout["y_reg"] == list(range(12, 16))
        assert layout["carry"] == 16
        assert layout["overflow"] == 17

    def test_n21_layout(self):
        """Verify register layout for N=21 (n=5)."""
        layout = shor_register_layout(21)
        assert layout["n"] == 5
        assert layout["n_count"] == 10
        assert layout["n_qubits"] == 22


class TestShorCircuit:
    def test_shors_circuit_runs_n15_a7(self):
        """shors_circuit(15, 7) should run without errors."""
        tn = shors_circuit(15, 7)
        assert len(tn.tensors) > 0
        assert len(tn.output_indices) == tn.n_qubits

    def test_as_interleaved_format(self):
        """as_interleaved() should produce a valid opt_einsum input."""
        tn = shors_circuit(15, 7)
        interleaved = tn.as_interleaved()
        # Should alternate tensor, index_list, ..., output_indices
        assert len(interleaved) == 2 * len(tn.tensors) + 1
        # Last element is output_indices
        assert isinstance(interleaved[-1], list)
        # Each pair: tensor then list of ints
        for i in range(len(tn.tensors)):
            assert isinstance(interleaved[2 * i], torch.Tensor)
            assert isinstance(interleaved[2 * i + 1], list)

    def test_tensor_network_contracts(self):
        """The full tensor network should contract without errors."""
        tn = shors_circuit(15, 7)
        result = opt_einsum.contract(*tn.as_interleaved())
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.complex128

    def test_state_normalization(self):
        """The contracted state should be normalized."""
        tn = shors_circuit(15, 7)
        result = opt_einsum.contract(*tn.as_interleaved())
        prob_total = result.abs().pow(2).sum()
        assert torch.allclose(prob_total.real,
                              torch.tensor(1.0, dtype=torch.float64),
                              atol=1e-6), \
            f"State not normalized: total probability = {prob_total.real.item()}"

    def test_period_peaks_n15_a7(self):
        """For N=15, a=7, peaks should appear at multiples of 2^(2n)/r = 64.

        The period r=4 for 7 mod 15.
        Expected measurement peaks in counting register at 0, 64, 128, 192.
        """
        tn = shors_circuit(15, 7)
        result = opt_einsum.contract(*tn.as_interleaved())

        layout = shor_register_layout(15)
        n = layout["n"]           # 4
        n_count = layout["n_count"]  # 8
        n_qubits = tn.n_qubits    # 18

        # Get counting register probabilities by marginalizing
        vec = result.reshape(-1)
        counting_reg = layout["counting"]
        count_probs = {}
        for idx in range(2 ** n_qubits):
            amp = vec[idx].item()
            p = abs(amp) ** 2
            if p > 1e-9:
                # Extract counting register value
                # qubit q (axis q) value = (idx >> (n_qubits-1-q)) & 1 in C-order flat index
                count_val = sum(((idx >> (n_qubits - 1 - counting_reg[i])) & 1) << i
                                for i in range(n_count))
                count_probs[count_val] = count_probs.get(count_val, 0) + p

        # Expected peaks: multiples of 2^n_count / r = 256/4 = 64
        r = 4
        period_step = (2 ** n_count) // r  # = 64
        expected_peaks = {k * period_step for k in range(r)}  # {0, 64, 128, 192}

        # Collect peaks (values with probability > threshold)
        threshold = 0.05  # each peak should have ~25% probability
        actual_peaks = {k for k, p in count_probs.items() if p > threshold}

        assert actual_peaks == expected_peaks, \
            f"Peaks {actual_peaks} != expected {expected_peaks}\n" \
            f"count_probs={dict(sorted(count_probs.items(), key=lambda x: -x[1])[:10])}"

    def test_invalid_inputs_raise(self):
        """shors_circuit should raise ValueError for invalid inputs."""
        with pytest.raises(ValueError):
            shors_circuit(15, 15)  # a must be < N
        with pytest.raises(ValueError):
            shors_circuit(15, 1)   # a must be > 1
        with pytest.raises(ValueError):
            shors_circuit(15, 3)   # gcd(3, 15) = 3 != 1
        with pytest.raises(ValueError):
            shors_circuit(2, 1)    # N too small

    def test_summary_method(self):
        """TensorNetwork.summary() should produce a non-empty string."""
        tn = shors_circuit(15, 7)
        s = tn.summary()
        assert isinstance(s, str)
        assert "TensorNetwork" in s
        assert "n_qubits" in s
