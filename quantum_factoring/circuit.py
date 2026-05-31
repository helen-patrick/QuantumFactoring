"""QuantumCircuit: gate accumulator and wire-index tracker."""
import torch
from .tensor_network import TensorNetwork
from .utils import computational_basis_state


class QuantumCircuit:
    """Accumulates gates and tracks wire indices for tensor network construction.

    Wire index labeling (interleaved opt_einsum format):
    - Qubit q starts with wire index q (initial indices = [0, 1, ..., n_qubits-1]).
    - Each gate on k qubits consumes k current wire indices (input legs)
      and allocates k new ones (output legs).
    - next_index starts at n_qubits and increments by k per gate.
    """

    def __init__(self, n_qubits: int):
        self.n_qubits = n_qubits
        # Current wire index for each qubit
        self._wire: list[int] = list(range(n_qubits))
        self._next_index: int = n_qubits
        # Accumulated gates: list of (tensor, index_list, name)
        self._gates: list[tuple[torch.Tensor, list[int], str]] = []

    def apply_gate(self, gate: torch.Tensor, qubits: list[int], gate_name: str = "gate") -> None:
        """Apply a gate to the specified qubits.

        Args:
            gate: Gate tensor of shape (2,)*k + (2,)*k for k = len(qubits).
                  First k axes = output legs, last k axes = input legs.
            qubits: List of qubit indices the gate acts on.
            gate_name: Human-readable name for debugging/summary.
        """
        k = len(qubits)
        expected_shape = (2,) * (2 * k)
        if gate.shape != expected_shape:
            raise ValueError(
                f"Gate {gate_name!r} on {k} qubits must have shape {expected_shape}, "
                f"got {tuple(gate.shape)}"
            )

        # Input legs: current wire indices for each qubit
        input_legs = [self._wire[q] for q in qubits]

        # Output legs: allocate new wire indices
        output_legs = list(range(self._next_index, self._next_index + k))
        self._next_index += k

        # Gate index list: output legs first, then input legs
        # (matches gate tensor shape: first k axes = output, last k = input)
        gate_indices = output_legs + input_legs

        self._gates.append((gate, gate_indices, gate_name))

        # Update wire state: each qubit's wire now points to its new output
        for i, q in enumerate(qubits):
            self._wire[q] = output_legs[i]

    def to_tensor_network(
        self,
        initial_state: torch.Tensor | None = None,
        metadata: dict | None = None,
    ) -> TensorNetwork:
        """Build a TensorNetwork from the accumulated gates.

        Args:
            initial_state: State tensor of shape (2,)*n_qubits.
                           Defaults to |00...0> if None.
            metadata: Extra metadata to attach to the TensorNetwork.

        Returns:
            TensorNetwork with tensors[0] = initial_state, followed by gates.
        """
        if initial_state is None:
            initial_state = torch.zeros([2] * self.n_qubits, dtype=torch.complex128)
            initial_state.reshape(-1)[0] = 1.0 + 0j

        # Initial state tensor gets indices [0, 1, ..., n_qubits-1]
        state_indices = list(range(self.n_qubits))

        tensors = [initial_state]
        indices = [state_indices]
        gate_names = {0: "initial_state"}

        for i, (gate, gate_idx, name) in enumerate(self._gates):
            tensors.append(gate)
            indices.append(gate_idx)
            gate_names[i + 1] = name

        # Output indices are the final wire states
        output_indices = list(self._wire)

        meta = {"gate_names": gate_names}
        if metadata:
            meta.update(metadata)

        return TensorNetwork(
            tensors=tensors,
            indices=indices,
            output_indices=output_indices,
            n_qubits=self.n_qubits,
            metadata=meta,
        )
