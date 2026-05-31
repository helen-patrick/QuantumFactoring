"""TensorNetwork dataclass for representing quantum circuits as tensor networks."""
from dataclasses import dataclass, field
import torch


@dataclass
class TensorNetwork:
    """A tensor network representation of a quantum circuit.

    Each tensor represents either an initial state or a gate. The indices
    list tracks which wire indices each tensor connects to, using the
    opt_einsum interleaved format (no 52-char limit).

    tensors[0] is always the initial state.
    Subsequent tensors are gates in circuit order.

    Wire index convention:
    - Qubits 0..n_qubits-1 are the initial wire indices.
    - Each gate on k qubits consumes k input indices and produces k new indices.
    - next_index starts at n_qubits and increments by k per gate.
    """
    tensors: list[torch.Tensor]
    indices: list[list[int]]
    output_indices: list[int]
    n_qubits: int
    metadata: dict = field(default_factory=dict)

    def as_interleaved(self) -> list:
        """Return opt_einsum interleaved format: [t0, [i0], t1, [i1], ..., out_idx].

        This format avoids the 52-character subscript limit of einsum string notation.
        Pass the result directly to opt_einsum.contract(*tn.as_interleaved()).
        """
        result = []
        for tensor, idx_list in zip(self.tensors, self.indices):
            result.append(tensor)
            result.append(idx_list)
        result.append(self.output_indices)
        return result

    def summary(self) -> str:
        """Return a human-readable summary of the tensor network."""
        lines = [
            f"TensorNetwork summary:",
            f"  n_qubits:     {self.n_qubits}",
            f"  n_tensors:    {len(self.tensors)}",
            f"  output_indices: {self.output_indices}",
        ]
        for k, v in self.metadata.items():
            lines.append(f"  {k}: {v}")
        lines.append(f"  Tensors:")
        for i, (t, idx) in enumerate(zip(self.tensors, self.indices)):
            name = self.metadata.get("gate_names", {}).get(i, f"tensor[{i}]")
            lines.append(f"    [{i:4d}] {name:20s}  shape={list(t.shape)}  idx={idx}")
        return "\n".join(lines)
