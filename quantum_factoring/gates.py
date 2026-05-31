"""Primitive quantum gate tensors (complex128 PyTorch tensors).

Gate tensor axis convention:
- A single-qubit gate has shape (2, 2): axis 0 = output, axis 1 = input.
- A 2-qubit gate has shape (2, 2, 2, 2): axes 0,1 = outputs; axes 2,3 = inputs.
- In general, a k-qubit gate has shape (2,)*k + (2,)*k: first k axes = outputs,
  last k axes = inputs. This matches standard tensor-network convention.

For controlled gates, control qubits come first, then target qubits.
"""
import math
import torch


def _c128(*args) -> torch.Tensor:
    """Create a complex128 tensor from nested lists."""
    return torch.tensor(args, dtype=torch.complex128)


# ---------------------------------------------------------------------------
# Single-qubit gates  (shape: 2, 2)
# ---------------------------------------------------------------------------

def identity_gate() -> torch.Tensor:
    """Identity gate I."""
    return _c128([1, 0], [0, 1])


def x_gate() -> torch.Tensor:
    """Pauli-X (NOT) gate."""
    return _c128([0, 1], [1, 0])


def h_gate() -> torch.Tensor:
    """Hadamard gate."""
    s = 1.0 / math.sqrt(2)
    return torch.tensor([[s, s], [s, -s]], dtype=torch.complex128)


def phase_gate(phi: float) -> torch.Tensor:
    """Phase gate P(phi) = diag(1, e^{i*phi})."""
    return torch.tensor([[1, 0], [0, complex(math.cos(phi), math.sin(phi))]], dtype=torch.complex128)


def rk_gate(k: int, inverse: bool = False) -> torch.Tensor:
    """QFT rotation gate R_k = P(2*pi/2^k).

    Used in QFT: applies phase 2*pi/2^k to |1> state.
    When inverse=True, applies -2*pi/2^k.
    """
    phi = 2 * math.pi / (2 ** k)
    if inverse:
        phi = -phi
    return phase_gate(phi)


# ---------------------------------------------------------------------------
# Two-qubit gates  (shape: 2, 2, 2, 2)
# ---------------------------------------------------------------------------

def _gate_from_matrix_2q(mat: torch.Tensor) -> torch.Tensor:
    """Reshape a 4x4 matrix into a (2,2,2,2) gate tensor.

    Matrix convention: rows = output basis, cols = input basis,
    in lexicographic order |00>,|01>,|10>,|11> (qubit 0 = MSB in this ordering).
    Reshapes to (out0, out1, in0, in1).
    """
    return mat.reshape(2, 2, 2, 2)


def cnot_gate() -> torch.Tensor:
    """CNOT gate. Qubit 0 = control, Qubit 1 = target.

    Shape (2,2,2,2): (out_ctrl, out_tgt, in_ctrl, in_tgt).
    """
    mat = torch.zeros(4, 4, dtype=torch.complex128)
    # |00> -> |00>, |01> -> |01>, |10> -> |11>, |11> -> |10>
    mat[0, 0] = 1  # |00> -> |00>
    mat[1, 1] = 1  # |01> -> |01>
    mat[3, 2] = 1  # |10> -> |11>
    mat[2, 3] = 1  # |11> -> |10>
    return _gate_from_matrix_2q(mat)


def swap_gate() -> torch.Tensor:
    """SWAP gate.

    Shape (2,2,2,2): (out0, out1, in0, in1).
    """
    mat = torch.zeros(4, 4, dtype=torch.complex128)
    # |00>->|00>, |01>->|10>, |10>->|01>, |11>->|11>
    mat[0, 0] = 1
    mat[2, 1] = 1
    mat[1, 2] = 1
    mat[3, 3] = 1
    return _gate_from_matrix_2q(mat)


# ---------------------------------------------------------------------------
# Three-qubit gates  (shape: 2, 2, 2, 2, 2, 2)
# ---------------------------------------------------------------------------

def toffoli_gate() -> torch.Tensor:
    """Toffoli (CCX) gate. Qubits 0,1 = controls; Qubit 2 = target.

    Shape (2,2,2,2,2,2): (out0, out1, out2, in0, in1, in2).
    """
    mat = torch.eye(8, dtype=torch.complex128)
    # Swap rows/cols 6 and 7 (|110> <-> |111>)
    mat[[6, 7], :] = mat[[7, 6], :]
    return mat.reshape(2, 2, 2, 2, 2, 2)


def cswap_gate() -> torch.Tensor:
    """Fredkin (CSWAP) gate. Qubit 0 = control; Qubits 1,2 = targets.

    Shape (2,2,2,2,2,2): (out0, out1, out2, in0, in1, in2).
    """
    mat = torch.eye(8, dtype=torch.complex128)
    # Swap rows/cols 5 and 6 (|101> <-> |110>)
    mat[[5, 6], :] = mat[[6, 5], :]
    return mat.reshape(2, 2, 2, 2, 2, 2)


# ---------------------------------------------------------------------------
# Controlled gate builder
# ---------------------------------------------------------------------------

def controlled(U: torch.Tensor, n_ctrl: int = 1) -> torch.Tensor:
    """Build a controlled version of gate U with n_ctrl control qubits.

    Qubit ordering: control qubits first, then target qubits.

    Args:
        U: Gate tensor of shape (2,)*k + (2,)*k for k target qubits.
           (output axes first, then input axes)
        n_ctrl: Number of control qubits (default 1).

    Returns:
        Controlled gate tensor of shape (2,)*(n_ctrl+k) + (2,)*(n_ctrl+k).
    """
    # Infer number of target qubits from U's shape
    n_tgt = len(U.shape) // 2
    n_total = n_ctrl + n_tgt
    dim = 2 ** n_total
    dim_ctrl = 2 ** n_ctrl
    dim_tgt = 2 ** n_tgt

    # Build the full unitary as a matrix
    # Identity everywhere, then replace all-controls-1 block with U_mat
    full_mat = torch.eye(dim, dtype=torch.complex128)

    # U as a dim_tgt x dim_tgt matrix
    U_mat = U.reshape(dim_tgt, dim_tgt)

    # The all-controls-1 subspace: control state = dim_ctrl - 1 (all |1>s)
    # Combined index: ctrl_idx * dim_tgt + tgt_idx
    ctrl_all_ones = dim_ctrl - 1
    start = ctrl_all_ones * dim_tgt
    end = start + dim_tgt
    full_mat[start:end, start:end] = U_mat

    # Reshape to gate tensor: (2,)*(n_total) output + (2,)*(n_total) input
    return full_mat.reshape((2,) * n_total + (2,) * n_total)
