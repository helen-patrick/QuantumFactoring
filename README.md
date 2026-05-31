# QuantumFactoring

Shor's algorithm implemented as a PyTorch tensor network. Takes an integer N and base a, and produces a tensor network whose contraction (via `opt_einsum`) simulates the quantum circuit and yields measurement probabilities peaked at multiples of 2^(2n)/r — from which the period r of a^x mod N can be read off, giving factors of N.

## What's in the box

```
quantum_factoring/
├── __init__.py          # public API re-exports
├── utils.py             # math helpers: gcd, mod_inverse, int_to_bits, ...
├── tensor_network.py    # TensorNetwork dataclass + as_interleaved()
├── circuit.py           # QuantumCircuit: gate accumulator + wire-index tracker
├── gates.py             # gate tensors: H, X, CNOT, Toffoli, CSWAP, controlled()
├── qft.py               # QFT / IQFT circuit builders
├── modexp.py            # modular exponentiation oracle
└── shor.py              # shors_circuit(N, a) → TensorNetwork  [main entry point]
tests/                   # 57 unit tests (pytest)
requirements.txt
```

### Circuit structure

For N with n = ⌈log₂N⌉ and a counting register of 2n qubits (total 4n+2 qubits):

1. **H gates** on all 2n counting qubits.
2. **Modular exponentiation oracle**: controlled-U_{a^{2^j}} for j = 0..2n-1, mapping |x⟩ → |a^j · x mod N⟩.
3. **Inverse QFT** on the counting register.

The resulting tensor network can be contracted with `opt_einsum` to obtain the full output state amplitude tensor.

### Key design notes

- All gate tensors use `torch.complex128` and follow the convention: gate shape `(2,)*k + (2,)*k` where the first k axes are output legs and the last k axes are input legs.
- The tensor network uses the **opt_einsum interleaved format** (no 52-character subscript limit): `[tensor, [indices], tensor, [indices], ..., output_indices]`.
- The modular adder is implemented as a direct permutation unitary (no extra ancilla needed), with MAJ/UMA primitives also available for lower-level use.

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run tests:

```bash
pytest tests/
```

---

## Quickstart

### Use case 1: Generate a tensor network for a fixed-size number

If you want the raw tensor network:

```python
import opt_einsum
from quantum_factoring import shors_circuit, shor_register_layout

N = 15   # number to factor (must be odd, composite, >= 4)
a = 7    # base (must satisfy 1 < a < N and gcd(a, N) = 1)

# Build the tensor network
tn = shors_circuit(N, a)

print(tn.summary())
# TensorNetwork summary:
#   n_qubits:     18
#   n_tensors:    ...
#   output_indices: [...]
#   N: 15
#   a: 7
#   description: Shor's algorithm tensor network for N=15, a=7

# Inspect register layout (qubit index ranges)
layout = shor_register_layout(N)
print(layout)
# {'n': 4, 'n_count': 8, 'n_qubits': 18,
#  'counting': [0,1,...,7], 'x_reg': [8,...,11],
#  'y_reg': [12,...,15], 'carry': 16, 'overflow': 17}

# Get the opt_einsum interleaved format
interleaved = tn.as_interleaved()
# Pass to opt_einsum or cotengra:
result = opt_einsum.contract(*interleaved)
# result has shape (2,)*n_qubits — the full output state tensor

# Or pass to cotengra for optimised contraction:
# import cotengra as ctg
# tree = ctg.HyperOptimizer().search(interleaved)
# result = tree.contract(interleaved)
```

The `result` tensor has shape `(2,) * n_qubits` (one axis per qubit). Measurement probabilities for any subset of qubits can be extracted by summing `|result|²` over the remaining axes.

---

### Use case 2: Actually factor a number

The full factoring procedure: build the circuit, contract the tensor network, read the period from the counting register, then compute factors via `gcd`.

```python
import math
import opt_einsum
from quantum_factoring import shors_circuit, shor_register_layout

def factor(N: int, a: int) -> tuple[int, int] | None:
    """Attempt to factor N using Shor's algorithm with base a.

    Returns a non-trivial factor pair (p, q) with p*q == N, or None if
    the chosen a happened to give a bad period (try a different a).
    """
    tn = shors_circuit(N, a)
    layout = shor_register_layout(N)

    n_qubits = tn.n_qubits
    n_count  = layout["n_count"]
    counting = layout["counting"]

    # Contract the full tensor network
    result = opt_einsum.contract(*tn.as_interleaved())

    # Extract counting-register probability distribution
    # (marginalise over x_reg, y_reg, carry, overflow)
    vec = result.reshape(-1)
    count_probs: dict[int, float] = {}
    for flat_idx in range(2 ** n_qubits):
        p = abs(vec[flat_idx].item()) ** 2
        if p < 1e-9:
            continue
        # qubit i (axis i) value from C-order flat index:
        #   bit_i = (flat_idx >> (n_qubits - 1 - i)) & 1
        count_val = sum(
            ((flat_idx >> (n_qubits - 1 - counting[i])) & 1) << i
            for i in range(n_count)
        )
        count_probs[count_val] = count_probs.get(count_val, 0) + p

    # Find peaks (most probable counting values)
    peaks = sorted(count_probs, key=lambda k: -count_probs[k])

    # Each peak m estimates the period: r ≈ 2^n_count / m
    # Try the top few peaks and recover r via continued fractions
    from fractions import Fraction
    tried = set()
    for m in peaks[:8]:
        if m == 0:
            continue
        frac = Fraction(m, 2 ** n_count).limit_denominator(N)
        r = frac.denominator
        if r in tried or r == 0:
            continue
        tried.add(r)
        if r % 2 != 0:
            continue
        x = pow(a, r // 2, N)
        for candidate in [math.gcd(x - 1, N), math.gcd(x + 1, N)]:
            if 1 < candidate < N:
                return candidate, N // candidate

    return None  # period not found; try a different a


# Example: factor 15
result = factor(15, 7)
print(result)   # (3, 5) or (5, 3)

# Example: factor 21
result = factor(21, 2)
print(result)   # (3, 7) or (7, 3)

# If factor() returns None, try a different base a
import math
N = 35
for a in range(2, N):
    if math.gcd(a, N) != 1:
        continue
    r = factor(N, a)
    if r:
        print(f"N={N} = {r[0]} × {r[1]}  (using a={a})")
        break
```


## API reference

| Symbol | Description |
|--------|-------------|
| `shors_circuit(N, a)` | Build and return the `TensorNetwork` for Shor's algorithm on N with base a. |
| `shor_register_layout(N)` | Return a dict of qubit index ranges: `counting`, `x_reg`, `y_reg`, `carry`, `overflow`. |
| `TensorNetwork` | Dataclass: `tensors`, `indices`, `output_indices`, `n_qubits`, `metadata`. |
| `tn.as_interleaved()` | Return `[t0,[i0], t1,[i1], ..., out_idx]` for `opt_einsum.contract(*...)`. |
| `tn.summary()` | Human-readable string showing all tensors and their wire indices. |
| `QuantumCircuit(n)` | Gate accumulator. Use `apply_gate(gate, qubits)` then `to_tensor_network()`. |
| `h_gate()`, `x_gate()`, `cnot_gate()`, `toffoli_gate()`, ... | Primitive gate tensors (complex128). |
| `controlled(U, n_ctrl)` | Build a controlled version of any gate tensor U. |
| `build_qft(circuit, qubits)` | Append QFT gates to a circuit. |
| `build_iqft(circuit, qubits)` | Append inverse QFT gates. |
