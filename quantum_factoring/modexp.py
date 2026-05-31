"""Modular exponentiation oracle for Shor's algorithm.

Hierarchy:
  build_modexp_oracle(circuit, a, N, counting_reg, x_reg, y_reg, carry, overflow)
    └─ apply_controlled_ua(ctrl, a_pow, a_pow_inv, N, x_reg, y_reg, carry, overflow)
         ├─ apply_controlled_cmult(ctrl, a, N, x_reg, y_reg, carry, overflow)
         │    └─ apply_dcmadd(ctrl1, b_classical, N, x_reg, y_reg, carry, overflow)
         │         └─ apply_controlled_adder(controls, b, N, y_reg, carry, overflow)
         ├─ apply_cswap_register(ctrl, x_reg, y_reg)
         └─ apply_controlled_cmult(ctrl, a_inv, N, x_reg, y_reg, carry, overflow, subtract=True)

The adder is implemented as a direct permutation unitary for correctness and simplicity.
The carry and overflow qubits are present in the register layout but are untouched by the
adder (they remain in |0>); they are included for structural completeness and future gate-
level decomposition.

MAJ / UMA helpers are provided separately for low-level tests.
"""
import torch
from .circuit import QuantumCircuit
from .gates import cswap_gate, cnot_gate, toffoli_gate, x_gate, controlled
from .utils import int_to_bits, mod_inverse


# ---------------------------------------------------------------------------
# MAJ / UMA primitives (Cuccaro et al. 2004) — used in test_adder.py
# ---------------------------------------------------------------------------

def apply_maj(circuit: QuantumCircuit, a: int, b: int, c: int,
              extra_controls: list[int] | None = None) -> None:
    """MAJ(a, b, c) = CNOT(c,b), CNOT(c,a), Toffoli(a,b,c).

    Transforms (a, b, c) -> (a XOR c, b XOR c, MAJ(a,b,c)).
    Qubit c ends up holding the carry-out = majority(a,b,c).

    Args:
        a, b, c: Qubit indices (all three are quantum).
        extra_controls: Additional control qubits for all gates.
    """
    ctrl = extra_controls or []
    if ctrl:
        circuit.apply_gate(controlled(cnot_gate(), len(ctrl)), ctrl + [c, b],
                           f"MAJ-CNOT({c},{b})|ctrl")
        circuit.apply_gate(controlled(cnot_gate(), len(ctrl)), ctrl + [c, a],
                           f"MAJ-CNOT({c},{a})|ctrl")
        circuit.apply_gate(controlled(toffoli_gate(), len(ctrl)), ctrl + [a, b, c],
                           f"MAJ-Tof({a},{b},{c})|ctrl")
    else:
        circuit.apply_gate(cnot_gate(), [c, b], f"MAJ-CNOT({c},{b})")
        circuit.apply_gate(cnot_gate(), [c, a], f"MAJ-CNOT({c},{a})")
        circuit.apply_gate(toffoli_gate(), [a, b, c], f"MAJ-Tof({a},{b},{c})")


def apply_uma(circuit: QuantumCircuit, a: int, b: int, c: int,
              extra_controls: list[int] | None = None) -> None:
    """UMA(a, b, c) = Toffoli(a,b,c), CNOT(c,a), CNOT(a,b).

    Inverse of MAJ: restores a and c, computes sum in b.

    Args:
        a, b, c: Qubit indices.
        extra_controls: Additional control qubits.
    """
    ctrl = extra_controls or []
    if ctrl:
        circuit.apply_gate(controlled(toffoli_gate(), len(ctrl)), ctrl + [a, b, c],
                           f"UMA-Tof({a},{b},{c})|ctrl")
        circuit.apply_gate(controlled(cnot_gate(), len(ctrl)), ctrl + [c, a],
                           f"UMA-CNOT({c},{a})|ctrl")
        circuit.apply_gate(controlled(cnot_gate(), len(ctrl)), ctrl + [a, b],
                           f"UMA-CNOT({a},{b})|ctrl")
    else:
        circuit.apply_gate(toffoli_gate(), [a, b, c], f"UMA-Tof({a},{b},{c})")
        circuit.apply_gate(cnot_gate(), [c, a], f"UMA-CNOT({c},{a})")
        circuit.apply_gate(cnot_gate(), [a, b], f"UMA-CNOT({a},{b})")


# ---------------------------------------------------------------------------
# Cuccaro ripple-carry adder (quantum A + quantum B, 1 carry ancilla)
# Used directly in test_adder.py for verification.
# ---------------------------------------------------------------------------

def build_cuccaro_adder(
    circuit: QuantumCircuit,
    a_reg: list[int],
    b_reg: list[int],
    carry: int,
    subtract: bool = False,
) -> None:
    """Cuccaro ripple-carry adder: b_reg += a_reg (in-place, a_reg restored).

    Uses the MAJ/UMA chain from Cuccaro et al. 2004.
    After completion:
      - b_reg holds a_reg + b_reg (mod 2^n)
      - a_reg is restored to its original value
      - carry holds the carry-out (overflow bit)

    For subtraction (subtract=True): b_reg -= a_reg.

    Args:
        a_reg: n-qubit addend register (quantum, restored at end).
        b_reg: n-qubit augend/sum register (quantum).
        carry: 1-qubit carry ancilla (starts and ends at |0>).
        subtract: If True, compute b_reg -= a_reg.
    """
    n = len(a_reg)
    assert len(b_reg) == n, "a_reg and b_reg must have the same length"

    def _inv_uma(a, b, c):
        """Inverse of UMA(a,b,c): CNOT(a,b), CNOT(c,a), Toffoli(a,b,c)."""
        circuit.apply_gate(cnot_gate(), [a, b], "iUMA-CNOT(a,b)")
        circuit.apply_gate(cnot_gate(), [c, a], "iUMA-CNOT(c,a)")
        circuit.apply_gate(toffoli_gate(), [a, b, c], "iUMA-Tof(a,b,c)")

    def _inv_maj(a, b, c):
        """Inverse of MAJ(a,b,c): Toffoli(a,b,c), CNOT(c,a), CNOT(c,b)."""
        circuit.apply_gate(toffoli_gate(), [a, b, c], "iMAJ-Tof(a,b,c)")
        circuit.apply_gate(cnot_gate(), [c, a], "iMAJ-CNOT(c,a)")
        circuit.apply_gate(cnot_gate(), [c, b], "iMAJ-CNOT(c,b)")

    if not subtract:
        # Forward adder: MAJ chain → CNOT → UMA chain
        apply_maj(circuit, carry, b_reg[0], a_reg[0])
        for i in range(1, n):
            apply_maj(circuit, a_reg[i - 1], b_reg[i], a_reg[i])
        circuit.apply_gate(cnot_gate(), [a_reg[n - 1], carry], "carry-out")
        for i in range(n - 1, 0, -1):
            apply_uma(circuit, a_reg[i - 1], b_reg[i], a_reg[i])
        apply_uma(circuit, carry, b_reg[0], a_reg[0])
    else:
        # Inverse adder (subtraction): run forward adder gates in reverse order,
        # each gate replaced by its inverse.
        # Forward order was:
        #   MAJ_0, MAJ_1..MAJ_{n-1}, CNOT, UMA_{n-1}..UMA_1, UMA_0
        # Inverse (reversed, each gate self-inverse via gate-level reversal):
        #   inv_UMA_0, inv_UMA_1..inv_UMA_{n-1}, CNOT, inv_MAJ_{n-1}..inv_MAJ_0
        _inv_uma(carry, b_reg[0], a_reg[0])
        for i in range(1, n):
            _inv_uma(a_reg[i - 1], b_reg[i], a_reg[i])
        circuit.apply_gate(cnot_gate(), [a_reg[n - 1], carry], "carry-in-sub")
        for i in range(n - 1, 0, -1):
            _inv_maj(a_reg[i - 1], b_reg[i], a_reg[i])
        _inv_maj(carry, b_reg[0], a_reg[0])


# ---------------------------------------------------------------------------
# Modular adder: direct permutation unitary (correct and efficient)
# ---------------------------------------------------------------------------

def _mod_add_unitary(b: int, N: int, n: int, subtract: bool = False) -> torch.Tensor:
    """Build the n-qubit unitary matrix for |y> -> |(y ± b) mod N>.

    For 0 <= y < N: maps y -> (y ± b) mod N.
    For N <= y < 2^n: identity (these states shouldn't appear in Shor's circuit).

    Returns a tensor of shape (2,)*n + (2,)*n (output axes first, then input axes).

    Qubit convention: axis i of the gate tensor = qubit i = 2^i place value (LSB first).
    For input bits (b0, b1, ..., b_{n-1}), the integer value is sum(bi * 2^i).
    """
    import itertools
    gate = torch.zeros((2,) * (2 * n), dtype=torch.complex128)
    delta = b if not subtract else (-b) % N

    for in_bits in itertools.product(range(2), repeat=n):
        # in_bits[i] = qubit i value; integer value = sum(in_bits[i] * 2^i, i=0..n-1)
        in_val = sum(in_bits[i] * (1 << i) for i in range(n))
        out_val = (in_val + delta) % N if in_val < N else in_val
        out_bits = tuple((out_val >> i) & 1 for i in range(n))
        gate[out_bits + in_bits] = 1.0 + 0j

    return gate


def apply_controlled_adder(
    circuit: QuantumCircuit,
    controls: list[int],
    b: int,
    N: int,
    reg: list[int],
    carry: int,
    overflow: int,
    subtract: bool = False,
) -> None:
    """Add (or subtract) classical b mod N to quantum register reg.

    Implements |reg> -> |(reg ± b) mod N> via a direct permutation unitary,
    additionally controlled on all qubits in `controls`.

    The carry and overflow qubits from the register layout are accepted as
    arguments (for API compatibility) but remain untouched — they stay in |0>.

    Args:
        controls: List of control qubit indices.
        b: Classical integer to add/subtract (mod N).
        N: Modulus.
        reg: n-qubit quantum register to modify.
        carry, overflow: Ancilla qubits (unused here, remain |0>).
        subtract: If True, compute reg - b mod N.
    """
    n = len(reg)
    b = b % N
    if b == 0:
        return  # No-op

    add_gate = _mod_add_unitary(b, N, n, subtract=subtract)

    if controls:
        gate = controlled(add_gate, len(controls))
        circuit.apply_gate(gate, controls + reg,
                           f"ModAdd({'−' if subtract else '+'}{b},mod{N})")
    else:
        circuit.apply_gate(add_gate, reg,
                           f"ModAdd({'−' if subtract else '+'}{b},mod{N})")


# ---------------------------------------------------------------------------
# Double-controlled multiply-add: y_reg += a_classical * x_reg mod N
# ---------------------------------------------------------------------------

def apply_dcmadd(
    circuit: QuantumCircuit,
    ctrl1: int,
    a_classical: int,
    N: int,
    x_reg: list[int],
    y_reg: list[int],
    carry: int,
    overflow: int,
    subtract: bool = False,
) -> None:
    """Add a_classical * |x_reg> (mod N) to |y_reg>, controlled on ctrl1.

    Each bit x_reg[i] contributes (a_classical * 2^i mod N) to the sum.
    Applies apply_controlled_adder for each bit position, with controls = [ctrl1, x_reg[i]].

    Args:
        ctrl1: Primary control qubit.
        a_classical: Classical multiplier constant.
        N: Modulus.
        x_reg: Source register (n qubits), LSB first.
        y_reg: Destination register (n qubits).
        carry, overflow: Ancilla qubits passed to apply_controlled_adder.
        subtract: If True, subtract instead.
    """
    n = len(x_reg)
    for i in range(n):
        contrib = (a_classical * pow(2, i, N)) % N
        if contrib == 0:
            continue
        apply_controlled_adder(
            circuit, [ctrl1, x_reg[i]], contrib, N, y_reg, carry, overflow,
            subtract=subtract,
        )


# ---------------------------------------------------------------------------
# Controlled multiply: y_reg += a * x_reg mod N (controlled on ctrl)
# ---------------------------------------------------------------------------

def apply_controlled_cmult(
    circuit: QuantumCircuit,
    ctrl: int,
    a_classical: int,
    N: int,
    x_reg: list[int],
    y_reg: list[int],
    carry: int,
    overflow: int,
    subtract: bool = False,
) -> None:
    """Controlled multiply-add: if ctrl=1, |y_reg> += a_classical * |x_reg> mod N.

    Args:
        ctrl: Control qubit.
        a_classical: Classical multiplier.
        N: Modulus.
        x_reg: Source register.
        y_reg: Destination register.
        carry, overflow: Ancilla qubits.
        subtract: If True, subtract instead of add.
    """
    apply_dcmadd(circuit, ctrl, a_classical, N, x_reg, y_reg, carry, overflow, subtract=subtract)


# ---------------------------------------------------------------------------
# CSWAP register
# ---------------------------------------------------------------------------

def apply_cswap_register(
    circuit: QuantumCircuit,
    ctrl: int,
    x_reg: list[int],
    y_reg: list[int],
) -> None:
    """CSWAP x_reg and y_reg element-wise, controlled on ctrl.

    Applies CSWAP(ctrl, x_reg[i], y_reg[i]) for each i.
    """
    assert len(x_reg) == len(y_reg)
    for x, y in zip(x_reg, y_reg):
        circuit.apply_gate(cswap_gate(), [ctrl, x, y], f"CSWAP({ctrl},{x},{y})")


# ---------------------------------------------------------------------------
# Controlled-U_a: |x_reg> -> |a * x_reg mod N> (controlled)
# ---------------------------------------------------------------------------

def apply_controlled_ua(
    circuit: QuantumCircuit,
    ctrl: int,
    a_pow: int,
    a_pow_inv: int,
    N: int,
    x_reg: list[int],
    y_reg: list[int],
    carry: int,
    overflow: int,
) -> None:
    """Apply controlled-U_{a}: if ctrl=1, |x_reg> -> |a * x_reg mod N>.

    Uses the CMULT → CSWAP → CMULT⁻¹ trick:
    1. y_reg += a_pow * x_reg mod N  (y_reg starts at |0>)
    2. CSWAP x_reg and y_reg
    3. y_reg -= a_pow_inv * x_reg mod N  (restores y_reg to |0>)

    After step 3: x_reg = a_pow * x_reg_original mod N, y_reg = 0.

    Args:
        ctrl: Control qubit.
        a_pow: a^k mod N.
        a_pow_inv: (a^k)^{-1} mod N.
        N: Modulus.
        x_reg, y_reg: n-qubit registers.
        carry, overflow: Ancilla qubits.
    """
    apply_controlled_cmult(circuit, ctrl, a_pow, N, x_reg, y_reg, carry, overflow, subtract=False)
    apply_cswap_register(circuit, ctrl, x_reg, y_reg)
    apply_controlled_cmult(circuit, ctrl, a_pow_inv, N, x_reg, y_reg, carry, overflow, subtract=True)


# ---------------------------------------------------------------------------
# Full modular exponentiation oracle
# ---------------------------------------------------------------------------

def build_modexp_oracle(
    circuit: QuantumCircuit,
    a: int,
    N: int,
    counting_reg: list[int],
    x_reg: list[int],
    y_reg: list[int],
    carry: int,
    overflow: int,
) -> None:
    """Apply the modular exponentiation oracle for Shor's algorithm.

    For each counting qubit j (control), applies controlled-U_{a^{2^j}}:
      |j>|x_reg> -> |j> U_{a^{2^j}} |x_reg>
    where U_a |x> = |a*x mod N>.

    counting_reg[0] is least significant (j=0), with controlled-U_{a^1}.
    counting_reg[j] applies controlled-U_{a^{2^j}}.

    Args:
        circuit: QuantumCircuit to append gates to.
        a: Base for modular exponentiation (gcd(a, N) = 1).
        N: Modulus.
        counting_reg: Control register (2n qubits for n = ceil(log2(N))).
        x_reg: n-qubit source register (initialized to |1>).
        y_reg: n-qubit accumulator register (initialized to |0>).
        carry: Carry ancilla qubit.
        overflow: Overflow ancilla qubit.
    """
    a_pow = a % N
    for j, ctrl in enumerate(counting_reg):
        a_pow_inv = mod_inverse(a_pow, N)
        apply_controlled_ua(circuit, ctrl, a_pow, a_pow_inv, N,
                            x_reg, y_reg, carry, overflow)
        a_pow = (a_pow * a_pow) % N
