#!/usr/bin/env python3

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
