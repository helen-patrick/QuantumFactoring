"""Math helpers for Shor's algorithm implementation."""
import math
import torch


def validate_inputs(N: int, a: int) -> None:
    """Validate inputs for Shor's algorithm."""
    if N < 4:
        raise ValueError(f"N must be >= 4, got {N}")
    if N % 2 == 0:
        raise ValueError(f"N must be odd (not divisible by 2), got {N}")
    if a <= 1 or a >= N:
        raise ValueError(f"a must satisfy 1 < a < N, got a={a}, N={N}")
    g = math.gcd(a, N)
    if g != 1:
        raise ValueError(f"gcd(a, N) must be 1, got gcd({a}, {N}) = {g}")


def num_qubits_for(N: int) -> int:
    """Return n = ceil(log2(N)), the number of qubits needed to represent N."""
    return math.ceil(math.log2(N))


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return (g, x, y) such that a*x + b*y = g = gcd(a, b)."""
    if a == 0:
        return b, 0, 1
    g, x1, y1 = extended_gcd(b % a, a)
    return g, y1 - (b // a) * x1, x1


def mod_inverse(a: int, N: int) -> int:
    """Return a^-1 mod N. Raises ValueError if inverse doesn't exist."""
    g, x, _ = extended_gcd(a % N, N)
    if g != 1:
        raise ValueError(f"{a} has no inverse mod {N}")
    return x % N


def int_to_bits(x: int, n: int, lsb_first: bool = True) -> list[int]:
    """Convert integer x to list of n bits.

    Args:
        x: Integer to convert (0 <= x < 2^n).
        n: Number of bits.
        lsb_first: If True, bit[0] is least significant bit.
    """
    if x < 0 or x >= (1 << n):
        raise ValueError(f"x={x} out of range for {n} bits")
    bits = [(x >> i) & 1 for i in range(n)]
    if not lsb_first:
        bits = bits[::-1]
    return bits


def bits_to_int(bits: list[int], lsb_first: bool = True) -> int:
    """Convert list of bits to integer.

    Args:
        bits: List of 0/1 values.
        lsb_first: If True, bits[0] is least significant bit.
    """
    if lsb_first:
        return sum(b << i for i, b in enumerate(bits))
    else:
        return sum(b << (len(bits) - 1 - i) for i, b in enumerate(bits))


def computational_basis_state(bit_string: list[int]) -> torch.Tensor:
    """Create a computational basis state tensor from a bit string.

    Returns a tensor of shape (2,) * n_qubits representing |bit_string>.
    Each axis corresponds to one qubit; axis order matches bit_string order.

    Args:
        bit_string: List of 0/1 values, one per qubit.
    """
    n = len(bit_string)
    state = torch.zeros([2] * n, dtype=torch.complex128)
    state[tuple(bit_string)] = 1.0 + 0j
    return state
