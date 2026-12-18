#!/usr/bin/env python3
"""
Layer 1: Zero-Float Exact Rational & Algebraic Verifier
========================================================
Refutation of Conjecture V.6 (conj:productNaff) of Abdelkhalek et al.
(Int. J. Quantum Inf. 13, 1550045, 2015; arXiv:1509.00398).

ZERO floating-point literals, ZERO float() calls, ZERO math/numpy/mpmath imports.
Uses only Python standard library: ast, fractions.Fraction, hashlib, pathlib.
"""

import ast
import hashlib
from fractions import Fraction
from pathlib import Path


def ast_audit(path: Path) -> tuple[int, int, int]:
    """Verify zero float literals, zero float() calls, zero floating-point imports."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    float_lits = 0
    float_calls = 0
    bad_imports = 0
    forbidden_mods = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "sympy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_mods:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_mods:
                bad_imports += 1
    return (float_lits, float_calls, bad_imports)


def poly_mul(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def poly_add(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    n = max(len(p), len(q))
    out = [Fraction(0)] * n
    for i in range(n):
        if i < len(p):
            out[i] += p[i]
        if i < len(q):
            out[i] += q[i]
    return out


def poly_sub(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    return poly_add(p, [-c for c in q])


def poly_deriv(p: list[Fraction]) -> list[Fraction]:
    return [Fraction(i) * p[i] for i in range(1, len(p))]


def poly_trim(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_eval(p: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def int_root_floor(n: int, k: int) -> int:
    """Exact floor(n^(1/k)) for nonnegative integer n and positive integer k."""
    assert n >= 0 and k >= 1
    if n == 0:
        return 0
    lo = 1
    hi = 1 << ((n.bit_length() + k - 1) // k + 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid - 1
    assert lo ** k <= n < (lo + 1) ** k
    return lo


def rat_root_bracket(x: Fraction, k: int, scale: int = 10**12) -> tuple[Fraction, Fraction]:
    """Exact rational bracket [lo, hi] around x^(1/k) for positive Fraction x."""
    assert x > 0 and k >= 1
    num = x.numerator * (scale ** k)
    den = x.denominator
    q_floor = num // den
    r_lo = int_root_floor(q_floor, k)
    if (r_lo ** k) * den == num:
        val = Fraction(r_lo, scale)
        return (val, val)
    r_hi = r_lo + 1
    assert (r_lo ** k) * den <= num < (r_hi ** k) * den
    return (Fraction(r_lo, scale), Fraction(r_hi, scale))


def check_1_skewness_sos() -> None:
    """Theorem 1(a) & Theorem 2: weighted SOS identity and strict composite growth."""
    for d in range(2, 16):
        lhs = poly_mul(
            [Fraction(d - 1), Fraction(-1)],
            poly_mul([Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]),
        )
        rhs = [Fraction(d - 1), Fraction(2 * d - 3), Fraction(d - 3), Fraction(-1)]
        assert poly_trim(poly_sub(lhs, rhs)) == [Fraction(0)]
        # Verify sum over extremal vector z = (d-1, -1, ..., -1)
        zs = [Fraction(d - 1)] + [Fraction(-1)] * (d - 1)
        assert sum(zs) == 0
        assert sum(z * z for z in zs) == d * (d - 1)
        assert sum(z * z * z for z in zs) == d * (d - 1) * (d - 2)

    for d1 in range(2, 26):
        for d2 in range(2, 26):
            d = d1 * d2
            for di in (d1, d2):
                diff = (d - 2) ** 2 * (di - 1) - (di - 2) ** 2 * (d - 1)
                factored = (d - di) * ((d - 1) * (di - 1) - 1)
                assert diff == factored and diff > 0
    print("CHECK_1_SKEWNESS_SOS=PASS")


def check_2_octic_concavity_sos() -> None:
    """Theorem 4(a): exact rational derivatives and ordinary polynomial SOS for P_8(s)."""
    # From e^{-h(s)} = (s^6 + 6s^3 + 1) / (2*(s^3 + 1)^2):
    #   dh/ds = 2*3*s^2/(s^3+1) - (6*s^5 + 18*s^2)/(s^6+6*s^3+1)
    #         = [6s^2(s^6+6s^3+1) - (6s^5+18s^2)(s^3+1)] / [(s^3+1)(s^6+6s^3+1)]
    p_s3p1 = [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    p_s6 = [Fraction(1), Fraction(0), Fraction(0), Fraction(6), Fraction(0), Fraction(0), Fraction(1)]
    dh_num = poly_sub(
        poly_mul([Fraction(0), Fraction(0), Fraction(6)], p_s6),
        poly_mul(poly_deriv(p_s6), p_s3p1),
    )
    dh_num_expected = poly_mul(
        [Fraction(0), Fraction(0), Fraction(12)],
        poly_mul([Fraction(-1), Fraction(1)], [Fraction(1), Fraction(1), Fraction(1)]),
    )
    assert poly_trim(poly_sub(dh_num, dh_num_expected)) == [Fraction(0)]

    # From f(s) = 3*ln(s^2+1) - 2*ln(s^3+1):
    #   df/ds = 6s/(s^2+1) - 6s^2/(s^3+1) = [6s(s^3+1) - 6s^2(s^2+1)] / [(s^2+1)(s^3+1)]
    p_s2p1 = [Fraction(1), Fraction(0), Fraction(1)]
    df_num = poly_sub(
        poly_mul([Fraction(0), Fraction(6)], p_s3p1),
        poly_mul([Fraction(0), Fraction(0), Fraction(6)], p_s2p1),
    )
    df_num_expected = poly_mul([Fraction(0), Fraction(-6)], [Fraction(-1), Fraction(1)])
    assert poly_trim(poly_sub(df_num, df_num_expected)) == [Fraction(0)]

    # df/dh = (df/ds)/(dh/ds) = -A(s)/B(s)
    A = p_s6
    B = poly_mul(
        [Fraction(0), Fraction(2)],
        poly_mul(p_s2p1, [Fraction(1), Fraction(1), Fraction(1)]),
    )
    # Cross-multiply check: (df_num * p_s6) * B == -(dh_num * p_s2p1) * A
    assert poly_trim(
        poly_add(
            poly_mul(poly_mul(df_num, p_s6), B),
            poly_mul(poly_mul(dh_num, p_s2p1), A),
        )
    ) == [Fraction(0)]

    # Exact derivative of -A/B is -(A'B - AB')/B^2; check A'B - AB' = 2*(s^2 - 1)*P_8(s)
    P8 = [
        Fraction(1), Fraction(2), Fraction(7), Fraction(-6),
        Fraction(6), Fraction(-6), Fraction(7), Fraction(2), Fraction(1),
    ]
    wronskian = poly_sub(poly_mul(poly_deriv(A), B), poly_mul(A, poly_deriv(B)))
    expected_w = poly_mul([Fraction(-2), Fraction(0), Fraction(2)], P8)
    assert poly_trim(poly_sub(wronskian, expected_w)) == [Fraction(0)]

    # Check ordinary polynomial SOS decomposition over Q[s]:
    # P_8(s) = (s^4 + s^3)^2 + 3*s^6 + 3*s^4*(s-1)^2 + 3*s^2*(s-1)^2 + 3*s^2 + (s+1)^2
    s_m_1_sq = [Fraction(1), Fraction(-2), Fraction(1)]
    sos_terms = [
        poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
                 [Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(1)]),
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(3)],
        poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(3)], s_m_1_sq),
        poly_mul([Fraction(0), Fraction(0), Fraction(3)], s_m_1_sq),
        [Fraction(0), Fraction(0), Fraction(3)],
        poly_mul([Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]),
    ]
    P8_sos = [Fraction(0)]
    for term in sos_terms:
        P8_sos = poly_add(P8_sos, term)
    assert poly_trim(poly_sub(P8, P8_sos)) == [Fraction(0)]
    print("CHECK_2_OCTIC_CONCAVITY_SOS=PASS")


def check_3_golden_ratio_limit() -> None:
    """Theorem 4(d): exact palindromic sextic, cubic reduction, and Delta_inf = ln(9/8)."""
    A = [Fraction(1), Fraction(0), Fraction(0), Fraction(6), Fraction(0), Fraction(0), Fraction(1)]
    B = poly_mul(
        [Fraction(0), Fraction(2)],
        poly_mul([Fraction(1), Fraction(0), Fraction(1)], [Fraction(1), Fraction(1), Fraction(1)]),
    )
    sextic = poly_sub(A, B)
    factored = poly_mul(
        poly_mul([Fraction(1), Fraction(-3), Fraction(1)], [Fraction(1), Fraction(-1), Fraction(1)]),
        poly_mul([Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]),
    )
    assert poly_trim(poly_sub(sextic, factored)) == [Fraction(0)]

    # Reduced cubic in w = s + s^{-1}: w^3 - 2w^2 - 5w + 6 = (w-3)(w-1)(w+2)
    cubic = [Fraction(6), Fraction(-5), Fraction(-2), Fraction(1)]
    c_fac = poly_mul(
        poly_mul([Fraction(-3), Fraction(1)], [Fraction(-1), Fraction(1)]),
        [Fraction(2), Fraction(1)],
    )
    assert poly_trim(poly_sub(cubic, c_fac)) == [Fraction(0)]
    assert poly_eval(cubic, Fraction(3)) == 0

    w_star = Fraction(3)
    s3_sum = w_star ** 3 - 3 * w_star
    assert s3_sum == 18
    u_star = (s3_sum + 6) / (2 * (s3_sum + 2))
    exp_f_star = (w_star ** 3) / (s3_sum + 2)
    exp_delta = exp_f_star / (2 * u_star)
    assert u_star == Fraction(3, 5)
    assert exp_f_star == Fraction(27, 20)
    assert exp_delta == Fraction(9, 8)
    print("CHECK_3_GOLDEN_RATIO_LIMIT=PASS (u*=3/5, exp(f*)=27/20, exp(Delta_inf)=9/8)")


def check_4_critical_line_dichotomy() -> None:
    """Theorem 3(b): (d+2)^2 - 16(d-1) = (d-2)(d-10) => g(d) > 4 iff d >= 11."""
    for d in range(2, 65):
        lhs = (d + 2) ** 2 - 16 * (d - 1)
        rhs = (d - 2) * (d - 10)
        assert lhs == rhs
        if d in (2, 10):
            assert lhs == 0
        elif 3 <= d <= 9:
            assert lhs < 0
        else:
            assert lhs > 0
    print("CHECK_4_CRITICAL_LINE_DICHOTOMY=PASS (d>=11 <=> m>=4 on H_2^m)")


def check_5_finite_eps_rational_certs() -> None:
    """Theorem 4(c) & Table 1: pure-rational integer-power certificates for m in {2,3,4,5,6,8}."""
    cases = [(2, 7), (3, 9), (4, 11), (5, 14), (6, 19), (8, 34)]
    for m, k in cases:
        d = 1 << m
        D = d - 1
        N = k * k + D
        p0 = Fraction(k * k, N)
        p1 = Fraction(1, N)
        S2 = p0 * p0 + D * p1 * p1
        assert S2 > Fraction(1, 2)

        x_sq = 2 * (1 - S2)
        assert 0 < x_sq < 1
        _, x_hi = rat_root_bracket(x_sq, 2)
        assert x_hi < 1

        q0 = Fraction((k + D) ** 2, d * N)
        q1 = Fraction((k - 1) ** 2, d * N)
        assert q0 + D * q1 == 1

        _, q0_23_hi = rat_root_bracket(q0 * q0, 3)
        _, q1_23_hi = rat_root_bracket(q1 * q1, 3)
        lhs_hi = q0_23_hi + D * q1_23_hi

        c_lo, _ = rat_root_bracket(Fraction(1 << (m - 1), 1), 3)
        u_plus = (1 + x_hi) / 2
        u_minus = (1 - x_hi) / 2
        up_23_lo, _ = rat_root_bracket(u_plus * u_plus, 3)
        um_23_lo, _ = rat_root_bracket(u_minus * u_minus, 3)
        rhs_lo = c_lo * (up_23_lo + um_23_lo)

        assert lhs_hi < rhs_lo, f"Failed rational cert at m={m}, k={k}"

    # Compact 5-digit human-readable brackets for m=2, k=7 in Theorem 4(c):
    r_hi = Fraction(24495, 10000)
    assert r_hi * r_hi > 6
    a1 = Fraction(85499, 10000)
    a2 = Fraction(43268, 10000)
    c2 = Fraction(12599, 10000)
    up = Fraction(113519, 10000)
    um = Fraction(57401, 10000)
    assert a1 ** 3 > 25 ** 2
    assert a2 ** 3 > 9 ** 2
    assert c2 ** 3 < 2
    assert up ** 3 < (26 + 5 * r_hi) ** 2
    assert um ** 3 < (26 - 5 * r_hi) ** 2
    assert a1 + 3 * a2 == Fraction(215303, 10000)
    assert c2 * (up + um) == Fraction(215342108, 10000000)
    assert a1 + 3 * a2 < c2 * (up + um)
    print("CHECK_5_FINITE_EPS_RATIONAL_CERTS=PASS (6 dimensions: m=[2, 3, 4, 5, 6, 8])")


def check_6_explicit_remainder_const() -> None:
    """Theorem 1(b): exact rational remainder arithmetic for C_{d,beta}=75*beta*(d-1) and 4*beta*d."""
    w_max = Fraction(2, 5) + Fraction(1, 25)
    assert w_max == Fraction(11, 25) and w_max < Fraction(1, 2)
    w2_coeff = Fraction(4) + Fraction(4, 5) + Fraction(1, 25)
    assert w2_coeff == Fraction(121, 25)
    z_coeff = (Fraction(1, 2) + Fraction(1, 4) * w_max + Fraction(5, 2) * (w_max ** 2)) * w2_coeff
    assert z_coeff < Fraction(6)
    assert Fraction(6) * Fraction(1, 4) * Fraction(1, 25) == Fraction(3, 50) < Fraction(1, 2)

    coeff_D = Fraction(1, 2) + Fraction(331, 100) + Fraction(5, 2) * (w2_coeff ** 2)
    coeff_1 = Fraction(2, 5) + Fraction(3, 5) + Fraction(9)
    assert coeff_D == Fraction(31187, 500)
    assert coeff_1 == Fraction(10)
    for D in range(1, 20):
        assert coeff_D * D + coeff_1 < Fraction(75) * D
        # Upper bound constant: 2 + 2/5 + (331/100)*(D-1) < 4*(D+1)
        assert Fraction(12, 5) + Fraction(331, 100) * (D - 1) < Fraction(4) * (D + 1)
    print("CHECK_6_EXPLICIT_REMAINDER_CONST=PASS (C_{d,beta}=75*beta*(d-1), upper=4*beta*d)")


def check_7_critical_line_concavity_p10() -> None:
    """Theorem 3(b): exact u-rationalization derivatives and degree-10 concavity polynomial P_10(u)."""
    # h(u) = ln 2 + 3*ln(1+u^4) - 2*ln(1+3u^4)
    # dh/du = 12u^3/(1+u^4) - 24u^3/(1+3u^4) = 12u^3(u^4 - 1) / [(1+u^4)(1+3u^4)]
    p_1pu4 = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    p_1p3u4 = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(3)]
    dh_num = poly_sub(
        poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(12)], p_1p3u4),
        poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(24)], p_1pu4),
    )
    dh_expected = [Fraction(0), Fraction(0), Fraction(0), Fraction(-12), Fraction(0), Fraction(0), Fraction(0), Fraction(12)]
    assert poly_trim(poly_sub(dh_num, dh_expected)) == [Fraction(0)]

    # f(u) = 4*ln(1+u^3) - 3*ln(1+u^4)
    # df/du = 12u^2/(1+u^3) - 12u^3/(1+u^4) = 12u^2(1 - u) / [(1+u^3)(1+u^4)]
    p_1pu3 = [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    df_num = poly_sub(
        poly_mul([Fraction(0), Fraction(0), Fraction(12)], p_1pu4),
        poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(12)], p_1pu3),
    )
    df_expected = [Fraction(0), Fraction(0), Fraction(12), Fraction(-12)]
    assert poly_trim(poly_sub(df_num, df_expected)) == [Fraction(0)]

    # df/dh = -N(u)/D(u), N = 1 + 3u^4, D = u(1+u)(1+u^2)(1+u^3)
    N = p_1p3u4
    D = poly_mul(
        poly_mul([Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)]),
        poly_mul([Fraction(1), Fraction(0), Fraction(1)], p_1pu3),
    )
    # Cross-multiply check: (df_num * p_1p3u4) * D == -(dh_num * p_1pu3) * N
    assert poly_trim(
        poly_add(
            poly_mul(poly_mul(df_num, p_1p3u4), D),
            poly_mul(poly_mul(dh_num, p_1pu3), N),
        )
    ) == [Fraction(0)]

    # P_10(u) = D'(u)N(u) - D(u)N'(u)
    P10 = poly_sub(poly_mul(poly_deriv(D), N), poly_mul(D, poly_deriv(N)))
    P10_expected = [
        Fraction(1), Fraction(2), Fraction(3), Fraction(8), Fraction(-4),
        Fraction(0), Fraction(4), Fraction(0), Fraction(3), Fraction(6), Fraction(9),
    ]
    assert poly_trim(poly_sub(P10, P10_expected)) == [Fraction(0)]

    # Positive decomposition on (0,1):
    # P_10(u) = 9u^10 + 6u^9 + 3u^8 + 4u^6 + 4u^3(1 - u) + 4u^3 + 3u^2 + 2u + 1
    P10_pos = poly_add(
        [Fraction(1), Fraction(2), Fraction(3), Fraction(4), Fraction(0),
         Fraction(0), Fraction(4), Fraction(0), Fraction(3), Fraction(6), Fraction(9)],
        poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(4)], [Fraction(1), Fraction(-1)]),
    )
    assert poly_trim(poly_sub(P10, P10_pos)) == [Fraction(0)]
    print("CHECK_7_CRITICAL_LINE_CONCAVITY_P10=PASS")


def check_8_shannon_exact_int_cert() -> None:
    """Theorem 3(c): exact integer-power certificate for Shannon (1,1) at m=64, eps=1/128."""
    # Pythagorean triple (20, 21, 29): z = 21/29 => x = 20/29 => p=(25/29, 4/29), q=(49/58, 9/58)
    assert 20 * 20 + 21 * 21 == 29 * 29
    assert Fraction(1, 2) * (1 - Fraction(21, 29)) == Fraction(4, 29)
    assert Fraction(1, 2) * (1 - Fraction(20, 29)) == Fraction(9, 58)
    assert Fraction(4, 29) < Fraction(9, 58) < Fraction(1, 2)

    # Exact integer-power equivalence of b(1/128) + (1/2)*ln(2) < b(4/29):
    # Multiply by 128*29 = 3712 and exponentiate:
    # 2^28864 * 5^6400 < 29^3712 * 127^3683
    lhs_int = (1 << 28864) * (5 ** 6400)
    rhs_int = (29 ** 3712) * (127 ** 3683)
    assert lhs_int < rhs_int
    margin_bits = rhs_int.bit_length() - lhs_int.bit_length()
    assert margin_bits == 48
    print(f"CHECK_8_SHANNON_EXACT_INT_CERT=PASS (m=64, eps=1/128, bit_margin={margin_bits})")


def main() -> None:
    me = Path(__file__).resolve()
    audit = ast_audit(me)
    print(f"AST_AUDIT={audit}")
    assert audit == (0, 0, 0), f"Floating-point contamination detected: {audit}"
    check_1_skewness_sos()
    check_2_octic_concavity_sos()
    check_3_golden_ratio_limit()
    check_4_critical_line_dichotomy()
    check_5_finite_eps_rational_certs()
    check_6_explicit_remainder_const()
    check_7_critical_line_concavity_p10()
    check_8_shannon_exact_int_cert()
    sha = hashlib.sha256(me.read_bytes()).hexdigest()
    print(f"SCRIPT_SHA256={sha}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
