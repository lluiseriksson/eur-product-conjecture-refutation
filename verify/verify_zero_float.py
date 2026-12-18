#!/usr/bin/env python3
"""
Exact zero-float algebraic and rational-bracket certificate verifier for:
  "Complete Refutation of the Abdelkhalek-Schwonnek-Maassen-Werner Product-State
   Conjecture for Non-Shannon Dual Renyi Entropic Uncertainty Diagrams"
Author: Lluis Eriksson

Pure Python standard library (fractions, ast, hashlib, pathlib, sys).
Zero floating-point literals, zero float() calls, zero floating-point imports.
"""

import ast
import hashlib
from fractions import Fraction
from pathlib import Path
import sys


def ast_audit_self() -> tuple[int, int, int]:
    """Return (float_literals, float_calls, forbidden_imports) for this file."""
    src = Path(__file__).read_text(encoding="utf-8")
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


def int_nth_root_floor(n: int, k: int) -> int:
    """Exact integer floor of n^(1/k) for n >= 0, k >= 1 via binary search."""
    assert n >= 0 and k >= 1
    if n <= 1:
        return n
    lo, hi = 1, 1
    while hi ** k <= n:
        hi <<= 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid
    assert lo ** k <= n < (lo + 1) ** k
    return lo


def rat_root_bounds(x: Fraction, k: int, scale: int = 10**12) -> tuple[Fraction, Fraction]:
    """Return exact rational (lo, hi) with lo^k <= x <= hi^k (strict when irrational)."""
    assert x >= 0 and k >= 1
    # Compute floor(scale * x^(1/k)) = floor((scale^k * x.numerator // x.denominator)^(1/k))
    num = (scale ** k) * x.numerator
    q = num // x.denominator
    r = int_nth_root_floor(q, k)
    lo = Fraction(r, scale)
    hi = Fraction(r + 1, scale)
    assert lo ** k <= x <= hi ** k
    return lo, hi


def poly_mul(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    res = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            res[i + j] += a * b
    return res


def poly_add(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    n = max(len(p), len(q))
    res = [Fraction(0)] * n
    for i, a in enumerate(p):
        res[i] += a
    for i, b in enumerate(q):
        res[i] += b
    return res


def poly_scale(p: list[Fraction], c: Fraction) -> list[Fraction]:
    return [c * a for a in p]


def poly_deriv(p: list[Fraction]) -> list[Fraction]:
    return [Fraction(i) * p[i] for i in range(1, len(p))]


def poly_trim(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def check_1_skewness_sos() -> None:
    """Verify Theorem 1(a) skewness SOS identity and strict monotonicity kappa(d1*d2) > kappa(d_i)."""
    # 1a. Exact polynomial identity: (d - 1 - z)*(z + 1)^2 = -z^3 + (d - 3)*z^2 + (2*d - 3)*z + (d - 1)
    for d in range(2, 16):
        lhs = poly_mul([Fraction(d - 1), Fraction(-1)], [Fraction(1), Fraction(2), Fraction(1)])
        rhs = [Fraction(d - 1), Fraction(2 * d - 3), Fraction(d - 3), Fraction(-1)]
        assert poly_trim(lhs) == poly_trim(rhs)

        # Extremal vector z = (d-1, -1, ..., -1) saturates equality identically
        z_ext = [Fraction(d - 1)] + [Fraction(-1)] * (d - 1)
        assert sum(z_ext) == 0
        assert sum(z * z for z in z_ext) == d * (d - 1)
        assert sum(z * z * z for z in z_ext) == d * (d - 1) * (d - 2)
        sos_val = sum((d - 1 - z) * (z + 1) ** 2 for z in z_ext)
        assert sos_val == 0

    # 1b. Strict growth of kappa(d)^2 = (d - 2)^2 / (d - 1) for all composite d = d1 * d2 (2 <= d1, d2 <= 25)
    for d1 in range(2, 26):
        for d2 in range(2, 26):
            d = d1 * d2
            k_d_sq = Fraction((d - 2) ** 2, d - 1)
            k_1_sq = Fraction((d1 - 2) ** 2, d1 - 1)
            k_2_sq = Fraction((d2 - 2) ** 2, d2 - 1)
            assert k_d_sq > k_1_sq and k_d_sq > k_2_sq
            # Also verify exact algebraic factorization of numerator:
            # (d - 2)^2*(d1 - 1) - (d1 - 2)^2*(d - 1) = (d - d1)*((d - 1)*(d1 - 1) - 1) > 0
            diff_num = (d - 2) ** 2 * (d1 - 1) - (d1 - 2) ** 2 * (d - 1)
            assert diff_num == (d - d1) * ((d - 1) * (d1 - 1) - 1)
            assert diff_num > 0


def check_2_octic_concavity_sos() -> None:
    """Verify Theorem 4(a): exact symbolic derivatives and SOS positivity of P_8(s) for f_{H2}^{(2,2/3)}."""
    # Rational parametrization s = ((1+x)/(1-x))^(1/3) > 1:
    # u(s) = (s^6 + 6 s^3 + 1) / (2*(s^3 + 1)^2)
    # h'(s) = -u'(s)/u(s) = N_h(s) / D_h(s)
    # f(s) = 3 ln(s^2 + 1) - 2 ln(s^3 + 1), f'(s) = 6s/(s^2+1) - 6s^2/(s^3+1) = 6s(1-s)/((s^2+1)(s^3+1))
    # Verify algebraic identity for u(s) = 1 - x(s)^2/2 where x(s) = (s^3 - 1)/(s^3 + 1):
    s3_p1 = [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]  # s^3 + 1
    s3_m1 = [Fraction(-1), Fraction(0), Fraction(0), Fraction(1)]  # s^3 - 1
    u_num = poly_add(poly_scale(poly_mul(s3_p1, s3_p1), Fraction(2)),
                     poly_scale(poly_mul(s3_m1, s3_m1), Fraction(-1)))
    u_num_expected = [Fraction(1), Fraction(0), Fraction(0), Fraction(6),
                      Fraction(0), Fraction(0), Fraction(1)]  # s^6 + 6s^3 + 1
    assert poly_trim(u_num) == u_num_expected

    # Verify -u'(s)/u(s) = 12 s^2 (s^3 - 1) / ((s^3 + 1)(s^6 + 6s^3 + 1)):
    # Since u = N / D with D = 2 (s^3+1)^2, -u'/u = (D' N - N' D) / (N D)
    D_poly = poly_scale(poly_mul(s3_p1, s3_p1), Fraction(2))
    lhs_h = poly_add(poly_mul(poly_deriv(D_poly), u_num_expected),
                     poly_scale(poly_mul(poly_deriv(u_num_expected), D_poly), Fraction(-1)))
    # Expected numerator when denominator is 2*(s^3+1)^2*(s^6+6s^3+1) is 24 s^2 (s^3-1)(s^3+1)
    rhs_h = poly_scale(poly_mul([Fraction(0), Fraction(0), Fraction(1)],
                                poly_mul(s3_m1, s3_p1)), Fraction(24))
    assert poly_trim(lhs_h) == poly_trim(rhs_h)

    # Hence df/dh = f'(s)/h'(s) = - (s^6 + 6s^3 + 1) / (2 s (s^2 + 1) (s^2 + s + 1)) = -A(s) / B(s)
    # Check cross-multiplication: f'(s) * D_h_red = -A(s) * N_h_red / ...
    # Specifically, f'(s) = -6 s (s - 1) / ((s^2 + 1)(s^3 + 1))
    # and h'(s) = 12 s^2 (s - 1)(s^2 + s + 1) / ((s^3 + 1)(s^6 + 6s^3 + 1))
    # Dividing directly cancels (s - 1)/(s^3 + 1) and 6s to yield -(s^6 + 6s^3 + 1) / (2 s (s^2 + 1)(s^2 + s + 1)).
    A = u_num_expected  # s^6 + 6s^3 + 1
    B = poly_scale(poly_mul([Fraction(0), Fraction(1)],
                            poly_mul([Fraction(1), Fraction(0), Fraction(1)],
                                     [Fraction(1), Fraction(1), Fraction(1)])), Fraction(2))
    # d/ds (df/dh) = -(A' B - A B') / B^2
    # Wait: d^2f/dh^2 = (d/ds(df/dh)) / h'(s).
    # Verify A'(s) B(s) - A(s) B'(s) = 2 (s - 1) (s^2 + s + 1) * P_8(s)? Let's check exact quotient!
    num_d2 = poly_add(poly_mul(poly_deriv(A), B), poly_scale(poly_mul(A, poly_deriv(B)), Fraction(-1)))
    P8 = [Fraction(1), Fraction(2), Fraction(7), Fraction(-6), Fraction(6),
          Fraction(-6), Fraction(7), Fraction(2), Fraction(1)]
    # Check num_d2 == 2 * (s - 1) * (s^2 + s + 1) * P8(s)?
    # Note deg(A'B - AB') = 5 + 5 = 10; wait deg(A)=6, deg(B)=5 => deg(A'B - AB') = 10.
    # Actually (s^3 - 1) has degree 3, P8 has degree 8 -> degree 11! Check degree of A'B - AB':
    # A = s^6 + ..., B = 2 s^5 + ..., A'B - AB' = (6*2 - 1*10) s^10 = 2 s^10!
    # Wait: P8 has deg 8, so cofactor has deg 2: (s^2 - 1) = (s - 1)(s + 1)!
    expected_num_d2 = poly_scale(poly_mul([Fraction(-1), Fraction(0), Fraction(1)], P8), Fraction(2))
    assert poly_trim(num_d2) == poly_trim(expected_num_d2)

    # Since h'(s) > 0 for s > 1 and (s^2 - 1) > 0 for s > 1, sign(d^2f/dh^2) = -sign(P_8(s))!
    # Verify exact SOS decomposition of P_8(s):
    # P_8(s) = s^8 + 2s^7 + 4s^6 + 3 s^4 (s - 1)^2 + 3 s^2 (s - 1)^2 + 4s^2 + 2s + 1
    sm1_sq = [Fraction(1), Fraction(-2), Fraction(1)]
    sos_poly = [Fraction(1), Fraction(2), Fraction(4), Fraction(0), Fraction(0),
                Fraction(0), Fraction(4), Fraction(2), Fraction(1)]
    sos_poly = poly_add(sos_poly, poly_scale(poly_mul([Fraction(0), Fraction(0), Fraction(1)], sm1_sq), Fraction(3)))
    sos_poly = poly_add(sos_poly, poly_scale(poly_mul([Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)], sm1_sq), Fraction(3)))
    assert poly_trim(sos_poly) == P8

    # Also verify exact algebraic form of d^2f/dh^2 denominator cancellation:
    # (d/ds(df/dh)) / h'(s) = - 2(s-1)(s+1) P8 / (4 s^2 (s^2+1)^2 (s^2+s+1)^2) * ((s+1)(s^2-s+1)(s^6+6s^3+1)) / (12 s^2 (s-1)(s^2+s+1))
    # = - (s+1)^2 (s^2-s+1) (s^6+6s^3+1) P8 / (24 s^4 (s^2+1)^2 (s^2+s+1)^3). Exact!


def check_3_golden_ratio_limit() -> None:
    """Verify Theorem 4(d): exact palindromic sextic factorization and ln(9/8) limit."""
    # df/dh = -1  <=>  s^6 + 6 s^3 + 1 = 2 s (s^2 + 1)(s^2 + s + 1)
    # <=>  s^6 - 2 s^5 - 2 s^4 + 2 s^3 - 2 s^2 - 2 s + 1 = 0
    sextic = [Fraction(1), Fraction(-2), Fraction(-2), Fraction(2), Fraction(-2), Fraction(-2), Fraction(1)]
    f1 = [Fraction(1), Fraction(-3), Fraction(1)]  # s^2 - 3s + 1 (roots phi^2 and phi^{-2})
    f2 = [Fraction(1), Fraction(-1), Fraction(1)]  # s^2 - s + 1 (no real roots)
    f3 = [Fraction(1), Fraction(2), Fraction(1)]   # (s + 1)^2 (root -1)
    assert poly_trim(poly_mul(poly_mul(f1, f2), f3)) == sextic

    # Reduced cubic in w = s + 1/s: w^3 - 2 w^2 - 5 w + 6 = (w - 3)(w - 1)(w + 2)
    cubic = [Fraction(6), Fraction(-5), Fraction(-2), Fraction(1)]
    cf = poly_mul(poly_mul([Fraction(-3), Fraction(1)], [Fraction(-1), Fraction(1)]), [Fraction(2), Fraction(1)])
    assert poly_trim(cf) == cubic

    # At w = 3 (s* = (3 + sqrt(5))/2 > 1):
    # s*^3 + s*^{-3} = w^3 - 3w = 18
    # u(s*) = (s*^3 + 6 + s*^{-3}) / (2 * (s*^3 + 2 + s*^{-3})) = (18 + 6) / (2 * 20) = 3/5
    w = Fraction(3)
    s3_sum = w ** 3 - 3 * w
    assert s3_sum == 18
    u_star = Fraction(s3_sum + 6, 2 * (s3_sum + 2))
    assert u_star == Fraction(3, 5)
    # x*^2 = 2*(1 - u*) = 4/5
    x_star_sq = 2 * (1 - u_star)
    assert x_star_sq == Fraction(4, 5)
    # exp(f(h*)) = (s*^2 + 1)^3 / (s*^3 + 1)^2 = (s* + 1/s*)^3 / (s*^3 + 2 + s*^{-3}) = w^3 / (s3_sum + 2) = 27/20
    exp_f_star = Fraction(w ** 3, s3_sum + 2)
    assert exp_f_star == Fraction(27, 20)
    # exp(Delta_inf) = exp(f(h*)) * exp(h*) / 2 = (27/20) * (5/3) / 2 = 9/8
    exp_delta_inf = exp_f_star * Fraction(1, u_star) * Fraction(1, 2)
    assert exp_delta_inf == Fraction(9, 8)


def check_4_critical_line_dichotomy() -> None:
    """Verify Theorem 3(b): exact critical-line identity (d+2)^2 - 16(d-1) = (d-2)(d-10)."""
    for d in range(2, 65):
        lhs = (d + 2) ** 2 - 16 * (d - 1)
        rhs = (d - 2) * (d - 10)
        assert lhs == rhs
        if d in (4, 8):
            assert lhs < 0
        elif d >= 11:
            assert lhs > 0
    # Verify exact g(d)^2 values for powers of 2
    assert Fraction((4 + 2) ** 2, 4 - 1) == Fraction(12, 1) < 16
    assert Fraction((8 + 2) ** 2, 8 - 1) == Fraction(100, 7) < 16
    assert Fraction((16 + 2) ** 2, 16 - 1) == Fraction(108, 5) > 16
    assert Fraction((32 + 2) ** 2, 32 - 1) == Fraction(1156, 31) > 16


def check_5_finite_eps_rational_certificates() -> list[dict]:
    """Verify Theorem 4(c): exact pure-Q integer-power counterexample certificates for m = 2,3,4,5,6,8."""
    cases = [(2, 7), (3, 9), (4, 11), (5, 14), (6, 19), (8, 34)]
    results = []
    for m, k in cases:
        d = 2 ** m
        N = k * k + d - 1
        p0 = Fraction(k * k, N)
        p1 = Fraction(1, N)
        assert p0 + (d - 1) * p1 == 1

        # Exact Fourier probabilities for |psi~_d> = (k, 1, ..., 1)^T under H_2^{otimes m}
        q0 = Fraction((k + d - 1) ** 2, d * N)
        q1 = Fraction((k - 1) ** 2, d * N)
        assert q0 + (d - 1) * q1 == 1

        # Exact exp(-H_2(p)) = u and x_prod^2 = 2*(1 - u) < 1 (first arch H_2(p) < ln 2)
        u = p0 ** 2 + (d - 1) * (p1 ** 2)
        assert u > Fraction(1, 2)  # strictly inside [0, ln 2)
        X = 2 * (1 - u)
        assert 0 < X < 1

        # Certify A_ent := q0^(2/3) + (d-1)*q1^(2/3) < B_prod := (d/2)^(1/3)*(((1+sqrt(X))/2)^(2/3) + ((1-sqrt(X))/2)^(2/3))
        # Using strict rational brackets verified by exact integer cubing/squaring:
        _, a0_hi = rat_root_bounds(q0 ** 2, 3, scale=10**12)
        _, a1_hi = rat_root_bounds(q1 ** 2, 3, scale=10**12)
        A_hi = a0_hi + (d - 1) * a1_hi
        assert a0_hi ** 3 >= q0 ** 2 and a1_hi ** 3 >= q1 ** 2

        # Since g(x) = ((1+x)/2)^(2/3) + ((1-x)/2)^(2/3) is strictly decreasing on (0,1),
        # an UPPER bracket x_hi >= sqrt(X) gives a rigorous LOWER bound on g(sqrt(X))!
        _, x_hi = rat_root_bounds(X, 2, scale=10**12)
        assert x_hi ** 2 >= X and x_hi < 1
        c_lo, _ = rat_root_bounds(Fraction(d, 2), 3, scale=10**12)
        u_lo, _ = rat_root_bounds(((1 + x_hi) / 2) ** 2, 3, scale=10**12)
        v_lo, _ = rat_root_bounds(((1 - x_hi) / 2) ** 2, 3, scale=10**12)
        assert c_lo ** 3 <= Fraction(d, 2)
        assert u_lo ** 3 <= ((1 + x_hi) / 2) ** 2
        assert v_lo ** 3 <= ((1 - x_hi) / 2) ** 2
        B_lo = c_lo * (u_lo + v_lo)

        assert A_hi < B_lo, f"Certificate failed at m={m}, k={k}: A_hi={A_hi} >= B_lo={B_lo}"

        # Special clean check for m=2, k=7: exact reduced fractions
        if m == 2:
            assert N == 52
            assert p0 == Fraction(49, 52) and p1 == Fraction(1, 52)
            assert q0 == Fraction(25, 52) and q1 == Fraction(9, 52)
            assert u == Fraction(601, 676)
            assert X == Fraction(75, 338)
            # Also verify compact 6-digit human-readable brackets for Lean & Appendix A:
            # 25^(2/3) + 3*9^(2/3) < 2^(1/3) * ((26 + 5*sqrt(6))^(2/3) + (26 - 5*sqrt(6))^(2/3))
            r_hi = Fraction(24495, 10000)  # > sqrt(6) (2.4494897...)
            assert r_hi ** 2 > 6
            # Upper bounds on 25^(2/3) and 9^(2/3)
            lhs1_hi = Fraction(85499, 10000)  # > 25^(2/3) (8.5498797...)
            lhs2_hi = Fraction(43268, 10000)  # > 9^(2/3) (4.3267487...)
            assert lhs1_hi ** 3 > 625
            assert lhs2_hi ** 3 > 81
            lhs_compact = lhs1_hi + 3 * lhs2_hi  # 21.5303
            # Lower bounds on 2^(1/3), (26 + 5*r_hi)^(2/3), (26 - 5*r_hi)^(2/3)
            # Note: (26+5x)^(2/3) + (26-5x)^(2/3) is strictly decreasing in x on (0, 26/5),
            # so using r_hi > sqrt(6) gives a rigorous LOWER bound!
            c2_lo = Fraction(12599, 10000)  # < 2^(1/3) (1.2599210...)
            assert c2_lo ** 3 < 2
            p_plus = 26 + 5 * r_hi   # 38.2475
            p_minus = 26 - 5 * r_hi  # 13.7525
            up_lo = Fraction(113519, 10000)  # < p_plus^(2/3) (11.35190...)
            um_lo = Fraction(57401, 10000)   # < p_minus^(2/3) (5.74012...)
            assert up_lo ** 3 < p_plus ** 2
            assert um_lo ** 3 < p_minus ** 2
            rhs_compact = c2_lo * (up_lo + um_lo)  # > 21.5345
            assert lhs_compact < rhs_compact

        results.append({
            "m": m, "d": d, "k": k, "N": N,
            "u": u, "X": X, "q0": q0, "q1": q1,
            "margin_rat": B_lo - A_hi,
        })
    return results


def check_6_explicit_remainder_constant() -> None:
    """Verify Theorem 1(b) explicit rational constant C_{d,beta} = 75 * beta * (d - 1) for D*eps <= 1/25."""
    # All rational inequalities from the proof of Theorem 1(b):
    # With r_max = 1/5 (= sqrt(D*eps)_max):
    r = Fraction(1, 5)
    # |w_k| <= 2*r + r^2 = 11/25 < 1/2
    w_max = 2 * r + r ** 2
    assert w_max == Fraction(11, 25) and w_max < Fraction(1, 2)
    # avg(w^2) / eps <= 4 + 4*r + r^2 = 121/25
    w2_coeff = 4 + 4 * r + r ** 2
    assert w2_coeff == Fraction(121, 25)
    # |Z| / (beta*(1-beta)*eps) <= (1/2)*w2_coeff + (1/4)*w2_coeff*(2+r)*r + (5/2)*(w2_coeff^2)*r^2
    z_coeff = (Fraction(1, 2) * w2_coeff
               + Fraction(1, 4) * w2_coeff * (2 + r) * r
               + Fraction(5, 2) * (w2_coeff ** 2) * (r ** 2))
    assert z_coeff < 6
    # |Z| <= (1/4) * 6 * (1/25) = 3/50 < 1/2
    assert Fraction(1, 4) * 6 * (r ** 2) == Fraction(3, 50) < Fraction(1, 2)
    # Total coefficient / beta <= (1/2)*(D + 4/5) + (1/4)*(12/5 + 12*D + 6*D/5 + D/25) + (5/2)*(121/25)^2*D + 9
    # Check for D = 1 (worst case for constant-vs-D ratio) and check slope in D:
    slope_D = Fraction(1, 2) + Fraction(1, 4) * (12 + Fraction(6, 5) + Fraction(1, 25)) + Fraction(5, 2) * (w2_coeff ** 2)
    const_term = Fraction(2, 5) + Fraction(3, 5) + Fraction(9, 1)
    assert slope_D + const_term < 75  # holds for all D >= 1 since slope_D < 75 and slope_D + const_term < 75!
    assert slope_D < 75


def main() -> None:
    audit = ast_audit_self()
    assert audit == (0, 0, 0), f"AST audit failed: {audit}"
    check_1_skewness_sos()
    check_2_octic_concavity_sos()
    check_3_golden_ratio_limit()
    check_4_critical_line_dichotomy()
    certs = check_5_finite_eps_rational_certificates()
    check_6_explicit_remainder_constant()

    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"AST_AUDIT={audit}")
    print("CHECK_1_SKEWNESS_SOS=PASS")
    print("CHECK_2_OCTIC_CONCAVITY_SOS=PASS")
    print("CHECK_3_GOLDEN_RATIO_LIMIT=PASS (u*=3/5, exp(f*)=27/20, exp(Delta_inf)=9/8)")
    print("CHECK_4_CRITICAL_LINE_DICHOTOMY=PASS (d>=11 <=> m>=4 on H_2^m)")
    print(f"CHECK_5_FINITE_EPS_RATIONAL_CERTS=PASS ({len(certs)} dimensions: m={[c['m'] for c in certs]})")
    print("CHECK_6_EXPLICIT_REMAINDER_CONST=PASS (C_{d,beta}=75*beta*(d-1))")
    print(f"SCRIPT_SHA256={digest}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
