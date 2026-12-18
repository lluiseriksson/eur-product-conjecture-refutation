#!/usr/bin/env python3
"""
Layer 2: 50-Digit High-Precision Verifier (mpmath)
==================================================
Computes and verifies all decimal transcendental quantities in Tables 1-2,
finite Shannon (1,1) certificates, finite critical-line (3/2, 3/4) certificates,
and rigorous finite-epsilon non-power-of-two certificates inside Theorem 1(b).
"""

import json
from fractions import Fraction
from pathlib import Path
import mpmath as mp

mp.mp.dps = 50
LN2 = mp.log(2)


def bin_shannon(u: mp.mpf) -> mp.mpf:
    if u <= 0 or u >= 1:
        return mp.mpf(0)
    return -u * mp.log(u) - (1 - u) * mp.log(1 - u)


def bin_renyi(alpha: mp.mpf, u: mp.mpf) -> mp.mpf:
    if alpha == 1:
        return bin_shannon(u)
    if u <= 0 or u >= 1:
        return mp.mpf(0)
    return mp.log(u ** alpha + (1 - u) ** alpha) / (1 - alpha)


def qubit_boundary(alpha: mp.mpf, beta: mp.mpf, h: mp.mpf) -> mp.mpf:
    """Exact single-qubit H_2 lower boundary f_{H_2}^{(alpha,beta)}(h) for h in [0, ln 2]."""
    if h <= 0:
        return LN2
    if h >= LN2:
        return mp.mpf(0)
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(185):
        mid = (lo + hi) / 2
        val = bin_renyi(alpha, (1 + mid) / 2)
        if val > h:
            lo = mid
        else:
            hi = mid
    z = (lo + hi) / 2
    x = mp.sqrt(1 - z * z)
    return bin_renyi(beta, (1 + x) / 2)


def solve_stationary_t(alpha: mp.mpf) -> mp.mpf:
    """Solve exact stationary equation t^(2*alpha - 1) = (1 - t)/(1 + t) on (0, 1) to 50 digits."""
    k = 2 * alpha - 1
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(185):
        mid = (lo + hi) / 2
        # F(t) = t^k - (1-t)/(1+t) is strictly increasing on (0,1), F(0)=-1, F(1)=1
        if mid ** k - (1 - mid) / (1 + mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def two_val_entropy(alpha: mp.mpf, d: int, p0: mp.mpf) -> mp.mpf:
    D = d - 1
    if alpha == 1:
        return bin_shannon(p0) + (1 - p0) * mp.log(D)
    return mp.log(p0 ** alpha + (mp.mpf(D) ** (1 - alpha)) * ((1 - p0) ** alpha)) / (1 - alpha)


def sym_entropies(alpha: mp.mpf, beta: mp.mpf, d: int, eps: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    D = d - 1
    hp = two_val_entropy(alpha, d, 1 - eps)
    q0 = (mp.sqrt(1 - eps) + mp.sqrt(D * eps)) ** 2 / d
    hq = two_val_entropy(beta, d, q0)
    return hp, hq


def main() -> None:
    results: dict = {}

    # 1. Golden-ratio limit at (2, 2/3)
    h_star_2 = mp.log(mp.mpf(5) / 3)
    f_star_2 = mp.log(mp.mpf(27) / 20)
    delta_inf_2 = mp.log(mp.mpf(9) / 8)
    assert abs(qubit_boundary(mp.mpf(2), mp.mpf(2) / 3, h_star_2) - f_star_2) < mp.mpf("1e-45")
    assert abs((f_star_2 + h_star_2 - LN2) - delta_inf_2) < mp.mpf("1e-45")
    results["golden_ratio"] = {
        "h_star": mp.nstr(h_star_2, 20),
        "f_star": mp.nstr(f_star_2, 20),
        "Delta_inf_nats": mp.nstr(delta_inf_2, 20),
        "Delta_inf_bits": mp.nstr(delta_inf_2 / LN2, 20),
    }

    # 2. Table 1: (alpha, beta) = (2, 2/3) integer-amplitude certificates on H_2^{otimes m}
    print("=== TABLE 1: (alpha, beta) = (2, 2/3) INTEGER-AMPLITUDE CERTIFICATES ===")
    t1_cases = [(2, 7), (3, 9), (4, 11), (5, 14), (6, 19), (8, 34)]
    table1 = []
    for m, k in t1_cases:
        d = 1 << m
        D = d - 1
        N = k * k + D
        eps = mp.mpf(D) / N
        hp, hq_ent = sym_entropies(mp.mpf(2), mp.mpf(2) / 3, d, eps)
        assert hp < LN2
        hq_prod = (m - 1) * LN2 + qubit_boundary(mp.mpf(2), mp.mpf(2) / 3, hp)
        gap = hq_ent - hq_prod
        assert gap < 0
        row = {
            "m": m,
            "d": d,
            "k": k,
            "N": N,
            "H2_p": mp.nstr(hp, 20),
            "H23_ent": mp.nstr(hq_ent, 20),
            "H23_prod": mp.nstr(hq_prod, 20),
            "gap": mp.nstr(gap, 20),
        }
        table1.append(row)
        print(f"  m={m} (d={d:3d}), k={k:2d}, N={N:4d}: H2(p)={mp.nstr(hp,10)}, gap={mp.nstr(gap,10)}")
    results["table1"] = table1

    # 3. Table 2: Asymptotic MU collapse across dual pairs INCLUDING Shannon (1,1)
    print("\n=== TABLE 2: ASYMPTOTIC COLLAPSE & PRODUCT FLOOR ACROSS DUAL PAIRS ===")
    t2_alphas = [
        Fraction(1, 1),
        Fraction(11, 10),
        Fraction(5, 4),
        Fraction(7, 5),
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(3, 1),
    ]
    proved_concave_alphas = {Fraction(1, 1), Fraction(3, 2), Fraction(2, 1)}
    table2 = []
    for a_frac in t2_alphas:
        b_frac = Fraction(a_frac, 2 * a_frac - 1)
        slope0_frac = Fraction(1, 2 * a_frac - 1)
        a = mp.mpf(a_frac.numerator) / a_frac.denominator
        b = mp.mpf(b_frac.numerator) / b_frac.denominator

        # Exact stationary point via t^(2a-1) = (1-t)/(1+t), z=(1-t^2)/(1+t^2), x=2t/(1+t^2)
        t_opt = solve_stationary_t(a)
        z_opt = (1 - t_opt * t_opt) / (1 + t_opt * t_opt)
        x_opt = 2 * t_opt / (1 + t_opt * t_opt)
        h_opt = bin_renyi(a, (1 + z_opt) / 2)
        f_opt = bin_renyi(b, (1 + x_opt) / 2)
        delta_inf = f_opt + h_opt - LN2
        assert delta_inf > 0
        if a_frac == Fraction(2, 1):
            assert abs(delta_inf - delta_inf_2) < mp.mpf("1e-45")
        if a_frac == Fraction(1, 1):
            # Exact check: theta = pi/4, z = x = 1/sqrt(2)
            assert abs(z_opt - 1 / mp.sqrt(2)) < mp.mpf("1e-45")

        # Evaluate entangled excess at m=50 (for alpha > 1) and m=64 (for alpha = 1)
        if a_frac == Fraction(1, 1):
            m_eval = 64
            d_eval = 1 << m_eval
            eps_eval = mp.mpf(1) / 128
            hp_eval, hq_eval = sym_entropies(a, b, d_eval, eps_eval)
            mu_exc = hp_eval + hq_eval - m_eval * LN2
            # Exact concave product excess at H1(p) = hp_eval: f_{H2}^{(1,1)}(hp_eval) + hp_eval - ln 2
            exact_prod_exc = qubit_boundary(a, b, hp_eval) + hp_eval - LN2
            c_floor_val = (delta_inf / h_opt) * hp_eval
            assert mu_exc < c_floor_val < exact_prod_exc
            floor_is_exact = True
        else:
            m_eval = 50
            d_eval = 1 << m_eval
            eps_star = 1 - mp.exp(-((a - 1) / a) * h_opt)
            hp_eval, hq_eval = sym_entropies(a, b, d_eval, eps_star)
            assert hp_eval < h_opt
            mu_exc = hp_eval + hq_eval - m_eval * LN2
            if a_frac in proved_concave_alphas:
                # By proved strict concavity of f_{H2}^{(a,b)}, delta(t)/t is strictly decreasing on (0, h_opt]
                c_val = delta_inf / h_opt
                floor_is_exact = True
            else:
                # Dense 200-point numerical evaluation (explicitly marked non-certified in metadata)
                c_val = min(
                    (qubit_boundary(a, b, h_opt * j / 200) + h_opt * j / 200 - LN2) / (h_opt * j / 200)
                    for j in range(1, 201)
                )
                floor_is_exact = False
            c_floor_val = c_val * hp_eval
            assert mu_exc < c_floor_val

        row = {
            "alpha": f"{a_frac.numerator}/{a_frac.denominator}" if a_frac.denominator != 1 else str(a_frac.numerator),
            "beta": f"{b_frac.numerator}/{b_frac.denominator}" if b_frac.denominator != 1 else str(b_frac.numerator),
            "slope0": f"{slope0_frac.numerator}/{slope0_frac.denominator}" if slope0_frac.denominator != 1 else str(slope0_frac.numerator),
            "h_opt": mp.nstr(h_opt, 20),
            "Delta_inf": mp.nstr(delta_inf, 20),
            "m_eval": m_eval,
            "mu_excess": mp.nstr(mu_exc, 20),
            "floor_val": mp.nstr(c_floor_val, 20),
            "floor_is_exact": floor_is_exact,
        }
        table2.append(row)
        tag = "EXACT" if floor_is_exact else "NUM200"
        print(f"  a={row['alpha']:>5s}, b={row['beta']:>5s}, m={m_eval}: h*={mp.nstr(h_opt,8)}, Delta_inf={mp.nstr(delta_inf,10)}, MU_exc={mp.nstr(mu_exc,6)} < floor({tag})={mp.nstr(c_floor_val,8)}")
    results["table2"] = table2

    # 4. Critical-line (3/2, 3/4) rigorous finite certificates (justified by Theorem 3(b) strict concavity)
    print("\n=== CRITICAL LINE (3/2, 3/4) RIGOROUS FINITE CERTIFICATES ===")
    crit_cases = [(4, 60), (5, 39), (6, 39), (8, 58)]
    crit_out = []
    for m, k in crit_cases:
        d = 1 << m
        D = d - 1
        N = k * k + D
        eps = mp.mpf(D) / N
        hp, hq_ent = sym_entropies(mp.mpf(3) / 2, mp.mpf(3) / 4, d, eps)
        hq_prod = (m - 1) * LN2 + qubit_boundary(mp.mpf(3) / 2, mp.mpf(3) / 4, hp)
        gap = hq_ent - hq_prod
        assert gap < 0
        crit_out.append({"m": m, "d": d, "k": k, "H15_p": mp.nstr(hp, 20), "gap": mp.nstr(gap, 20)})
        print(f"  m={m} (d={d:3d}), k={k:2d}: H_1.5(p)={mp.nstr(hp,10)}, gap={mp.nstr(gap,10)}")
    results["critical_line"] = crit_out

    # 5. Shannon (1,1) rigorous finite certificates (justified by Theorem 3(c) strict concavity)
    print("\n=== SHANNON (1, 1) RIGOROUS FINITE CERTIFICATES ===")
    shannon_cases = [(21, 1, 256), (24, 1, 256), (32, 3, 512), (48, 3, 512), (64, 1, 128)]
    shannon_out = []
    for m, num, den in shannon_cases:
        d = 1 << m
        eps = mp.mpf(num) / den
        hp, hq_ent = sym_entropies(mp.mpf(1), mp.mpf(1), d, eps)
        assert hp < LN2
        hq_prod = (m - 1) * LN2 + qubit_boundary(mp.mpf(1), mp.mpf(1), hp)
        gap = hq_ent - hq_prod
        assert gap < 0
        shannon_out.append({
            "m": m,
            "eps": f"{num}/{den}",
            "H1_p": mp.nstr(hp, 20),
            "H1_q_ent": mp.nstr(hq_ent, 20),
            "H1_q_prod": mp.nstr(hq_prod, 20),
            "gap": mp.nstr(gap, 20),
        })
        print(f"  m={m:2d}, eps={num}/{den}: H1(p)={mp.nstr(hp,10)}, H1(q_ent)={mp.nstr(hq_ent,12)}, prod={mp.nstr(hq_prod,12)}, gap={mp.nstr(gap,10)}")
    results["shannon_certs"] = shannon_out

    # 6. Rigorous finite-epsilon non-power-of-two bipartite certificates inside Theorem 1(b)
    print("\n=== NON-POWER-OF-TWO RIGOROUS FINITE-EPS CERTIFICATES (Theorem 1(b) + Lemma 2(a)) ===")
    non_pow2 = []
    for d1, d2 in [(2, 3), (3, 3), (2, 5), (3, 4), (4, 5)]:
        d = d1 * d2
        D = d - 1
        kd = (d - 2) / mp.sqrt(D)
        kp = max((d1 - 2) / mp.sqrt(d1 - 1), (d2 - 2) / mp.sqrt(d2 - 1))
        assert kd > kp
        eps = mp.mpf("1e-8")
        hp, hq_ent = sym_entropies(mp.mpf(2), mp.mpf(2) / 3, d, eps)
        assert hp <= mp.mpf(1) / (25 * D)
        E = hp / 2 + mp.mpf(3) / 2 * hp * hp
        hq_prod_lb = mp.log(d) - mp.mpf(4) / 3 * E - mp.mpf(4) / 27 * kp * (E ** (mp.mpf(3) / 2)) - 50 * D * (E ** 2)
        gap_rigorous = hq_ent - hq_prod_lb
        assert gap_rigorous < 0
        non_pow2.append({
            "d1": d1, "d2": d2, "d": d,
            "kappa_d": mp.nstr(kd, 15),
            "kappa_prod": mp.nstr(kp, 15),
            "eps": "1e-8",
            "rigorous_gap": mp.nstr(gap_rigorous, 12),
        })
        print(f"  ({d1}x{d2}={d:2d}) eps=1e-8: kappa(d)={mp.nstr(kd,8)} > kp={mp.nstr(kp,8)}, hq_ent - Thm1b_LB = {mp.nstr(gap_rigorous,8)}")
    results["non_power_of_two"] = non_pow2

    out_path = Path(__file__).resolve().parent / "hp_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nHP_ALL_PASS")


if __name__ == "__main__":
    main()
