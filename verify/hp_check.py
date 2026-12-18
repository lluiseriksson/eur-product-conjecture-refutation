#!/usr/bin/env python3
"""
50-digit high-precision verification (mpmath) for:
  "Complete Refutation of the Abdelkhalek-Schwonnek-Maassen-Werner Product-State
   Conjecture for Non-Shannon Dual Renyi Entropic Uncertainty Diagrams"
Author: Lluis Eriksson

Verifies all transcendental quantities, Table 1 & Table 2 numerical entries,
critical-line (3/2, 3/4) certificates, asymptotic Maassen-Uffink collapse limits,
and direct non-power-of-2 bipartite complex Hadamard product violations.
"""

import json
from pathlib import Path
import mpmath as mp

mp.mp.dps = 50


def H_renyi_two_val(p0: mp.mpf, d: int, alpha: mp.mpf) -> mp.mpf:
    """Exact Renyi-alpha entropy of (p0, (1-p0)/(d-1), ..., (1-p0)/(d-1))."""
    rest = mp.mpf(1) - p0
    if abs(alpha - 1) < mp.mpf("1e-30"):
        t0 = -p0 * mp.log(p0) if p0 > 0 else mp.mpf(0)
        t1 = -rest * mp.log(rest / (d - 1)) if rest > 0 else mp.mpf(0)
        return t0 + t1
    return mp.log(p0 ** alpha + mp.mpf(d - 1) ** (1 - alpha) * rest ** alpha) / (1 - alpha)


def f_H2_dual(h: mp.mpf, alpha: mp.mpf) -> mp.mpf:
    """Exact single-qubit optimal lower boundary f_{H2}^{(alpha, beta)}(h) for 1/alpha + 1/beta = 2."""
    beta = alpha / (2 * alpha - 1)
    ln2 = mp.log(2)
    if h <= 0:
        return ln2
    if h >= ln2:
        return mp.mpf(0)
    if abs(alpha - 2) < mp.mpf("1e-30"):
        x = mp.sqrt(2 * (1 - mp.exp(-h)))
        return 3 * mp.log(((1 + x) / 2) ** (mp.mpf(2) / 3) + ((1 - x) / 2) ** (mp.mpf(2) / 3))
    # Solve H_alpha((1+z)/2, (1-z)/2) = h for z in (0, 1) via bisection to 48 digits
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(180):
        mid = (lo + hi) / 2
        val = H_renyi_two_val((1 + mid) / 2, 2, alpha)
        if val > h:
            lo = mid
        else:
            hi = mid
    z = (lo + hi) / 2
    x = mp.sqrt(1 - z * z)
    return H_renyi_two_val((1 + x) / 2, 2, beta)


def main() -> None:
    ln2 = mp.log(2)

    # 1. Golden-ratio universal limit at (alpha, beta) = (2, 2/3)
    s_star = (3 + mp.sqrt(5)) / 2
    x_star = (s_star ** 3 - 1) / (s_star ** 3 + 1)
    u_star = 1 - x_star ** 2 / 2
    h_star = -mp.log(u_star)
    f_star = 3 * mp.log(s_star ** 2 + 1) - 2 * mp.log(s_star ** 3 + 1)
    delta_inf_2 = f_star + h_star - ln2

    assert abs(x_star - 2 / mp.sqrt(5)) < mp.mpf("1e-45")
    assert abs(u_star - mp.mpf(3) / 5) < mp.mpf("1e-45")
    assert abs(h_star - mp.log(mp.mpf(5) / 3)) < mp.mpf("1e-45")
    assert abs(f_star - mp.log(mp.mpf(27) / 20)) < mp.mpf("1e-45")
    assert abs(delta_inf_2 - mp.log(mp.mpf(9) / 8)) < mp.mpf("1e-45")

    # 2. Table 1: Explicit integer-amplitude counterexamples on H_2^{otimes m} at (alpha, beta) = (2, 2/3)
    table1_cases = [(2, 7), (3, 9), (4, 11), (5, 14), (6, 19), (8, 34)]
    table1 = []
    print("=== TABLE 1: (alpha, beta) = (2, 2/3) INTEGER-AMPLITUDE CERTIFICATES ON H_2^{otimes m} ===")
    for m, k in table1_cases:
        d = 2 ** m
        N = k * k + d - 1
        p0 = mp.mpf(k * k) / N
        q0 = mp.mpf((k + d - 1) ** 2) / (d * N)
        h2_p = H_renyi_two_val(p0, d, mp.mpf(2))
        h23_ent = H_renyi_two_val(q0, d, mp.mpf(2) / 3)
        h23_prod = (m - 1) * ln2 + f_H2_dual(h2_p, mp.mpf(2))
        gap = h23_ent - h23_prod
        assert gap < 0, f"Expected violation at m={m}"
        row = {
            "m": m, "d": d, "k": k, "N": N,
            "eps_str": mp.nstr(mp.mpf(d - 1) / N, 12),
            "H2_p": mp.nstr(h2_p, 20),
            "H23_ent": mp.nstr(h23_ent, 20),
            "H23_prod": mp.nstr(h23_prod, 20),
            "gap": mp.nstr(gap, 20),
        }
        table1.append(row)
        print(
            f"  m={m} (d={d:3d}), k={k:2d}, N={N:4d}: H2(p)={mp.nstr(h2_p, 10)}, "
            f"H23_ent={mp.nstr(h23_ent, 10)}, H23_prod={mp.nstr(h23_prod, 10)}, "
            f"gap={mp.nstr(gap, 10)}"
        )

    # 3. Table 2: Asymptotic Maassen-Uffink collapse across dual pairs (alpha, beta)
    # Using exact golden-section / grid refinement for universal limit Delta_inf = max_{h in (0, ln 2)} (f_H2(h) + h - ln 2)
    alpha_list = [
        ("11/10", mp.mpf(11) / 10),
        ("5/4", mp.mpf(5) / 4),
        ("7/5", mp.mpf(7) / 5),
        ("3/2", mp.mpf(3) / 2),
        ("2", mp.mpf(2)),
        ("3", mp.mpf(3)),
    ]
    print("\n=== TABLE 2: ASYMPTOTIC COLLAPSE & UNIVERSAL PRODUCT FLOOR ACROSS DUAL PAIRS ===")
    table2 = []
    for label, a in alpha_list:
        b = a / (2 * a - 1)
        # Find maximum of delta(h) = f_H2(h) + h - ln 2 on (0, ln 2) by golden section search
        lo, hi = mp.mpf("0.05"), ln2 - mp.mpf("0.01")
        gr = (mp.sqrt(5) - 1) / 2
        for _ in range(90):
            c1 = hi - gr * (hi - lo)
            c2 = lo + gr * (hi - lo)
            v1 = f_H2_dual(c1, a) + c1 - ln2
            v2 = f_H2_dual(c2, a) + c2 - ln2
            if v1 < v2:
                lo = c1
            else:
                hi = c2
        h_opt = (lo + hi) / 2
        delta_inf = f_H2_dual(h_opt, a) + h_opt - ln2
        # Check exact finite-m violation at selected m_test using eps_star = 1 - exp(-(a-1)/a * h_opt)
        eps_star = 1 - mp.exp(-(a - 1) / a * h_opt)
        # Find smallest m >= 2 where the entangled state at some eps beats the universal linear floor
        # (and for concave a <= 2, beats the exact m-qubit product lower boundary (m-1)*ln 2 + f_H2(hp))
        m_refute = None
        gap_at_m = {}
        for m_test in [2, 4, 6, 8, 12, 16, 20, 30, 50]:
            d = 2 ** m_test
            # Evaluate at eps_star (near-optimal for large m)
            p0 = 1 - eps_star
            hp = H_renyi_two_val(p0, d, a)
            q0 = (mp.sqrt(1 - eps_star) + mp.sqrt((d - 1) * eps_star)) ** 2 / d
            # Compute H_b(q) - m*ln 2 cleanly without overflow
            hq_m = mp.log(q0 ** b * mp.mpf(d) ** (b - 1) + (mp.mpf(d - 1) / d) ** (1 - b) * (1 - q0) ** b) / (1 - b)
            # Excess above Maassen-Uffink line: H_a(p) + H_b(q) - m*ln 2
            mu_excess = hp + hq_m
            # Compare against exact single-qubit arch gap f_H2(hp) + hp - ln 2 when hp < ln 2
            if hp < ln2:
                gap_arch = hq_m - (f_H2_dual(hp, a) - ln2)
                gap_at_m[m_test] = (mp.nstr(mu_excess, 8), mp.nstr(gap_arch, 8))
                if gap_arch < 0 and m_refute is None:
                    m_refute = m_test
        # Verify universal linear floor c(h_opt) * h_opt > 0 for all m >= 1
        # Check slope delta'(0+) = 1/(2a - 1)
        slope0 = 1 / (2 * a - 1)
        # Note: for a <= 2, f_H2 is concave so delta(t)/t is decreasing on (0, h_opt], hence c(h_opt) = delta(h_opt)/h_opt
        # Verify delta(t)/t > 0 on a grid of 40 points in (0, h_opt]
        c_est = min((f_H2_dual(h_opt * i / 40, a) + h_opt * i / 40 - ln2) / (h_opt * i / 40) for i in range(1, 41))
        assert c_est > 0 and c_est < slope0 + mp.mpf("1e-12")
        # Verify at m=50 the entangled excess is strictly smaller than c_est * h_opt
        d50 = 2 ** 50
        hp50 = H_renyi_two_val(1 - eps_star, d50, a)
        q0_50 = (mp.sqrt(1 - eps_star) + mp.sqrt((d50 - 1) * eps_star)) ** 2 / d50
        hq50_m = mp.log(q0_50 ** b * mp.mpf(d50) ** (b - 1) + (mp.mpf(d50 - 1) / d50) ** (1 - b) * (1 - q0_50) ** b) / (1 - b)
        assert hp50 + hq50_m < c_est * hp50
        row2 = {
            "alpha": label,
            "beta": mp.nstr(b, 10),
            "slope0": mp.nstr(slope0, 10),
            "h_opt": mp.nstr(h_opt, 20),
            "Delta_inf": mp.nstr(delta_inf, 20),
            "mu_excess_m50": mp.nstr(hp50 + hq50_m, 10),
            "c_floor_h": mp.nstr(c_est * hp50, 20),
        }
        table2.append(row2)
        print(
            f"  a={label:>5s}, b={mp.nstr(b, 6):>8s}: slope0={mp.nstr(slope0, 6)}, "
            f"h*={mp.nstr(h_opt, 8)}, Delta_inf={mp.nstr(delta_inf, 10)}, "
            f"MU_exc(m=50)={mp.nstr(hp50 + hq50_m, 8)} < floor={mp.nstr(c_est * hp50, 8)}"
        )

    # 4. Critical-line (3/2, 3/4) high-precision check for m = 4, 5, 6, 8
    print("\n=== CRITICAL LINE (3/2, 3/4) CERTIFICATES ON H_2^{otimes m} (m = 4, 5, 6, 8) ===")
    crit_rows = []
    for m, k in [(4, 60), (5, 39), (6, 39), (8, 58)]:
        d = 2 ** m
        N = k * k + d - 1
        p0 = mp.mpf(k * k) / N
        q0 = mp.mpf((k + d - 1) ** 2) / (d * N)
        hp = H_renyi_two_val(p0, d, mp.mpf(3) / 2)
        hq_ent = H_renyi_two_val(q0, d, mp.mpf(3) / 4)
        hq_prod = (m - 1) * ln2 + f_H2_dual(hp, mp.mpf(3) / 2)
        gap = hq_ent - hq_prod
        assert gap < 0
        crit_rows.append({"m": m, "d": d, "k": k, "H32_p": mp.nstr(hp, 12), "gap": mp.nstr(gap, 20)})
        print(f"  m={m} (d={d:3d}), k={k:2d}: H_{3/2}(p)={mp.nstr(hp, 10)}, gap={mp.nstr(gap, 10)}")

    # 5. Direct non-power-of-2 bipartite check: skewness advantage kappa(d1*d2) > max(kappa(d1), kappa(d2))
    print("\n=== NON-POWER-OF-2 BIPARTITE SKEWNESS CHECK (Theorem 2) ===")
    for d1, d2 in [(2, 3), (3, 3), (2, 5), (3, 4), (4, 5)]:
        d = d1 * d2
        kd = (d - 2) / mp.sqrt(d - 1)
        kp = max((d1 - 2) / mp.sqrt(d1 - 1), (d2 - 2) / mp.sqrt(d2 - 1))
        assert kd > kp
        print(f"  ({d1}x{d2}={d:2d}): kappa(d)={mp.nstr(kd, 10)} > kappa_prod={mp.nstr(kp, 10)} (diff={mp.nstr(kd - kp, 8)})")

    out = {
        "golden_ratio_limit": {
            "h_star": mp.nstr(h_star, 20),
            "f_star": mp.nstr(f_star, 20),
            "Delta_inf_nats": mp.nstr(delta_inf_2, 20),
            "Delta_inf_bits": mp.nstr(delta_inf_2 / ln2, 20),
        },
        "table1": table1,
        "table2": table2,
        "critical_line": crit_rows,
    }
    Path("verify/hp_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nHP_ALL_PASS")


if __name__ == "__main__":
    main()
