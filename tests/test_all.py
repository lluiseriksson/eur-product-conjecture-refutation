#!/usr/bin/env python3
"""
Layer 3: Adversarial and Manuscript-Parity Test Suite (pytest -v -W error)
==========================================================================
"""

import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import mpmath as mp

REPO = Path(__file__).resolve().parent.parent


def renyi(alpha: float, p: np.ndarray) -> float:
    p = p[p > 0]
    if abs(alpha - 1.0) < 1e-12:
        return float(-np.sum(p * np.log(p)))
    return float(np.log(np.sum(p ** alpha)) / (1.0 - alpha))


def f_qubit_2_23(h: float) -> float:
    if h <= 0.0:
        return float(np.log(2.0))
    if h >= np.log(2.0):
        return 0.0
    x = np.sqrt(max(0.0, 2.0 * (1.0 - np.exp(-h))))
    return float(3.0 * np.log(((1.0 + x) / 2.0) ** (2.0 / 3.0) + ((1.0 - x) / 2.0) ** (2.0 / 3.0)))


def test_layer1_zero_float() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO / "verify" / "verify_zero_float.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "AST_AUDIT=(0, 0, 0)" in res.stdout
    assert "CHECK_7_CRITICAL_LINE_CONCAVITY_P10=PASS" in res.stdout
    assert "CHECK_8_SHANNON_EXACT_INT_CERT=PASS" in res.stdout
    assert "ZERO_FLOAT_ALL_PASS" in res.stdout


def test_layer2_hp_check() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO / "verify" / "hp_check.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "HP_ALL_PASS" in res.stdout


def test_theorem1_explicit_mixed_state_lower_bound() -> None:
    """Test Theorem 1(b) explicit mixed-state bound on 4000 random density matrices."""
    rng = np.random.default_rng(20261218)
    checked = 0
    for d in (2, 3, 4, 5):
        D = d - 1
        j = np.arange(d)[:, None]
        k = np.arange(d)[None, :]
        U = np.exp(2j * np.pi * j * k / d) / np.sqrt(d)
        kappa_d = (d - 2) / np.sqrt(D)
        eps_max = 1.0 / (25.0 * D)
        for beta in (0.55, 2.0 / 3.0, 0.75, 0.9):
            for _ in range(250):
                eps = rng.uniform(1e-6, eps_max)
                # Build random valid density matrix [[1-eps, v*], [v, B]] with v v* <= (1-eps) B
                G = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
                B = G @ G.conj().T
                B = B * (eps / np.trace(B).real)
                eigvals, eigvecs = np.linalg.eigh(B)
                B_half = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.conj().T
                w = rng.normal(size=D) + 1j * rng.normal(size=D)
                w = w / np.linalg.norm(w) * rng.uniform(0.0, 1.0)
                v = np.sqrt(1.0 - eps) * (B_half @ w)
                rho = np.zeros((d, d), dtype=complex)
                rho[0, 0] = 1.0 - eps
                rho[1:, 0] = v
                rho[0, 1:] = v.conj()
                rho[1:, 1:] = B
                q = np.real(np.diag(U @ rho @ U.conj().T))
                hq = renyi(beta, q)
                lb = (
                    np.log(d)
                    - 2.0 * beta * eps
                    - (2.0 * beta * (2.0 * beta - 1.0) / 3.0) * kappa_d * (eps ** 1.5)
                    - 75.0 * beta * D * (eps ** 2)
                )
                assert hq >= lb - 1e-12
                checked += 1
    assert checked == 4000


def test_theorem4_product_states_never_violate_H2xH2() -> None:
    """Test 2500 random PURE product states (r=1) + 2500 random MIXED product states (r=U^{1/3}) on H_2 x H_2."""
    rng = np.random.default_rng(150900398)
    ln2 = float(np.log(2.0))

    def check_pair(r1: float, r2: float) -> None:
        v1 = rng.normal(size=3)
        v1 = (v1 / np.linalg.norm(v1)) * r1
        v2 = rng.normal(size=3)
        v2 = (v2 / np.linalg.norm(v2)) * r2
        h1 = renyi(2.0, np.array([(1.0 + v1[2]) / 2.0, (1.0 - v1[2]) / 2.0]))
        h2 = renyi(2.0, np.array([(1.0 + v2[2]) / 2.0, (1.0 - v2[2]) / 2.0]))
        q1 = renyi(2.0 / 3.0, np.array([(1.0 + v1[0]) / 2.0, (1.0 - v1[0]) / 2.0]))
        q2 = renyi(2.0 / 3.0, np.array([(1.0 + v2[0]) / 2.0, (1.0 - v2[0]) / 2.0]))
        h = h1 + h2
        if h < ln2:
            lb = ln2 + f_qubit_2_23(h)
        else:
            lb = f_qubit_2_23(h - ln2)
        assert q1 + q2 >= lb - 1e-12

    # 2500 pure product states (r1 = r2 = 1)
    for _ in range(2500):
        check_pair(1.0, 1.0)
    # 2500 mixed product states (interior of Bloch ball, r = U^{1/3})
    for _ in range(2500):
        check_pair(float(rng.uniform(0.0, 1.0) ** (1.0 / 3.0)), float(rng.uniform(0.0, 1.0) ** (1.0 / 3.0)))


def test_shannon_and_critical_line_certificates_and_controls() -> None:
    """Verify positive finite Shannon (1,1) violations and qualified small-m controls."""
    mp.mp.dps = 50
    ln2 = mp.log(2)

    def b_sh(u: mp.mpf) -> mp.mpf:
        return -u * mp.log(u) - (1 - u) * mp.log(1 - u)

    def f_sh(h: mp.mpf) -> mp.mpf:
        lo, hi = mp.mpf(0), mp.mpf(1)
        for _ in range(180):
            mid = (lo + hi) / 2
            if b_sh((1 + mid) / 2) > h:
                lo = mid
            else:
                hi = mid
        z = (lo + hi) / 2
        return b_sh((1 + mp.sqrt(1 - z * z)) / 2)

    # Positive finite Shannon (1,1) certificates (m=24 and m=64)
    for m, eps in [(24, mp.mpf(1) / 256), (64, mp.mpf(1) / 128)]:
        d = 1 << m
        D = d - 1
        hp = b_sh(eps) + eps * mp.log(D)
        q0 = (mp.sqrt(1 - eps) + mp.sqrt(D * eps)) ** 2 / d
        hq = b_sh(q0) + (1 - q0) * mp.log(D)
        prod_lb = (m - 1) * ln2 + f_sh(hp)
        assert hq < prod_lb

    # Qualified small-m negative control for Shannon (1,1) on m in {2,3,4,6} over tested grid
    for m in (2, 3, 4, 6):
        d = 1 << m
        D = d - 1
        for eps_f in (0.001, 0.01, 0.03, 0.05):
            eps = mp.mpf(str(eps_f))
            hp = b_sh(eps) + eps * mp.log(D)
            if hp >= ln2:
                continue
            q0 = (mp.sqrt(1 - eps) + mp.sqrt(D * eps)) ** 2 / d
            hq = b_sh(q0) + (1 - q0) * mp.log(D)
            assert hq > (m - 1) * ln2 + f_sh(hp)

    # Qualified small-eps negative control at critical line (3/2, 3/4) for m in {2, 3}
    for m in (2, 3):
        d = 1 << m
        D = d - 1
        eps = mp.mpf("1e-4")
        hp = -2 * mp.log((1 - eps) ** (mp.mpf(3) / 2) + (mp.mpf(D) ** (mp.mpf(-1) / 2)) * (eps ** (mp.mpf(3) / 2)))
        q0 = (mp.sqrt(1 - eps) + mp.sqrt(D * eps)) ** 2 / d
        hq = 4 * mp.log(q0 ** (mp.mpf(3) / 4) + (mp.mpf(D) ** (mp.mpf(1) / 4)) * ((1 - q0) ** (mp.mpf(3) / 4)))
        # Match single-qubit boundary at H_{3/2}(p) = hp
        lo, hi = mp.mpf(0), mp.mpf(1)
        for _ in range(180):
            mid = (lo + hi) / 2
            val = -2 * mp.log(((1 + mid) / 2) ** (mp.mpf(3) / 2) + ((1 - mid) / 2) ** (mp.mpf(3) / 2))
            if val > hp:
                lo = mid
            else:
                hi = mid
        z = (lo + hi) / 2
        x = mp.sqrt(1 - z * z)
        f_crit = 4 * mp.log(((1 + x) / 2) ** (mp.mpf(3) / 4) + ((1 - x) / 2) ** (mp.mpf(3) / 4))
        assert hq > (m - 1) * ln2 + f_crit


def test_bipartite_non_power_of_two_rigorous_finite_violation() -> None:
    """Verify U_{d1}^F x U_{d2}^F exact distributions AND rigorous Theorem 1(b) finite-eps violations."""
    def dft(n: int) -> np.ndarray:
        j = np.arange(n)[:, None]
        k = np.arange(n)[None, :]
        return np.exp(2j * np.pi * j * k / n) / np.sqrt(n)

    mp.mp.dps = 50
    for d1, d2 in ((2, 3), (3, 3)):
        d = d1 * d2
        D = d - 1
        # Matrix-level check of Lemma 1 exact distributions at eps = 0.02
        U = np.kron(dft(d1), dft(d2))
        assert np.allclose(U @ U.conj().T, np.eye(d), atol=1e-13)
        eps_m = 0.02
        psi = np.full(d, np.sqrt(eps_m / D), dtype=complex)
        psi[0] = np.sqrt(1.0 - eps_m)
        q_mat = np.abs(U @ psi) ** 2
        q0_th = (np.sqrt(1.0 - eps_m) + np.sqrt(D * eps_m)) ** 2 / d
        assert abs(q_mat[0] - q0_th) < 1e-14
        assert np.allclose(q_mat[1:], (1.0 - q0_th) / D, atol=1e-14)

        # Rigorous finite-epsilon certificate inside Theorem 1(b) admissible range eps <= 1/(25*(d-1)):
        eps = mp.mpf("1e-8")
        assert eps <= mp.mpf(1) / (25 * D)
        hp = -mp.log((1 - eps) ** 2 + (eps ** 2) / D)
        assert hp <= mp.mpf(1) / (25 * D)
        q0 = (mp.sqrt(1 - eps) + mp.sqrt(D * eps)) ** 2 / d
        hq_ent = 3 * mp.log(q0 ** (mp.mpf(2) / 3) + (mp.mpf(D) ** (mp.mpf(1) / 3)) * ((1 - q0) ** (mp.mpf(2) / 3)))
        kp = max((d1 - 2) / mp.sqrt(d1 - 1), (d2 - 2) / mp.sqrt(d2 - 1))
        E = hp / 2 + mp.mpf(3) / 2 * hp * hp
        hq_prod_lb = mp.log(d) - mp.mpf(4) / 3 * E - mp.mpf(4) / 27 * kp * (E ** (mp.mpf(3) / 2)) - 50 * D * (E ** 2)
        assert hq_ent < hq_prod_lb


def test_manuscript_table_digit_parity() -> None:
    """Automatically assert 100% digit-for-digit parity of paper/main.tex Tables 1-2 with verify/hp_results.json."""
    tex = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
    hp = json.loads((REPO / "verify" / "hp_results.json").read_text(encoding="utf-8"))

    t1_rows = re.findall(
        r"\$(\d+)\$\s*&\s*\$(\d+)\$\s*&\s*\$(\d+)\$\s*&\s*\$(\d+)\$\s*&\s*\$([0-9.]+)\$\s*&\s*\$([0-9.]+)\$\s*&\s*\$([0-9.]+)\$\s*&\s*\$(-[0-9.]+)\$",
        tex,
    )
    assert len(t1_rows) == len(hp["table1"]), f"Table 1 row count mismatch: {len(t1_rows)}"
    for row, ref in zip(t1_rows, hp["table1"]):
        m, d, k, N, h2p, h23e, h23p, gap = row
        assert int(m) == ref["m"] and int(d) == ref["d"] and int(k) == ref["k"] and int(N) == ref["N"]
        assert h2p == f"{float(ref['H2_p']):.10f}"
        assert h23e == f"{float(ref['H23_ent']):.10f}"
        assert h23p == f"{float(ref['H23_prod']):.10f}"
        assert gap == f"{float(ref['gap']):.10f}"

    t2_rows = re.findall(
        r"\$([0-9/]+)\$\s*&\s*\$([0-9/]+)\$\s*&\s*\$([0-9/]+)\$\s*&\s*\$([0-9.]+)\$\s*&\s*\$([0-9.]+)\$\s*&\s*\$(\d+)\$\s*&\s*\$([0-9.]+)\s*\\times\s*10\^\{(-\d+)\}\$\s*&\s*\$([0-9.]+)(?:\^\\dagger)?\$",
        tex,
    )
    assert len(t2_rows) == len(hp["table2"]), f"Table 2 row count mismatch: {len(t2_rows)}"
    for row, ref in zip(t2_rows, hp["table2"]):
        a, b, sl, hs, di, m_ev, mu_m, mu_e, fl = row
        assert a == ref["alpha"] and b == ref["beta"] and sl == ref["slope0"] and int(m_ev) == ref["m_eval"]
        assert hs == f"{float(ref['h_opt']):.8f}"
        assert di == f"{float(ref['Delta_inf']):.10f}"
        assert fl == f"{float(ref['floor_val']):.8f}"
        s_ref = f"{float(ref['mu_excess']):.5e}"
        m_ref, e_ref = s_ref.split("e")
        assert mu_m == m_ref and int(mu_e) == int(e_ref)
