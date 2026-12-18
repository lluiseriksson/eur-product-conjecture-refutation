"""
Adversarial and structural pytest suite for:
  "Complete Refutation of the Abdelkhalek-Schwonnek-Maassen-Werner Product-State
   Conjecture for Non-Shannon Dual Renyi Entropic Uncertainty Diagrams"
Author: Lluis Eriksson
"""

import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def H_renyi(p: np.ndarray, alpha: float) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 1e-15]
    if abs(alpha - 1.0) < 1e-12:
        return float(-np.sum(p * np.log(p)))
    return float(np.log(np.sum(p ** alpha)) / (1.0 - alpha))


def f_H2_2_23(h: float) -> float:
    if h <= 0.0:
        return float(np.log(2.0))
    if h >= np.log(2.0):
        return 0.0
    x = np.sqrt(max(0.0, 2.0 * (1.0 - np.exp(-h))))
    return float(3.0 * np.log(((1.0 + x) / 2.0) ** (2.0 / 3.0) + ((1.0 - x) / 2.0) ** (2.0 / 3.0)))


def test_layer1_zero_float() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "verify_zero_float.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST_AUDIT=(0, 0, 0)" in proc.stdout
    assert "ZERO_FLOAT_ALL_PASS" in proc.stdout


def test_layer2_hp_check() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "hp_check.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in proc.stdout


def test_theorem1_explicit_mixed_state_lower_bound() -> None:
    """Verify Theorem 1(b) with explicit C_{d,beta} = 75*beta*(d-1) on 4000 random mixed states."""
    rng = np.random.default_rng(20261218)
    for d in [2, 3, 4, 5]:
        D = d - 1
        U = np.exp(2j * np.pi * np.arange(d)[:, None] * np.arange(d)[None, :] / d) / np.sqrt(d)
        kappa = (d - 2) / np.sqrt(d - 1)
        for beta in [0.55, 2.0 / 3.0, 0.75, 0.9]:
            for _ in range(250):
                eps = rng.uniform(1e-5, 1.0 / (25.0 * D))
                A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                M = A @ A.conj().T
                B = M[1:, 1:]
                B = B * (eps / np.trace(B).real)
                eb, ub = np.linalg.eigh(0.5 * (B + B.conj().T))
                Bhalf = ub @ np.diag(np.sqrt(np.maximum(eb, 0.0))) @ ub.conj().T
                c = rng.normal(size=D) + 1j * rng.normal(size=D)
                c = c * (rng.uniform(0.0, 1.0) / np.linalg.norm(c))
                v = np.sqrt(1.0 - eps) * (Bhalf @ c)
                rho = np.zeros((d, d), dtype=complex)
                rho[0, 0] = 1.0 - eps
                rho[1:, 0] = v
                rho[0, 1:] = v.conj()
                rho[1:, 1:] = B
                q = np.real(np.diag(U @ rho @ U.conj().T))
                Hb = H_renyi(q, beta)
                rhs = (
                    np.log(d)
                    - 2.0 * beta * eps
                    - (2.0 * beta * (2.0 * beta - 1.0) / 3.0) * kappa * (eps ** 1.5)
                    - 75.0 * beta * D * (eps ** 2)
                )
                assert Hb >= rhs - 1e-13


def test_theorem4_product_states_never_violate_H2xH2() -> None:
    """Adversarial control: 5000 random pure & mixed product states on H_2 x H_2 respect exact product floor."""
    rng = np.random.default_rng(777)
    H2 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    U = np.kron(H2, H2)
    for _ in range(5000):
        # Random mixed qubit states via Bloch ball
        rhos = []
        for _ in range(2):
            v = rng.normal(size=3)
            v = v / np.linalg.norm(v) * (rng.uniform(0.0, 1.0) ** (1.0 / 3.0))
            rho = 0.5 * np.array([[1.0 + v[2], v[0] - 1j * v[1]], [v[0] + 1j * v[1], 1.0 - v[2]]])
            rhos.append(rho)
        rho12 = np.kron(rhos[0], rhos[1])
        p = np.real(np.diag(rho12))
        q = np.real(np.diag(U @ rho12 @ U.conj().T))
        h2 = H_renyi(p, 2.0)
        h23 = H_renyi(q, 2.0 / 3.0)
        ln2 = np.log(2.0)
        if h2 < ln2:
            floor = ln2 + f_H2_2_23(h2)
        else:
            floor = f_H2_2_23(h2 - ln2)
        assert h23 >= floor - 1e-12


def test_adversarial_negative_control_shannon_and_critical_m2_m3() -> None:
    """Negative controls: (a) symmetric state does NOT violate at Shannon (1,1); (b) at (3/2,3/4) fails for m=2,3 but succeeds for m=4."""
    ln2 = np.log(2.0)
    # (a) Shannon (1, 1) on H_2^{otimes m}, m = 2, 3, 4, 6
    for m in [2, 3, 4, 6]:
        d = 2 ** m
        for eps in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2]:
            p = np.array([1.0 - eps] + [eps / (d - 1)] * (d - 1))
            q0 = (np.sqrt(1.0 - eps) + np.sqrt((d - 1) * eps)) ** 2 / d
            q = np.array([q0] + [(1.0 - q0) / (d - 1)] * (d - 1))
            hp = H_renyi(p, 1.0)
            hq = H_renyi(q, 1.0)
            if hp < ln2:
                # Solve binary entropy h_bin((1+z)/2) = hp for z in (0, 1)
                lo, hi = 0.0, 1.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    val = H_renyi(np.array([(1 + mid) / 2, (1 - mid) / 2]), 1.0)
                    if val > hp:
                        lo = mid
                    else:
                        hi = mid
                z = 0.5 * (lo + hi)
                x = np.sqrt(max(0.0, 1.0 - z * z))
                f_val = H_renyi(np.array([(1 + x) / 2, (1 - x) / 2]), 1.0)
                assert hq >= (m - 1) * ln2 + f_val - 1e-12

    # (b) Critical line (3/2, 3/4): m = 2 (d=4) and m = 3 (d=8) do NOT violate at small eps; m = 4 (d=16) DOES!
    for m, expect_violation in [(2, False), (3, False), (4, True)]:
        d = 2 ** m
        eps = 0.004
        p = np.array([1.0 - eps] + [eps / (d - 1)] * (d - 1))
        q0 = (np.sqrt(1.0 - eps) + np.sqrt((d - 1) * eps)) ** 2 / d
        q = np.array([q0] + [(1.0 - q0) / (d - 1)] * (d - 1))
        hp = H_renyi(p, 1.5)
        hq = H_renyi(q, 0.75)
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if H_renyi(np.array([(1 + mid) / 2, (1 - mid) / 2]), 1.5) > hp:
                lo = mid
            else:
                hi = mid
        z = 0.5 * (lo + hi)
        x = np.sqrt(max(0.0, 1.0 - z * z))
        f_val = H_renyi(np.array([(1 + x) / 2, (1 - x) / 2]), 0.75)
        gap = hq - ((m - 1) * ln2 + f_val)
        if expect_violation:
            assert gap < -1e-5
        else:
            assert gap > 0.0


def test_bipartite_non_power_of_two_explicit_violation() -> None:
    """Verify Theorem 2 directly on non-power-of-2 Fourier products U^F_2 x U^F_3 (d=6) and U^F_3 x U^F_3 (d=9) at (2, 2/3)."""
    def dft(n: int) -> np.ndarray:
        j = np.arange(n)[:, None]
        k = np.arange(n)[None, :]
        return np.exp(2j * np.pi * j * k / n) / np.sqrt(n)

    for d1, d2, eps in [(2, 3, 0.02), (3, 3, 0.02)]:
        d = d1 * d2
        U = np.kron(dft(d1), dft(d2))
        psi = np.full(d, np.sqrt(eps / (d - 1)), dtype=complex)
        psi[0] = np.sqrt(1.0 - eps)
        p = np.abs(psi) ** 2
        q = np.abs(U @ psi) ** 2
        hp = H_renyi(p, 2.0)
        hq = H_renyi(q, 2.0 / 3.0)
        # Check exact analytic two-valued formula matches matrix product
        q0_exp = (np.sqrt(1.0 - eps) + np.sqrt((d - 1) * eps)) ** 2 / d
        assert abs(q[0] - q0_exp) < 1e-13
        assert abs(hp - (-np.log((1 - eps) ** 2 + eps ** 2 / (d - 1)))) < 1e-13
        # Check hq strictly beats the asymptotic product-state lower bound to order eps^(3/2)
        kappa_prod = max((d1 - 2) / np.sqrt(d1 - 1), (d2 - 2) / np.sqrt(d2 - 1))
        kappa_ent = (d - 2) / np.sqrt(d - 1)
        assert kappa_ent > kappa_prod
        assert hq < np.log(d) - (4.0 / 3.0) * eps - (4.0 / 27.0) * kappa_prod * (eps ** 1.5)
