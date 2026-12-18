# Complete Refutation of the Abdelkhalek-Schwonnek-Maassen-Werner Product-State Conjecture for All Finite Dual Rényi and Shannon Entropic Uncertainty Diagrams

Companion verification repository for the manuscript:

> **Lluis Eriksson**, *Complete Refutation of the Abdelkhalek-Schwonnek-Maassen-Werner Product-State Conjecture for All Finite Dual Rényi and Shannon Entropic Uncertainty Diagrams* (December 2026).

## Result Summary

We completely refute **Conjecture V.6 (`conj:productNaff`)** of K. Abdelkhalek, R. Schwonnek, H. Maassen, F. Furrer, J. Duhme, P. Raynal, B.-G. Englert, and R. F. Werner (*Optimality of entropic uncertainty relations*, Int. J. Quantum Inf. **13**, 1550045, 2015; `arXiv:1509.00398`, Section V.E) for **every** finite dual Rényi pair $(\alpha,\beta) \in (\tfrac{1}{2},\infty)^2$ satisfying $\alpha^{-1} + \beta^{-1} = 2$, **including the Shannon point $(\alpha,\beta) = (1,1)$**:

1. **Theorem 1:** One-line weighted SOS proof of Wilkins' extremal skewness bound $\kappa(d) = (d-2)/\sqrt{d-1}$ plus a direct Schur-complement lower bound on $H_\beta(q(\rho))$ for all pure and mixed density matrices $\rho \in \mathcal{S}(\mathbb{C}^d)$ with explicit remainder $C_{d,\beta} = 75\beta(d-1)$ (and sharp symmetric upper bound $+4\beta d \varepsilon^2$).
2. **Theorem 2:** Unconditional bipartite refutation in every composite dimension $d = d_1 d_2 \ge 4$ for every product of complex Hadamard matrices $U_1 \otimes U_2$ and every dual pair with $\max(\alpha,\beta) > \tfrac{3}{2}$.
3. **Theorem 3:** Universal Maassen-Uffink boundary collapse on $H_2^{\otimes m}$ refuting bipartite Conjecture V.6 for every finite dual pair $\alpha \in (\tfrac{1}{2},\infty)$ including Shannon $(\alpha,\beta) = (1,1)$, strict qubit concavity and small-$\varepsilon$ symmetric-family threshold $d \ge 11$ ($m \ge 4$) at $(\tfrac{3}{2},\tfrac{3}{4})$, and strict qubit concavity plus an exact finite Shannon counterexample at $m = 64$, $\varepsilon = \tfrac{1}{128}$ certified via the Pythagorean triple $(20,21,29)$ and $2^{28864}\cdot 5^{6400} < 29^{3712}\cdot 127^{3683}$.
4. **Theorem 4:** Exact strict concavity of $f_{H_2}^{(2,2/3)}$ via an ordinary polynomial SOS octic $P_8(s)$, exact golden-ratio limit gap $\Delta_\infty^{(2,2/3)} = \ln\frac{9}{8}$ at $h_* = \ln\frac{5}{3}$, and pure-rational integer-amplitude certificates for $m \in \{2,3,4,5,6,8\}$ starting at $m = 2$ with $|\tilde\psi_4\rangle = (7,1,1,1)^T$.

## Verification Layers

- **Layer 1 (`verify/verify_zero_float.py`):** Zero-float pure standard-library rational/integer verifier (`AST_AUDIT=(0, 0, 0)`, 8 exact checks).
- **Layer 2 (`verify/hp_check.py`):** 50-digit `mpmath` verifier generating `verify/hp_results.json`.
- **Layer 3 (`tests/test_all.py`):** `pytest -v -W error` adversarial suite (4,000 random mixed states, 2,500 pure + 2,500 mixed product states, rigorous $\varepsilon = 10^{-8}$ non-power-of-two violations, finite Shannon certificates + qualified small-$m$ controls, and automated digit-for-digit parity of `paper/main.tex` Tables 1-2).
- **Layer 4 (`lean/`):** Pure-`Init` Lean 4.36.0 formalization (`-DwarningAsError=true`, 17 exact integer algebraic theorems, axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$, zero `Classical.choice`, zero Mathlib).

## License

MIT License (c) 2026 Lluis Eriksson.
