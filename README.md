# Complete Refutation of the Abdelkhalek-Schwonnek-Maassen-Werner Product-State Conjecture for Non-Shannon Dual Renyi Entropic Uncertainty Diagrams

**Author:** Lluis Eriksson (`editor@airr.science`)  
**License:** MIT

Companion verification and formalization repository for the complete refutation of Conjecture 1 (`conj:productNaff`, *Product states for matrices with product form*) of Abdelkhalek, Schwonnek, Maassen, Furrer, Duhme, Raynal, Englert, and Werner (*Int. J. Quantum Inf.* 13, 1550045, 2015; `arXiv:1509.00398`, Section 5.5) for every non-Shannon dual Renyi pair $(\alpha, \beta) \neq (1, 1)$ satisfying $\alpha^{-1} + \beta^{-1} = 2$.

## Verification Layers

1. **Exact zero-float rational verifier (`verify/verify_zero_float.py`):**
   Pure Python standard library (`AST_AUDIT=(0, 0, 0)`). Verifies exact polynomial/SOS identities, rational critical-line dichotomy, explicit remainder constant $C_{d,\beta} = 75\beta(d-1)$, and pure-rational integer-power bracket counterexample proofs for $H_2^{\otimes m}$ ($m \in \{2, 3, 4, 5, 6, 8\}$) at $(\alpha, \beta) = (2, 2/3)$.
2. **50-digit high-precision verifier (`verify/hp_check.py`):**
   Computes and cross-checks all transcendental entries in Tables 1 and 2, the exact golden-ratio limit gap $\Delta_\infty^{(2,2/3)} = \ln(9/8)$ at $h_* = \ln(5/3)$, critical-line $(3/2, 3/4)$ certificates ($m \in \{4, 5, 6, 8\}$), and non-power-of-two bipartite skewness gaps.
3. **Adversarial pytest suite (`tests/test_all.py`):**
   Runs `pytest -v -W error`, checking Theorem 1(b) on 4,000 random mixed states, checking 5,000 random pure/mixed product states on $H_2 \otimes H_2$, testing non-power-of-two Fourier products, and executing negative controls at Shannon $(1, 1)$ and at $(3/2, 3/4)$ for $m \in \{2, 3\}$.
4. **Pure-Init Lean 4.36.0 mechanization (`lean/EurProductRefutation/`):**
   Compiles with `-DwarningAsError=true`, zero Mathlib, zero `sorry`/`admit`/`native_decide`, zero `Classical.choice`, standard axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$.
5. **Manuscript (`paper/main.tex` & `paper/main.pdf`):**
   Full self-contained proofs of Theorems 1 to 4 with figures and Appendix A.

## Quick Run

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -v -W error tests/test_all.py
cd lean && lake build && lake env lean -DwarningAsError=true EurProductRefutation/Audit.lean
```
