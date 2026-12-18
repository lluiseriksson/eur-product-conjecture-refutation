from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
})

ln2 = np.log(2.0)

def H_two(p0, d, a):
    rest = 1.0 - p0
    return float(np.log(p0**a + (d - 1.0)**(1.0 - a) * (rest**a)) / (1.0 - a))

def f_H2_2(h):
    x = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - np.exp(-h))))
    return 3.0 * np.log(((1.0 + x) / 2.0) ** (2.0 / 3.0) + ((1.0 - x) / 2.0) ** (2.0 / 3.0))

# === FIGURE 1: (2, 2/3) Entropy Diagram Collapse & m=2 Rational Certificate ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

hs = np.linspace(0.0, ln2, 400)
ax1.plot(hs, f_H2_2(hs), "k-", lw=2.2, label=r"Product lower boundary $f_{H_2}^{(2,2/3)}(h)$")
ax1.plot(hs, ln2 - hs, "k--", lw=1.4, label=r"Maassen-Uffink line $\ln 2 - h$")

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for m, col in zip([2, 4, 8, 20], colors):
    d = 2**m
    epss = np.linspace(1e-5, 0.292, 300)
    hp_list, hq_list = [], []
    for eps in epss:
        hp = H_two(1.0 - eps, d, 2.0)
        if hp >= ln2 - 1e-4:
            continue
        q0 = (np.sqrt(1.0 - eps) + np.sqrt((d - 1.0) * eps)) ** 2 / d
        hq_m = np.log(q0**(2.0/3.0) * (d**(-1.0/3.0)) + ((d - 1.0)/d)**(1.0/3.0) * ((1.0 - q0)**(2.0/3.0))) * 3.0
        hp_list.append(hp)
        hq_list.append(hq_m + ln2)
    ax1.plot(hp_list, hq_list, color=col, lw=1.6, label=rf"Entangled $|\psi_{{2^{{{m}}}}}\rangle$ ($m={m}$)")

# Mark exact golden-ratio gap at h* = ln(5/3)
h_star = np.log(5.0 / 3.0)
f_star = np.log(27.0 / 20.0)
ax1.annotate(
    "", xy=(h_star, ln2 - h_star), xytext=(h_star, f_star),
    arrowprops=dict(arrowstyle="<->", color="#8b0000", lw=1.5),
)
ax1.text(h_star + 0.015, 0.5*(f_star + ln2 - h_star) + 0.02,
         r"$\Delta_\infty = \ln\frac{9}{8}$", color="#8b0000", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
ax1.set_xlabel(r"$H_2(p)$ (nats)")
ax1.set_ylabel(r"$H_{2/3}(q) - (m-1)\ln 2$ (nats)")
ax1.set_title(r"(a) Asymptotic Maassen-Uffink collapse at $(\alpha,\beta)=(2,\frac{2}{3})$")
ax1.set_xlim(0, ln2)
ax1.set_ylim(0, ln2 + 0.03)
ax1.grid(True, alpha=0.25)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

# Right panel: zoom on m=2 gap H_{2/3}(q_ent) - (ln 2 + f_{H2}(H_2(p)))
eps2 = np.linspace(1e-4, 0.16, 400)
hp2, gap2 = [], []
for eps in eps2:
    hp = H_two(1.0 - eps, 4, 2.0)
    q0 = (np.sqrt(1.0 - eps) + np.sqrt(3.0 * eps)) ** 2 / 4.0
    hq = H_two(q0, 4, 2.0 / 3.0)
    hp2.append(hp)
    gap2.append((hq - (ln2 + f_H2_2(hp))) * 1e4)

ax2.axhline(0.0, color="k", lw=1.2, ls="--", label="Product boundary (gap = 0)")
ax2.plot(hp2, gap2, color="#1f77b4", lw=2.0, label=r"$|\psi_4(\varepsilon)\rangle$ on $H_2 \otimes H_2$")
# Highlight exact rational certificate k = 7, eps = 3/52
eps_c = 3.0 / 52.0
hp_c = np.log(676.0 / 601.0)
q0_c = 25.0 / 52.0
gap_c = (H_two(q0_c, 4, 2.0/3.0) - (ln2 + f_H2_2(hp_c))) * 1e4
ax2.plot([hp_c], [gap_c], "ro", ms=6.5, zorder=5, label=r"Rational cert $|\tilde\psi_4\rangle=(7,1,1,1)^T$")
ax2.annotate(
    r"$\Delta = -6.245 \times 10^{-4}$ nats",
    xy=(hp_c, gap_c), xytext=(hp_c + 0.045, gap_c - 0.8),
    arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
    fontsize=9, color="#b00000",
)
ax2.set_xlabel(r"$H_2(p)$ (nats)")
ax2.set_ylabel(r"Gap $\Delta \times 10^4$ (nats)")
ax2.set_title(r"(b) Direct $2\times 2$ violation on $H_2 \otimes H_2$ at $(2,\frac{2}{3})$")
ax2.set_xlim(0.0, 0.30)
ax2.set_ylim(-8.2, 2.5)
ax2.grid(True, alpha=0.25)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

plt.tight_layout()
plt.savefig(str(Path(__file__).resolve().parent / "figures" / "fig1_diagram_collapse.png"), dpi=300)
plt.close()

# === FIGURE 2: Critical-Line Dichotomy g(d) & All-Alpha Collapse ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

ds = np.linspace(2.0, 34.0, 400)
gs = (ds + 2.0) / np.sqrt(ds - 1.0)
ax1.plot(ds, gs, color="#1f77b4", lw=2.0, label=r"$g(d) = (d+2)/\sqrt{d-1}$")
ax1.axhline(4.0, color="k", lw=1.4, ls="--", label=r"Qubit product ceiling $g(2) = 4$")
for d_pt, col, lab in [(4, "#d62728", r"$m=2,3$ (no small-$\varepsilon$ sym. viol.)"), (8, "#d62728", None),
                       (16, "#2ca02c", r"$m \geq 4$ ($d \geq 16$: refuted)"), (32, "#2ca02c", None)]:
    ax1.plot([d_pt], [(d_pt + 2.0) / np.sqrt(d_pt - 1.0)], "o", color=col, ms=7, label=lab)
ax1.axvline(10.0, color="gray", lw=1.0, ls=":")
ax1.text(10.5, 3.55, r"threshold $d=10$", fontsize=8.8, color="#444444")
ax1.set_xlabel(r"Total dimension $d = 2^m$")
ax1.set_ylabel(r"Critical coefficient $g(d)$")
ax1.set_title(r"(a) Critical-line dichotomy at $(\alpha,\beta)=(\frac{3}{2},\frac{3}{4})$")
ax1.set_xlim(1.5, 34.5)
ax1.set_ylim(3.35, 6.4)
ax1.grid(True, alpha=0.25)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

# Right panel: MU excess H_a(p) + H_b(q) - m ln 2 vs m across dual pairs alpha >= 1 (including Shannon)
ms = np.arange(4, 68, 4)
# Shannon alpha = 1.00 with dimension-dependent eps_m = h_* / ln(2^m - 1)
h_sh = 0.4164955307
excs_sh = []
for m in ms:
    d = 2.0 ** m
    D = d - 1.0
    eps_m = h_sh / np.log(D)
    b_e = -eps_m * np.log(eps_m) - (1.0 - eps_m) * np.log(1.0 - eps_m)
    hp = b_e + eps_m * np.log(D)
    q0 = (np.sqrt(1.0 - eps_m) + np.sqrt(D * eps_m)) ** 2 / d
    b_q = -q0 * np.log(q0) - (1.0 - q0) * np.log(1.0 - q0)
    hq_m = b_q - q0 * np.log(D) + np.log(D / d)
    excs_sh.append(hp + hq_m)
ax2.semilogy(ms, excs_sh, "s--", ms=3.5, lw=1.7, color="#111111", label=r"$\alpha=1.00$ (Shannon)")

pal = ["#9467bd", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
for a_val, lab, col in [(1.1, r"$\alpha=1.10$", pal[0]),
                        (1.25, r"$\alpha=1.25$", pal[1]),
                        (1.5, r"$\alpha=1.50$", pal[2]),
                        (2.0, r"$\alpha=2.00$", pal[3]),
                        (3.0, r"$\alpha=3.00$", pal[4])]:
    b_val = a_val / (2.0 * a_val - 1.0)
    h_ref = 0.48
    eps_ref = 1.0 - np.exp(-(a_val - 1.0) / a_val * h_ref)
    excs = []
    for m in ms:
        d = 2.0 ** m
        hp = np.log((1.0 - eps_ref)**a_val + (d - 1.0)**(1.0 - a_val) * (eps_ref**a_val)) / (1.0 - a_val)
        q0 = (np.sqrt(1.0 - eps_ref) + np.sqrt((d - 1.0) * eps_ref)) ** 2 / d
        hq_m = np.log((q0**b_val) * (d**(b_val - 1.0)) + ((d - 1.0)/d)**(1.0 - b_val) * ((1.0 - q0)**b_val)) / (1.0 - b_val)
        excs.append(hp + hq_m)
    ax2.semilogy(ms, excs, "o-", ms=3.5, lw=1.6, color=col, label=lab)

ax2.axhspan(0.097, 0.140, color="#aaaaaa", alpha=0.25, label=r"Peak excess band $\Delta_\infty^{(\alpha,\beta)}$")
ax2.set_xlabel(r"Number of qubits $m$ ($d = 2^m$)")
ax2.set_ylabel(r"MU excess $H_\alpha(p) + H_\beta(q) - m\ln 2$ (nats)")
ax2.set_title(r"(b) Collapse below product excess for all $\alpha \geq 1$")
ax2.set_xlim(3, 66)
ax2.set_ylim(1e-5, 0.55)
ax2.grid(True, which="both", alpha=0.22)
ax2.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

plt.tight_layout()
plt.savefig(str(Path(__file__).resolve().parent / "figures" / "fig2_phase_transition.png"), dpi=300)
plt.close()
print("FIGURES_GENERATED_OK")
