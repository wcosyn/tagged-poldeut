"""Builds photo_observables_highE.ipynb (plain nbformat-4 JSON, no jupyter needed).

Notebook version of ../photo_observables.py: tagged photoproduction observables on the
deuteron at Q^2 = 0 in the impulse approximation (taggedpd.tagged_photo).

    python build_photo_notebook.py                     # photo_observables_highE.ipynb, E_gamma >= 0.5 GeV
    python build_photo_notebook.py --emin 0.8 --out other.ipynb

``--emin`` is the lowest photon energy [GeV] used anywhere in the notebook.
"""

import argparse
import json
import os


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n")}


cells = [
md(r"""
# Tagged photoproduction on the deuteron ($Q^2 = 0$)

Observables of $\gamma + D \to X + N_{\rm spectator}$ in the impulse approximation (IA),
from `taggedpd.tagged_photo`. This is the $Q^2\to 0$ limit of the tagged-DIS structure
functions:

$$
\frac{d\sigma}{d\Gamma_p} = \frac{2\pi^2\alpha}{p_D\cdot k}\,\mathcal F,\qquad
F_{UU,T} = h\,P_{UU}(\alpha_p,p_T)\,F_{T,n}(W_n),\qquad
W_n^2 = m^2 + (2-\alpha_p)\,M_D E_\gamma .
$$

**Read this first: what the IA predicts here.** Every surviving structure function is
*(nuclear LF density) × (one nucleon function of $W_n$)*. So:

* the cross section **factorizes**: the $E_\gamma$ / $W_n$ dependence is $\sigma_{\gamma n}(W_n)$,
  and the $(\alpha_p, p_T)$ dependence is the deuteron momentum distribution;
* **tensor asymmetries do not depend on $E_\gamma$ or on the nucleon input**: $F_T$ cancels.
  They are pure deuteron structure, the same as the transverse part of the tagged-DIS ones;
* linear photon polarization has **no effect** in the IA, and with an unpolarized photon
  the vector polarization has no effect either;
* circular-photon observables need $A_{1n}(W)$, which is not available yet (see Sec. 8).

Validity: $W_n$ above pion threshold, $p_T \lesssim 0.2$–$0.3$ GeV and $\alpha_p$ near 1, where
final-state interactions are small. The plots below stay mostly in that window.

**Photon energies:** only $E_\gamma \ge$ `E_MIN` = __EMIN__ GeV are used (set in the next cell).
Near and below the Δ, the integrated IA cross section deviates more from the inclusive
deuteron (≈14% at 0.3 GeV vs ≈1% above 0.5 GeV), because part of the spectator phase space then
puts $W_n$ close to pion threshold, where Fermi smearing and the on-shell $W_n$ matter most.
"""),
code(r"""
import os, sys
sys.path.insert(0, os.path.abspath('..'))          # use the repo checkout

import numpy as np
import matplotlib.pyplot as plt

from taggedpd.crosssection import TaggedDIS, Polarization
from taggedpd.inclusive import inclusive_sf, W_from_nu
from taggedpd.tagged_photo import (structure_functions, photo_response, photo_dsigma,
                                   tensor_asymmetry, circular_asymmetry, normalization_checks)

%matplotlib inline
plt.rcParams.update({"font.size": 12, "figure.figsize": (8, 5), "figure.max_open_warning": 0})

model_p = TaggedDIS("AV18", tagged="p")   # spectator p, active neutron (gamma n)
model_n = TaggedDIS("AV18", tagged="n")   # spectator n, active proton  (gamma p)
model = model_p

E_MIN, E_MAX = __EMIN__, 2.5      # photon energy range used everywhere [GeV]
E0, a0, pT0, phi0 = 1.0, 1.05, 0.10, 0.0
E_values = np.linspace(E_MIN, E_MAX, 150)
pT_values = np.linspace(0.001, 0.20, 200)
alpha_values = np.linspace(0.8, 1.2, 200)
phi_values = np.linspace(0, 2 * np.pi, 300)
theta_values = np.linspace(0, 180, 181)

dsigma_label = r"$d\sigma/[(d\alpha_p/\alpha_p)\,d^2p_T]$ [$\mu$b/GeV$^2$]"
sf_label = r"Structure function [GeV$^{-2}$]"
trap = getattr(np, "trapezoid", None) or np.trapz


def plot(x, curves, xlabel, ylabel, title, hline=None):
    plt.figure()
    for label, y in curves.items():
        plt.plot(x, np.broadcast_to(y, np.shape(x)), label=label, linewidth=1.8)
    if hline is not None:
        plt.axhline(hline, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=np.abs(b) > 1e-15)


# spectator integration grid
a_int = np.linspace(0.4, 1.6, 161)
pT_int = np.linspace(1e-4, 0.9, 141)
A, PT = np.meshgrid(a_int, pT_int, indexing="ij")


def integrate_sigma(dsigma):
    # int (dalpha/alpha) d^2pT  dsigma/[(dalpha/alpha) d^2pT]
    return trap(trap(2 * np.pi * PT * dsigma / A, pT_int, axis=1), a_int)


def total_sigma(m, E, pol=None):
    sf, _ = structure_functions(m, E, A, PT)
    if pol is not None:                 # only T_LL survives the phi_p integration
        pol = Polarization(TLL=pol.TLL)
    return integrate_sigma(photo_dsigma(sf, E, phi_p=0.0, pol=pol))
"""),

md(r"""
## 0. Normalization checks
Number density, polarization transfer, the $F_T\leftrightarrow\sigma_T$ convention, the integrated
cross section against the Christy–Bosted inclusive deuteron, and positivity.
"""),
code("checks = normalization_checks(E_gamma=[E for E in (0.5, 0.8, 1.2, 2.0) if E >= E_MIN] or [E_MIN])"),

md(r"""
## 1. Total cross sections
The integrated p-tag + n-tag cross section should reproduce the inclusive deuteron
$\sigma_T$ (Christy–Bosted) to about 1%. This is the most important normalization plot.
"Proton tagged" means the active nucleon is the **neutron**.
"""),
code(r"""
E_total = np.linspace(E_MIN, E_MAX, 80)
sigma_p = np.array([total_sigma(model_p, E) for E in E_total])   # gamma n
sigma_n = np.array([total_sigma(model_n, E) for E in E_total])   # gamma p
sigma_total = sigma_p + sigma_n
sigma_CB = inclusive_sf(W_from_nu(E_total), "d", quantity="sigma_T", Q2=0.0)

plot(E_total, {r"p-tagged ($\gamma n$)": sigma_p, r"n-tagged ($\gamma p$)": sigma_n,
               "Total IA": sigma_total, "Christy-Bosted deuteron": sigma_CB},
     r"$E_\gamma$ [GeV]", r"$\sigma$ [$\mu$b]", "Total photoabsorption cross section")
plot(E_total, {"IA / CB": ratio(sigma_total, sigma_CB)},
     r"$E_\gamma$ [GeV]", r"$\sigma_{\rm IA}/\sigma_{\rm CB}$", "Total cross section ratio", hline=1)
plot(E_total, {r"$\sigma_{\gamma n}/\sigma_{\gamma p}$ (smeared)": ratio(sigma_p, sigma_n)},
     r"$E_\gamma$ [GeV]", "ratio", "p-tagged / n-tagged", hline=1)
"""),

md(r"""
## 2. Differential cross section
Because of factorization, the $E_\gamma$ curves at different $p_T$ all have the **same shape**
($\sigma_{\gamma n}(W_n)$, Δ and second/third resonance region), scaled by the momentum density.
Changing $\alpha_p$ shifts $W_n$ and so moves the resonance peaks. The $p_T$ and $\alpha_p$ shapes
are the deuteron momentum distribution. Plotting against $W_n$ shows the resonances at fixed positions.
"""),
code(r"""
curves = {}
for pt in [0.0, 0.05, 0.10, 0.15, 0.20]:
    sf, kin = structure_functions(model, E_values, a0, pt)
    curves[f"pT = {pt} GeV"] = photo_dsigma(sf, E_values, phi0)
plot(E_values, curves, r"$E_\gamma$ [GeV]", dsigma_label, rf"Energy dependence ($\alpha_p$ = {a0})")
plot(kin["W_on"], {k: v for k, v in curves.items() if not k.startswith("pT = 0.0")},
     r"$W_n$ [GeV]", dsigma_label, "Invariant-mass dependence")

curves = {}
for a in [0.85, 0.95, 1.0, 1.05, 1.15]:
    sf, _ = structure_functions(model, E_values, a, pT0)
    curves[rf"$\alpha_p={a}$"] = photo_dsigma(sf, E_values, phi0)
plot(E_values, curves, r"$E_\gamma$ [GeV]", dsigma_label, rf"Energy dependence ($p_T$ = {pT0} GeV)")
"""),
code(r"""
curves = {}
for a in [0.85, 0.95, 1.0, 1.05, 1.15]:
    sf, _ = structure_functions(model, E0, a, pT_values)
    curves[rf"$\alpha_p={a}$"] = photo_dsigma(sf, E0, phi0)
plot(pT_values, curves, r"$p_T$ [GeV]", dsigma_label, rf"$p_T$ dependence ($E_\gamma$ = {E0} GeV)")
plt.figure(); [plt.semilogy(pT_values, v, label=k) for k, v in curves.items()]
plt.xlabel(r"$p_T$ [GeV]"); plt.ylabel(dsigma_label); plt.title("same, log scale")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

curves = {}
for pt in [0.0, 0.05, 0.10, 0.15, 0.20]:
    sf, _ = structure_functions(model, E0, alpha_values, pt)
    curves[f"pT = {pt} GeV"] = photo_dsigma(sf, E0, phi0)
plot(alpha_values, curves, r"$\alpha_p$", dsigma_label, rf"$\alpha_p$ dependence ($E_\gamma$ = {E0} GeV)")
"""),

md(r"""
## 3. Structure functions
The ratios $F_i/F_{UU,T}$ are independent of $E_\gamma$: they are ratios of LF densities.
$F_{UT_{LT}}\propto p_T$ and $F_{UT_{TT}}\propto p_T^2$ at small $p_T$.
"""),
code(r"""
labels = {"UU_T": r"$F_{UU,T}$", "UTLL_T": r"$F_{UT_{LL},T}$",
          "UTLT_T": r"$F_{UT_{LT},T}$", "UTTT_T": r"$F_{UT_{TT},T}$"}
tens = ["UTLL_T", "UTLT_T", "UTTT_T"]

sf, kin = structure_functions(model, E0, a0, pT_values)
plot(pT_values, {labels[k]: sf[k] for k in labels}, r"$p_T$ [GeV]", sf_label,
     rf"Structure functions ($E_\gamma$={E0}, $\alpha_p$={a0})", hline=0)
plot(pT_values, {labels[k]: ratio(sf[k], sf["UU_T"]) for k in tens}, r"$p_T$ [GeV]",
     r"$F_i/F_{UU,T}$", "Relative tensor structure functions (independent of $E_\gamma$)", hline=0)

sf_a, _ = structure_functions(model, E0, alpha_values, pT0)
plot(alpha_values, {labels[k]: ratio(sf_a[k], sf_a["UU_T"]) for k in tens}, r"$\alpha_p$",
     r"$F_i/F_{UU,T}$", rf"Relative tensor structure functions ($p_T$={pT0} GeV)", hline=0)
"""),

md(r"""
## 4. Tensor asymmetry
$A_T = [\sigma(+)+\sigma(-)-2\sigma(0)]/[\sigma(+)+\sigma(-)+\sigma(0)]$ for pure deuteron states along
an axis at polar angle $\theta_N$ from $e_z$ ($e_z$ is **opposite** to the photon momentum).

With an unpolarized real photon there is no lepton plane, so only $\phi_p-\phi_N$ is physical.
Here $\phi_N = 0$, so $\phi_p$ is measured from the plane of the target polarization axis.
"""),
code(r"""
sf, _ = structure_functions(model, E0, a0, pT_values)
plot(pT_values, {rf"$\theta_N={t}^\circ$": tensor_asymmetry(sf, phi0, np.deg2rad(t))
                 for t in [0, 30, 45, 60, 90]},
     r"$p_T$ [GeV]", r"$A_T$", rf"Tensor asymmetry ($\alpha_p$={a0}, $\phi_p-\phi_N$=0)", hline=0)

curves = {}
for pt in [0.05, 0.10, 0.15, 0.20]:
    sf, _ = structure_functions(model, E0, alpha_values, pt)
    curves[f"pT = {pt} GeV"] = tensor_asymmetry(sf, theta_N=0)
plot(alpha_values, curves, r"$\alpha_p$", r"$A_T$", r"Tensor asymmetry, $\theta_N=0$ (parallel)", hline=0)

curves = {}
for pt in [0.05, 0.10, 0.15, 0.20]:
    sf, _ = structure_functions(model, E0, a0, pt)
    curves[f"pT = {pt} GeV"] = np.array([tensor_asymmetry(sf, theta_N=np.deg2rad(t)) for t in theta_values])
plot(theta_values, curves, r"$\theta_N$ [deg]", r"$A_T$", "Tensor asymmetry vs. target orientation", hline=0)

sf, _ = structure_functions(model, E0, a0, pT0)
plot(np.rad2deg(phi_values), {rf"$\theta_N={t}^\circ$": tensor_asymmetry(sf, phi_values, np.deg2rad(t))
                              for t in [0, 30, 45, 60, 90]},
     r"$\phi_p-\phi_N$ [deg]", r"$A_T$", rf"Azimuthal tensor asymmetry ($p_T$={pT0} GeV)", hline=0)
"""),
code(r"""
# A_T does not depend on E_gamma (F_T cancels): check numerically
E_lo, E_hi = max(0.6, E_MIN), 1.8
sf1, _ = structure_functions(model, E_lo, a0, pT_values)
sf2, _ = structure_functions(model, E_hi, a0, pT_values)
print(f"max |A_T(E={E_lo}) - A_T(E={E_hi})| =",
      np.max(np.abs(tensor_asymmetry(sf1, theta_N=0.5) - tensor_asymmetry(sf2, theta_N=0.5))))
"""),

md(r"""
## 5. Target polarization
With an unpolarized photon, $\Lambda=+1$ and $\Lambda=-1$ give identical rates (no vector term), so
those curves lie on top of each other. $\mathcal F_S = 0$ for the same reason.

Integrated over the spectator, only $T_{LL}$ survives, and $\int P_{T_{LL}} \approx 0$. So the
**inclusive** tensor asymmetry is tiny. It is plotted directly (the three spin-state curves would overlap).
"""),
code(r"""
sf, _ = structure_functions(model, E0, a0, pT_values)
curves = {f"Λ = {s:+d}": photo_dsigma(sf, E0, phi0, pol=Polarization.pure_state(s, 0.0, 0.0))
          for s in (1, 0, -1)}
curves["Unpolarized"] = photo_dsigma(sf, E0, phi0)
plot(pT_values, curves, r"$p_T$ [GeV]", dsigma_label, r"Spin states, $\theta_N = 0$")

sf, _ = structure_functions(model, E0, a0, pT0)
plot(np.rad2deg(phi_values),
     {f"Λ = {s:+d}": photo_dsigma(sf, E0, phi_values, pol=Polarization.pure_state(s, np.pi / 4, 0.0))
      for s in (1, 0, -1)},
     r"$\phi_p-\phi_N$ [deg]", dsigma_label, r"Spin states, $\theta_N = 45^\circ$")
"""),
code(r"""
E_pol = np.linspace(E_MIN, E_MAX, 40)
s = {L: np.array([total_sigma(model_p, E, Polarization.pure_state(L, 0.0, 0.0))
                  + total_sigma(model_n, E, Polarization.pure_state(L, 0.0, 0.0)) for E in E_pol])
     for L in (1, 0, -1)}
AT_incl = (s[1] + s[-1] - 2 * s[0]) / (s[1] + s[-1] + s[0])
plot(E_pol, {r"$A_T^{\rm incl}$": AT_incl}, r"$E_\gamma$ [GeV]", r"$A_T$",
     r"Inclusive (spectator-integrated) tensor asymmetry, $\theta_N=0$", hline=0)
"""),

md("## 6. Heatmaps in $(\\alpha_p, p_T)$"),
code(r"""
AA, PP = np.meshgrid(np.linspace(0.8, 1.2, 200), np.linspace(0.001, 0.20, 200), indexing="ij")
sf, _ = structure_functions(model, E0, AA, PP)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
im = ax[0].pcolormesh(AA, PP, photo_dsigma(sf, E0, phi0), shading="auto", cmap="viridis")
fig.colorbar(im, ax=ax[0], label=dsigma_label); ax[0].set_title(rf"$d\sigma$, $E_\gamma$={E0} GeV")
AT = tensor_asymmetry(sf, theta_N=0.0)
lim = np.nanmax(np.abs(AT))
im = ax[1].pcolormesh(AA, PP, AT, shading="auto", cmap="coolwarm", vmin=-lim, vmax=lim)
fig.colorbar(im, ax=ax[1], label=r"$A_T$"); ax[1].set_title(r"$A_T$, $\theta_N=0$")
for a in ax:
    a.set_xlabel(r"$\alpha_p$"); a.set_ylabel(r"$p_T$ [GeV]")
plt.tight_layout(); plt.show()
"""),

md(r"""
## 7. Single-differential distributions and wave-function dependence
$d\sigma/dp_T$ and $d\sigma/d\alpha_p$ integrate over the full grid ($p_T$ up to 0.9 GeV), where the IA is
not reliable in the tails. Use them for overall shapes, not for the high-$p_T$ region.
"""),
code(r"""
curves_pt, curves_alpha = {}, {}
for E in [E for E in (0.5, 0.8, 1.0, 1.5, 2.0) if E >= E_MIN]:
    sf, _ = structure_functions(model, E, A, PT)
    integrand = 2 * np.pi * PT * photo_dsigma(sf, E, phi0) / A
    curves_pt[f"E = {E} GeV"] = trap(integrand, a_int, axis=0)
    curves_alpha[f"E = {E} GeV"] = trap(integrand, pT_int, axis=1)
plot(pT_int, curves_pt, r"$p_T$ [GeV]", r"$d\sigma/dp_T$ [$\mu$b/GeV]", r"$p_T$ distribution")
plot(a_int, curves_alpha, r"$\alpha_p$", r"$d\sigma/d\alpha_p$ [$\mu$b]", r"$\alpha_p$ distribution")

cs, cA = {}, {}
for wf in ["AV18", "CDBonn", "Paris"]:
    sf, _ = structure_functions(TaggedDIS(wf, tagged="p"), E0, a0, pT_values)
    cs[wf] = photo_dsigma(sf, E0, phi0)
    cA[wf] = tensor_asymmetry(sf, theta_N=0.0)
plot(pT_values, cs, r"$p_T$ [GeV]", dsigma_label, "Wave-function dependence")
plot(pT_values, cA, r"$p_T$ [GeV]", r"$A_T$", r"Wave-function dependence of $A_T$ ($\theta_N=0$)", hline=0)
"""),

md(r"""
## 8. Checks and the circular-photon sensitivity
* $W_{\rm on}$ vs $W_X$: the on-shell prescription shifts $W_n$ by a few MeV at small $p_T$,
  growing like $p_T^2$.
* Linear photon polarization: flat in the IA. This checks the code, not the physics.
* Circular asymmetry with $A_1 \equiv 1$: this is **not a prediction**. It gives the nuclear factor
  $A_{\rm circ}/A_{1n}$ (dilution from the D-state and from $S_T\to S_L$ transfer). Multiply by a real
  $A_{1n}(W_n)$ (MAID, resonance photocouplings) to get the asymmetry. The sign also depends on
  $e_z$ being opposite to the photon.
"""),
code(r"""
sf, kin = structure_functions(model, E0, a0, pT_values)
plot(pT_values, {r"$W_{\rm on}-W_X$ [MeV]": 1e3 * (kin["W_on"] - kin["W_X"])},
     r"$p_T$ [GeV]", "MeV", "On-shell vs. actual invariant mass of X")

sf, _ = structure_functions(model, E0, a0, pT0)
plot(np.rad2deg(phi_values), {rf"$P_\ell={Pl}$": photo_dsigma(sf, E0, phi_values, P_lin=Pl, psi=0.0)
                              for Pl in (0.0, 0.5, 1.0)},
     r"$\phi_p$ [deg]", dsigma_label, "Linear polarization check (flat in IA)")

unit_A1 = lambda W, nucleon: np.ones_like(W)
sf, _ = structure_functions(model, E0, a0, pT_values, A1=unit_A1)
plot(pT_values, {rf"$\theta_N={t}^\circ$": circular_asymmetry(sf, phi0, np.deg2rad(t)) for t in (0, 45, 90)},
     r"$p_T$ [GeV]", r"$A_{\rm circ}/A_{1n}$", "Circular-asymmetry nuclear factor (unit $A_1$)", hline=0)
"""),

md("## 9. Numbers at the reference point"),
code(r"""
sf, kin = structure_functions(model, E0, a0, pT0)
print(f"E_gamma = {E0} GeV, alpha_p = {a0}, pT = {pT0} GeV")
print(f"W_on = {kin['W_on']:.4f} GeV, W_X = {float(kin['W_X']):.4f} GeV\n")
for name, value in sf.items():
    print(f"{name:14s} = {value}")
print("\ndsigma unpolarized:", photo_dsigma(sf, E0, phi0), "ub/GeV^2")
for L in (1, 0, -1):
    print(f"dsigma Lambda={L:+d}:", photo_dsigma(sf, E0, phi0, pol=Polarization.pure_state(L, 0.0, 0.0)))
print("\nA_T parallel:     ", tensor_asymmetry(sf, theta_N=0))
print("A_T perpendicular:", tensor_asymmetry(sf, theta_N=np.pi / 2))
sp, sn = total_sigma(model_p, E0), total_sigma(model_n, E0)
print(f"\nsigma p-tag = {sp:.1f} ub, n-tag = {sn:.1f} ub, total = {sp + sn:.1f} ub")
"""),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emin", type=float, default=0.5, help="lowest photon energy [GeV]")
    ap.add_argument("--out", default="photo_observables_highE.ipynb")
    args = ap.parse_args()
    for c in cells:
        c["source"] = c["source"].replace("__EMIN__", f"{args.emin:g}")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": cells}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i}"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", out)
