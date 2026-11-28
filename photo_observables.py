
import numpy as np
import matplotlib.pyplot as plt

from taggedpd.crosssection import TaggedDIS, Polarization
from taggedpd.inclusive import inclusive_sf, W_from_nu

from taggedpd.tagged_photo import (
    structure_functions,
    photo_response,
    photo_dsigma,
    tensor_asymmetry,
    circular_asymmetry,
    linear_asymmetry
)

# ==========================================
# SELECT WHICH PLOTS TO GENERATE
# ==========================================

PLOT_TOTAL = True
PLOT_DIFFERENTIAL = True
PLOT_STRUCTURE_FUNCTIONS = True
PLOT_TENSOR_ASYMMETRIES = True
PLOT_POLARIZATION = True
PLOT_HEATMAPS = True
PLOT_INTEGRATED = True
PLOT_WAVEFUNCTIONS = True
PLOT_CHECKS = True

plt.rcParams.update({
    "font.size": 12,
    "figure.figsize": (8, 5),
    "figure.max_open_warning": 0
})

# ==========================================
# INITIAL PARAMETERS
# ==========================================

model = TaggedDIS("AV18", tagged="p")

model_p = TaggedDIS("AV18", tagged="p")
model_n = TaggedDIS("AV18", tagged="n")

E0 = 1.0
a0 = 1.05
pT0 = 0.10
phi0 = 0.0

E_values = np.linspace(0.30, 2.50, 150)
pT_values = np.linspace(0.001, 0.20, 200)
alpha_values = np.linspace(0.8, 1.2, 200)
phi_values = np.linspace(0, 2*np.pi, 300)
theta_values = np.linspace(0, 180, 181)

dsigma_label = r"$d\sigma$ [$\mu$b/GeV$^2$]"
sf_label = r"Structure function [GeV$^{-2}$]"

trap = getattr(np, "trapezoid", None) or np.trapz

# ==========================================
# GENERAL PLOTTING FUNCTION
# ==========================================

def plot(x, curves, xlabel, ylabel, title):

    plt.figure()

    for label, y in curves.items():
        y = np.broadcast_to(y, np.shape(x))
        plt.plot(x, y, label=label, linewidth=1.8)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()


def ratio(a, b):

    a, b = np.broadcast_arrays(a, b)

    return np.divide(
        a, b,
        out=np.full(a.shape, np.nan),
        where=np.abs(b) > 1e-15
    )


# ==========================================
# INTEGRATION GRID
# ==========================================

a_int = np.linspace(0.4, 1.6, 161)
pT_int = np.linspace(0.0001, 0.9, 141)

A, PT = np.meshgrid(a_int, pT_int, indexing="ij")


def integrate_sigma(dsigma):

    integrand = 2*np.pi*PT*dsigma/A

    integral_pT = trap(integrand, pT_int, axis=1)

    return trap(integral_pT, a_int)


def total_sigma(model, E, pol=None):

    sf, kin = structure_functions(model, E, A, PT)

    # Only TLL survives full azimuthal integration.
    if pol is not None:
        pol = Polarization(TLL=pol.TLL)

    dsigma = photo_dsigma(
        sf, E, phi_p=0.0, pol=pol
    )

    return integrate_sigma(dsigma)


# ==========================================
# 1-4. TOTAL CROSS SECTIONS
# ==========================================

if PLOT_TOTAL:

    E_total = np.linspace(0.3, 2.5, 80)

    sigma_p = np.array([
        total_sigma(model_p, E) for E in E_total
    ])

    sigma_n = np.array([
        total_sigma(model_n, E) for E in E_total
    ])

    sigma_total = sigma_p + sigma_n

    W_d = W_from_nu(E_total)

    sigma_CB = inclusive_sf(
        W_d, "d", quantity="sigma_T", Q2=0.0
    )

    # PLOT 1: Total cross section

    plot(
        E_total,
        {
            "Proton tagged": sigma_p,
            "Neutron tagged": sigma_n,
            "Total IA": sigma_total
        },
        r"$E_\gamma$ [GeV]",
        r"$\sigma$ [$\mu$b]",
        "Total Photoabsorption Cross Section"
    )

    # PLOT 2: Comparison with inclusive model

    plot(
        E_total,
        {
            "Tagged IA": sigma_total,
            "Christy-Bosted": sigma_CB
        },
        r"$E_\gamma$ [GeV]",
        r"$\sigma$ [$\mu$b]",
        "Comparison with Inclusive Deuteron"
    )

    # PLOT 3: Ratio to Christy-Bosted

    plot(
        E_total,
        {"IA / CB": ratio(sigma_total, sigma_CB)},
        r"$E_\gamma$ [GeV]",
        r"$\sigma_{\rm IA}/\sigma_{\rm CB}$",
        "Total Cross Section Ratio"
    )

    plt.axhline(1, color="black", linestyle="--")

    # PLOT 4: Proton-tagged / neutron-tagged

    plot(
        E_total,
        {"p-tag / n-tag": ratio(sigma_p, sigma_n)},
        r"$E_\gamma$ [GeV]",
        r"$\sigma_{p\rm-tag}/\sigma_{n\rm-tag}$",
        "Spectator Tagging Ratio"
    )

    plt.axhline(1, color="black", linestyle="--")


# ==========================================
# 5-9. DIFFERENTIAL CROSS SECTIONS
# ==========================================

if PLOT_DIFFERENTIAL:

    # PLOT 5: Energy dependence for different pT

    curves = {}

    for pt in [0.0, 0.05, 0.10, 0.15, 0.20]:

        sf, kin = structure_functions(
            model, E_values, a0, pt
        )

        curves[f"pT = {pt} GeV"] = photo_dsigma(
            sf, E_values, phi0
        )

    plot(
        E_values, curves,
        r"$E_\gamma$ [GeV]", dsigma_label,
        "Photon Energy Dependence at Different pT"
    )

    # PLOT 6: Energy dependence for different alpha

    curves = {}

    for a in [0.85, 0.95, 1.0, 1.05, 1.15]:

        sf, kin = structure_functions(
            model, E_values, a, pT0
        )

        curves[fr"$\alpha_p={a}$"] = photo_dsigma(
            sf, E_values, phi0
        )

    plot(
        E_values, curves,
        r"$E_\gamma$ [GeV]", dsigma_label,
        "Photon Energy Dependence at Different Alpha"
    )

    # PLOT 7: Transverse momentum dependence

    curves = {}

    for a in [0.85, 0.95, 1.0, 1.05, 1.15]:

        sf, kin = structure_functions(
            model, E0, a, pT_values
        )

        curves[fr"$\alpha_p={a}$"] = photo_dsigma(
            sf, E0, phi0
        )

    plot(
        pT_values, curves,
        r"$p_T$ [GeV]", dsigma_label,
        "Transverse Momentum Dependence"
    )

    # PLOT 8: Alpha dependence

    curves = {}

    for pt in [0.0, 0.05, 0.10, 0.15, 0.20]:

        sf, kin = structure_functions(
            model, E0, alpha_values, pt
        )

        curves[f"pT = {pt} GeV"] = photo_dsigma(
            sf, E0, phi0
        )

    plot(
        alpha_values, curves,
        r"$\alpha_p$", dsigma_label,
        "Light-Front Momentum Fraction Dependence"
    )

    # PLOT 9: Cross section versus invariant mass

    curves = {}

    for pt in [0.05, 0.10, 0.15, 0.20]:

        sf, kin = structure_functions(
            model, E_values, a0, pt
        )

        curves[f"pT = {pt} GeV"] = photo_dsigma(
            sf, E_values, phi0
        )

    plot(
        kin["W_on"], curves,
        r"$W_n$ [GeV]", dsigma_label,
        "Invariant Mass Dependence"
    )


# ==========================================
# 10-14. STRUCTURE FUNCTIONS
# ==========================================

if PLOT_STRUCTURE_FUNCTIONS:

    labels = {
        "UU_T": r"$F_{UU,T}$",
        "UTLL_T": r"$F_{UT_{LL},T}$",
        "UTLT_T": r"$F_{UT_{LT}}$",
        "UTTT_T": r"$F_{UT_{TT}}$"
    }

    sf, kin = structure_functions(
        model, E0, a0, pT_values
    )

    # PLOT 10: Unpolarized structure function

    plot(
        pT_values,
        {labels["UU_T"]: sf["UU_T"]},
        r"$p_T$ [GeV]", sf_label,
        "Unpolarized Structure Function"
    )

    # PLOT 11: Tensor structure functions

    plot(
        pT_values,
        {
            labels[k]: sf[k]
            for k in ["UTLL_T", "UTLT_T", "UTTT_T"]
        },
        r"$p_T$ [GeV]", sf_label,
        "Tensor Structure Functions"
    )

    plt.axhline(0, color="black", linewidth=0.8)

    # PLOT 12: Structure functions versus energy

    sf_E, kin = structure_functions(
        model, E_values, a0, pT0
    )

    plot(
        E_values,
        {labels[k]: sf_E[k] for k in labels},
        r"$E_\gamma$ [GeV]", sf_label,
        "Structure Functions vs. Photon Energy"
    )

    # PLOT 13: Structure functions versus alpha

    sf_a, kin = structure_functions(
        model, E0, alpha_values, pT0
    )

    plot(
        alpha_values,
        {labels[k]: sf_a[k] for k in labels},
        r"$\alpha_p$", sf_label,
        "Structure Functions vs. Alpha"
    )

    # PLOT 14: Relative tensor contributions

    plot(
        pT_values,
        {
            labels[k]: ratio(sf[k], sf["UU_T"])
            for k in ["UTLL_T", "UTLT_T", "UTTT_T"]
        },
        r"$p_T$ [GeV]",
        r"$F_i/F_{UU,T}$",
        "Relative Tensor Contributions"
    )

    plt.axhline(0, color="black", linewidth=0.8)


# ==========================================
# 15-18. TENSOR ASYMMETRIES
# ==========================================

if PLOT_TENSOR_ASYMMETRIES:

    # PLOT 15: Tensor asymmetry versus pT

    sf, kin = structure_functions(
        model, E0, a0, pT_values
    )

    curves = {}

    for theta in [0, 30, 45, 60, 90]:

        curves[fr"$\theta_N={theta}^\circ$"] = (
            tensor_asymmetry(
                sf,
                phi_p=phi0,
                theta_N=np.deg2rad(theta)
            )
        )

    plot(
        pT_values, curves,
        r"$p_T$ [GeV]", r"$A_T$",
        "Tensor Asymmetry vs. Transverse Momentum"
    )

    # PLOT 16: Tensor asymmetry versus alpha

    curves = {}

    for pt in [0.05, 0.10, 0.15, 0.20]:

        sf, kin = structure_functions(
            model, E0, alpha_values, pt
        )

        curves[f"pT = {pt} GeV"] = tensor_asymmetry(
            sf, theta_N=0
        )

    plot(
        alpha_values, curves,
        r"$\alpha_p$", r"$A_T$",
        "Tensor Asymmetry vs. Alpha"
    )

    # PLOT 17: Target orientation dependence

    curves = {}

    for pt in [0.05, 0.10, 0.15, 0.20]:

        sf, kin = structure_functions(
            model, E0, a0, pt
        )

        curves[f"pT = {pt} GeV"] = np.array([
            tensor_asymmetry(
                sf, theta_N=np.deg2rad(theta)
            )
            for theta in theta_values
        ])

    plot(
        theta_values, curves,
        r"$\theta_N$ [degrees]", r"$A_T$",
        "Tensor Asymmetry vs. Target Orientation"
    )

    # PLOT 18: Azimuthal dependence

    sf, kin = structure_functions(
        model, E0, a0, pT0
    )

    curves = {}

    for theta in [0, 30, 45, 60, 90]:

        curves[fr"$\theta_N={theta}^\circ$"] = (
            tensor_asymmetry(
                sf,
                phi_p=phi_values,
                theta_N=np.deg2rad(theta)
            )
        )

    plot(
        np.rad2deg(phi_values), curves,
        r"$\phi_p$ [degrees]", r"$A_T$",
        "Azimuthal Tensor Asymmetry"
    )


# ==========================================
# 19-22. TARGET POLARIZATION
# ==========================================

if PLOT_POLARIZATION:

    # PLOT 19: Individual spin states

    sf, kin = structure_functions(
        model, E0, a0, pT_values
    )

    curves = {}

    for spin in [+1, 0, -1]:

        pol = Polarization.pure_state(
            spin, 0.0, 0.0
        )

        curves[f"Spin = {spin}"] = photo_dsigma(
            sf, E0, phi0, pol=pol
        )

    curves["Unpolarized"] = photo_dsigma(
        sf, E0, phi0
    )

    plot(
        pT_values, curves,
        r"$p_T$ [GeV]", dsigma_label,
        "Cross Sections for Different Spin States"
    )

    # PLOT 20: Angular dependence of spin states

    sf, kin = structure_functions(
        model, E0, a0, pT0
    )

    curves = {}

    for spin in [+1, 0, -1]:

        pol = Polarization.pure_state(
            spin, np.pi/4, 0.0
        )

        curves[f"Spin = {spin}"] = photo_dsigma(
            sf, E0, phi_values, pol=pol
        )

    plot(
        np.rad2deg(phi_values), curves,
        r"$\phi_p$ [degrees]", dsigma_label,
        "Angular Dependence of Polarized Cross Sections"
    )

    # PLOT 21: FU, FS, FT decomposition

    sf, kin = structure_functions(
        model, E0, a0, pT_values
    )

    pol = Polarization.pure_state(
        +1, np.pi/4, 0.0
    )

    response = photo_response(
        sf, phi0, pol=pol
    )

    plot(
        pT_values,
        {
            r"$\mathcal{F}_U$": response["FU"],
            r"$\mathcal{F}_S$": response["FS"],
            r"$\mathcal{F}_T$": response["FT"],
            "Total": response["total"]
        },
        r"$p_T$ [GeV]", sf_label,
        "Individual Hadronic Response Contributions"
    )

    # PLOT 22: Integrated polarized cross sections

    E_pol = np.linspace(0.3, 2.5, 60)

    curves = {}

    for spin in [+1, 0, -1]:

        pol = Polarization.pure_state(
            spin, 0.0, 0.0
        )

        curves[f"Spin = {spin}"] = np.array([
            total_sigma(model_p, E, pol)
            + total_sigma(model_n, E, pol)
            for E in E_pol
        ])

    plot(
        E_pol, curves,
        r"$E_\gamma$ [GeV]",
        r"$\sigma$ [$\mu$b]",
        "Integrated Cross Sections for Spin States"
    )


# ==========================================
# 23-24. TWO-DIMENSIONAL HEATMAPS
# ==========================================

if PLOT_HEATMAPS:

    a_grid = np.linspace(0.8, 1.2, 200)
    pt_grid = np.linspace(0.001, 0.20, 200)

    AA, PP = np.meshgrid(
        a_grid, pt_grid, indexing="ij"
    )

    sf, kin = structure_functions(
        model, E0, AA, PP
    )

    # PLOT 23: Differential cross section heatmap

    dsigma = photo_dsigma(sf, E0, phi0)

    plt.figure()

    plt.pcolormesh(
        AA, PP, dsigma,
        shading="auto", cmap="viridis"
    )

    plt.colorbar(label=dsigma_label)
    plt.xlabel(r"$\alpha_p$")
    plt.ylabel(r"$p_T$ [GeV]")
    plt.title("Differential Cross Section")
    plt.tight_layout()

    # PLOT 24: Tensor asymmetry heatmap

    AT = tensor_asymmetry(
        sf, theta_N=0.0
    )

    plt.figure()

    lim = np.nanmax(np.abs(AT))

    plt.pcolormesh(
        AA, PP, AT,
        shading="auto", cmap="coolwarm",
        vmin=-lim, vmax=lim
    )

    plt.colorbar(label=r"$A_T$")
    plt.xlabel(r"$\alpha_p$")
    plt.ylabel(r"$p_T$ [GeV]")
    plt.title("Tensor Asymmetry")
    plt.tight_layout()


# ==========================================
# 25-26. SINGLE-DIFFERENTIAL CROSS SECTIONS
# ==========================================

if PLOT_INTEGRATED:

    curves_pt = {}
    curves_alpha = {}

    for E in [0.5, 0.8, 1.0, 1.5, 2.0]:

        sf, kin = structure_functions(
            model, E, A, PT
        )

        dsigma = photo_dsigma(sf, E, phi0)

        integrand = 2*np.pi*PT*dsigma/A

        # Integrate over alpha
        dsigma_dpT = trap(
            integrand, a_int, axis=0
        )

        # Integrate over pT
        dsigma_dalpha = trap(
            integrand, pT_int, axis=1
        )

        curves_pt[f"E = {E} GeV"] = dsigma_dpT

        curves_alpha[f"E = {E} GeV"] = dsigma_dalpha

    # PLOT 25: d sigma / d pT

    plot(
        pT_int, curves_pt,
        r"$p_T$ [GeV]",
        r"$d\sigma/dp_T$ [$\mu$b/GeV]",
        "Integrated Transverse Momentum Distribution"
    )

    # PLOT 26: d sigma / d alpha

    plot(
        a_int, curves_alpha,
        r"$\alpha_p$",
        r"$d\sigma/d\alpha_p$ [$\mu$b]",
        "Integrated Light-Front Distribution"
    )


# ==========================================
# 27-28. WAVEFUNCTION COMPARISONS
# ==========================================

if PLOT_WAVEFUNCTIONS:

    curves_sigma = {}
    curves_AT = {}

    for wf in ["AV18", "CDBonn", "Paris"]:

        m = TaggedDIS(wf, tagged="p")

        sf, kin = structure_functions(
            m, E0, a0, pT_values
        )

        curves_sigma[wf] = photo_dsigma(
            sf, E0, phi0
        )

        curves_AT[wf] = tensor_asymmetry(
            sf, theta_N=0.0
        )

    # PLOT 27: Cross-section comparison

    plot(
        pT_values, curves_sigma,
        r"$p_T$ [GeV]", dsigma_label,
        "Deuteron Wavefunction Comparison"
    )

    # PLOT 28: Tensor asymmetry comparison

    plot(
        pT_values, curves_AT,
        r"$p_T$ [GeV]", r"$A_T$",
        "Tensor Asymmetry for Different Wavefunctions"
    )


# ==========================================
# 29-31. PHYSICS CHECKS
# ==========================================

if PLOT_CHECKS:

    # PLOT 29: On-shell vs. actual invariant mass

    sf, kin = structure_functions(
        model, E0, a0, pT_values
    )

    plot(
        pT_values,
        {
            r"$W_{\rm on}$": kin["W_on"],
            r"$W_X$": kin["W_X"]
        },
        r"$p_T$ [GeV]",
        r"$W$ [GeV]",
        "On-Shell and Actual Invariant Mass"
    )

    # PLOT 30: Linear polarization independence

    sf, kin = structure_functions(
        model, E0, a0, pT0
    )

    curves = {}

    for Pl in [0.0, 0.5, 1.0]:

        curves[fr"$P_\ell={Pl}$"] = photo_dsigma(
            sf,
            E0,
            phi_values,
            P_lin=Pl,
            psi=0.0
        )

    plot(
        np.rad2deg(phi_values), curves,
        r"$\phi_p$ [degrees]", dsigma_label,
        "Linear Polarization Check"
    )

    # PLOT 31: Circular polarization sensitivity
    #
    # IMPORTANT:
    # A1 = 1 is a unit-response diagnostic.
    # It is NOT a physical neutron A1 model.

    def unit_A1(W, nucleon):
        return np.ones_like(W)

    sf, kin = structure_functions(
        model, E0, a0, pT_values,
        A1=unit_A1
    )

    curves = {}

    for theta in [0, 45, 90]:

        curves[fr"$\theta_N={theta}^\circ$"] = (
            circular_asymmetry(
                sf,
                phi_p=phi0,
                theta_N=np.deg2rad(theta)
            )
        )

    plot(
        pT_values, curves,
        r"$p_T$ [GeV]",
        r"$A_{\rm circ}/A_1$",
        "Circular Asymmetry Sensitivity (Unit A1)"
    )


# ==========================================
# PRINT NUMERICAL VALUES
# ==========================================

sf, kin = structure_functions(
    model, E0, a0, pT0
)

print("\nKINEMATICS")
print("E_gamma =", E0, "GeV")
print("alpha_p =", a0)
print("pT =", pT0, "GeV")
print("W_on =", kin["W_on"], "GeV")
print("W_X =", kin["W_X"], "GeV")

print("\nSTRUCTURE FUNCTIONS")

for name, value in sf.items():
    print(f"{name:20s} = {value}")

print("\nCROSS SECTIONS")

print("Unpolarized:",
      photo_dsigma(sf, E0, phi0))

for spin in [+1, 0, -1]:

    pol = Polarization.pure_state(
        spin, 0.0, 0.0
    )

    print(
        f"Spin {spin}:",
        photo_dsigma(sf, E0, phi0, pol=pol)
    )

print("\nTENSOR ASYMMETRIES")

print("Parallel:",
      tensor_asymmetry(sf, theta_N=0))

print("Perpendicular:",
      tensor_asymmetry(sf, theta_N=np.pi/2))

print("\nTOTAL CROSS SECTIONS")

print("Proton tagged:", total_sigma(model_p, E0))
print("Neutron tagged:", total_sigma(model_n, E0))

print(
    "Total IA:",
    total_sigma(model_p, E0)
    + total_sigma(model_n, E0),
    "microbarn"
)

plt.show()
