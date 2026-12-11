r"""Tagged photoproduction on the polarized deuteron (Q^2 = 0) in the impulse approximation.

Process: gamma(k, P_circ, P_lin, psi) + D(p_D | S_D, T_D) -> X + p(p_p), tagged spectator
proton and active neutron (``TaggedDIS(..., tagged="n")`` swaps the roles).

This is the Q^2 -> 0 limit of the tagged-DIS IA structure functions of
:class:`~taggedpd.crosssection.TaggedDIS`:

* transverse unpolarized/tensor (UU_T, UTLL_T, UTLT_T, UTTT_T) = h P F_T with
  F_T = 2 F1(W_n, Q^2=0). Exact in the IA: the W2 (eps.p_n)^2 term vanishes as W2 ~ Q^2.
* circular photon, vector target (circSL, circST_cos1) = h P G_L with G_L = 2 g1(W_n, 0)
  = A1 F_T, A1 = (sigma_1/2 - sigma_3/2)/(sigma_1/2 + sigma_3/2). With q^+ = 0 the
  g2 terms cancel exactly and only the nucleon LF helicity (P.SL_SL, P.ST_SL) couples.
* longitudinal / LT-interference structures: absent at Q^2 = 0.
* all linear-photon structures (l...): zero in the IA (W2 ~ Q^2 again).
* T-odd structures (UST_sin1, lSL_sin2, lST_*, circTLT_sin1, circTTT_sin2): zero in the IA.

h = 2[2(2pi)^3]/(2 - alpha_p) and the LF densities P are the same as in tagged DIS.
The nucleon input is evaluated at the on-shell W_n^2 = m^2 + (2 - alpha_p) M_D E_gamma.

Cross section (:func:`photo_dsigma`):

.. math::
    \frac{d\sigma}{d\Gamma_p} = \frac{2\pi^2\alpha}{p_D\cdot k}\,\mathcal F,
    \qquad d\Gamma_p = \frac{1}{2(2\pi)^3}\frac{d\alpha_p}{\alpha_p}d^2p_T,

from sigma_gammaN = 2 pi^2 alpha F_T / (p_n.k) (Hand convention, as in the Christy-Bosted
fit) and p_n.k = (2 - alpha_p)/2 p_D.k. :func:`normalization_checks` verifies this against
the inclusive deuteron sigma_T. Notebook: notebooks/photo_observables_highE.ipynb.
"""

from __future__ import annotations

import os
import sys

import numpy as np

if not __package__:
    # run directly as a script (e.g. VS Code "Run Python File"): make the
    # repository root importable so the absolute imports below work
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from taggedpd.constants import ALPHA_EM, GEV2_TO_NB, M_DEUTERON, M_NUCLEON, M_PROTON, TWO_2PI3
from taggedpd.crosssection import Polarization, TaggedDIS
from taggedpd.inclusive import inclusive_sf

__all__ = ["SF_NAMES", "IA_ZERO", "UB_GEV2", "photo_kinematics", "spectator_phase_space",
           "photon_density_matrix", "structure_functions", "photo_response", "photo_dsigma",
           "tensor_asymmetry", "circular_asymmetry", "linear_asymmetry", "normalization_checks"]

UB_GEV2 = GEV2_TO_NB / 1e3  # 1 GeV^-2 = 389.38 microbarn


# ===========================================================================
# kinematics
# ===========================================================================
def photo_kinematics(E_gamma, alpha_p, pT):
    """Spectator and active-nucleon kinematics in the deuteron rest frame.

    The z axis points opposite to the photon. Returns a dict with the spectator energy
    ``E_p`` and ``pz``, the active-nucleon virtuality ``p_active_sq``, the invariant mass
    of X (``W_X``, off shell; ``W_on``, on-shell prescription used for the nucleon input)
    and the gamma-D invariant ``s``.
    """
    E_gamma, alpha_p, pT = (np.asarray(v, float) for v in (E_gamma, alpha_p, pT))
    if np.any(E_gamma <= 0) or np.any((alpha_p <= 0) | (alpha_p >= 2)):
        raise ValueError("Invalid photon energy or alpha_p")

    p_plus = alpha_p * M_DEUTERON / 2
    E_p = (p_plus**2 + M_NUCLEON**2 + pT**2) / (2 * p_plus)
    pz = p_plus - E_p
    p_active_sq = (M_DEUTERON - E_p)**2 - pz**2 - pT**2   # active nucleon is off shell
    two_pq = M_DEUTERON * E_gamma * (2 - alpha_p)         # 2 p_n.q with q^+ = 0

    return {
        "E_p": E_p,
        "pz": pz,
        "p_active_sq": p_active_sq,
        "W_X": np.sqrt(np.maximum(p_active_sq + two_pq, 0)),
        "W_on": np.sqrt(M_NUCLEON**2 + two_pq),             # = DIS x_n prescription
        "s": M_DEUTERON**2 + 2 * M_DEUTERON * E_gamma,
    }


def spectator_phase_space():
    """Coefficient of d(alpha_p)/alpha_p d^2pT in dGamma_p: 1/[2(2pi)^3]."""
    return 1 / TWO_2PI3


def photon_density_matrix(P_circ=0, P_lin=0, psi=0):
    """2x2 photon helicity density matrix for circular P_circ and linear P_lin at angle psi."""
    if P_circ**2 + P_lin**2 > 1 + 1e-12:
        raise ValueError("Unphysical photon polarization")
    return 0.5 * np.array([
        [1 + P_circ, -P_lin * np.exp(-2j * psi)],
        [-P_lin * np.exp(2j * psi), 1 - P_circ],
    ])


# ===========================================================================
# structure functions
# ===========================================================================
SF_NAMES = [
    # unpolarized target
    "UU_T", "lU_cos2",
    # vector-polarized target
    "lSL_sin2", "circSL", "UST_sin1", "lST_sin1", "lST_sin3", "circST_cos1",
    # tensor-polarized target
    "UTLL_T", "lTLL_cos2",
    "UTLT_T", "lTLT_cos1", "lTLT_cos3", "circTLT_sin1",
    "UTTT_T", "lTTT_const", "lTTT_cos4", "circTTT_sin2",
]

#: structure functions that vanish identically in the IA at Q^2 = 0
IA_ZERO = (
    # linear photon polarization: W2 (eps.p_n)^2 term ~ Q^2
    "lU_cos2", "lTLL_cos2", "lTLT_cos1", "lTLT_cos3", "lTTT_const", "lTTT_cos4",
    # T-odd
    "UST_sin1", "lSL_sin2", "lST_sin1", "lST_sin3", "circTLT_sin1", "circTTT_sin2",
)


def structure_functions(model, E_gamma, alpha_p, pT, A1=None):
    """All 18 IA structure functions [GeV^-2] at Q^2 = 0; returns (sf, kin).

    Parameters
    ----------
    model : TaggedDIS
        Provides the LF densities (``model.lf``) and the active nucleon (``model.active``).
    E_gamma : photon energy in the deuteron rest frame [GeV]
    alpha_p, pT : spectator LF fraction and transverse momentum [GeV]
    A1 : callable(W, nucleon) -> real-photon helicity asymmetry, optional
        (sigma_1/2 - sigma_3/2)/(sigma_1/2 + sigma_3/2). Without it, circSL and
        circST_cos1 are None (photo_response raises if they are needed).
    """
    P = model.lf(alpha_p, pT)
    kin = photo_kinematics(E_gamma, alpha_p, pT)
    W = kin["W_on"]

    FT = inclusive_sf(W, model.active, quantity="F_T", Q2=0.0)   # 2 F1(W, Q^2=0)
    if not np.all(np.isfinite(FT)):
        raise ValueError("W outside the inclusive model range")
    GL = None if A1 is None else A1(W, model.active) * FT         # 2 g1(W, Q^2=0)

    h = 2 * TWO_2PI3 / (2 - np.asarray(alpha_p, float))
    zero = np.zeros_like(h * P.UU)
    sf = {name: zero for name in IA_ZERO}

    sf["UU_T"] = h * P.UU * FT
    sf["circSL"] = None if GL is None else h * P.SL_SL * GL
    sf["circST_cos1"] = None if GL is None else h * P.ST_SL * GL
    sf["UTLL_T"] = h * np.sqrt(3 / 2) * P.TLL_U * FT
    sf["UTLT_T"] = h * np.sqrt(2) * P.TLT_U * FT
    sf["UTTT_T"] = h / np.sqrt(2) * P.TTT_U * FT

    return {name: sf[name] for name in SF_NAMES}, kin


# ===========================================================================
# angular decomposition and cross section
# ===========================================================================
def photo_response(sf, phi_p, pol=None, P_circ=0, P_lin=0, psi=0):
    """Hadronic response {FU, FS, FT, total} for the given target and photon polarization.

    phi_p is the spectator azimuth; with an unpolarized photon only differences to the
    target angles (phi_S, phi_TL, phi_TT) are physical. Structure functions whose
    coefficient vanishes are skipped, so ``None`` entries are allowed there.
    """
    pol = Polarization() if pol is None else pol
    photon_density_matrix(P_circ, P_lin, psi)   # validates the photon polarization

    f = np.asarray(phi_p)
    pc, pl = P_circ, P_lin
    SL, ST = pol.SL, pol.ST
    TLL, TLT, TTT = pol.TLL, pol.TLT, pol.TTT
    phiS, phiTL, phiTT = pol.phi_S, pol.phi_TL, pol.phi_TT

    weights = {
        # unpolarized
        "UU_T": 0.5,
        "lU_cos2": 0.5 * pl * np.cos(2 * f - 2 * psi),
        # vector
        "lSL_sin2": 0.5 * pl * SL * np.sin(2 * f - 2 * psi),
        "circSL": 0.5 * pc * SL,
        "UST_sin1": 0.5 * ST * np.sin(f - phiS),
        "lST_sin1": 0.5 * pl * ST * np.sin(f + phiS - 2 * psi),
        "lST_sin3": 0.5 * pl * ST * np.sin(3 * f - phiS - 2 * psi),
        "circST_cos1": 0.5 * pc * ST * np.cos(f - phiS),
        # tensor
        "UTLL_T": 0.5 * TLL,
        "lTLL_cos2": 0.5 * pl * TLL * np.cos(2 * f - 2 * psi),
        "UTLT_T": 0.5 * TLT * np.cos(f - phiTL),
        "lTLT_cos1": 0.5 * pl * TLT * np.cos(f + phiTL - 2 * psi),
        "lTLT_cos3": 0.5 * pl * TLT * np.cos(3 * f - phiTL - 2 * psi),
        "circTLT_sin1": 0.5 * pc * TLT * np.sin(f - phiTL),
        "UTTT_T": 0.5 * TTT * np.cos(2 * f - 2 * phiTT),
        "lTTT_const": 0.5 * pl * TTT * np.cos(2 * psi - 2 * phiTT),
        "lTTT_cos4": 0.5 * pl * TTT * np.cos(4 * f - 2 * phiTT - 2 * psi),
        "circTTT_sin2": 0.5 * pc * TTT * np.sin(2 * f - 2 * phiTT),
    }

    groups = {"FU": SF_NAMES[:2], "FS": SF_NAMES[2:8], "FT": SF_NAMES[8:]}
    result = {}
    for group, names in groups.items():
        total = 0.0
        for name in names:
            coefficient = weights[name]
            if np.all(np.abs(coefficient) < 1e-14):
                continue
            if sf[name] is None:
                raise NotImplementedError(f"Missing structure function: {name}")
            total = total + coefficient * sf[name]
        result[group] = total
    result["total"] = result["FU"] + result["FS"] + result["FT"]
    return result


def photo_dsigma(sf, E_gamma, phi_p, pol=None, P_circ=0, P_lin=0, psi=0, ub=True):
    """d sigma / [(d alpha_p / alpha_p) d^2 pT]  [microbarn / GeV^2] (``ub=False``: GeV^-4).

    (2 pi^2 alpha / p_D.k) x [2(2pi)^3]^-1 x 2 photo_response, see the module docstring
    (the factor 2 makes UU_T enter with weight 1).
    """
    response = photo_response(sf, phi_p, pol, P_circ, P_lin, psi)["total"]
    pk = M_DEUTERON * np.asarray(E_gamma, float)
    out = 2 * np.pi**2 * ALPHA_EM / pk * spectator_phase_space() * 2 * response
    return out * UB_GEV2 if ub else out


# ===========================================================================
# asymmetries (pure deuteron states along N(theta_N, phi_N); e_z opposite to the photon)
# ===========================================================================
def tensor_asymmetry(sf, phi_p=0, theta_N=0, phi_N=0):
    """A_T = [s(+) + s(-) - 2 s(0)] / [s(+) + s(-) + s(0)], unpolarized photon.

    Equal to 2 x (tensor part of the Lambda = +1 state) / UU_T. Independent of E_gamma
    and of the nucleon input in the IA (F_T cancels).
    """
    pol = Polarization.pure_state(+1, theta_N, phi_N)
    tensor = (pol.TLL * sf["UTLL_T"]
              + pol.TLT * np.cos(phi_p - pol.phi_TL) * sf["UTLT_T"]
              + pol.TTT * np.cos(2 * phi_p - 2 * pol.phi_TT) * sf["UTTT_T"])
    return 2 * tensor / sf["UU_T"]


def circular_asymmetry(sf, phi_p=0, theta_N=0):
    """Double-spin asymmetry [s(++) - s(-+) - s(+-) + s(--)] / sum, s(photon helicity, Lambda).

    Needs circSL / circST_cos1, i.e. ``structure_functions(..., A1=...)``.
    """
    a = {}
    for helicity in (+1, -1):
        for spin in (+1, -1):
            pol = Polarization.pure_state(spin, theta_N, 0)
            a[(helicity, spin)] = photo_response(sf, phi_p, pol, P_circ=helicity)["total"]
    numerator = a[(1, 1)] - a[(-1, 1)] - a[(1, -1)] + a[(-1, -1)]
    return numerator / sum(a.values())


def linear_asymmetry(sf, phi_p=0, theta_N=0, psi=0):
    """Linear-photon x vector-target asymmetry for photon planes psi and psi + pi/2 (0 in the IA)."""
    a = {}
    other = psi + np.pi / 2
    for angle in (psi, other):
        for spin in (+1, -1):
            pol = Polarization.pure_state(spin, theta_N, 0)
            a[(angle, spin)] = photo_response(sf, phi_p, pol, P_lin=1.0, psi=angle)["total"]
    numerator = a[(psi, 1)] - a[(other, 1)] - a[(psi, -1)] + a[(other, -1)]
    return numerator / sum(a.values())


# ===========================================================================
# normalization checks
# ===========================================================================
def _spectator_grid(a_range=(0.4, 1.6), n_a=481, pT_max=0.9, n_pT=361):
    """(A, PT) mesh and an integrator over dalpha d^2pT."""
    a = np.linspace(*a_range, n_a)
    pT = np.linspace(1e-4, pT_max, n_pT)
    A, PT = np.meshgrid(a, pT, indexing="ij")
    trap = getattr(np, "trapezoid", None) or np.trapz

    def int_dalpha_d2pT(f):
        return trap(trap(2 * np.pi * PT * f, pT, axis=1), a)

    return A, PT, int_dalpha_d2pT


def normalization_checks(wavefunction="AV18", E_gamma=(0.5, 0.8, 1.2), A1=None,
                         rtol_xsec=0.03, verbose=True):
    """Run the normalization checks of the Q^2 = 0 IA model; returns {name: (value, target, ok)}.

    1. number density   int dGamma_p h P.UU (2-alpha_p)/2 = 1  (one active nucleon)
    2. tensor number    int dGamma_p h P.TLL_U (2-alpha_p)/2 = 0
    3. S_L transfer     int dGamma_p h P.SL_SL (2-alpha_p)/2 = 1 - 3/2 P_D
    4. F_T <-> sigma_T  sigma_T = 2 pi^2 alpha F_T / (p.k), Hand convention with M_p
    5. cross section    p-tag + n-tag, integrated over the spectator, = sigma_T(gamma d)
                        of Christy-Bosted (within ``rtol_xsec``; IA, no FSI) per E_gamma
    6. positivity       all pure deuteron states x photon helicities give rates >= 0
                        (uses ``A1``, default the extreme A1 = -1)
    """
    out = {}
    A, PT, integ = _spectator_grid()
    dGamma = 1 / (A * TWO_2PI3)                      # per dalpha d^2pT
    h = 2 * TWO_2PI3 / (2 - A)

    models = {t: TaggedDIS(wavefunction, tagged=t) for t in ("p", "n")}
    lf = models["p"].lf
    P = lf(A, PT)
    P_D = lf.wf.norm_D / lf.wf.norm

    def number(dens):
        return integ(dGamma * h * dens * (2 - A) / 2)

    v = number(P.UU)
    out["number density"] = (v, 1.0, abs(v - 1) < 2e-3)
    v = number(P.TLL_U)
    out["tensor number"] = (v, 0.0, abs(v) < 5e-3)
    v = number(P.SL_SL)
    out["S_L transfer (1 - 1.5 P_D)"] = (v, 1 - 1.5 * P_D, abs(v - (1 - 1.5 * P_D)) < 1e-2)

    W = np.array([1.2, 1.5, 1.9])
    pk = (W**2 - M_PROTON**2) / 2
    ratio = inclusive_sf(W, "n", "sigma_T") / (
        2 * np.pi**2 * ALPHA_EM * inclusive_sf(W, "n", "F_T") / pk * UB_GEV2)
    v = float(np.max(np.abs(ratio - 1)))
    out["F_T <-> sigma_T (max |dev|)"] = (v, 0.0, v < 1e-3)

    for E in np.atleast_1d(E_gamma):
        tot = 0.0
        for m in models.values():
            sf, _ = structure_functions(m, E, A, PT)
            tot += integ(photo_dsigma(sf, E, 0.0) / A)   # dsigma/(dalpha/alpha d^2pT) -> sigma
        W_d = np.sqrt(M_PROTON**2 + 2 * M_PROTON * E)   # CB deuteron: free-proton W
        r = tot / float(inclusive_sf(W_d, "d", "sigma_T"))
        out[f"sigma(p+n tag)/sigma_d  E={E:g} GeV"] = (r, 1.0, abs(r - 1) < rtol_xsec)

    A1_pos = A1 if A1 is not None else (lambda W, n: -1.0 + 0 * W)
    E0 = float(np.atleast_1d(E_gamma)[0])
    sf, _ = structure_functions(models["p"], E0, 1.05, np.linspace(0.01, 0.5, 50), A1=A1_pos)
    worst = np.inf
    for th in (0.0, 0.7, np.pi / 2):
        for phi_p in (0.0, 1.0, 2.5):
            for L in (1, 0, -1):
                for pc in (1, -1):
                    r = photo_response(sf, phi_p, Polarization.pure_state(L, th, 0.0),
                                       P_circ=pc)["total"]
                    worst = min(worst, float(np.min(r / sf["UU_T"])))
    out["positivity (min rate / UU_T)"] = (worst, 0.0, worst >= -1e-12)

    if verbose:
        print("Normalization checks (tagged photoproduction, IA, Q^2 = 0)")
        for name, (val, target, ok) in out.items():
            print(f"  [{'ok' if ok else 'FAIL'}] {name:38s} {val: .5f}   (target {target:.5f})")
    return out


if __name__ == "__main__":
    # python taggedpd/tagged_photo.py  or  python -m taggedpd.tagged_photo
    # (plots: notebooks/photo_observables_highE.ipynb)
    checks = normalization_checks()
    if not all(ok for _, _, ok in checks.values()):
        print("WARNING: some normalization checks failed")
