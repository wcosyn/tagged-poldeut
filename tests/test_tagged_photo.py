"""Tagged photoproduction at Q^2 = 0 (taggedpd.tagged_photo).

Two layers of checks:

* ``test_normalization_checks`` runs the module's own ``normalization_checks()`` table;
* the physics tests below recompute each relation independently (own grid, own
  integrals), so a bug inside ``normalization_checks`` cannot hide a real problem.

Every test prints its numbers (also without ``pytest -s``).
"""

import numpy as np
import pytest

from taggedpd import Polarization, TaggedDIS, inclusive_sf
from taggedpd.constants import ALPHA_EM, M_PROTON, TWO_2PI3
from taggedpd.tagged_photo import (IA_ZERO, SF_NAMES, UB_GEV2, normalization_checks,
                                   photo_dsigma, photo_response, structure_functions,
                                   tensor_asymmetry)

_trap = getattr(np, "trapezoid", None) or np.trapz

# independent spectator grid in (alpha_p, pT)
_a = np.linspace(0.4, 1.6, 481)
_pT = np.linspace(1e-4, 0.9, 361)
_A, _PT = np.meshgrid(_a, _pT, indexing="ij")


def _int_dalpha_d2pT(f):
    return _trap(_trap(2 * np.pi * _PT * f, _pT, axis=1), _a)


@pytest.fixture(scope="module")
def model():
    return TaggedDIS("AV18", tagged="p")


@pytest.fixture
def show(capsys):
    """print() that is visible even when pytest captures output."""
    def _show(*args):
        with capsys.disabled():
            print(*args)
    return _show


# ===========================================================================
# 1. the module's normalization table
# ===========================================================================
def test_normalization_checks(show):
    show()
    res = normalization_checks(verbose=False)
    show("Normalization checks (tagged photoproduction, IA, Q^2 = 0)")
    for name, (val, target, ok) in res.items():
        show(f"  [{'ok' if ok else 'FAIL'}] {name:38s} {val: .5f}   (target {target:.5f})")
    failed = {k: v for k, v in res.items() if not v[2]}
    assert not failed, failed


# ===========================================================================
# 2. physics checks, computed independently
# ===========================================================================
def test_number_density_normalization(model, show):
    """int dGamma_p h P (2-alpha_p)/2: UU -> 1 (one active nucleon), T_LL -> 0,
    S_L -> 1 - 3/2 P_D (D-state depolarization)."""
    P = model.lf(_A, _PT)
    w = (1 / (_A * TWO_2PI3)) * (2 * TWO_2PI3 / (2 - _A)) * (2 - _A) / 2   # dGamma_p h (2-a)/2
    n_UU = _int_dalpha_d2pT(w * P.UU)
    n_TLL = _int_dalpha_d2pT(w * P.TLL_U)
    n_SL = _int_dalpha_d2pT(w * P.SL_SL)
    P_D = model.lf.wf.norm_D / model.lf.wf.norm
    show(f"\n  number density  UU = {n_UU:.5f} (1)   T_LL = {n_TLL:+.5f} (0)   "
         f"S_L = {n_SL:.5f} ({1 - 1.5 * P_D:.5f}),  P_D = {P_D:.4f}")
    assert n_UU == pytest.approx(1.0, abs=2e-3)
    assert abs(n_TLL) < 5e-3
    assert n_SL == pytest.approx(1 - 1.5 * P_D, abs=0.01)


def test_FT_sigmaT_convention(show):
    """sigma_T = 2 pi^2 alpha F_T / (p.k), p.k = (W^2 - M_p^2)/2 (Hand, as in the fit)."""
    W = np.array([1.2, 1.5, 1.9])
    for t in ("p", "n"):
        FT = inclusive_sf(W, t, "F_T")
        sig = inclusive_sf(W, t, "sigma_T")
        pred = 2 * np.pi**2 * ALPHA_EM * FT / ((W**2 - M_PROTON**2) / 2) * UB_GEV2
        show(f"\n  [{t}] sigma_T / (2 pi^2 alpha F_T / p.k) at W = {W}: {np.round(sig / pred, 6)}")
        assert np.allclose(sig, pred, rtol=1e-3)


@pytest.mark.parametrize("E", [0.4, 0.5, 0.8, 1.2, 2.0])
def test_integrated_cross_section_matches_inclusive_deuteron(E, show):
    """p-tagged + n-tagged, integrated over the spectator, vs Christy-Bosted sigma_T(gamma d).
    This fixes the absolute normalization of photo_dsigma."""
    parts = {}
    for tag in ("p", "n"):
        sf, _ = structure_functions(TaggedDIS("AV18", tagged=tag), E, _A, _PT)
        parts[tag] = _int_dalpha_d2pT(photo_dsigma(sf, E, 0.0) / _A)   # dsigma/(dalpha/alpha d2pT)
    total = parts["p"] + parts["n"]
    W_d = np.sqrt(M_PROTON**2 + 2 * M_PROTON * E)                      # CB deuteron: free-proton W
    sig_d = float(inclusive_sf(W_d, "d", "sigma_T"))
    show(f"\n  E = {E}: p-tag {parts['p']:.1f} + n-tag {parts['n']:.1f} = {total:.1f} ub   "
         f"CB deuteron {sig_d:.1f} ub   ratio {total / sig_d:.4f}")
    assert total == pytest.approx(sig_d, rel=0.03)


def test_positivity_of_pure_states(model, show):
    """Every pure deuteron spin state x photon helicity gives a non-negative rate (|A1| <= 1)."""
    pT = np.linspace(0.01, 0.5, 50)
    worst = {}
    for A1v in (-1.0, 1.0):
        sf, _ = structure_functions(model, 1.0, 1.05, pT, A1=lambda W, n, v=A1v: v + 0 * W)
        m = np.inf
        for th in (0.0, 0.7, np.pi / 2):
            for phi_p in (0.0, 1.0, 2.5):
                for L in (1, 0, -1):
                    for pc in (1, -1):
                        r = photo_response(sf, phi_p, Polarization.pure_state(L, th, 0.0),
                                           P_circ=pc)["total"]
                        m = min(m, float(np.min(r / sf["UU_T"])))
        worst[A1v] = m
    show(f"\n  min rate / UU_T over states:  A1 = -1: {worst[-1.0]:.5f}   A1 = +1: {worst[1.0]:.5f}")
    assert all(v >= -1e-12 for v in worst.values())


def test_tensor_asymmetry_independent_of_energy(model, show):
    """F_T cancels: A_T is pure deuteron structure in the IA."""
    pT = np.linspace(0.02, 0.3, 20)
    sf1, _ = structure_functions(model, 0.6, 1.05, pT)
    sf2, _ = structure_functions(model, 1.8, 1.05, pT)
    a1, a2 = tensor_asymmetry(sf1, 0.3, 0.5), tensor_asymmetry(sf2, 0.3, 0.5)
    show(f"\n  max |A_T(E=0.6) - A_T(E=1.8)| = {np.max(np.abs(a1 - a2)):.2e}")
    assert np.allclose(a1, a2, rtol=1e-12)


def test_pT_to_zero_limits(model, show):
    """Structures that need spectator transverse momentum vanish relative to UU_T as pT -> 0
    (T_LT and S_T -> S_L nucleon like pT, T_TT like pT^2)."""
    sf, _ = structure_functions(model, 1.0, 1.05, np.array([1e-4, 0.1]), A1=lambda W, n: 0.3 + 0 * W)
    show()
    for k, power in (("UTLT_T", 1), ("UTTT_T", 2), ("circST_cos1", 1)):
        r = np.abs(sf[k] / sf["UU_T"])
        show(f"  {k:12s} / UU_T:  pT=1e-4: {r[0]:.2e}   pT=0.1: {r[1]:.2e}   (expect ~ pT^{power})")
        assert r[0] < 10 * r[1] * (1e-4 / 0.1) ** power


# ===========================================================================
# 3. code structure
# ===========================================================================
def test_ia_zeros_and_missing(model):
    sf, _ = structure_functions(model, 1.0, 1.05, np.array([0.05, 0.1]))
    assert list(sf) == SF_NAMES
    assert all(np.all(sf[k] == 0) for k in IA_ZERO)
    assert sf["circSL"] is None and sf["circST_cos1"] is None
    # linear polarization does not change the response in the IA
    a = photo_response(sf, 0.4)["total"]
    b = photo_response(sf, 0.4, P_lin=1.0, psi=0.3)["total"]
    assert np.allclose(a, b)
    # circular polarization needs A1
    with pytest.raises(NotImplementedError):
        photo_response(sf, 0.4, Polarization(SL=1.0), P_circ=1.0)


if __name__ == "__main__":
    # running this file directly (e.g. VS Code "Run Python File") runs the whole test file
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
