# Development notes

Record of how `taggedpd` was built, which choices were made and why, how it was validated,
and what was found along the way. For usage and conventions see the [README](../README.md).

## Origin and scope

`taggedpd` is a standalone Python port of the parts of the C++ `nucqcd` repository (formerly `physics-code`)
needed for tagged DIS on the polarized deuteron, written to serve as the physics engine
of an MC generator. The requirements were:

- reproduce the (reduced) cross section of W. Cosyn & C. Weiss, *Semi-inclusive deep-inelastic scattering on a polarized spin-1 target. II. Deuteron and spectator nucleon tagging*, Phys. Rev. C **114**, 025202 (2026), [arXiv:2603.23700](https://arxiv.org/abs/2603.23700) (JLAB-THY-26-4661), using the master formula of
  W. Cosyn & C. Weiss, *Semi-inclusive deep-inelastic scattering on a polarized spin-1 target. I. Cross section and spin observables*, Phys. Rev. C **114**, 025201 (2026), [arXiv:2603.23699](https://arxiv.org/abs/2603.23699) (JLAB-THY-26-4663);
- use the deuteron LF densities of `Poldeut::getLFdistributions_new` with the AV18,
  CD-Bonn and Paris Yukawa parametrizations, requiring a **positive D wave**;
- test the wave-function normalization, Eq. (3.23), against an exact result;
- use the nucleon F1, F2, g1, g2 of `NucleonStructure`;
- be fast and lightweight, with no integrations at run time (the WW g2 is gridded);
- provide a notebook reproducing arXiv:2603.23700's figures as a cross-check;
- comment the code amply.

### Decisions taken

| Question | Decision | Rationale |
|---|---|---|
| Repository | `tagged-poldeut`, package `taggedpd`, private on GitHub | — |
| g1 input | GRSV2000 LO (the grid already in `nucqcd/share/grsv`), behind a pluggable interface, plus an LHAPDF backend | It is what the C++, and therefore the figures, actually use. The posted text of arXiv:2603.23700 says DSSV09, a different fit (corrected in the 2026-11-21 replacement). |
| R = σ_L/σ_T | constant R = 0.18 by default; E143 `r1998` available | matches Sec. VI A of arXiv:2603.23700 |
| F1 target-mass factor | (1+γ²) included by default (`target_mass=True`) | the C++ code that produced the figures includes it; `False` gives the strict DIS limit |
| WW g1+g2 | accurate tabulated integral by default; `ww="cpp"` reproduces the old C++ Riemann sum | the old C++ sum was inaccurate (issue 1 below, now fixed in nucqcd) |
| Master formula | taken from arXiv:2603.23699 Eqs. (4.36)–(4.39) | arXiv:2603.23700 only quotes it |
| Wave functions | used as published, not rescaled to norm 1 | the norms are 1 to within 2×10⁻⁴; this keeps agreement with the C++ |

## Mapping from `nucqcd`

| `nucqcd` | `taggedpd` | Notes |
|---|---|---|
| `Tools/TDeuteron.cpp`, `TYukawaPWF.cpp` | `wavefunctions.py` | Boundary conditions are solved as in the C++ constructor. W is evaluated analytically; the C++ interpolates on a 0–1200 MeV, 1 MeV grid. |
| `DIS/Poldeut.cpp::getLFdistributions_new` | `densities.py` | Equations of arXiv:2603.23700 coded directly. The C++ C0L/D0T forms are numerically identical. The C++ tensor outputs carry extra factors √(3/2), √2, 1/√2, and its internal names `P_STST_par`/`perp` are swapped relative to the header (callers get the right values). |
| `Tools/NucleonStructure.cpp` (`f2n_b`, `f2p_b`, `bodek`, `getF_SLAC`) | `nucleon.SLACStructure` | The goto logic of `bodek` is rewritten with numpy masks. |
| `Tools/grsv2000pdf_g1.f` (`PARPOL`, `DFINT`) | `nucleon.GRSV2000Structure` | Same bilinear interpolation in (ln x, ln Q²); out-of-range x, Q² are clamped rather than stopping. |
| `Tools/R199x.f` (`R1998`) | `nucleon.r1998` | — |
| plot scripts in `~/Calculations/poldeut/plots` | `notebooks/build_notebook.py` | — |

## Validation

Reference data in `tests/reference/` is subsampled C++ output: `lf_dens_24_*_fine*.txt` and
`neutron_SF.txt` from `~/Calculations/poldeut/results`.

- **Wave functions.** Eq. (3.23) by quadrature agrees with the closed form
  Σ CᵢCⱼ/(mᵢ+mⱼ) to 10⁻⁷. The closed form is evaluated in exact rational arithmetic,
  because for Paris float64 loses ~10⁻⁶ to cancellation between terms of order 10¹⁰;
  it was cross-checked against 40-digit mpmath. Norms: AV18 1.00016, CD-Bonn 0.9999998,
  Paris 1.00013. The D wave is positive for all three sets (`d_wave_sign = +1`, same as the C++).
- **LF densities vs C++.** All 9 distributions on the full (α_p, p_T) grid: median relative
  difference ~10⁻⁵. Larger deviations, up to ~2%, appear only near nodes, where values cross zero.
- **Sum rules / Table III (AV18).** I_[SL] = 0.9108 (arXiv:2603.23700: 0.911), δ∥ = 0.1252 (0.125),
  δ⊥ = 0.0513 (0.0512), ε_[SL] = −0.0571 (−0.0568), ε_[ST] = 0.0550 (0.0550). Eqs. (4.23)
  and (4.24) equal the wave-function norm exactly. Note that AV18 has a slow high-k tail,
  with 4×10⁻⁵ of the norm above 3 GeV.
- **Nucleon SFs vs C++.** F2 and g1 agree to ~10⁻⁶. F1 agrees to 10⁻⁴ with the target-mass
  factor. The WW table agrees with adaptive quadrature to ~10⁻⁴, and with the fixed C++
  (`tests/reference/neutron_SF.txt.gz`) to ~10⁻⁴ (up to ~10⁻⁵ absolute at the sign change
  of g1+g2 near x ≈ 0.35, where the C++ is the more accurate of the two).
  `tests/reference/neutron_SF_oldWW.txt.gz` keeps the pre-fix C++ output, reproduced by
  `ww="cpp"`.
- **Cross section.** The x-integrated momentum (5.19), spin (5.29) and Burkhardt–Cottingham
  (5.34) sum rules hold. These are tested with analytic toy nucleon structure functions,
  so the expected values are exact. The closed-form asymmetries (6.4), (6.8), (6.12) and
  (6.16) and the Table II extremes are reproduced by the generic pure-state construction
  of arXiv:2603.23699. The φ_p average of the master formula equals the analytic ⟨F⟩₁. dσ equals
  the C++ `calc_dsigma_unpol` expression exactly. Neutron tagging (`tagged="n"`) is
  tested against proton tagging: same LF distributions, and each structure function
  scales with the ratio of the proton/neutron input it contains.
- **Notebook.** It executes cleanly in Jupyter (kernel "Python (taggedpd)", local
  `.venv`). Figs. 3–8, 10, 11, 13, 14, 16 and 17 agree with arXiv:2603.23700. Figs. 9, 12 and 15
  differ from the posted/PRC versions for the reasons below; the regenerated figures in the
  arXiv replacement of 2026-11-21 come from the fixed scripts, which agree with `taggedpd` (see "Status of fixes").
- **Speed.** About 3 µs per event for the full σ_red, vectorized; start-up ~0.1 s.

## Issues found in existing material

These affected the draft of arXiv:2603.23700 (found before publication).

1. **Fig. 12 is ~30% too small.** `tagdeut_ALL_ALT.py`, `tagdeut_ALL_ALT_pt.py` and
   `tagdeut_ALL_g2.py` used `gamma = 2.*x_n*0.93/Q2`, which should be `/np.sqrt(Q2)`. On
   top of that, `NucleonStructure::getG1plusg2_grsv2000` (a 101-point left Riemann sum)
   overestimated |g₁+g₂| by 7.5% at x = 0.1 and by ~3× at x = 0.002. At α_p = 1,
   p_T = 0 the correct value is 0.0098; the figure shows ≈0.0075. The g2 figure from
   `tagdeut_ALL_g2.py` is affected in the same way. *(Fixed, see below.)*
2. **Figs. 9 and 15 are 10× too large.** `tagdeut_unpolcross_log.py` and
   `tagdeut_unpolcross_ndep.py` convert to nb with `0.197*0.197*10E07`; `10E07` is 10⁸,
   where the conversion needs 10⁷. The same factor is in `tagdeut_obs.py` and
   `tagdeut_obs_v2.py`. The CD-Bonn/AV18 ratio of Fig. 15 is unaffected.
3. **Fig. 9 caption.** "s = 800 GeV²" is the electron–nucleon invariant (5×41 GeV, script
   `y = Q2/(x*s)`); this is what gives ε = 0.98. `Kinematics.from_s(..., per_nucleon=True)`
   implements this convention exactly.
4. **g1 parametrization.** The text (Sec. VI A) cites DSSV09; the code uses GRSV2000 LO.
5. **Eq. (4.25), "(same for T_LT, T_TT)".** ∫P[T_TT,U] = −0.22 and ∫(2−α_p)P[T_LT,U] = 0.021.
   Both vanish only together with the azimuthal factors of Eq. (4.22) under φ_p
   integration. The "traceless" argument applies to T_LL only.
6. **Eq. (5.16c)** pairs cos(φ_p − 2φ_TT) with cos(3φ_p − φ_TT). arXiv:2603.23699's master formula
   has cos(3φ_p − 2φ_TT), which is what is used here.
7. **Table III, ω₂(AV18) = 0.0576.** The parametrization gives 0.0578 exactly; a 1.2 GeV
   cutoff gives 0.0577. The origin of the difference is unclear.
8. **The IA "= 0" list of beam-polarized tensor structures** (Sec. V, the equation before "linear in
   ... s_n") uses the outdated angles φ_{T∥}, φ_{T⊥}. The T_TT entries read sin φ_T⊥, sin(φ_p−φ_T⊥),
   sin(3φ_p−φ_T⊥), where arXiv:2603.23699 has sin(φ_p−2φ_TT), sin(2φ_p−2φ_TT), sin(3φ_p−2φ_TT), and
   F_[LT_LT]^sin(φ_p−φ_TL) is missing. All of these structures are zero in the IA, so no number is affected.
   Found while preparing the arXiv replacement.
9. **arXiv:2603.23699 (Part I) Eq. (5.7b): φ_N = 0 for parallel polarization should be π.** This was found while
   reviewing the 2020 paper (PRC 102, 065204), whose (3.51b) has S_T cos φ_S < 0. `beam_axis_angles` had
   copied φ_N = 0. **Fixed on 2026-11-21**; `tests/test_crosssection.py::test_parallel_beam_polarization_signs`
   checks S_L, S_T cos φ_S and T_LT cos φ_TL against 2020 (3.51) and (3.53b), the latter with its sign corrected.
   Same review, Part I only (fixed in the arXiv replacement, not used by taggedpd): the (4.46c) sign,
   the T_LL term of (4.47d), and the missing F_US_T^{sinφ_S} term in (5.16). The details are in
   `~/Dropbox/deuteron/poltag/hep3/physics_review.md`.

## Status of fixes

State on 2026-11-21. Issues 1 and 2 are fixed at the source and in the figures of the arXiv
replacement. Issues 3–6 and 8 are fixed in its text. Issue 7 is left as is. The replacement (both
papers, not yet posted) is in `2026 - Kinematics/arXiv_final/` on OneDrive. Its README and the
per-item logs there record every change. The published PRC versions still contain all the issues.

- **Paper text (arXiv replacement, 2026-11-21):**
  - issue 3: Eq. (4.25) parenthetical now "(for T_LT, T_TT the integrals vanish only together with
    the azimuthal factors in Eq. (4.22))"; also the typo "integrates to [zero] due to";
  - issue 4: Eq. (5.16c) cos(3φ_p − 2φ_TT);
  - issue 5: Fig. 9 caption states that s is the electron–nucleon squared c.m. energy;
  - issue 6: Sec. VI A cites GRSV2000 (LO), Glück et al., PRD 63, 094005;
  - issue 8: the list uses φ_{T_L}, φ_{T_T} and the master-formula angles, and the missing entry was added.
  Equation, figure and table numbers are unchanged, so the references in this repository still apply.
- **Figures (arXiv replacement):** regenerated with the fixed scripts on the Nov 18 data. They are saved under new
  names: `sigma_unpol_log_arXivfix.pdf` (Fig. 9, 10× smaller), `ALT_nodepol_v2_arXivfix.pdf`
  (Fig. 12, ~30% larger) and `sigma_unpol_ndep_v2_arXivfix.pdf` (Fig. 15, 10× smaller; y-range moved
  down one decade to 1e-1–1e3, the only change to `tagdeut_unpolcross_ndep.py`). `ALL_nodepol_v2.pdf`
  (Fig. 11) and `ALL_nucldep.pdf` (Fig. 16) were regenerated too but are pixel-identical to the published ones
  (γ_n hardly matters for A_LL at leading power), so the originals are kept. The script copies are in
  `arXiv_final/plot_scripts_arXivfix/`; nothing in `~/Calculations/poldeut/plots` was overwritten.
- **g2 study figure** (not in the papers): the fixed `tagdeut_ALL_g2.py` on the new data gives
  `~/Calculations/poldeut/plots/ALL_g2_kin2_arXivfix.pdf`. The old script on the old data reproduces
  `ALL_g2_kin2.pdf` pixel for pixel, so this is the version to replace. F_[LS_L] is unchanged. The cos φ_p terms grow
  (total ≈ +30% at its maximum; the g₂-only term ≈ 0.015 → 0.023 in magnitude at x_n ≈ 0.3). The
  older `ALL_g2.pdf` uses different kinematics and was not regenerated.

- **Plot scripts** (`~/Calculations/poldeut/plots`, not under version control; originals in
  `plots/backup_2026-11-18_before_fixes/`):
  - γ_n → `2*x_n*m/np.sqrt(Q2)` in `tagdeut_ALL_ALT.py`, `tagdeut_ALL_ALT_pt.py`,
    `tagdeut_ALL_g2.py` and `tagdeut_ALL_nucldep.py`;
  - `tagdeut_ALT_study.py`: the same √Q² fix in γ and γ_n, and γ → γ_n in the `F_LST`
    lines. That last change follows Eq. (5.27), where the neutron structure function
    carries γ_n; it is a judgement call, so check it against the intent of that study;
  - `10E07` → `1E07` in `tagdeut_unpolcross_log.py`, `tagdeut_unpolcross_ndep.py`,
    `tagdeut_obs.py` and `tagdeut_obs_v2.py`.
- **C++** (nucqcd, branch `fix-ww-integral`, commit `e9d1e6a`, merged and
  pushed): Gauss–Legendre WW integral in both `NucleonStructure` and the older
  `NuclStructure` (used by `Poldeut` and `DeuteronStructure`); new table generator
  `progs/poldeut/neutron_sf`.
- **Data**: `~/Calculations/poldeut/results/neutron_SF.txt` and `neutron_SF_more.txt`
  regenerated with `neutron_sf 100` / `neutron_sf 300`. Only the g1+g2 column changed.
  Old files in `results/backup_2026-11-18_old_WW/`.
- **Check**: the fixed `tagdeut_ALL_ALT.py` on the new data agrees with `taggedpd` for
  Fig. 12 to 4 digits (0.00985 at α_p = 1, p_T = 0); the fixed `tagdeut_unpolcross_log.py`
  agrees with `taggedpd` for Fig. 9 to 0.3% (rounded ħc and α in the script).

Still open:

- Post the arXiv replacements, and then update the references here that say "posted text".

## Photoproduction branch (2026-11-19)

On branch `photoproduction`: a Python port of the Christy–Bosted resonance fits and a
photoabsorption interface that later parametrizations can extend. File and function names
below are the current ones, after the refactor described at the end of this section:
`photoabsorption.py` became `inclusive.py`, and `photoproduction()` became `inclusive_sf()`,
with `photoproduction` kept as an alias.

### What was added

| file | content |
|---|---|
| `taggedpd/christy_bosted.py` | Port of `F1F209.f` (P. E. Bosted, M. E. Christy), in nucqcd as `Tools/F1F209_test.f`: `RESMOD507`, `CHRISTY507`, `RESMODD`, `MEC`, `RESD`, `PIND`, and the A ≤ 2 branches of `F1F2IN09`. |
| `taggedpd/inclusive.py` | `inclusive_sf(W, target, quantity, Q2)` (alias `photoproduction`), the `InclusiveModel` interface (alias `PhotoabsorptionModel`), `ChristyBosted`, `BelowThreshold`, `Blend`, `Piecewise`, `default_photoabsorption()`. |
| `taggedpd/inclusive.py` (re-exported from `nucleon`) | `ChristyBostedStructure`: p and n F1, F2 in (x, Q²) as a `NucleonStructure` provider. |
| `tests/test_christy_bosted.py` | Regression against the Fortran, the Q² → 0 limit, the neutron construction, and the interface. |
| `tests/reference/christy_bosted_{sp,dp}.txt.gz`, `tests/reference/fortran/` | Fortran reference tables, the driver, and build instructions. |
| `notebooks/build_inclusive_notebook.py` → `inclusive.ipynb` | Plots of σ_T and F1 for p, n, d, the neutron construction, small Q², binning, and extending the model. |

References (cited in the module, README and notebook): Christy & Bosted, PRC 81, 055213
(2010), arXiv:0712.3731 (proton); Bosted & Christy, PRC 77, 065206 (2008),
arXiv:0711.0159 (deuteron and neutron). The fit ranges quoted are taken from these
abstracts.

### Decisions

| Question | Decision | Rationale |
|---|---|---|
| Which Fortran routines | Those needed for p, n, d: everything except the A > 2 branch, `F1F2QE09` and `RESDER` | `RESDER` needs `F1F207D2emat.dat`, which is not available; QE does not describe photodisintegration |
| Single-precision literals in the Fortran | Use double precision in Python | Agreement with the double-literal Fortran is ~10⁻¹⁵; with the Fortran as shipped, ≤10⁻⁵ (p, n) and ≤2×10⁻³ (d, where W bins shift) |
| 1 MeV W binning in `RESMODD` | `binned=True` in the low-level port (exact regression); smooth evaluation in `inclusive_sf` (formerly `photoproduction` and `ChristyBostedStructure` | The binning is a table artifact. It produces a staircase in n and d (~1% steps above W = 1.2, up to tens of % within 25 MeV of threshold) |
| Default validity domain | The published fit ranges. Between the pion threshold and the lower fit edge, the same functions are used, labelled "threshold extrapolation". Zero below threshold for p and n; NaN outside all pieces | The user wants Christy–Bosted where it is valid, with room for low-W and high-W (Regge) models; NaN makes coverage gaps visible |
| Model selection | Ordered `Piecewise` list, first matching domain wins; `return_source=True` reports which piece was used | New parametrizations are inserted without touching existing ones |
| Module name | `photoabsorption.py` at first, now `inclusive.py` (see the refactor below) | Exporting a function with the same name as its module from `__init__` would shadow the submodule |
| `ChristyBostedStructure.FT_FL` | Returns (2F₁, 2F₁R) directly from the fit | Rebuilding F_L as (1+γ²)F₂/x − 2F₁ with the physical neutron mass is off by ~0.5%, because the fit uses the proton mass |

### Validation

- All 14 output columns (proton F1, R, σ_T, σ_L; F̄₁; F1, F2, R of p, n, d) are compared
  with the Fortran on 2938 (W, Q²) points: W from 0.95 to 3.2 GeV, 13 values of Q² from 0
  to 8 GeV². Maximum relative difference: 3×10⁻¹⁵ against the double-literal build,
  1×10⁻⁵ (p, n) and 9×10⁻⁴ (d) against the build as shipped.
- At Q² = 0: σ_L = F2 = R = 0, σ_T > 0, and σ_T ↔ F1 equals the fit's own conversion. The
  γp Δ peak is 486 µb at W = 1.210 GeV.
- The baseline suite (53 passed, 1 skipped) is unchanged; the full suite is 69 passed,
  1 skipped.
- Speed: p ~1.1 µs per point, n ~1.4 µs, d ~27 µs. The deuteron smearing loop was
  restricted to the points in each bin, which made it about 2.6× faster.

### Observations about the fits (not bugs in the port)

1. **Steep Q² dependence near Q² = 0.** Example: the height of the proton's second
   resonance has the factor 1 + 6823 Q²/(1 + 33521 Q²). At W = 1.5 the proton σ_T changes
   by +22% and the neutron by −30% between Q² = 0 and 10⁻³ GeV². For quasi-real photons
   the Q² = 0 value is therefore not the right one.
2. **The deuteron below W ≈ 1.2 at Q² = 0 is dominated by the MEC term**, ~300 µb near
   threshold. It uses max(0.3, Q²), so for real photons it is frozen at Q² = 0.3, and it
   lies outside the deuteron fit's W range. It is not constrained by real-photon data
   there.
3. **σ(γn)/σ(γp) ≈ 1.15 at the Δ peak.** The Δ is isovector, so this most likely comes
   from the unfolding (smearing and MEC) used to extract the neutron.
4. The nucqcd C++ (`NucleonStructure::getF_CB`, `NuclStructure`) calls `F1F2IN09`
   in (x, Q²). Its W² = M² + Q²(1/x − 1) equals M² at Q² = 0, below the 1.155 GeV² cut, so
   real photons cannot be reached through that interface. The proton is passed as Z = 1,
   A = 0; this works only because only `int(A) < 2` is tested.

### PRELIMINARY 2021 fit (F1F221), added 2026-11-19

**Status: preliminary and unpublished.** W. Cosyn will check with M. E. Christy before any
use in published work; until then the 2009 fits remain the default and the reference.

- **Search for a newer fit.** No published successor to PRC 81, 055213 / PRC 77, 065206
  was found. The newer version exists only as code in JLab SIMC
  (https://github.com/JeffersonLab/simc_gfortran):
  - `F1F2IN21.f`: "F1F220 v0.995", 2021-02-20, committed 2021-06;
  - `F1F2IN21_v1.0.f`: "F1F221 v1.0 prerelease 1", 2022-04-04, committed 2022-07, with
    proton fit "120521" and neutron fit 2021-11-16. **This is the version ported.**

  Its header attributes the deuteron/neutron fit to Christy, Kalantarians, Ethier and
  Melnitchouk, "to be published"; no such paper was found. F1F221 has been used, for
  example, in the recent JLab measurement of the deuteron-to-proton structure-function
  ratio. The SIMC repository has no license file.
- **What was added.**
  - `taggedpd/christy_bosted21.py`: `RESMODP/N`, `RESCSP/N`, `SF`, `GETFY`, `DSIMPS`,
    `SMEARSUB`, `SMEARSUBLOWQ`, `RESCSD`, and `F1F2IN21` for A ≤ 2.
  - The CD-Bonn on-shell tables, gzipped, in `taggedpd/data/f1f2tables/`.
  - `ChristyBosted2021` in `inclusive.py`, `default_photoabsorption(fit="2021")`,
    and `ChristyBostedStructure(version="2021")`. All emit `PreliminaryFitWarning`, and
    every name carries "(PRELIMINARY)".
  - Tests in `tests/test_christy_bosted21.py`, with reference tables generated by
    `tests/reference/fortran/cb21_reference.f`.
  - Notebook section 7, which compares the 2009 and 2021 fits.
- **Not ported.** The quasi-elastic part (`F1F2QE21`, `SQESUB`), off-shell smearing (switched
  off in `RESCSD` in this version) and A > 2.
- **Validation.** All 10 output columns agree with the double-literal Fortran to ≤ 8×10⁻¹⁶
  on 3616 points, with Q² from 0 to 25 GeV². Against the Fortran as shipped they agree to
  ≤ 2×10⁻⁵, except at exactly Q² = 0.05. There the shipped build compares
  `q2 .LT. 0.05` with float32(0.05) > 0.05 and takes the low-Q² branch; that case is also
  tested. The smearing functions integrate to 1 at γ = 1. The 2021 and 2009 proton fits
  agree within 15% across the resonance region at Q² = 0.
- **Quirks of the original, reproduced on purpose.**
  1. `SF` computes F2 as 0/0 at Q² = 0; the port returns F2 = 0 there (the only deviation).
  2. `GETFY` uses bin index `int(500 y) + 1`, so the "interpolation" is an extrapolation
     from the next pair of y nodes.
  3. Because `SMEARSUBLOWQ` (Q² < 0.05) integrates F1(z) while `SMEARSUB` integrates
     2zF1/(2x) = F1/y, the deuteron F1 jumps at Q² = 0.05 GeV²: by −1% to −0.5% above the Δ,
     +3% to +9% at W = 1.15–1.08, and up to a factor of 2 at W ≈ 1.0.
  4. The deuteron F1 has 1–5% steps as a function of Q² near threshold. They come from the
     fixed 48/60/76-node Simpson grid crossing the 0.002 table bins.
  5. For γ > 5 (outside the tables) the Fortran reads zero-padded common-block entries; the
     port does the same, with γ clamped at the array size.
  6. `if((w-mp).LT.wdif(1)) sig = 0` in `RESMODP/N` can never be true.
  7. `GETFY` only reads the tables if `SQESUB(..., first=.true.)` was called beforehand. If
     `F1F2IN21` is called without that initialization, the deuteron is silently zero.
- **Physics differences from 2009, Q² = 0.** The proton agrees within ~5% except near
  threshold. The neutron differs by ±20%: σn/σp at the Δ is 0.95 (2009: 1.15), and near
  threshold the 2021 neutron is about twice the 2009 one. The 2021 neutron also has a cusp
  at the η threshold, where the exponent t₁ of its non-resonant η term is ≈ 0.03. The 2021
  deuteron has no strength below the free-nucleon threshold (no MEC).
- **Speed.** p and n ~1 µs per point; the deuteron ~110 µs per point.

### Structure-function conventions in `inclusive_sf` (added 2026-11-19)

`quantity=` now also accepts `"sigma_L"`, `"R"`, `"F2"`, `"F_T"`, `"F_L"`, `"F_L_scaling"`
and `"xF_L"`. The definitions are in the README table and in the `inclusive` module
docstring.

| Question | Decision | Rationale |
|---|---|---|
| Normalization of F_T and F_L | arXiv:2603.23700's: F_T = 2F1, F_L = (1+γ²)F2/x_T − 2F1, with x_T = x_N for p, n and x_D for d (see the deuteron convention below) | Matches `NucleonStructure.FT_FL` and the tagged-DIS code. The x-weighted F_L that Christy–Bosted and SIMC use is available as `"xF_L"` |
| "With or without the scaling limit" | `"F_L"` is the exact relation, equal to R·F_T; `"F_L_scaling"` = F2/x − 2F1 is Eq. (5.10) | In the resonance region γ² = Q²/ν² is not small, and the scaling form can turn negative: −0.43 vs +0.056 at the Δ for Q² = 1 GeV² |
| Mass in ν and γ | The mass each fit uses itself (`kin_mass`): 2009, 0.93828 for p, n and d; 2021, 0.938272 for p and n and the average nucleon mass for d. It labels ν = (W² − M² + Q²)/2M, hence γ² = Q²/ν². *Since 2026-11-21* x uses the target mass `sf_mass` instead: `kin_mass` for p, n, M_D for d (x_D) | With this choice F_L = R·F_T holds to rounding against each fit's own R, and the deuteron `xF_L` reproduces RESCSD's FL (xF_L is invariant under the deuteron convention change) |
| Q² = 0 | F2, R, σ_L and all F_L variants are exactly 0 | These are the limits; x = 0 there |
| Models that provide only σ_T | F_T works everywhere; F2- and F_L-type quantities only at Q² = 0, otherwise `NotImplementedError` | Avoids silently inventing an R for a future Regge model |
| `Blend` | Interpolates each quantity separately | Simple. The blended R is then not exactly σ_L/σ_T of the blended cross sections; this is documented |

Tests: `test_quantity_conventions_2009` (p, n, d at three values of Q²; every identity in
the table to ≤10⁻⁹), `test_quantity_conventions_2021`,
`test_scaling_relation_breaks_down_at_low_Q2`, `test_quantities_at_real_photon_point`,
and two tests for models that provide only σ_T.

### Environment note

On this machine `python3 -m venv` cannot bootstrap pip (`python3.12-venv` is not
installed). The `.venv` was created with `--system-site-packages --without-pip`, and the
system pip was then used to install pytest, numpy 2, scipy and matplotlib into it. With
the system numpy 1.26, `tests/test_nucleon.py::test_ww_integral_identity` fails because
`np.trapezoid` needs numpy ≥ 2, although `pyproject.toml` declares numpy ≥ 1.22.

### One inclusive layer for photoproduction and tagged DIS (refactor, 2026-11-19)

**Motivation (W. Cosyn).** The Christy–Bosted fits should be usable in tagged DIS at finite
Q² as well as for real photons, and the code should stay as general as possible.

**Before the refactor** there were two parallel interfaces sharing the Christy–Bosted code:
`NucleonStructure`, in (x, Q²) for p and n, used by `TaggedDIS`; and `PhotoabsorptionModel`,
in (W, Q²) for p, n and d, with region switching and the conventions table. `TaggedDIS`
could use only one provider everywhere, SLAC/LHAPDF could not be combined with
Christy–Bosted, and F_T/F_L were defined in two places.

**After the refactor:**

| Piece | Role |
|---|---|
| `taggedpd/inclusive.py` (renamed from `photoabsorption.py`) | The single home for unpolarized inclusive input in (W, Q²). (W, Q²) is used because Q² = 0 is degenerate in (x, Q²). `inclusive_sf()` is the entry point; `photoproduction` and `PhotoabsorptionModel` remain as aliases |
| `InclusiveModel.evaluate` | The only place where σ_L, R, F_T, F_L, F_L_scaling and xF_L are derived from F1 and F2 |
| `FromNucleonStructure(provider, W/Q² domain)` | Any (x, Q²) provider (SLAC, LHAPDF, …) as a (W, Q²) piece. Default Q² ≥ 1, since DIS fits do not describe real photons |
| `AsNucleonStructure(model, target_mass=True)` | Any model or `Piecewise` as a `NucleonStructure`; `FT_FL` returns `"F_T"` together with `"F_L"`, or with `"F_L_scaling"` if `target_mass=False` |
| `resonance_dis_model(dis=SLAC, W_blend=(2.5, 3.0), fit="2009")` | `Blend` from CB to DIS over the window (only where both apply), DIS above it, the CB pieces, then DIS as catch-all (e.g. Q² > 8). The deuteron uses the CB pieces only |
| `ChristyBostedStructure` | Now `AsNucleonStructure` of a single CB fit, defined in `inclusive.py` and lazily re-exported from `nucleon` (avoids a circular import) |
| `Blend.domain` | Now the intersection of the W window with *both* models' domains |
| `notebooks/inclusive.ipynb` (renamed) | New section 8: resonance + DIS model and its effect in tagged DIS |

**Checks.**
- About 8000 outputs (all quantities of `inclusive_sf` for p, n, d at three Q² values for
  both fits; `ChristyBostedStructure`; `TaggedDIS` with the default and with the CB
  structure) were saved before the refactor and compared after it. Everything is
  bit-identical (≤ 8×10⁻¹⁵) except the deliberate change below.
- Wrapping SLAC through `FromNucleonStructure` and `AsNucleonStructure` reproduces it to
  10⁻¹⁴, and `TaggedDIS` gives an identical σ_red (`tests/test_inclusive.py`).
- The blend is continuous at both edges.
- In DIS kinematics the combined model reproduces SLAC exactly, and in the resonance region
  it reproduces `ChristyBostedStructure`.

**Deliberate change.** `ChristyBostedStructure` now converts x → W with the physical
neutron mass for the neutron, like nucqcd's `NucleonStructure::getF_CB` and the
generic adapter. It previously used the fit's proton mass for both nucleons. The neutron
changes by up to 1–2% near threshold (large x); the proton by < 10⁻⁵.

**Physics observation.** Compared with SLAC everywhere (arXiv:2603.23700's input), Christy–Bosted
in the active neutron's resonance region changes the tagged σ_red by tens of percent, and
by up to a factor ~2 at the Δ (x ≈ 0.8, Q² = 2), because the Bodek fit's neutron resonances
are much weaker and broader. In the blend window the two fits agree within ~5% for the
proton and ~13% for the neutron at Q² = 1.

**Open.** No model covers real photons above W ≈ 3 GeV, or Q² < 1 above the CB range; these
return NaN by default. That region is reserved for a Regge-type model.

### Deuteron inclusive SFs in the arXiv:2603.23700 convention (2026-11-21)

**Motivation.** The inclusive layer returned the Fortran fits' deuteron convention,
F1 = M W1 with the nucleon mass and x_N = Q²/(2Mν) ∈ (0, 2]. arXiv:2603.23700 writes the deuteron
structure functions with the deuteron as the target, so the two did not match.

| Question | Decision | Rationale |
|---|---|---|
| Deuteron F1 in `inclusive.py` | F1^D = M_D W1, paired with x_D = Q²/(2M_D ν) = Q²/(2p_D·q) ∈ (0, 1]; Callan–Gross F2^D = 2x_D F1^D | arXiv:2603.23700 convention; the deuteron is the target, "per nucleus" means the deuteron's own SFs, not divided by 2 |
| What changes | F1, F_T, F_L, F_L_scaling for d are multiplied by M_D/M. σ_T, σ_L, R, F2, x F1 and xF_L are unchanged. p, n are unchanged | Only the mass in F1 = M_T W1 and in x changes; W1, W2 themselves do not |
| Low-level ports (`christy_bosted`, `christy_bosted21`) | Keep the Fortran convention (F1 = M W1, x_N ∈ (0, 2]); docstrings now say so ("F1 / 2" for `resd`, `mec_deuteron`) | They are regression ports of the Fortran and are tested against it bit for bit |
| Implementation | `InclusiveModel.sf_mass(target)` (M_D for d, `kin_mass` otherwise) sets x_T; `_sf_factor` converts F1 in `F1`/`sigma_T` and in `ChristyBosted.F1F2R`, `ChristyBosted2021.F1F2`. `ChristyBosted.sigma_T` uses the native F1 directly | A user model for d that implements `sigma_T` gets the convention automatically; one that implements `F1` must return M_D W1 |
| Hand flux for d | Keep the free-nucleon K = (W² − M²)/2M = ν − Q²/2M, not K_D = ν − Q²/2M_D | Used by the fits and the data they were fitted to. Γσ_T, W1, W2, R and all F's are independent of the choice; σ_T(K_D) = σ_T K/K_D (equal at Q² = 0, ≈0.72 at Q² = 0.5, W = 1.232; ≈0.73 at Q² = 1, W = 1.5) |
| Relation to tagged DIS | The arXiv:2603.23700 variable x = 2x_D ∈ (0, 2] (used by `TaggedDIS`) is *not* used in the inclusive layer, which labels d by x_D | Avoids mixing x_N, x_D and x; all three are spelled out in the README variables table |

**Relation to p, n.** For free nucleons at rest in the deuteron (no Fermi motion, no
binding) the hadronic tensors add at the same (ν, Q²), i.e. at the same input W:
W1^D ≈ W1p + W1n and W2^D ≈ W2p + W2n. In the present conventions, with
x_N = (M_D/M) x_D ≈ 2x_D, this gives F2^D(x_D) ≈ F2p(x_N) + F2n(x_N) and
F1^D(x_D) ≈ (M_D/M)[F1p(x_N) + F1n(x_N)]. The F1-type deuteron functions are therefore about
4× the nucleon average, F2 about 2×. σ_T, σ_L add like W1, W2 (same K), and R^D is the
W1-weighted average. (Earlier text wrote F1^D ≈ 2(F1p + F1n); the exact factor is M_D/M.)
Check with the Christy–Bosted 2009 deuteron fit, which adds Fermi smearing and MEC:
W1^D/(W1p + W1n) and W2^D/(W2p + W2n) are 0.97–0.99 for W = 2–2.8 GeV at Q² = 0.5–5 GeV²,
and 0.65–0.85 at the Δ (W = 1.23), where smearing lowers and broadens the peak.
In the Fortran convention (F1 = M W1 for d too) the relation is F1^D ≈ F1p + F1n.

**Docs.** README, the `inclusive` module docstring and both notebooks got an explicit
variables table (ν, W as a way of specifying ν for d, x_N / x_D / arXiv:2603.23700 x with their ranges), Hand's flux and
Γ written in invariants, the real-photon limit, the K vs K_D discussion, and an explanation
of the dip-region (MEC) term. Formulas in the README are now LaTeX.

**Checks.** Tests updated for the convention: the deuteron F1 equals (M_D/M) times the
Fortran F1 (2009 with M = 0.93828, 2021 with the average nucleon mass) to 10⁻¹³;
x_D F1^D = x_N F1^Fortran; xF_L is the same in both conventions; all identities of the
conventions table hold with x_T = x_D. Full suite: 115 passed.

**Clarifications of W, ν and K (2026-11-21, docs only, no code change).** Questions from
W. Cosyn showed that the first version of the docs was ambiguous. They now state:

- **All variables are Lorentz invariants.** They are described in the *target rest frame*,
  not the "lab", and can be computed in any frame, collider kinematics included.
- **ν = p_T·q/M_T is one quantity for all targets.** It is the photon energy in the target
  rest frame. p·q/M and p_D·q/M_D are just its invariant forms for a nucleon or a
  deuteron target. In a collider, ν is **not** the photon energy in the collider frame;
  compute p_D·q/M_D from the four-vectors.
- **W for the deuteron is not the mass of any physical system**, only a way of
  specifying ν. The earlier docs called it a "label", which was unclear. W² = (p_N + q)² for a free nucleon moving with the
  deuteron, p_N = (M/M_D) p_D, i.e. at rest in the deuteron rest frame, which gives
  W² = M² + 2Mν − Q². It is not the γ*d mass W_D, nor that of a bound nucleon.
- **K = (W² − M²)/2M = ν − Q²/2M is the same for p, n and d** at given (W, Q²), because W,
  ν and M are the same. The README expression K = p_D·q/M_D − Q²/2M is this same K written
  in deuteron invariants. It is not a different definition. The alternative K_D (with M_D
  in the Q² term) is not used; see the Hand-flux row above.

## Known limitations and open items

- Impulse approximation only: no FSI, so the T-odd structures are zero. The
  power-suppressed structure functions are rough estimates, as arXiv:2603.23700 states.
- `LHAPDFStructure` is tested (`tests/test_lhapdf.py`) with CT18LO and NNPDFpol11_100 only:
  parton-model sums and isospin against direct LHAPDF calls, the WW table against
  quadrature, gridded vs direct, and rough agreement with SLAC F₂ / GRSV2000 g₁ (within
  ~14% for 0.1 ≤ x ≤ 0.5 at Q² = 10). Testing it fixed two bugs: a scalar x with an array of
  Q² raised, and scalars came back as shape-(1,) arrays. LHAPDF is now called vectorized
  (construction 8 s → 0.7 s). It is LO only (no NLO coefficient functions, no target-mass
  factor), and uses LHAPDF's extrapolation outside a set's range. For event generation wrap
  it in `GriddedStructure`.
- DSSV09 is not implemented. Adding it needs its grids, wrapped as a `NucleonStructure`
  subclass.
- The LF wave function uses the nonrelativistic approximation, Eq. (3.24), which
  arXiv:2603.23700 considers accurate for |k| ≲ 300 MeV. Outside the kinematic limit α_p < 2 − x,
  and for unphysical y, the cross section is returned as 0.
- `GRSV2000Structure` clamps x < 10⁻⁴ and Q² outside [0.8, 10⁶] GeV² to the grid edges.
  Check `GRSV2000Structure.in_range` if this matters.

## Environment

```bash
cd ~/Git/poldeut          # clone of github.com/wcosyn/tagged-poldeut
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]" jupyterlab nbconvert ipykernel matplotlib
python -m ipykernel install --user --name taggedpd --display-name "Python (taggedpd)"
python -m pytest
python notebooks/build_notebook.py          # regenerate paper_figures.ipynb from its source
jupyter nbconvert --to notebook --execute --output paper_figures.executed.ipynb notebooks/paper_figures.ipynb
```

`notebooks/paper_figures.ipynb` is generated from `notebooks/build_notebook.py`; edit the
builder, not the notebook. Executed copies (`*.executed.ipynb`) and `notebooks/figures/`
stay local (git-ignored).
