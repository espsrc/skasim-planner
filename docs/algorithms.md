# Algorithms and conventions

This specification defines the v1 estimate engine. The reviewed PoC v2.1 is the parity reference for geometry, weighting, PSF and preview conventions. The v1 changes below apply to the channel grid, LOW SEFDs, gridding, time sampling and diagnostics. Frequencies are in MHz in configs and Hz in physical formulas. Use radians in trigonometric and Fourier expressions and `λ = c/ν`. [PoC formulas](../handoff/docs/algorithms.md), [Numerical reviews](../handoff/docs/review-summaries.md)

## Run inputs

- **Channel grid (SKASim rule).** Resolve bandwidth `B`, channel count `n` and width `df` from two inputs. Use `B = n*df` or `df = B/n`. For a missing count, use `n = max(1, round_half_even(B/df))` and adjust `B = n*df`. All three must agree within `1e-6 MHz`. Defaults are 100 MHz, eight channels and 12.5 MHz. OSKAR's first channel centre is `f0 = nu_center - n*df/2 + df/2` and channel `k` is `f0 + k*df`, for `0 ≤ k < n`. The mean is `nu_center`, matching `fix/open-issues` commit `1294878`.
- **Track.** Use `N_t = max(1, floor(T/7.997 s))` for duration `T`. Evaluate the track at dump midpoints. The planner centres the track on culmination by default. SKASim at `fae01dc` starts at culmination when `start_time` is absent. Both honour an explicit start time. Report the default-track difference when relevant.
- **Image geometry (SKASim rule).** Resolve FoV, pixel count and cell size per pass using the SKASim rules. Its sampling reference is `λ/B_max` for the longest physical baseline. It targets five pixels per reference beam for FoV-only input, rounds derived dimensions up to a power of two in 64–16384, and warns below three or above ten pixels per reference beam.
- **Primary beam (SKASim rule).** At reference frequency `ν_ref = nu_center`, the Gaussian voltage FWHM `F` is the maximum of `1.25λ/D` and the effective imaging FoVs. Use `D = 15 m` for MID and `38 m` for LOW. At frequency `ν`, use `s = sin(F*ν_ref/ν)/(2√(2 ln 2))` and power response `P(θ,ν) = exp(−sin²θ/s²)`. Power FWHM is `2 asin(s√ln 2)`. At the minimum field it is approximately `0.884λ/D` at `ν_ref`. Report when a large image FoV widens the simulated beam. [Phase 1 RFC](skasim-phase1-rfc.md)

## Geometry and sampling (Estimate)

Station coordinates are east, north and up (ENU) in metres relative to the array centre. At site latitude `φ`, transform to equatorial XYZ using `X = −sinφ*N + cosφ*U`, `Y = E`, `Z = cosφ*N + sinφ*U`. Use baselines `r_j − r_i` for `i < j`. With hour angle `H = LST − RA` and declination `δ`, project the baseline into wavelengths:

```text
u = ( sinH*X + cosH*Y ) / λ
v = (−sinδ*cosH*X + sinδ*sinH*Y + cosδ*Z) / λ
w = ( cosδ*cosH*X − cosδ*sinH*Y + sinδ*Z) / λ
```

Hour angle advances at `2π/86164.0905` rad/s. Add Hermitian partners at `(−u, −v)`. The coplanar preview uses `u,v`. For a source with declination `δ` and RA offset `Δα` from phase centre `(α₀,δ₀)`, use SIN direction cosines `l = cosδ sinΔα` and `m = sinδ cosδ₀ − cosδ sinδ₀ cosΔα`. FITS inputs may use SIN or TAN WCS with one-based CRPIX. East is left, north is up, and the phase and snapped view centres lie on pixel centres.

Use one representative frequency at the channel mean for fractional bandwidth `B/nu_center ≤ 2%`. Otherwise use `n_f = min(5,n)` sub-bands with centres `f0 + ((k+½)*n/n_f − ½)*df`, `0 ≤ k < n_f`. The display may decimate points independently of the density and PSF passes.

**Time modes.** Stream baselines by time chunk. For a sub-second compute target on giant arrays such as LOW AA*/AA4, adaptive mode thins the time samples across the full track. Bin the Briggs density on a coarser grid so sparsely sampled tracks do not create spurious empty cells. For `n_s` retained time samples and `stepU ≈ u_max*|H_end−H_start|/n_s`, choose the density cell width to keep `stepU` within roughly 1.5 cells where grid limits allow. The effective super-weight is `N_img/N_density`. Record the retained dump count and super-weight. **Exact** streams every dump with no thinning-driven super-weight. It uses the same frequency and imaging approximations as the adaptive mode.

## Sensitivity and weighting (Estimate)

- **Radiometer equation.** For Stokes I, natural continuum RMS in Jy/beam is `σ_nat = 1/(2η_c √(T*B*Σ_{i<j} 1/(SEFD_i*SEFD_j)))`. Use `η_c = 0.88` for SKASim parity. Channel RMS is `σ_nat√n` for equal-width channels with the same SEFD. Use the channel's own SEFD when it varies across the band. Convert to brightness temperature with `ΔT_b = σ*1e−26*λ²/(2 k_B Ω_b)`, where `Ω_b = π θ_maj θ_min/(4 ln 2)`. For unchanged observing parameters, the time to reach a target RMS scales as `T*(σ/σ_target)²`.
- **LOW SEFD (Placeholder).** Convert the per-station sensitivity in Braun et al. (2019), Table 9, to Jy with `S_B = 2 k_B*10²⁶/(A_eff/T_sys)` and interpolate in log frequency and log SEFD. Scale the shape by `5283.2 Jy/S_B(200 MHz)` (about 2.34). For a continuum band use the inverse-square mean `S_eff = ⟨S(ν)^−2⟩^−½` over the covered bandwidth. The anchored curve and RMS derived from it carry `placeholder`. The flat 200 MHz value is available for SKASim parity. [Braun et al., Table 9](https://www.skao.int/sites/default/files/documents/Anticipated%20Performance%20of%20the%20SKA.pdf#page=24)
- **MID SEFD.** Use the applicable station-type values in Bands 1, 2, 5a and 5b. In overlap regions prefer receivers with a SKASim table and then the closest band centre. Warn when the band straddles receivers. Bands 3 and 4 use a 350 Jy per SKA dish placeholder and exclude MeerKAT. In Bands 5a and 5b, the `1e12 Jy` MeerKAT sentinel gives negligible inverse-variance weight. Warn if the simulator uses unweighted `oskar-dirty` with that injected noise.
- **Noise ramp.** For OSKAR per-visibility RMS ramp endpoints `a,b`, natural RMS is `√((a²+ab+b²)/3) / √(2*N_baselines*N_t*n)`.
- **Density and gridding.** Use natural sample weights `w = 1/(SEFD_i*SEFD_j)` for SEFD injection and unity for equal-noise sampling. Count Hermitian samples in the uv density grid. For image cell size `Δ` in radians, drop samples when either `abs(u)` or `abs(v)` reaches `1/(2Δ)` and report the excluded weight fraction. Apply supported WSClean `-minuv-l` and `-maxuv-l` cuts. Use a compact anti-aliasing kernel (Kaiser–Bessel or spheroidal) for PSF and preview Fourier gridding. Normalise the gridding weights and account for the kernel response in the image. Keep a configurable nearest-cell mode for PoC parity tests.
- **Briggs and taper.** With natural cell sums `W` and robust parameter `R`, use `f² = (5*10^(−R))²/(ΣW²/ΣW)` and `g = 1/(1+W*f²)`. At `R ≥ 5`, use the natural limit. Model `oskar-dirty` without Briggs. A Gaussian WSClean taper of image-plane FWHM `θ` multiplies `g` by `exp(−(πθ)²(u²+v²)/(4 ln 2))`. The imaging weight is `w*g`. Multiply natural RMS by the weighting penalty `√(ΣW * Σ(g²W))/Σ(gW)`.

## PSF (Estimate)

Stream a dedicated pass with the imaging weights. The reference PSF uses a 512² grid with image cell `1/(2.2*u_max)` rad, where `u_max` is the maximum absolute uv coordinate. Fourier-transform the Hermitian grid and normalise the central peak to unity.

Measure the first crossing of 0.5 of the peak along 12 position angles from 0° to 165° in 15° steps. Bracket on the bilinearly interpolated image at quarter-cell steps and refine by bisection with a direct cosine sum. Fit `1/r² = a + b cos(2PA) + c sin(2PA)`, where `r` is the half-width. With `q = √(b²+c²)`, the full widths are `2/√(a−q)` and `2/√(a+q)`. The major-axis PA is `(atan2(c,b)+π)/2`, mapped to `(−90°, 90°]`, north through east. Measure the highest sidelobe outside `1.5 θ_maj` and report major/minor cuts out to `2.5 θ_maj`.

Sparse arrays can produce a half-power contour whose ellipse fit is unbounded.
In that case the planner measures the two full widths directly at the half-power
crossings along the fitted principal directions.

## Fourier preview (Estimate)

1. **Model plane.** Build a Jy/pixel plane on a grid padded to twice the display width, then crop the filtered result. Evaluate one channel centre or, for multi-frequency synthesis (MFS), up to nine channel centres. Divide each uv sub-band's imaging-weight share across the preview frequencies mapped to it. Apply the primary beam per frequency and sky position for apparent-sky layers. Evaluate catalogue and `continuum_i_alpha` spectra with `I*(ν/ν_ref)^α`. Static Stokes maps keep their input intensity. For cubes, combine input channels with overlap weights `overlap/df` against the requested channel edges. Reproject with flux-conserving sampling.
2. **Restored and dirty filters.** The restored transfer function is `2πσ_majσ_min exp(−2π² kᵀΣk)`. The rotated covariance `Σ` comes from the PSF ellipse in display-pixel units and `k` is in cycles per pixel. The dirty transfer function is `N_pad² * gridded_imaging_weights/Σ_all w_imaging` for the padded grid width `N_pad`. Keep the denominator from before clipping to the display grid. Both filters include the pixel-box factor `sinc(k_x)*sinc(k_y)` and return Jy/beam. Label the view pixel-averaged when the PSF minor axis spans fewer than two pixels.
3. **Residual noise.** Use the same residual-noise model in both views. The nearest-cell reference power per uv cell is `G2 = Σ w_imaging² σ_vis² ∝ Σ w*g²`. Filter white noise by `√G2` times the pixel-box response, with pixel-size scaling. Normalise to the imaging RMS using the all-sample noise weight and report the RMS of the displayed, band-limited noise. Anchor white noise in sky coordinates with a seeded quadtree. Hash the seed, level and cell index and make each set of four children average to its parent, so pans and zooms show the same realisation.

## Other estimates and diagnostics

| Output | Convention |
| --- | --- |
| Elevation | `asin(sinφ sinδ + cosφ cosδ cosH)`, with transit elevation `90° − abs(φ−δ)`. Use 200 track samples for the fraction below the limit. Warn below the elevation limit and report an error for a field that never rises. |
| Largest angular scale | `0.983/L5` rad from the natural-weighted fifth percentile of projected baseline lengths in wavelengths. Use `0.6λ/B_min` before projected baselines are available. |
| Shadowing | Natural-weight fraction on projected baselines shorter than the dish or station diameter. Warn above 0.1%. |
| Bandwidth smearing | Bridle & Schwab (1999) peak fraction `1.0645 erf(0.8326β)/β`, with `β = (df/ν)*r/θ`, offset `r` and `θ = √(θ_maj θ_min)`. Use the unity limit at zero offset. |
| Time smearing | Bridle & Schwab peak approximation `1 − 1.22e−9*(r/θ)²*τ²`, with dump duration `τ` in seconds. Report both smearing terms at the primary-beam half-power radius and image edges. Warn below 95% peak retention. |
| Measurement Set size | `rows = N_baselines*N_t`. Estimate bytes as `rows*(120 + n*(32 + 16 + model_bytes))`, with `model_bytes = 32` when image-model prediction writes MODEL_DATA and zero otherwise. Warn above 200 GB. |

- **LOW ionosphere.** Warn when low frequencies and long projected baselines make ionospheric phase errors relevant. The thermal-noise and PSF estimates omit those errors. Quantifying their image impact requires a full simulation with a propagation model.
- **Wide-band MFS.** Warn about spectral-index artefacts when a broad MFS pass combines appreciably different source spectra or frequency-dependent beams and PSFs. The preview includes frequency-dependent flux and attenuation. Residual spectral structure after deconvolution requires a full simulation.

## Parity checks

For PoC comparisons, use nearest-cell gridding and the legacy PoC channel and SEFD inputs so the v1 changes can be tested independently. Check uv signs, PSF axes and PA, the Briggs noise penalty, and the radiometer RMS. A centred 1 Jy point source approaches 1 Jy/beam in both preview modes as pixel averaging and uv clipping become negligible. Verify the displayed noise RMS against the image standard deviation and the sky registration of the noise across zooms. [PoC reference cases](../handoff/docs/plan.md)
