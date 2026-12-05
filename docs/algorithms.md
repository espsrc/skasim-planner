# Algorithms and conventions

This specification defines the v1 estimate engine. The reviewed PoC v2.1 is the parity reference for geometry, weighting, PSF and preview conventions. The v1 changes below apply to the channel grid, LOW SEFDs, gridding, time sampling and diagnostics. Frequencies are in MHz in configs and Hz in physical formulas. Use radians in trigonometric and Fourier expressions and `λ = c/ν`. [PoC formulas](../handoff/docs/algorithms.md), [Numerical reviews](../handoff/docs/review-summaries.md)

## Run inputs

- **Channel grid (SKASim rule).** Resolve bandwidth `B`, channel count `n` and width `df` from two inputs. Use `B = n*df` or `df = B/n`. For a missing count, use `n = max(1, round_half_even(B/df))` and adjust `B = n*df`. All three must agree within `1e-6 MHz`. Defaults are 100 MHz, eight channels and 12.5 MHz. OSKAR's first channel centre is `f0 = nu_center - n*df/2 + df/2` and channel `k` is `f0 + k*df`, for `0 ≤ k < n`. The mean is `nu_center`, matching `fix/open-issues` commit `1294878`.
- **Track.** Use `N_t = max(1, floor(T/7.997 s))` for duration `T`. Evaluate the track at dump midpoints. The planner centres the track on culmination by default. SKASim at `fae01dc` starts at culmination when `start_time` is absent. Both honour an explicit start time. Report the default-track difference when relevant.
- **Image geometry (SKASim rule).** Resolve FoV, pixel count and cell size per pass using the SKASim rules. Its sampling reference is `λ/B_max` for the longest physical baseline. It targets five pixels per reference beam for FoV-only input, rounds derived dimensions up to a power of two in 64–16384, and warns below three or above ten pixels per reference beam.
- **Simulated primary beam (SKASim rule).** At reference frequency `ν_ref = nu_center`, the Gaussian voltage FWHM `F` is the maximum of `1.25λ/D` and the effective imaging FoVs. Use `D = 15 m` for MID and `38 m` for LOW. At frequency `ν`, use `s = sin(F*ν_ref/ν)/(2√(2 ln 2))` and power response `P(θ,ν) = exp(−sin²θ/s²)`. Power FWHM is `2 asin(s√ln 2)`. At the minimum field it is approximately `0.884λ/D` at `ν_ref`. Report when a large image FoV widens the simulated beam. [Phase 1 RFC](skasim-phase1-rfc.md)

## Planner primary beam

**Physical (Estimate)** is the default. The planner evaluates Stokes-I station beams using the
station types and observing frequency. SKA-MID uses a cosine taper fitted to FEKO patterns.
MeerKAT uses the Mauch et al. cosine taper and SARAO JimBeam widths. SKA-LOW uses an Airy model
fitted to as-built station layouts. LOFAR uses Airy models with the measured HBA and LBA
station-width laws. [SKA-MID FEKO patterns](https://gitlab.com/ska-telescope/external/rascil-main/-/tree/master/data/models),
[MeerKAT DEEP2](https://arxiv.org/abs/1912.06212), [JimBeam](https://github.com/ska-sa/katbeam/blob/main/katbeam/jimbeam.py),
[SKA-LOW layouts](https://gitlab.com/ska-telescope/ska-low-tmdata), [van Haarlem et al.](https://arxiv.org/abs/1305.3550)

The other models include the VLA's per-frequency Stokes-I polynomial, ATCA's inverse polynomials,
tapered dish models for e-MERLIN, ALMA and SMA, and CARMA's measured Gaussian widths. The catalogue
records model parameters, individual source citations, frequency ranges and power floors. The
estimate API emits a warning when a station type in the effective beam is used outside its
frequency range. [Perley, EVLA Memo 195](https://library.nrao.edu/public/memos/evla/EVLAM_195.pdf),
[Packaged beam catalogue](../src/skasim_planner/data/primary_beams.json)

For stations `i,j`, response `P_ij = V_i V_j` is the product of the real, signed station voltage
patterns. In the main lobe this is `√(P_i P_j)`. Group baselines by pair of station types `c` and
form `P_eff = Σ_c W_c P_c / Σ_c W_c`. Each `W_c` sums the active imaging pass's sampled visibility
weights across its track and sub-bands, including Briggs or near-uniform weighting, taper and uv
cuts. A planar aperture model broadens the elevation axis by `1/sin(el)` at the imaging-weighted
mean elevation. The planner uses one projected ellipse for the track and averages the projected
zenith direction modulo 180°. Each time sample contributes to the angle in proportion to its
imaging weight and the squared length of its projected zenith direction.

For a fixed frequency, the exact dirty image sums `PSF_c ⊛ (P_c · sky)` over classes, with the
class PSFs scaled by their imaging weight shares. The preview convolves `P_eff · sky` with the
combined PSF. The approximation is exact at an isolated point source's peak for unit-peak class
PSFs. The table gives measured relative peak errors for off-axis Gaussian sources of one and ten
synthesised-beam FWHM at Briggs robust 0.

| Array | At half power | At 20% power |
|---|---:|---:|
| SKA-MID AA*, 1360 MHz | −1.05%, −2.99% | −2.69%, −7.47% |
| e-MERLIN with Lovell, 1420 MHz, Lovell–Mk2 flagged | +3.22%, +17.48% | +4.64%, +53.55% |

**SKASim 0.5 parity (SKASim rule)** uses the widened Gaussian above. Its minimum voltage FWHM is
`1.25λ/D`, which gives approximately `0.884λ/D` in power. Typical tapered dishes have a wider
main lobe. Heterogeneous arrays can also have a narrower effective physical beam if large dishes
carry enough weight. The choice lives in the planner session and estimate requests.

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
  - **Approximation:** For SKA-LOW `braun2019_anchored`, the continuum effective SEFD `S_eff = ⟨S(ν)^−2⟩^−½` (`5791 Jy` across `50–350 MHz`, `ν_eff ≈ 229 MHz`) assumes inverse-variance spectral weighting `w(ν) ∝ SEFD(ν)^−2`, whereas `weighting`, `psf` and `preview` grid the sub-bands with equal channel weights (`ν_eff ≈ 199 MHz`, equivalent unweighted continuum SEFD `10281 Jy`) for parity with SKASim 0.5's flat noise injection.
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

**Approximation:** The planner measures the true 0.5-power contour along 12 azimuths (matching PoC v2.1), whereas WSClean's default restoring-beam fit (`-beam-fitting-size 10`) runs an unweighted 2-D least-squares Gaussian fit over a `10 × FWHM` box. On core-heavy SKA-MID and SKA-LOW arrays at `robust ≥ 0`, the dirty PSF consists of a narrow long-baseline spike atop a broad short-baseline plateau, so WSClean's default `10×` fit reports a `25%–116%` (up to `~2.2×`) wider restoring beam (e.g. `2.80″` vs `2.23″` on MID `R = 0`, `19.4″` vs `12.1″` on LOW `R = 0`, `15.3″` vs `7.10″` on MID `R = +2`) unless `-beam-fitting-size 2` is passed.

## Fourier preview (Estimate)

1. **Model plane.** Build a Jy/pixel plane on a grid padded to twice the display width, then crop the filtered result. Evaluate one channel centre or, for multi-frequency synthesis (MFS), up to nine channel centres. Divide each uv sub-band's imaging-weight share across the preview frequencies mapped to it. Apply the primary beam per frequency and sky position for apparent-sky layers. Evaluate catalogue and `continuum_i_alpha` spectra with `I*(ν/ν_ref)^α`. Static Stokes maps keep their input intensity. For cubes, combine input channels with overlap weights `overlap/df` against the requested channel edges. Reproject with flux-conserving sampling.
2. **Restored and dirty filters.** The restored transfer function is `2πσ_majσ_min exp(−2π² kᵀΣk)`. The rotated covariance `Σ` comes from the PSF ellipse in display-pixel units and `k` is in cycles per pixel. The dirty transfer function is `N_pad² * gridded_imaging_weights/Σ_all w_imaging` for the padded grid width `N_pad`. Keep the denominator from before clipping to the display grid. Both filters include the pixel-box factor `sinc(k_x)*sinc(k_y)` and return Jy/beam. Label the view pixel-averaged when the PSF minor axis spans fewer than two pixels.
3. **Dirty view.** A dirty image has nothing to do with CLEAN, so the dirty view does not depend on the CLEAN residuals switch. It is always rendered through the full-sky residual layer with nothing cleaned (see CLEAN residuals): every source within 1.5 image widths of the phase centre, including those outside the image and far outside the zoomed view, with compact sources placed exactly in Fourier space. The padded-grid path above would miss sources beyond the padded grid and under-read off-grid point sources through the bilinear splat (a 1 Jy source reads 0.82 instead of 0.89 at 0.6″ cells). The noise is added as in the restored view, with the same realisation and rms. The 2-D FITS download is the displayed image. FITS cubes keep the per-channel padded-grid path with the dirty transfer above, because a full-sky layer per channel would need one sidelobe grid per channel; a dirty cube therefore omits sources beyond the padded grid, and its header says so.
4. **Channel gridding.** The robust gain is tabulated on the density grid of the weights' uv sub-band frequencies. One channel is gridded at its own frequency (or a 0.5% frequency slab for dirty cubes), so each sample takes the gain at its uv position scaled to the nearest sub-band frequency, `g(u·f_sub/f, v·f_sub/f)`. Without the scaling, samples fall into density cells their frequency never filled, get zero weight and bias the channel beam: a 1 Jy point source at the phase centre read up to 40% high in a dirty cube channel.
5. **Residual noise.** Use the same residual-noise model in both views. The nearest-cell reference power per uv cell is `G2 = Σ w_imaging² σ_vis² ∝ Σ w*g²`. Filter white noise by `√G2` times the pixel-box response, with pixel-size scaling. Normalise to the imaging RMS using the all-sample noise weight and report the RMS of the displayed, band-limited noise. Anchor white noise in sky coordinates with a seeded quadtree. Hash the seed, level and cell index and make each set of four children average to its parent, so pans and zooms show the same realisation.
6. **Colour-scale and contour reference σ.** Zoomed out, the sky preview averages the image into display pixels: at the default 0.7° field a 256-px preview has 9.8″ cells, about 20 beams each. That lowers the measured noise of the displayed pixels (`sigma_jy`) by up to √N. By default the planner follows CARTA and anchors the Auto stretch (min = −2.5σ, asinh β = 3σ), the colour-bar σ ticks and the σ contours to the full-resolution image noise `image_sigma_jy`. That is the continuum rms, or the channel rms when one channel is shown. It does not depend on zoom and is used even when preview noise is off. Each displayed artefact layer's full-resolution rms (scaled from its displayed rms by the pixel-averaging and UV-clipping factor of its own transfer) is added in quadrature: CLEAN residuals in the restored view, and calibration scatter in both the restored and dirty views. When thermal noise is off (plans without simulated noise), the Image reference symmetrically combines any active artefact layers' full-resolution rms in quadrature, falling back to 0 when neither thermal noise nor an artefact layer is active (such as model and apparent views). The image itself stays pixel-averaged. The "Display" reference stays on the displayed rms (`sigma_jy`).

**PB-corrected view.** For restored and dirty images, divide the final plane by
`P_eff(l,m)` where `P_eff ≥ cutoff`. The division includes the sky, residuals, calibration
scatter and thermal noise. Store NaN elsewhere and hatch those pixels on the canvas.
The default cutoff is CASA's `pblimit = 0.2`, with 0.1 and 0.05 also available. The nominal
noise is `σ₀/P_eff`. The maximum amplification is the reciprocal of the cutoff (5, 10 or
20 for the presets). Colour scaling excludes masked pixels and clips the corrected Auto
stretch using finite-pixel percentiles. Layer rms, measured calibration DR and the thermal
σ readouts use the apparent image. The corrected colourbar shows brightness units. The
inspector gives contour brightness levels at the pointing centre and the contours use
local S/N with `σ(l,m) = σ₀/P_eff(l,m)`. The continuum divisor uses the preview's band
weights and frequency samples, assuming a flat spectrum for the divisor. Channel previews
and FITS cube planes use their own frequency. The overlays mark the main-lobe half-power
and cutoff contours.

Physical, PB-corrected and calibrated 2-D FITS exports include `PBMODEL`, `PBCOR`,
`PBCUTOFF` and a history entry. Calibrated 2-D exports also carry `CALAMP`, `CALPHASE`,
`CALINT` and `CALSEED`. Cube exports record the omission of experimental calibration in
the history. An uncorrected, uncalibrated SKASim 0.5 parity export keeps the legacy FITS
header and image bytes.
[CASA tclean parameter reference](https://casadocs.readthedocs.io/en/stable/api/tt/casatasks.imaging.tclean.html)

**Approximation (per-channel beam scaling):** Single-channel previews and 3-D FITS `BEAMS` tables scale the band-mean PSF axes linearly as `ν̄/ν` with fixed PA. This is exact for untapered uniform-weight tracks, but breaks when a fixed angular `-taper-gaussian` is applied across a wide fractional band (e.g. on a `60″`-tapered SKA-LOW `68–332 MHz` cube, `ν̄/ν` predicts `276.5″` at `68 MHz` and `56.6″` at `332 MHz` vs actual `116.8″` and `83.7″`).

**Approximation (MFS factorisation):** Continuum MFS dirty and residual previews factorise the band sum as `Σ_c s_c (S_c ⊛ B_c) ≈ (Σ_c s_c S_c) ⊛ (Σ_c s_c B_c)`. This is exact for `restored` views (single restoring beam) and flat-spectrum skies, but omits frequency-dependent PSF sidelobes (`I_1 · (B(ν) − B̄)`) from steep-spectrum sources across wide fractional bands (flagged by `wideband_mfs`).

**Approximation (zoomed-out Nyquist clipping and DC bin):** Zoomed-out previews clip visibilities at the display Nyquist `1/(2Δ_disp)` (`clip=True`) rather than folding higher-frequency baselines through `sinc(u Δ_disp) sinc(v Δ_disp)`. That avoids aliased UV speckles on dirty views, but under-predicts coarse-pixel box-averaged `sigma_jy` and dirty point-source pixel peaks (by `~25%–28%` at `zoom = 1`, converging to `< 0.1%` once the beam is resolved; CARTA stretch uses zoom-independent `image_sigma_jy`). Visibilities landing in UV cell `(0, 0)` enter `expected_sigma_jy` but produce a spatially constant DC offset with zero sample `std` (`sigma_jy`).

## CLEAN residuals (Estimate)

The **CLEAN residuals** switch under **Imaging effects** in the Setup panel is off by default. When it is on, the restored view becomes `cleaned ⊗ clean beam + uncleaned ⊛ dirty PSF + noise`. The switch affects the restored view only. The dirty view always sends every source through the residual layer, with nothing cleaned, whatever the switch (see Fourier preview). Its header reports the layer either way (`limited_by` "dirty view", outside and dropped sources) without a layer rms, because there the layer is the whole image. An empty sky still returns an (empty) residual layer, and the legacy generated `source_flux_jy` singleton is split like a catalogue component.

1. **Inside and outside.** "Outside" means outside the pass's imaged field, which is `pixels × cell`. It never means outside the zoomed or panned view. Sources outside the imaged field are never cleaned. Their uncleaned fraction is 1.
2. **What CLEAN leaves.** CLEAN finds peaks in the dirty image and stops at the residual level `T`, so the split uses dirty-image brightness `P_dirty`, the source convolved with the dirty PSF (unit peak). For extended emission with a core-heavy array, `P_dirty` can be 2–3× the clean-beam peak.
   - **Catalogue components** leave `min(1, T/P_dirty)` of their flux uncleaned. A point source has `P_dirty = S`. For a Gaussian, `P_dirty/S` is the PSF-weighted mean of the unit-flux profile, measured on the dirty PSF of the split grid.
   - **Image models** are split per native pixel. Each model is drawn once, after the primary beam, onto a fixed grid of 1024² pixels with six pixels across the dirty beam's minor axis. The cell doubles until the grid is twice the model's footprint. The grid is convolved with the dirty PSF there. The uncleaned fraction starts at `min(1, T/|P_dirty|)` per grid pixel. It is then lowered, in up to eight passes, wherever the dirty image of the uncleaned part still exceeds `T` inside the image, because neighbouring emission adds dirty-beam wings. The fraction is interpolated to the model's native pixels and gives two copies of the model, cleaned and uncleaned, whose sum is the original. Cubes and Taylor terms are scaled per spatial pixel in every channel. The split is measured on the band-weighted image of the shown band, or on the shown channel. The split never depends on zoom, pan or preview size. Image models carry Stokes I only, so for Q, U and V only catalogue components are split.
   - The split is cached by content: model hashes, phase centre, primary beam, weights, frequencies, Stokes, beams, gridding, image field and smearing.
3. **CLEAN depth.** `T` is the highest of three levels:
   - the `-threshold` value, with Jy, mJy or µJy units;
   - `auto_threshold × σ`, where `σ` is the image rms when noise is simulated and 0 otherwise;
   - the depth that uses up `niter`.

   A peak `P_dirty` takes `ln(P_dirty/T)/(−ln(1−g))` iterations at loop gain `g`, from the last `-gain` flag, with a default of 0.1 (clamping `1 − g ≥ 1e−12` at `g = 1.0`). When absent from the config/flags, WSClean passes inherit SKASim's defaults (`SKASim rule`): `-auto-threshold 0.3`, `-auto-mask 3.0` (recorded as unmodelled in the CLEAN depth meta), and continuum `-multiscale` (disabled in `cube` mode). That count is multiplied by about one CLEAN component per dirty-beam volume. That is `max(1, S/P_dirty)` for a component and `|S_pixel|/|P_dirty|` for each image-model pixel. Noise peaks add `n_beams × E(T/σ)/(−ln(1−g))` iterations, where `n_beams` uses the dirty beam (`psf_beam`, independent of `-beam-size`) and `E(t) = 2∫_t^∞ Q(x)/x dx` for a Gaussian tail `Q`. Solve `N(T) = niter` for `T`. The `oskar-dirty` imager or `niter = 0` cleans nothing. When a flag is given twice, the last one wins, the same rule as for the pass's extra flags. With `-multiscale`, the Högbom-like model is kept and the layer is flagged (`multiscale`). Its extended-emission residual is then a conservative upper bound. The layer also reports `uncleaned_fraction`, the share of the apparent flux inside the image left uncleaned.
4. **Sidelobe levels.** The uncleaned sky is gridded with the imaging weights and multiplied by its own gridded transfer function. The time and frequency sampling keep hour-angle and fractional-bandwidth steps below `4/n` of the grid's uv limit, with a 1.5 safety factor. Within that cap, time is sampled twice as finely again, because far sidelobes need the finer track sampling to be accurate. Frequency uses at most 64 steps and the total is capped at 6×10⁷ samples. Exact mode uses every dump up to the same cap. The robust weighting density is tabulated at the weights' sub-band frequencies. A sample at another frequency therefore takes the weight at its uv position scaled to the nearest sub-band frequency. Otherwise it would fall into cells that frequency never filled and get no weight. A single channel is gridded at its frequency quantised to 0.1% logarithmic slabs, so scrubbing through a cube reuses the grids. The dirty beam is then at most 0.05% too wide or narrow, which shifts the sidelobes of the farthest level-1 source by at most a quarter of a pixel at 256 px (half a pixel at 512 px); the layer differs from the exact-frequency one by about 1% rms.
   - **Finest (view) level:** a grid five view-widths wide at the view cell `cs`. Sources within 1.5 view widths of the view centre are drawn on it. Their nearest periodic copy is at least 3 view widths from the view, and the error against a direct visibility sum stays below about 6% up to the edge of the zone.
   - **Coarse ladder and full-field level:** when the view is zoomed or panned, coarser levels cover wider zones out to 1.5 image widths of the phase centre, each on a five-width grid evaluated onto the view pixels by an exact separable Fourier sum with the box ratio `sinc(k·cs/cs_k)/sinc(k)`. For `zoom < 8`, only the phase-centred full-field level at `cs₀ = effective_fov/size` is added (exact two-level path). For `zoom ≥ 8`, intermediate levels are inserted starting at zoom 4 (`cs₀/4`) and growing by a step factor of 4 (`z = 4, 16, …` while `zoom ≥ 2z`, so `z = 4` is active at zooms 8 and 16). Each intermediate level snaps its centre to half a level width around the view centre, keeping the full 3-width wrap-free margin even on panned views while preserving cache hits across local pans. Each coarse level subtracts the already-rendered inner zone and is cached by content in `_LEVEL0_CACHE` (bounded at 256 MB).
   - Sources beyond all zones are reported as dropped.
5. **Compact sources.** Components smaller than three cells are placed in Fourier space, brightest first and up to 4000 per level. With **Realistic smearing** off, each uses a circular Gaussian with the component's geometric-mean size convolved with an isotropic smearing blur of FWHM `θ√(1/p − 1)`, where `p` is the combined Bridle–Schwab time and bandwidth peak retention at the source offset, while extended components and image-model pixels go through the preview's model plane unblurred. With **Realistic smearing** on, every catalogue component and image-model pixel uses the anisotropic radial-bandwidth and UV-track time-smearing kernel below, and the CLEAN split uses the smeared dirty peaks.
6. **Estimate check.** `outside_sources` lists the catalogue sources outside each pass's image and the brightest of them after the primary beam. It is a warning at ≥1000σ of the image rms and information otherwise.

**Limitations.** The model is Högbom-like and unmasked. Real CLEAN without a mask can also place components on sidelobes of outside sources above `T`, and `-auto-mask` is not modelled. Inside, the residual peaks near `T` (within about 10–15%), but its spatial pattern is an approximation. Overlapping sources are split independently. Primary-beam attenuation uses the selected planner or SKASim 0.5 beam. The w-term is ignored (coplanar). The 2-D FITS download includes the residual layer when it is drawn; FITS cubes do not.

**Approximation (gridding oversampling and wideband sidelobe frequency cap):** To keep oversampled grid memory bounded, `VisibilityGrid` lowers Kaiser–Bessel oversampling to `scale = max(2, min(8, 4096 // n))`, dropping to `scale = 2` (half-cell rounding) at `n ≥ 2048` (`~1.9%` max in-view DFT error at `n = 2560` vs `0.4%` at `scale = 8`). On ultra-wideband SKA-LOW tracks (`300 MHz` at `200 MHz`), `sidelobe_sampling` caps `n_f ≤ 64` (and `43` under `MAX_SAMPLES = 6×10⁷` at `n = 2560`), leaving weak concentric MFS grating rings (`~0.3%` peak, `0.07%` RMS) in far sidelobes.

## Realistic smearing (Estimate)

The **Realistic smearing** switch under **Imaging effects** in the Setup panel is off by default. When enabled, observed views (`restored` and `dirty`), the CLEAN residual split and sidelobe layers, and both 2-D and 3-D FITS exports model anisotropic radial chromatic aberration over one channel width `Δν` and Earth-rotation UV-track smearing over one correlator dump `τ`, conserving total flux while reducing off-axis peaks and elongating off-axis sources.

1. **Bandwidth smearing vector.** Averaging visibilities uniformly across a rectangular channel of width `Δν` centred on `ν̄` scales `(u, v) ∝ ν`. By the Fourier scaling theorem, a point source at SIN direction cosines `(l, m)` (radians) is convolved radially toward/away from the phase centre with a 1-D boxcar segment:

   ```text
   Δℓ_bw = (Δl_bw, Δm_bw) = (Δν / ν̄) · (l, m)
   K_bw(k_l, k_m) = sinc(k_l Δl_bw + k_m Δm_bw),   sinc(x) = sin(πx) / (πx)
   ```

   For multi-frequency synthesis, `ν̄ = Σ_c s_c ν_c` is the imaging-weight-averaged frequency of the pass; for single-channel views and 3-D FITS cubes, `ν̄` is each channel's own centre frequency `ν_c` (so low-frequency channels smear more strongly than high-frequency channels across wide fractional bands).

2. **UV-track time-average smearing vector.** Over one correlator integration `τ` (`ΔH = ω_E τ`, `ω_E = 2π / 86164.0905 rad/s`), a baseline `(X, Y, Z)` moves along its UV ellipse with exact derivatives:

   ```text
   du/dH = (cosH · X − sinH · Y) / λ =: m_⊥(H)
   dv/dH = sinδ₀ · (sinH · X + cosH · Y) / λ = sinδ₀ · u
   ```

   Whereas `dv/dH = sinδ₀ · u` is exact for every baseline and hour angle, `du/dH` depends on baseline azimuth, non-coplanar `Z`, and hour angle. Fitting `du/dH ≈ a_uu u + a_uv v` by imaging-weight least squares across the track (`w_s = w_nat · g(u_s · ν_sub/ν̄, v_s · ν_sub/ν̄)`):

   ```text
   [ a_uu ]   [ S_uu   S_uv ]⁺ [ S_mu ]
   [ a_uv ] = [ S_uv   S_vv ]  [ S_mv ]
   ```

   (using a rank-1 minimum-norm pseudoinverse on degenerate single-dump snapshots) leaves an unexplained variance `R² = S_mm − (a_uu S_mu + a_uv S_mv) ≥ 0` on multi-hour or non-coplanar tracks. Splitting the full mean drift `d₀(l, m) = (a_uu l + sinδ₀ m, a_uv l)` into two equal-weight symmetric branches `d₀ ± c(l, m)` with `c` `Σ_uv`-orthogonal to `d₀` (`c ∝ (S_vv d_{0,v} + S_uv d_{0,u}, −S_uv d_{0,v} − S_uu d_{0,u})`, scaled so `cᵀ Σ_uv c = l² R²`) preserves both the least-squares drift vector and the full-track second moment `E_w[(u' l + v' m)²]` across all position angles without mid-azimuth branch cancellation:

   ```text
   Δℓ_{t,±} = (Δl_{t,±}, Δm_{t,±}) = (ω_E τ) · (d₀(l, m) ± c(l, m))
   K_t(k_l, k_m) = ½ sinc(k_l Δl_{t,+} + k_m Δm_{t,+}) + ½ sinc(k_l Δl_{t,−} + k_m Δm_{t,−})
   ```

   This reduces to a single branch near the poles (`R² → 0`, `(a_uu, a_uv) = (0, −1/sinδ₀)`), stays nonsingular at the equator (`δ₀ = 0°`, `dv/dH = 0`), and matches 96-sub-dump direct visibility integrations across `δ₀ ∈ [−80°, +45°]` and `PA ∈ [0°, 90°]` on 4 h tracks to `0.00%–6.1%` (`0.00%–5.5%` at `δ₀ = +45°`).

3. **Exact boxcar peak retention.** Convolving a unit-peak Gaussian beam of FWHM `θ` (`σ = θ / √(8 ln 2)`) with a 1-D boxcar of length `L = β θ` gives the exact non-truncated peak retention:

   ```text
   R_box(β) = [ √(π / (4 ln 2)) · erf(√(ln 2) · β) ] / β,   R_box(0) = 1
   ```

   Notice `√(π / (4 ln 2)) ≈ 1.06447` and `√(ln 2) ≈ 0.83255` (matching Bridle & Schwab's bandwidth formula). For combined bandwidth and time retention (`SmearingModel.retention_at` and `SmearingMeta`), each branch integrates the exact 2-D parallelogram Gaussian convolution over both `Δℓ_bw` and `Δℓ_{t,k}` in beam-whitened coordinates (handling non-orthogonal or collinear streaks and elliptical beam PA without under-predicting collinear retention as `R_box(β_bw) · R_box(β_t)` would).

4. **Zoom-safe rendering without Nyquist Dirichlet crosses.**
   - **Restored sky and 3-D FITS cubes (both `restored` and `dirty`):** When zoomed out (for example `cs ≈ 5″` vs a `1.5″` beam), the pixel-integrated unit-peak restoring beam (whose integral in pixel units is the beam solid angle `2π σ_maj σ_min` so `sky ⊗ beam` reads in Jy/beam) spans a single pixel, so its discrete Fourier transfer is flat out to Nyquist (`k = ±0.5`). Placing fractional-pixel Dirac deltas via continuous Fourier phases `exp(−2πi k·x₀)` against a flat transfer function would sample a 2-D Dirichlet kernel and create unphysical horizontal/vertical `sinc` crosses on compact sources. Instead, compact components are deposited onto the Jy/pixel sky plane along their exact `(Δx_bw, Δy_bw)` and `(Δx_{t,k}, Δy_{t,k})` pixel segments via bilinear splatting using positive Gauss–Legendre quadrature (`2–5` nodes for `0.05 < l ≤ 2 px`, giving exact `1/12` boxcar variance already at `2` nodes) and midpoint quadrature (`step ≤ 0.4 px` above `2 px`, with the product capped at `m₁ × m₂ ≤ 65536`; `m = 1` only for `l ≤ 0.05 px`). Extended Gaussians and FITS/cube image planes are convolved via 50%-overlapping 2-D Hann (`sin²`) tiles (`∑ w_p(x, y) ≡ 1`, adaptive tile stride when smearing varies rapidly across a tile) with non-negative physically clipped splatted parallelogram kernels before convolving with the restoring (or per-channel dirty-cube) transfer. Because the smearing quadrature weights, bilinear splatting, Hann tiles, parallelogram kernels and restoring kernel are all non-negative, non-negative Stokes `I` models stay non-negative (up to `~10⁻⁸` float32 FFT roundoff) while signed Stokes `Q/U/V` or absorption cubes preserve their sign without Nyquist Dirichlet cross artefacts at any zoom.
   - **Dirty view and CLEAN residual sidelobes:** On the 5× padded UV-gridded sidelobe levels (`residuals.py`), compact and elliptical Gaussian components in the exact Fourier budget decompose into an exact isotropic minor-axis factor `exp(−2π² σ_min² (k_x² + k_y²))` plus 1-D Gauss-Hermite quadrature along the major-axis excess `√(σ_maj² − σ_min²)` and Gauss-Legendre quadrature along `(Δx_bw, Δy_bw)` and `(Δx_{t,k}, Δy_{t,k})`. Point-like sub-point batches on large grids (`n ≥ 1024`) are evaluated in one pass via a `1.5×`-oversampled 6-tap Kaiser–Bessel Type-1 NUFFT, while smaller or isotropic-width batches use separable `float32` `cgemm` products (with 32-row-blocked `sinc` strips as an extreme-streak fallback). Extended components and uncleaned image planes pass through the streaming Hann overlap-add parallelogram convolution before multiplying by the dirty transfer. In `prepare_split`, dirty-image component peaks and `1024²` image-model dirty maps include smearing attenuation before solving for the CLEAN stopping threshold `T`, reflecting the shallower effective CLEAN depth on smeared off-axis sources.

**Limitations.** Channel bandpasses and correlator dumps are modelled as uniform rectangular boxcars. Higher-order (`≥ 3`-moment) baseline-to-baseline dispersion in `du/dH` beyond the 2-branch `Σ_uv`-orthogonal variance closure, non-coplanar `w`-term phase curvature, and time-varying primary-beam rotation are not included.

## Calibration errors (Estimate)

**Calibration errors** in Setup → **Imaging effects** is an experimental sky-preview control. It defaults to off. The initial setting when enabled is 2% amplitude rms and 5° phase rms, with a 60 s solution interval and seed 1. The Good and Poor presets use 1% / 1° and 5% / 15°. The settings apply to Restored, Dirty and the corresponding 2-D FITS export. Spectral cube export records the omission in FITS HISTORY. This control is independent of the exported SKASim config.

1. **Antenna gains.** Draw independent zero-mean Gaussian amplitude offsets `a` and phase offsets `φ` with rms `ε_a` and `ε_φ` (fraction and radians). For each antenna use `g = (1+a) exp(iφ)`, constant across frequency and over each solution interval. Assign dump midpoints to the intervals. The interval spans at least one dump and at most the sampled track. Full track draws one random gain per antenna. The model has one random component. A separate static offset combined with fast random terms is a possible extension. Stokes I, Q, U and V use the same scalar gains. Jones-matrix polarisation leakage (D-terms) is outside the model.
2. **Coherent and scattered terms.** For a cross-correlation write `g_i g_j* = C + η_ij`, with `C = exp(−ε_φ²)` and `E[η_ij] = 0`. Multiply imaging weights by `η_ij` to build the scatter transfer `Ẽ`. At 15° the expected coherent attenuation is 6.62%. Restoring the coherent flux with the clean beam gives that attenuation the shape of the restored source. Applying the mean loss through the dirty beam would leave a mean negative dirty response around a restored point source even in the limit of infinitely many solutions.
3. **Composition.** Apply the scatter to the whole apparent sky, including its uncleaned flux and off-field sources within the existing sidelobe zones. With Realistic smearing enabled the scatter uses the same anisotropically smeared apparent sky as the sidelobe renderer. This approximates the joint visibility averaging by applying smearing to the sky before convolution. With it disabled the scatter inherits the sidelobe renderer's compact-source approximation. The CLEAN stopping depth `T` and cleaned/uncleaned split are computed from the un-attenuated sky prior to applying `C` and `Ẽ`. The Dirty view is `C (sky ⊛ PSF) + sky ⊛ Ẽ`, which is `sky ⊛ (PSF + E)` with `E = (C−1) PSF + Ẽ`. For Restored, scale the entire coherent signal by `C`, using the clean beam for restored flux and the dirty beam for any CLEAN residuals, and add `sky ⊛ Ẽ`. Add thermal noise after this composition. Zero gain rms leaves the pixels identical to the off state.
4. **Sampling and gridding.** Use the sidelobe UV and frequency quadrature, Briggs and taper weights, clipping, and pixel-box response. Keep the sum of weights before clipping. At a thinned UV step, average the *baseline gain products* over the solution intervals represented by that step, weighted by the number of physical dumps from each interval. This keeps independent one-dump solutions even when the UV pass samples far fewer time steps. Grid `wη_ij` at the UV position for baseline `i,j` and its conjugate at the reversed position. The transfer is Hermitian and the scatter image is real. Pure amplitude errors produce an even impulse response. Small phase errors are odd to first order. The second-order phase term is even.
5. **Fields and caching.** Uses the same generalised sidelobe ladder as CLEAN residuals, with a finer intermediate step factor of 2 for `zoom ≥ 8` (`z = 4, 8, 16, …` while `zoom ≥ 2z`, adding a zoom-8 level at `zoom = 16` so mid-field sources 4′–8′ away retain high-`|u|` calibration scatter). One UV pass fills all missing transfer grids in the ladder when cold together. A bounded cache (160 MB) keys each transfer by gain settings, track and weights, the effective primary beam (including model and baseline-class weights), grid and frequency sampling, independent of the view centre or sky model, alongside a compact 64-bin radial `|u|` power histogram (~2 KB per cell). The sky split, residual planes and apparent peak also key on the effective beam. Pans and revisiting cached zooms reuse the transfers; zooming `8 → 16` reuses the cached `z = 8, 4, 1` transfers.
6. **Full-resolution rms estimators and decorrelation factors.** Display-pixel averaging and UV clipping attenuate the rendered scatter and CLEAN-residual layers when zoomed out or on coarse ladder levels. Here **full resolution** means the point-sampled image (no display-pixel box averaging) band-limited at the imaging pass's native Nyquist `u_nyq = 1 / (2 Δ_img)`, matching `weights.density`. Each layer estimates its full-resolution rms (`layer_rms_jy`) from its displayed rms (`layer_rms_display_jy`, also reported in metadata) by combining per-level variance ratios `f_k ≥ 1` across the ladder:

   ```text
   Var_full = Var_disp + Σ_k (f_k² − 1) Var(img_k)
   ```

   - **Calibration layer (`K_orth`).** Within a solution interval `k` (hour-angle span `ΔH_sol = ω_E Δt_sol`) and baseline `b`, the antenna gain product error `η_kb = g_i g_j* − C` is constant across frequency and across dumps in interval `k`. For a point source at sky separation `(Δl, Δm)` (distance `r = √(Δl² + Δm²)`), averaging the visibility fringe `exp(2πi (u Δl + v Δm))` uniformly over a flat continuum band of fractional width `B/ν̄` (or single channel `Δν/ν_c`) scales `(u, v)` radially and multiplies the interval sum by `D_bw = sinc((B/ν̄)(u Δl + v Δm))`, while Earth rotation over `ΔH_sol` moves the baseline along its UV ellipse with velocity `(u̇, v̇) = (du/dH, dv/dH)` and multiplies it by `D_t = sinc(ΔH_sol (u̇ Δl + v̇ Δm))`. Under the fringe-diagonal assumption (distinct baselines and intervals decorrelate), each `(k, b)` contributes variance `∝ U_kb² D_bw² D_t²` (with `U_kb,disp` including the level's UV clip `|u|,|v| < u_clip` and display pixel box `sinc(u Δ_disp) sinc(v Δ_disp)`). Because `(u̇, v̇)` is tangent to the UV ellipse and approximately orthogonal to radial `(u, v)`, azimuthally averaging over baseline orientation gives the orthogonal decorrelation kernel:

     ```text
     K_orth(a_bw, a_t) = (1 / 2π) ∫_0^{2π} sinc²(a_bw cos θ) sinc²(a_t sin θ) dθ
     ```

     with `a_bw = (B/ν̄) |u| r` and `a_t = ΔH_sol ρ(|u|) |u| r`, where `ρ(|u|) = ⟨|du/dH| / |u|⟩` is accumulated alongside 64 log-`|u|` radial bins of `U_full²` (`H_full`) and `U_disp²` (`H_disp,k`) inside the existing calibration UV pass in `O(N_baselines)` streaming memory. For each ladder level `k`, `K_orth` is evaluated with 128 midpoint angles on `[0, π/2]` for `max(a_bw, a_t) ≤ 40` and an endpoint-clustered tangent-mapped quadrature with phase-step tail averaging above 40, averaged over 16 `S²`-weighted radius quantiles drawn from an `8 × 8` viewport mesh against the top 32 sources in level `k`'s zone (`zone_k \ zone_{k−1}`), giving `f_k = max(1, √(Σ_b H_full,b K̄_orth,b / Σ_b H_disp,k,b K̄_orth,b))`. Because `K_orth` itself carries the radial decay of calibration scatter (un-decorrelated random phases are spatially flat), uniform `S²` source weighting is exact.
   - **CLEAN-residual layer (`K_bw`).** When uncleaned emission sits inside the viewport on the finest level, its unresolved main lobe (`r ≈ 0`, `K_bw = 1`) dominates full-view variance, so the finest level keeps the undecorrelated dirty-PSF imaging-weight ratio `f = √(Σ W_img² / Σ (B² W_img²))` on the density grid. For strictly off-view levels (every coarse ladder level, and the finest level when no uncleaned source lies inside the viewport), every pixel sees off-source sidelobes whose dirty-PSF variance decays approximately as `S² / r²` and whose long-baseline sidelobes are suppressed by MFS bandwidth decorrelation `K_bw(a_bw) = (1 / 2π) ∫_0^{2π} sinc²(a_bw cos θ) dθ`. Weighting 64 radial `|u|` bins of `W_img²` and `B² W_img²` by `K_bw` averaged over 16 `(S² / r²)`-weighted radius quantiles yields `f_k`.
   - **Assumptions and caveats.** The derivation assumes (i) **frequency-independent antenna gains** across the band (spectral gain variations would further decorrelate channels and lower true scatter), (ii) a **flat continuum bandpass** and flat source spectra within the decorrelation factor (steep spectra or strongly frequency-varying primary beams slightly alter the effective band weighting), (iii) **azimuthal isotropy and `u̇ ⊥ u` orthogonality** (exact at the celestial pole; UV foreshortening at low declination introduces mild PA dependence, typically within ~10–15%), and (iv) **fringe-diagonal independence** across baselines and intervals (ignoring shared-antenna covariances near a bright source and short-track cross-baseline correlations). Image-model-only levels approximate source positions from model footprints.
   - **Reference σ and measured DR.** The Image σ reference adds these full-resolution layer rms values in quadrature with `image_sigma_jy` (and combines them symmetrically even when `image_sigma_jy = 0`); Display mode stays on the displayed rms (`sigma_jy`). Measured dynamic range divides the brightest apparent source peak among rendered sources (in the full-resolution restoring beam before gain errors and optional smearing) by the full-resolution calibration `layer_rms_jy`. Both use the pass's selected effective primary beam. Source structure, multiple sources, bandwidth/time decorrelation and the selected viewport affect the measured value.

### Single-source variance

The predicted DR uses the selected pass and a unit apparent point source. The effective
beam scales both the source peak and its scatter by the same gain in this approximation,
so changing the beam model at fixed imaging weights leaves the predicted ratio unchanged.

Let `U_kb` be the sum of imaging weights for solution interval `k` and baseline `b`, including fractional dump counts at thinned UV steps, and `W = Σ U_kb` for one baseline orientation. Write `M = 1+ε_a²` and `H = M exp(−2ε_φ²)`. Then `E[|η|²] = M²−C²`. If fringes from different baselines decorrelate across the region being measured and each interval's samples of a baseline have effectively the same fringe phase, the scatter variance is `(M²−C²) Σ U_kb² / (2 W²)`. The reciprocal of its rms is the UI's approximate predicted dynamic range (labelled with `≈`). With equal weights and small gains it tends to `√(N(N−1) N_int) / √(2(ε_a²+ε_φ²))`, about `N√N_int/(√2 ε)` for many antennas. Because it is a single-source interval-coherent estimate before bandwidth and interval time decorrelation, shared-antenna covariances can make local DR lower near a bright source while bandwidth and time decorrelation reduce far-field scatter and raise wide-field measured DR above this single-source figure.

The fringe approximation need not hold near the source, for redundant baselines or across wide time and frequency spans. At an individual sky position let `A_kb + i B_kb` sum the weighted complex fringes in each interval and baseline, including the UV cutoff and pixel response, divided by `W`. The real and imaginary variances of `η` are `v_R = (M²+H²)/2 − C²` and `v_I = (M²−H²)/2`. For distinct baselines sharing an antenna, their real covariance is `c_R = C(M+H)/2 − C²`. Their imaginary covariance is `±c_I` with `c_I = C(M−H)/2`. Use the plus sign when the shared antenna is in the same orientation in both baselines and minus otherwise. All real/imaginary cross-covariances vanish. Different intervals have independent gains. The exact pointwise variance for these sampled visibilities is

```text
Σ_k [(v_R − 2c_R) Σ_b A_kb² + c_R Σ_i (Σ_b touching i A_kb)²
   + (v_I − 2c_I) Σ_b B_kb² + c_I Σ_i (Σ_b signed at i B_kb)²].
```

For the ensemble expectation of the variance measured across pixels, subtract each coefficient's mean across those pixels and average the resulting variance over them. This calculation explains why an interval-weight prediction alone cannot give an exact viewport rms.

The model uses direction-independent gains on the planner's sampled coplanar UV coverage. It assumes no further self-calibration. Direction-dependent errors, including pointing, primary-beam errors and ionospheric structure, require a different model.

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
