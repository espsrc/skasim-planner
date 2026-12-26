# Physical & Mathematical Models

This page documents the physics, mathematical formulas, conventions, and literature citations implemented in `skasim-planner`. All equations match the authoritative codebase (`src/skasim_planner/estimate/` and `src/skasim_planner/models/`); for exact code pointers and low-level grid details, see the [Algorithms Specification](../algorithms.md).

---

## Conventions & constants

- Speed of light: $c = 299{,}792{,}458\ \mathrm{m\,s^{-1}}$ (`astropy.constants.c`), wavelength $\lambda = c / \nu$.
- Boltzmann constant: $k_B = 1.380649 \times 10^{-23}\ \mathrm{J\,K^{-1}}$.
- Sidereal day: $T_{\mathrm{sid}} = 86{,}164.0905\ \mathrm{s}$, Earth angular rotation rate $\omega_E = 2\pi / T_{\mathrm{sid}}$.
- Normalised sinc: $\mathrm{sinc}(x) = \sin(\pi x) / (\pi x)$ with $\mathrm{sinc}(0) = 1$ (matching `numpy.sinc`).
- Sky coordinates: orthographic (`SIN`) direction cosines $(l, m)$ oriented east-left, north-up relative to phase centre $(\alpha_0, \delta_0)$:

$$
l = \cos\delta \sin(\alpha - \alpha_0), \qquad
m = \sin\delta \cos\delta_0 - \cos\delta \sin\delta_0 \cos(\alpha - \alpha_0), \qquad
\sin^2\theta = l^2 + m^2
$$

---

## 1. Thermal noise & radiometer equation

### Natural Stokes-I image noise

For an array of $N_{\mathrm{stat}}$ active stations with System Equivalent Flux Densities $\mathrm{SEFD}_i$ (in Jy), on-source integration time $T$ (s; the track time above the minimum elevation, see [Time sampling & elevation limit](#time-sampling-elevation-limit)), total bandwidth $B_{\mathrm{Hz}}$ (Hz), and correlator efficiency $\eta_c$ (default $0.88$ for SKASim parity), the natural-weighted Stokes-I continuum RMS (Jy/beam) is the inverse-variance baseline sum (Thompson, Moran & Swenson 2017):

$$
\sigma_{\mathrm{nat}} = \frac{1}{2\,\eta_c \sqrt{T \, B_{\mathrm{Hz}} \displaystyle\sum_{0 \le i < j < N_{\mathrm{stat}}} \frac{1}{\mathrm{SEFD}_i \, \mathrm{SEFD}_j}}}
$$

For a homogeneous array with identical $\mathrm{SEFD}$ and $N_b = N_{\mathrm{stat}}(N_{\mathrm{stat}} - 1)/2$ baselines, this reduces to the familiar $\sigma_{\mathrm{nat}} = \mathrm{SEFD} / \bigl(\eta_c \sqrt{2 N_{\mathrm{stat}}(N_{\mathrm{stat}} - 1) B_{\mathrm{Hz}} T}\bigr)$.

### Weighted continuum, channel, and slab noise

Applying imaging weights increases thermal noise by the dimensionless weighting factor $F_{\mathrm{wt}} \ge 1$ (defined in Section 2):

$$
\sigma_{\mathrm{cont}} = \sigma_{\mathrm{nat}} \cdot F_{\mathrm{wt}}, \qquad
\sigma_{\mathrm{chan}} = \sigma_{\mathrm{cont}} \cdot \sqrt{n_{\mathrm{out}}}
$$

where $n_{\mathrm{out}} = \mathrm{clamp}(\text{channels\_out}, 1, n)$ for WSClean `cube` passes with explicit `channels_out < n` (combining $n$ MS channels into $n_{\mathrm{out}}$ output slabs of width $\Delta\nu_{\mathrm{out}} = B / n_{\mathrm{out}}$), and $n_{\mathrm{out}} = n$ otherwise.

For **SKA-LOW** with `low_model = "braun2019_anchored"` (default, <span class="prov-badge prov-placeholder">Placeholder</span>), station SEFDs follow Braun et al. (2019, Table 9) log–log interpolated and anchored to SKASim's `200 MHz` value (`5283.2201 Jy`):

$$
S_{\mathrm{eff}} = \left\langle S(\nu)^{-2} \right\rangle^{-1/2} \quad \text{over } [\max(50, \nu_{\mathrm{lo}}),\ \min(350, \nu_{\mathrm{hi}})]\ \mathrm{MHz}
$$

Per-channel RMS for `braun2019_anchored` evaluates the inverse-square band mean $S_{\mathrm{eff}}$ over a channel/slab of width $\Delta\nu_{\mathrm{out}}$ centred on $\nu_{\mathrm{center}}$ (for the headline KPI when no channel is selected) or on the channel/slab centre $f_k$ (when channel $k$ is selected).

### Literature-cited SEFD models (LOFAR, ATCA, ALMA, CARMA, SMA)

For the five observatories without bundled SKASim SEFD files, the planner ships verified, literature-cited nominal station SEFDs in `data/literature_sefds.json` (<span class="prov-badge prov-estimate">Estimate</span> in-band; <span class="prov-badge prov-placeholder">Placeholder</span> if tuned outside nominal receiver bands) and packs the generated station SEFD JSON into exported run bundles automatically. Frequency-tabulated bands (**LOFAR** and **ATCA**) use the same inverse-square log–log band average $S_{\mathrm{eff}} = \langle S(\nu)^{-2} \rangle^{-1/2}$ as SKA-LOW. All heterodyne millimetre/submillimetre values are **single-sideband (SSB) equivalent** per antenna ($\mathrm{SEFD} = 2 k_B T_{\mathrm{sys,SSB}} / (\eta_a A_{\mathrm{geom}})$), matching the sideband-separated correlator radiometer equation:

| Observatory | Band(s) | Nominal station SEFD (Jy) | Reference conditions & caveats | Primary citations |
| --- | --- | --- | --- | --- |
| **LOFAR** (`dutch` / `ilt`) | LBA (30–80 MHz), HBA Low (120–180 MHz), HBA Mid/High (180–243 MHz) | LBA: 26.5–60 kJy Dutch (0.5× Intl); HBA Low: 2.85–3.7 kJy Dutch (0.25× Intl); HBA High: 6.1–16 kJy Dutch (0.25× Intl) | Empirical zenith Galactic-halo curves on 3C295 (`HBA_DUAL_INNER` 24-tile Dutch, 96-tile Intl); off-zenith projection (~1.3× at Dec +30°) and Galactic-plane $T_{\mathrm{sky}}$ increase real noise; OSKAR layouts use 62 HBA sub-station positions | [van Haarlem et al. (2013)](https://arxiv.org/abs/1305.3550), A&A 556, A2 (DOI `10.1051/0004-6361/201220873`), Fig. 3 & Tables 1, 4, 5; [ASTRON LOFAR Docs](https://science.astron.nl/telescopes/lofar/lofar-system-overview/observing-modes/lofar-imaging-capabilities-and-sensitivity/); [Shimwell et al. (2022)](https://arxiv.org/abs/2202.11733) |
| **ATCA** (6 × 22 m) | 16 cm, 4 cm, 15 mm, 7 mm, 3 mm | 16 cm: 332–383; 4 cm: 211–228; 15 mm: 503–1,220; 7 mm: 694–1,593; 3 mm: 5,722–12,856 (CA01–05; CA06 = $10^{12}$ Jy) | Typical Narrabri weather, Dec −30°, el $\ge 12^\circ$; CA06 has no 3 mm receiver (5 active dishes, 10 baselines); mm bands are strongly weather-dependent | [ATCA Users Guide Table 1.1](https://www.narrabri.atnf.csiro.au/observing/users_guide/html/atug.html#table_sensitivity); [ATNF ATCA Sensitivity Calculator](https://www.narrabri.atnf.csiro.au/myatca/interactive_senscalc.html); [Wilson et al. (2011)](https://arxiv.org/abs/1105.3532), MNRAS 416, 832 (DOI `10.1111/j.1365-2966.2011.19054.x`) |
| **ALMA** (43 × 12 m) | Bands 1, 3–10 (35–950 GHz) | B1: 1,526; B3: 2,545; B4: 2,651; B5: 3,220; B6: 3,590; B7: 5,929; B8: 11,882; B9: 56,155; B10: 125,384 | 12-m $\eta_{\mathrm{ap}}$ (Table 9.3), $T_{\mathrm{rx,ASC}}$ (Table 9.2), Sect. 8.11 & Ch. 4 Figs. 4.15–4.44 at 60° el and nominal ALMA OT PWV octiles (Oct 6 = 2.75 mm down to Oct 1 = 0.472 mm); DSB $g=1$ for Bands 9–10; strongly PWV-, elevation-, and absorption-line-dependent; ALMA Eq. 9.8 also applies $\eta_q = 0.96$ (~4%) | [Cortes et al. (2026)](https://almascience.eso.org/documents-and-tools/cycle13/alma-technical-handbook), *ALMA Cycle 13 Technical Handbook*, Doc. 13.3 v1.0 (DOI `10.5281/zenodo.18793803`), Sect. 4.5, 8.11, Ch. 9 |
| **CARMA** (6 × 10.4 m + 9 × 6.1 m) | 1 cm, 3 mm, 1 mm | 1 cm: 3,280 / 7,331; 3 mm: 9,835 / 21,984; 1 mm: 24,871 / 55,597 (OVRO 10.4 m / BIMA 6.1 m) | Heterogeneous gains 65.0 Jy/K (10.4 m) and 145.3 Jy/K (6.1 m); Cedar Flat (2,200 m) 60° el, $\tau_0 = 0.03 / 0.07 / 0.25$ via Memo #33; decommissioned 2015 | [Bock et al. (2006)](https://doi.org/10.1117/12.671316), Proc. SPIE 6267, 626713; [CARMA Specs](https://www.astro.umd.edu/~mpound/mmarray.org/specs.html); CARMA Memos [#33](https://www.astro.umd.edu/~mpound/mmarray.org/memos/carma_memo33.pdf), [#49](https://www.astro.umd.edu/~mpound/mmarray.org/memos/carma_memo49.pdf), [#52](https://www.astro.umd.edu/~mpound/mmarray.org/memos/carma_memo52.pdf), [#61](https://www.astro.umd.edu/~mpound/mmarray.org/memos/carma_memo61.pdf); [Muchovej et al. (2007)](https://arxiv.org/abs/astro-ph/0610115), ApJ 663, 708 |
| **SMA** (7 × 6.0 m) | 230 GHz, 345 GHz | 230 GHz: 27,932; 345 GHz: 78,891 (SSB-equivalent) | Ruze $\eta_a = 0.805 \exp(-(4\pi\cdot 20\,\mu\mathrm{m}/\lambda)^2)$, Maunakea 60° el, PWV 2.0 mm (230 GHz) / 1.5 mm (345 GHz); assumes dual-pol receivers (single-pol has $\sqrt{2}$ higher rms) | [Ho, Moran & Lo (2004)](https://arxiv.org/abs/astro-ph/0406352), ApJ 616, L1 (DOI `10.1086/423245`); [SMA Quick Specs](https://sma1.sma.hawaii.edu/specs.html); [Gurwell (2020)](https://sma1.sma.hawaii.edu/beamcalc_notes2020.html) |

### OSKAR visibility noise ramp

When **OSKAR visibility noise range** (`noise_rms_start = a`, `noise_rms_end = b`, Jy per visibility) is active, OSKAR assigns a discrete per-channel ramp $r_j = a + j(b - a)/n$ ($0 \le j < n$) across $N_b$ baselines and $N_t$ dumps (the dumps above the minimum elevation):

$$
\sigma_{\mathrm{nat},j} = \frac{r_j}{\sqrt{2 N_b N_t}}, \qquad
\sigma_{\mathrm{nat}} = \sqrt{\frac{1}{n} \sum_{j=0}^{n-1} \frac{r_j^2}{2 N_b N_t n}}
$$

### Brightness temperature & time solver

From the synthesised beam solid angle $\Omega_b = \pi \theta_{\mathrm{maj}} \theta_{\mathrm{min}} / (4 \ln 2)$ (sr, with $\theta_{\mathrm{maj}}, \theta_{\mathrm{min}}$ in rad), the brightness-temperature RMS $\Delta T_b$ (K) and integration-time scaling for a target noise $\sigma_{\mathrm{target}}$ are:

$$
\Delta T_b = \frac{\sigma \cdot 10^{-26}\,\lambda^2}{2 k_B \Omega_b}, \qquad
T_{\mathrm{new}} = \mathrm{clip}\!\left(T \left(\frac{\sigma}{\sigma_{\mathrm{target}}}\right)^2,\ 1\ \mathrm{s},\ 30\ \mathrm{d}\right)
$$

where $\sigma = \sigma_{\mathrm{chan}}$ in `cube` mode and $\sigma = \sigma_{\mathrm{cont}}$ in `continuum` mode. Here $T$ and $T_{\mathrm{new}}$ are on-source times: the solver returns the shortest track (same start rule: centred on transit, culmination start, or explicit UTC start) whose time above the minimum elevation reaches $T_{\mathrm{new}}$. If the target sets, this track is longer than $T_{\mathrm{new}}$ and can span several days.

---

## 2. UV coverage, Briggs weighting & taper

### Baseline coordinates

Local station offsets $(E, N, U)$ (m) at site latitude $\phi$ transform to equatorial $(X, Y, Z)$ (m) and projected $(u, v, w)$ (wavelengths) at hour angle $H$ and declination $\delta_0$ (Thompson, Moran & Swenson 2017):

$$
\begin{pmatrix} X \\ Y \\ Z \end{pmatrix} =
\begin{pmatrix} -\sin\phi\,N + \cos\phi\,U \\ E \\ \cos\phi\,N + \sin\phi\,U \end{pmatrix}, \qquad
\begin{pmatrix} u \\ v \\ w \end{pmatrix} = \frac{1}{\lambda}
\begin{pmatrix}
\sin H & \cos H & 0 \\
-\sin\delta_0 \cos H & \sin\delta_0 \sin H & \cos\delta_0 \\
\cos\delta_0 \cos H & -\cos\delta_0 \sin H & \sin\delta_0
\end{pmatrix}
\begin{pmatrix} \Delta X \\ \Delta Y \\ \Delta Z \end{pmatrix}
$$

Hermitian conjugates sit at $(-u, -v)$. All Fourier sky previews are coplanar ($w = 0$).

### Time sampling & elevation limit

The target's elevation at hour angle $H$ is $\sin \mathrm{el}(H) = \sin\phi \sin\delta_0 + \cos\phi \cos\delta_0 \cos H$. With a minimum elevation $\mathrm{el}_{\min}$ (**Min elevation**, default $15^\circ$, Estimate), the target is usable for $|H| \le H_0$ modulo one sidereal turn, where

$$
\cos H_0 = \frac{\sin \mathrm{el}_{\min} - \sin\phi\sin\delta_0}{\cos\phi\cos\delta_0}
$$

($\cos H_0 \le -1$: always above the limit; $\cos H_0 \ge 1$: never). The track $[H_{\mathrm{start}}, H_{\mathrm{start}} + 2\pi T_{\mathrm{obs}} / T_{\mathrm{sid}}]$ is intersected with these arcs, giving one or more hour-angle segments (`up_hour_angle_segments`). Every estimate samples only these segments:

- the $N_t$ uv samples of any synthesis (display uv coverage, Briggs/uniform density grid, PSF, sky preview, CLEAN residual sidelobes, calibration-error layer, smearing model, aperture-array beam elevation) are spread uniformly over the time above the limit: sample $k$ sits at a fraction $(k + 0.5)/N_t$ of the concatenated segments. A track that stays above the limit keeps the unmasked rule $H_k = H_{\mathrm{start}} + (k + 0.5)\,\Delta H / N_t$ bit for bit;
- the exact dump count is the number of full-track dumps (centres $H_{\mathrm{start}} + (k + 0.5)\,\Delta H / N_{\mathrm{dump}}$) at or above the limit;
- the radiometer time is the on-source time $T = T_{\mathrm{obs}} \sum_s \Delta H_s / \Delta H$;
- calibration-error gains keep the full-track dump clock (solution intervals start at the beginning of the track), and each uv step averages the gains of its own up-dumps only.

The measurement-set size still counts every dump, because SKASim simulates and writes the whole track. The planner reports this as the `skasim_low_elevation_dumps` diagnostic.

<figure markdown="span">
  ![Comparison of uv coverage for 15 min snapshot, 1 h track, and 8 h track on SKA-MID AA*](../assets/screenshots/annotated/compare-uv-track.webp){ .screenshot }
  <figcaption>Earth-rotation synthesis on SKA-MID AA* ($\delta = -30^\circ$, centred on transit) as track duration increases.</figcaption>
</figure>

1. **15 min snapshot** (`0.25 h`) — sparse radial sampling with higher sidelobes.
2. **1 h track** (`1 h`) — curved arcs begin filling azimuthal gaps.
3. **8 h track** (`8 h`) — dense azimuthal $uv$ coverage across the inner and middle baselines.

### Natural weights, Briggs weighting, Gaussian taper & UV cuts

On WSClean passes with SEFD noise injection enabled, each baseline carries natural weight $w_b \propto (\mathrm{SEFD}_i \, \mathrm{SEFD}_j)^{-1}$ normalised to $\max w_b = 1$ (otherwise $w_b = 1$). Visibilities within image pixel Nyquist $u_{\lim} = 1 / (2 \Delta)$ are accumulated onto WSClean's weight grid as cell sums $W$, with every channel and its default padding. Following Briggs (1995) and WSClean's `ImageWeights`, the cell weighting gain $g_{\mathrm{weight}}$ and Gaussian taper $g_{\mathrm{taper}}$ (for image-plane taper FWHM $\theta_{\mathrm{taper}}$ in rad) are:

$$
g_{\mathrm{weight}} =
\begin{cases}
1, & \text{natural (or } R \ge 150\text{, or pass } \text{robust} \ge 5\text{)} \\
1 / W, & \text{uniform (or } R \le -150\text{)} \\
\dfrac{1}{1 + W f^2}, & \text{Briggs } R,\quad f^2 = \left(5 \times 10^{-R}\right)^2 \dfrac{\sum W}{\sum W^2}
\end{cases}
$$

$$
g_{\mathrm{taper}}(u, v) = \exp\!\left(-\frac{(\pi \theta_{\mathrm{taper}})^2 (u^2 + v^2)}{4 \ln 2}\right), \qquad
g(u, v) = g_{\mathrm{weight}}(u, v) \cdot g_{\mathrm{taper}}(u, v)
$$

Radial UV cuts (`-minuv-l`, `-maxuv-l`) zero $g$ outside $[u_{\min}, u_{\max}]$ **after** Briggs `FinishGridding()` (matching WSClean).

<figure markdown="span">
  ![Comparison of Natural, Briggs 0, and Briggs 0 plus 4 arcsec Gaussian taper PSFs on SKA-MID AA*](../assets/screenshots/annotated/compare-psf-weighting.webp){ .screenshot }
  <figcaption>Effect of Briggs weighting and Gaussian $uv$ tapering on the synthesised PSF and weighting noise penalty $F_{\mathrm{wt}}$ (SKA-MID AA*, Band 2).</figcaption>
</figure>

1. **Natural (robust +2)** — minimal noise penalty (`×1.00`) and broad PSF (`7.45″ × 6.79″`).
2. **Briggs robust 0** — sharper resolution (`2.25″ × 2.01″`) with moderate weighting penalty (`×1.40`).
3. **Briggs 0 + 4″ Gaussian taper** (`-taper-gaussian 4asec`) — downweights long baselines to produce a wider, rounder beam (`5.62″ × 5.50″`, penalty `×1.40`).

### Weighting factor & Nyquist-drop penalty

Let $W_{\mathrm{total}}$ be the total natural visibility weight across **all** visibilities (including Hermitian conjugates, UV-cut samples, and samples beyond pixel Nyquist $u_{\lim}$). The weighting noise penalty is:

$$
F_{\mathrm{wt}} = \frac{\sqrt{\max\!\left(\sum W,\ W_{\mathrm{total}}\right) \sum \left(W g^2\right)}}{\sum (W g)}
$$

Including $W_{\mathrm{total}}$ preserves the exact $1 / \sqrt{1 - f_{\mathrm{drop}}}$ SNR penalty whenever under-sampled image pixels drop long baselines beyond $u_{\lim}$ (triggering warning `nyquist_dropped_visibilities` above $5\%$ effective drop).

For **heterogeneous `oskar-dirty`** passes (where Karabo's `OskarDirtyImager` forms an unweighted visibility sum, $w_{\mathrm{img}} = 1$, while noise variance varies as $\sigma_{ij}^2 \propto \mathrm{SEFD}_i \mathrm{SEFD}_j$), the penalty becomes:

$$
F_{\mathrm{wt}}^{\mathrm{dirty}} = \frac{\sqrt{W_{\mathrm{inv\text{-}var,all}} \sum_{\mathrm{kept}} \sigma_{ij}^2}}{N_{\mathrm{kept}}}
$$

where $W_{\mathrm{inv\text{-}var,all}} = \sum_{\mathrm{all}} \sigma_{ij}^{-2}$ (evaluated with the same proportionality constant as $\sigma_{ij}^2$ so the scale cancels), which reduces to the Cauchy–Schwarz inflation factor $\sqrt{\langle \mathrm{SEFD}_i \mathrm{SEFD}_j \rangle \langle (\mathrm{SEFD}_i \mathrm{SEFD}_j)^{-1} \rangle}$ at zero drop.

---

## 3. Synthesised PSF & ellipse fitting

Imaging weights $w_{\mathrm{img}} = w_b g$ are gridded onto a $512 \times 512$ Hermitian UV grid using a 4-cell ($W = 4$) **Kaiser–Bessel** anti-aliasing kernel ($\beta = 8.6$) via polyphase oversampling ($s = \max(2, \min(8, 4096 / N))$), then divided in the image plane by the separable analytical gridding correction function (Jackson et al. 1991):

$$
C(k) = \frac{\beta}{\sinh\beta}
\begin{cases}
\dfrac{\sinh\sqrt{\beta^2 - (\pi W k)^2}}{\sqrt{\beta^2 - (\pi W k)^2}}, & (\pi W k)^2 \le \beta^2 \\[10pt]
\dfrac{\sin\sqrt{(\pi W k)^2 - \beta^2}}{\sqrt{(\pi W k)^2 - \beta^2}}, & (\pi W k)^2 > \beta^2
\end{cases}
\qquad k \in \left[-\tfrac{1}{2}, \tfrac{1}{2}\right)
$$

The normalised PSF main lobe is measured along 12 position angles $\mathrm{PA}_m = 15^\circ m$ ($0 \le m < 12$, north through east) by locating the first $0.5$-power crossing and refining with 9 bisection steps via direct cosine sums (falling back to unaliased 1-D cosine projections on highly elongated fan beams). Fitting the inverse squared radius $r(\mathrm{PA})^{-2} = a + b \cos(2\,\mathrm{PA}) + c \sin(2\,\mathrm{PA})$ by discrete Fourier projection with $q = \sqrt{b^2 + c^2}$ yields:

$$
\theta_{\mathrm{maj}} = \frac{2}{\sqrt{a - q}}, \qquad
\theta_{\mathrm{min}} = \frac{2}{\sqrt{a + q}}, \qquad
\mathrm{PA} = \frac{\mathrm{atan2}(c, b) + \pi}{2} \in (-90^\circ, +90^\circ]
$$

---

## 4. Primary beam models

### Normalised station voltage & power shapes

For angular offset $\theta = \arcsin\sqrt{l^2 + m^2}$ and normalised radius $t = \theta / \mathrm{FWHM}(\nu)$ with $\mathrm{FWHM}(\nu) = c_{\mathrm{FWHM}} (\lambda / D)$:

| Shape | Signed voltage $V(t)$ | Power $P(t)$ | 1st null / FWHM | 1st sidelobe |
| --- | --- | --- | ---: | ---: |
| `gaussian` | $\exp(-2\ln 2\, t^2)$ | $\exp(-4\ln 2\, t^2)$ | — | — |
| `cosine_taper` (Mauch et al. 2020) | $\dfrac{\cos(\pi a t)}{1 - 4 a^2 t^2} = \dfrac{\pi}{4}\,\dfrac{\mathrm{sinc}(a\lvert t\rvert - \frac{1}{2})}{a\lvert t\rvert + \frac{1}{2}}$, $a = 1.1889647809$ | $V(t)^2$ | $1.2616$ | $-23.0\ \mathrm{dB}$ |
| `airy` | $\dfrac{2 J_1(x)}{x}$, $x = 2 \times 1.6163399483\,t$ | $V(t)^2$ | $1.1853$ | $-17.6\ \mathrm{dB}$ |

Specialised empirical polynomials are used for **VLA** ($P(x) = \sum_k A_k x^{2k}$, $x = r_{\mathrm{arcmin}}\nu_{\mathrm{GHz}}$, 236 rows from Perley 2016 / EVLA Memo 195) and **ATCA** ($P(x) = 1 / \sum_k c_k x^{2k}$, J. Stevens CABB 16 cm fits & Wieringa & Kesteven 1992).

### Heterogeneous baseline & effective array beam

For a baseline pairing station types $i$ and $j$, the baseline power response is the real signed voltage product $P_{ij}(\theta, \nu) = V_i(\theta, \nu) V_j(\theta, \nu)$ (reducing to $\sqrt{P_i P_j}$ inside the first null). Grouping baselines by unordered station-type pair $c = (t_a, t_b)$ with active imaging-pass weight sums $W_c$ yields the effective array beam:

$$
P_{\mathrm{eff}}(l, m, \nu) = \frac{\displaystyle\sum_c W_c \, P_c(l, m, \nu)}{\displaystyle\sum_c W_c}
$$

### Planar aperture-array foreshortening

For planar arrays (**SKA-LOW**, **LOFAR**), projection onto the horizontal plane stretches the elevation FWHM by $1 / \sin(\mathrm{el}_{\mathrm{eff}})$. From the time weights $w_t$ of the samples above the minimum elevation, the planner computes a representative track elevation $\mathrm{el}_{\mathrm{eff}} = \max\bigl(\sum w_t \mathrm{el}_t / \sum w_t,\ 5^\circ\bigr)$ and mean zenith axis parallactic angle $q$:

$$
e_t = \cos\phi \sin H_t, \qquad n_t = \sin\phi \cos\delta_0 - \cos\phi \sin\delta_0 \cos H_t, \qquad
q = \frac{1}{2}\,\mathrm{atan2}\!\left(\sum_t 2 w_t e_t n_t,\ \sum_t w_t (n_t^2 - e_t^2)\right)
$$

Rotating $(l, m)$ into azimuth/elevation components gives the effective off-axis angle:

$$
\Delta l_{\mathrm{az}} = l \cos q - m \sin q, \qquad
\Delta m_{\mathrm{el}} = l \sin q + m \cos q, \qquad
\theta_{\mathrm{eff}} = \arcsin\sqrt{\min\!\left(1,\ \Delta l_{\mathrm{az}}^2 + (\Delta m_{\mathrm{el}} \sin\mathrm{el}_{\mathrm{eff}})^2\right)}
$$

### SKASim parity beam

In `beam_model = "skasim"` (<span class="prov-badge prov-skasim">SKASim rule</span>), all stations share one Gaussian voltage beam of reference width (in degrees) $F = \max\!\bigl(\mathrm{degrees}(1.25\,\lambda_{\mathrm{ref}} / D_{\mathrm{registry}}),\ \mathrm{FoV}_{\max}\bigr)$:

$$
F_\nu = \mathrm{radians}\!\left(\min\!\left(90^\circ,\ F \frac{\nu_{\mathrm{ref}}}{\nu}\right)\right), \qquad
s(\nu) = \frac{\sin F_\nu}{2\sqrt{2\ln 2}}, \qquad
P_{\mathrm{skasim}}(l, m, \nu) = \exp\!\left(-\frac{l^2 + m^2}{s(\nu)^2}\right)
$$

yielding $\mathrm{FWHM}_{\mathrm{power}}(\nu) = 2 \arcsin\bigl(s(\nu)\sqrt{\ln 2}\bigr) \approx 0.884\,\lambda/D$ at the diffraction limit.

### Primary-beam correction & noise amplification

In **PB corrected** mode on **Restored** and **Dirty** views with cutoff $p_{\mathrm{cut}}$ (default `0.2`, overridden by `-primary-beam-limit`; `None` blanks only $P_{\mathrm{eff}} < 10^{-6}$):

$$
I_{\mathrm{pbcor}}(l, m) = \frac{I(l, m)}{P_{\mathrm{eff}}(l, m)}, \qquad
\sigma_{\mathrm{pbcor}}(l, m) = \frac{\sigma_0}{P_{\mathrm{eff}}(l, m)}
\qquad \text{for } P_{\mathrm{eff}}(l, m) \ge \max(p_{\mathrm{cut}}, 10^{-6})
$$

Continuum views divide by the band-weighted flat-spectrum beam $P_{\mathrm{eff}}(l, m) = \sum_f s_f P_{\mathrm{eff}}(l, m, f)$; single-channel views and 3-D FITS cubes divide each channel by its own frequency's $P_{\mathrm{eff}}$.

---

## 5. Bandwidth & time-average smearing

### Headline smearing check

Evaluated at $r = \mathrm{PB\ FWHM}/2$ and each pass edge $r = \mathrm{FoV}/2$ (warning below `95%`):

- **Bandwidth smearing** (Bridle & Schwab 1999, ASP Conf. Ser. 180, Ch. 18), using geometric-mean PSF $\theta = \sqrt{\theta_{\mathrm{maj}}\theta_{\mathrm{min}}}$ and native MS channel width $\Delta\nu$:

$$
\beta = \frac{\Delta\nu}{\nu}\frac{r}{\theta}, \qquad
R_{\mathrm{bw}}(\beta) = \min\!\left(1,\ \frac{1.0645\,\mathrm{erf}(0.8326\,\beta)}{\beta}\right)
$$

- **Time-averaging smearing** (`headline_time_smearing`): averages the per-sample `SmearingModel` time-only peak retention over $N_{\mathrm{PA}} = 72$ uniformly spaced position angles $\mathrm{PA}_j = 2\pi j / N_{\mathrm{PA}}$ on $[0, 2\pi)$ at offsets $(l_j, m_j) = (r\sin\mathrm{PA}_j,\, r\cos\mathrm{PA}_j)$ (with $r, l_j, m_j$ in radians), using OSKAR's effective dump interval $\tau_{\mathrm{eff}} = T / N_t$ and whitening each time-streak branch $\Delta\vec{\ell}_{t,k} = (\Delta l_{t,k}, \Delta m_{t,k})$ (in radians, defined below with weights $w_k$ summing to $1$) by the elliptical PSF $(\theta_{\mathrm{maj}}, \theta_{\mathrm{min}}, \mathrm{PA})$:

$$
\mathbf{u}_{t,k}(l, m) = \left(\frac{\Delta l_{t,k}\sin\mathrm{PA} + \Delta m_{t,k}\cos\mathrm{PA}}{\sigma_{\mathrm{maj}}},\; \frac{\Delta l_{t,k}\cos\mathrm{PA} - \Delta m_{t,k}\sin\mathrm{PA}}{\sigma_{\mathrm{min}}}\right), \qquad
\sigma_{\mathrm{maj},\mathrm{min}} = \frac{\theta_{\mathrm{maj},\mathrm{min}}}{\sqrt{8\ln 2}}
$$

$$
R_{\mathrm{time}}(r) = \frac{1}{N_{\mathrm{PA}}} \sum_{j=0}^{N_{\mathrm{PA}}-1} \sum_{k} w_k \, R_{\mathrm{box}}\!\left(\frac{\|\mathbf{u}_{t,k}(l_j,\, m_j)\|}{\sqrt{8\ln 2}}\right)
$$

where the two symmetric branches carry $w_\pm = \frac{1}{2}$ when $R^2 > 0$ (reducing to a single $w_1 = 1$ branch when $R^2 = 0$), and the exact 1-D boxcar–Gaussian convolution peak retention is:

$$
R_{\mathrm{box}}(\beta) = \frac{\sqrt{\pi / (4\ln 2)}\,\mathrm{erf}\!\left(\sqrt{\ln 2}\,\beta\right)}{\beta}
$$

### Realistic 2-D anisotropic smearing (`SmearingModel`)

When **Realistic smearing** is enabled, uniform rectangular channel and dump averages at sky offset $(l, m)$ (in radians) give:

1. **Radial bandwidth streak:** $\Delta\vec{\ell}_{\mathrm{bw}} = (\Delta\nu / \bar{\nu})(l, m)$ with Fourier response $K_{\mathrm{bw}}(\mathbf{k}) = \mathrm{sinc}(\mathbf{k}\cdot\Delta\vec{\ell}_{\mathrm{bw}})$.
2. **2-branch UV-track time streak:** exact hour-angle baseline derivatives satisfy $\mathrm{d}u/\mathrm{d}H = (\cos H\,\Delta X - \sin H\,\Delta Y)/\lambda$ and $\mathrm{d}v/\mathrm{d}H = \sin\delta_0\,u$. Weighted least-squares regression $\mathrm{d}u/\mathrm{d}H \approx a_{uu} u + a_{uv} v$ over up to 4,096 baselines and 16 hour angles gives the mean drift vector $\mathbf{d}_0(l, m) = (a_{uu} l + \sin\delta_0\,m,\; a_{uv} l)$ and leaves residual variance $R^2 \ge 0$, decomposed into two symmetric $\Sigma_{uv}$-orthogonal branches $\mathbf{d}_0(l, m) \pm \mathbf{c}(l, m)$ preserving both mean drift and full-track second moment $\mathbb{E}_w\!\left[\left(\frac{\mathrm{d}u}{\mathrm{d}H}\,l + \frac{\mathrm{d}v}{\mathrm{d}H}\,m\right)^2\right]$:

$$
\Delta\vec{\ell}_{t,\pm} = (\omega_E \tau_{\mathrm{eff}})\bigl(\mathbf{d}_0(l, m) \pm \mathbf{c}(l, m)\bigr), \qquad
K_t(\mathbf{k}) = \frac{1}{2}\mathrm{sinc}(\mathbf{k}\cdot\Delta\vec{\ell}_{t,+}) + \frac{1}{2}\mathrm{sinc}(\mathbf{k}\cdot\Delta\vec{\ell}_{t,-})
$$

(collapsing to the single branch $\Delta\vec{\ell}_t = (\omega_E \tau_{\mathrm{eff}})\,\mathbf{d}_0(l, m)$ with $w_1 = 1$ when $R^2 = 0$).

Combined peak retention evaluates the exact 2-D parallelogram–Gaussian integral in beam-whitened coordinates (analytical `erf` along the longer streak, 16-point Gauss–Legendre along the shorter).

---

## 6. Sky preview pipeline, CLEAN residuals & thermal noise

### Views & transfers

At display `size` ($256$ or $512$) and `zoom` ($1/16\times$ to $256\times$), cell size is $c_s = \mathrm{FoV}_{\mathrm{eff}} / (\text{size} \cdot \text{zoom})$:

- **Model / Apparent (`Jy/pixel`):** evaluates catalogue components (Stokes $I, Q, U, V$ with Faraday rotation $2\,\mathrm{RM}\,(\lambda^2 - \lambda_{\mathrm{ref}}^2)$ and spectral power law $(\nu/\nu_{\mathrm{ref}})^\alpha$) and flux-conserving reprojected FITS/CASA images and cubes (weighted by $P_{\mathrm{eff}}$ in `apparent` view).
- **Restored (`Jy/beam`):** convolves with a pixel-integrated 2-D restoring Gaussian (Gauss–Legendre quadrature, normalised to $2\pi \sigma_{\mathrm{maj}}\sigma_{\mathrm{min}}$). Single-channel beams scale as $\bar{\nu}/f_{\mathrm{ch}}$ when untapered, or interpolate log-spaced per-channel PSF refits when `-taper-gaussian` is active.
- **Dirty (`Jy/beam`) & sidelobe ladder:** convolves through a wrap-free `PAD = 5` multi-level sidelobe ladder (rendering all sources within $1.5\times$ image widths, up to 4,000 exact Fourier compact sources per level) with dirty transfer:

$$
T_{\mathrm{dirty}}(k_x, k_y) = N^2 \frac{G_{\mathrm{img}}(k_x, k_y)}{\sum_{\mathrm{all}} w_{\mathrm{img}}}\, C(k_x)^{-1} C(k_y)^{-1}\,\mathrm{sinc}(k_x)\,\mathrm{sinc}(k_y)
$$

### CLEAN stopping depth & sky split

When **CLEAN residuals** is enabled on **Restored** views, the stopping depth $T$ is the shallowest of `-threshold`, $\text{auto\_threshold} \times \sigma_{\mathrm{img}}$ (default $0.3\sigma_{\mathrm{img}}$), and the depth reached in `niter` Högbom iterations at loop gain $g$ (default $0.1$):

$$
N(T) = \frac{\displaystyle\sum_k m_k \max\!\left(0,\, \ln\frac{P_{\mathrm{dirty},k}}{T}\right) + n_{\mathrm{beams}} \, E\!\left(\frac{T}{\sigma_{\mathrm{img}}}\right)}{-\ln(\max(1 - g,\, 10^{-12}))}, \qquad
E(t) = 2 \int_t^\infty \frac{Q(x)}{x}\,\mathrm{d}x
$$

where $Q(x) = \frac{1}{2}\mathrm{erfc}(x/\sqrt{2})$ and $n_{\mathrm{beams}} = \mathrm{FoV}_{\mathrm{arcsec}}^2 / (1.1331\,\theta_{\mathrm{maj}}\theta_{\mathrm{min}})$. Sources outside $\pm\mathrm{FoV}_{\mathrm{eff}}/2$ remain $100\%$ uncleaned; inside emission is split into cleaned (restoring beam) and uncleaned (dirty sidelobe ladder) components.

### Sky-anchored quadtree thermal noise

Thermal noise uses a deterministic 2-D quadtree random field anchored to sky coordinates $(l, m)$ so panning and zooming preserve the exact noise realisation across scales, filtered by the gridded noise power $G_2 = \sum w_{\mathrm{noise}}$ ($w_{\mathrm{noise}} = w_b g^2$ for WSClean):

$$
T_n(k_x, k_y) \propto \sqrt{G_2(k_x, k_y)}\,\mathrm{sinc}(k_x)\,\mathrm{sinc}(k_y), \qquad
\sigma_{\mathrm{expected}} = \sigma_{\mathrm{img}} \sqrt{\frac{\sum G_2\,\mathrm{sinc}^2}{S_n}}
$$

---

## 7. Calibration errors & dynamic range

Per-antenna scalar gains for solution interval $k$ and antenna $i$ are drawn independently with $\varepsilon_a = \text{amp\_rms\_pct} / 100$ and $\varepsilon_\phi = \mathrm{radians}(\text{phase\_rms\_deg})$:

$$
g_{k,i} = (1 + a_{k,i}) e^{i \phi_{k,i}}, \qquad
a_{k,i} \sim \mathcal{N}(0, \varepsilon_a^2), \qquad
\phi_{k,i} \sim \mathcal{N}(0, \varepsilon_\phi^2)
$$

Baseline products decompose into coherent attenuation $C$ and zero-mean scatter $\eta_{ij}$:

$$
g_i g_j^* = C + \eta_{ij}, \qquad C = e^{-\varepsilon_\phi^2}, \qquad
\mathbb{E}\!\left[|\eta_{ij}|^2\right] = (1 + \varepsilon_a^2)^2 - e^{-2\varepsilon_\phi^2}
$$

Acting on the entire apparent sky (with step-2 sidelobe ladder $z = 16, 8, 4, 1$):

$$
I_{\mathrm{dirty}}^{\mathrm{cal}} = C\,(\mathrm{sky} \circledast \mathrm{PSF}) + \mathrm{sky} \circledast \tilde{E}, \qquad
I_{\mathrm{rest}}^{\mathrm{cal}} = C\,(\mathrm{cleaned} \otimes B + \mathrm{uncleaned} \circledast \mathrm{PSF}) + \mathrm{sky} \circledast \tilde{E}
$$

Full-resolution calibration scatter RMS corrects display pixel averaging and UV clipping using the orthogonal bandwidth/interval decorrelation kernel:

$$
K_{\mathrm{orth}}(a_{\mathrm{bw}}, a_t) = \frac{1}{2\pi} \int_0^{2\pi} \mathrm{sinc}^2(a_{\mathrm{bw}}\cos\theta)\,\mathrm{sinc}^2(a_t\sin\theta)\,\mathrm{d}\theta
$$

where $a_{\mathrm{bw}} = (B_{\mathrm{eff}}/\bar{\nu}) |u| r$ and $a_t = \Delta H_{\mathrm{sol}} \rho(|u|) |u| r$. The analytical single-source fringe-diagonal predicted dynamic range (with interval-baseline weight sums $U_{k,b}$ and $W = \sum_{k,b} U_{k,b}$) is:

$$
\mathrm{DR}_{\mathrm{pred}} = \left[\frac{\left((1 + \varepsilon_a^2)^2 - e^{-2\varepsilon_\phi^2}\right) \sum_{k,b} U_{k,b}^2}{2 W^2}\right]^{-1/2}
\;\xrightarrow[\text{small errors}]{\text{equal weights}}\;
\frac{\sqrt{N_{\mathrm{stat}}(N_{\mathrm{stat}} - 1) N_{\mathrm{int}}}}{\sqrt{2(\varepsilon_a^2 + \varepsilon_\phi^2)}}
$$

Measured DR divides the brightest apparent peak inside the rendered zones by the $K_{\mathrm{orth}}$-corrected full-resolution calibration layer RMS.

---

## 8. Detectability, LAS & spectral cubes

- **Largest angular scale (LAS):** $\mathrm{LAS} = 0.983 / q_{05}$ (rad), where $q_{05}$ is the 5th percentile of a 200-bin log histogram of natural-weighted projected baseline lengths (after UV cuts).
- **Model detectability:** Catalogue component peaks are analytically convolved with the restoring beam $(\theta_{b,\mathrm{maj}}, \theta_{b,\mathrm{min}}, \mathrm{PA})$; image and cube models are convolved with the restoring beam (taking peak across $n_{\mathrm{out}}$ output slabs in `cube` mode, or uniform $1/n$ band average in `continuum` mode).
- **Spectral cubes & `channels-out`:** When `channels_out < n` on a WSClean `cube` pass, MS channels $k n // n_{\mathrm{out}} \dots (k+1)n//n_{\mathrm{out}} - 1$ are binned into $n_{\mathrm{out}}$ slabs of width $\Delta\nu_{\mathrm{out}} = B / n_{\mathrm{out}}$ centred at $\bar{\nu} + \bigl((k + \frac{1}{2})/n_{\mathrm{out}} - \frac{1}{2}\bigr) B$.

---

## 9. Synthetic background source counts

The one-click **Add background sources** generator (`src/skasim_planner/models/background.py`) samples extragalactic radio sources from the 1.4 GHz differential source counts $n(S) = \mathrm{d}N / (\mathrm{d}S\,\mathrm{d}\Omega)$ (in $\mathrm{Jy^{-1}\,sr^{-1}}$) of **Matthews, Condon, Cotton & Mauch (2021, ApJ 909, 193)**, tabulated as **source-brightness-weighted counts** $S^2 n(S) = S\,\mathrm{d}N / (\mathrm{d}\ln S\,\mathrm{d}\Omega)$ in $\mathrm{Jy\,sr^{-1}}$ (as distinct from static Euclidean-normalised counts $S^{5/2} n(S)$ in $\mathrm{Jy^{3/2}\,sr^{-1}}$):

- **Piecewise power-law knots:** MeerKAT DEEP2 direct counts (Table 5, 12 bins from $\log_{10}(S_{1.266}/\mathrm{Jy}) = -4.90$ to $-2.70$, shifted to $1.4\ \mathrm{GHz}$ with $\alpha = -0.7$), joined to NVSS direct counts (Table 6, 13 bins from $\log_{10}(S_{1.4}/\mathrm{Jy}) = -2.50$ to $-0.10$, with the $S_{\max} = 1.0\ \mathrm{Jy}$ endpoint linearly interpolated in $\log_{10}$ between Table 6's $-0.10$ (`2.551`) and $+0.10$ (`2.434`) bins). Between knots $[S_k, S_{k+1}]$, $S^2 n(S)$ (in $\mathrm{Jy\,sr^{-1}}$, with knot amplitude $A_k$ in $\mathrm{Jy\,sr^{-1}}$) is log-linear, giving cumulative sky density $N(S_{\min} < S < S_{\max})$ in $\mathrm{sr^{-1}}$ (converted to $\mathrm{deg^{-2}}$ via $(\pi / 180)^2$):

$$
S^2 n(S) = A_k \left(\frac{S}{S_k}\right)^{\gamma_k}, \qquad
N(S_{\min} < S < S_{\max}) = \int_{S_{\min}}^{S_{\max}} n(S)\,\mathrm{d}S
$$

- **Faint-end convergence, $1\,\mu\mathrm{Jy}$ floor & host cap:** Below the faintest shifted DEEP2 bin ($S_0 = 11.73\,\mu\mathrm{Jy}$), counts follow Matthews et al. (2021, §4) $P(D)$ convergence $\gamma = +0.5$ ($S^2 n(S) \propto S^{1/2}$, $n(S) \propto S^{-1.5}$, $N(>S) \propto S^{-1/2}$) down to a hard floor $S_{\mathrm{floor}} = 1\,\mu\mathrm{Jy}$. Exact closed-form 1.4 GHz cumulative counts below $1\ \mathrm{Jy}$ are $N(>1\,\mu\mathrm{Jy}) = 76{,}702\ \mathrm{deg}^{-2}$ (`76,701.7 deg⁻²`), $N(>10\,\mu\mathrm{Jy}) = 15{,}832\ \mathrm{deg}^{-2}$, $N(>100\,\mu\mathrm{Jy}) = 973\ \mathrm{deg}^{-2}$, $N(>1\,\mathrm{mJy}) = 81.9\ \mathrm{deg}^{-2}$, and $N(>10\,\mathrm{mJy}) = 16.8\ \mathrm{deg}^{-2}$. For a circular spherical cap of diameter $d$ (either $f_{\mathrm{PB}} \cdot \mathrm{FWHM}_{\mathrm{PB}}$ with $f_{\mathrm{PB}} \in (0, 2.0]$, or an explicit `field_diameter_deg`) and solid angle $\Omega = 2\pi(1 - \cos(d/2))$ (in $\mathrm{sr}$), density mode solves $N(>S_{\min}, <1\,\mathrm{Jy}) = d_{\mathrm{eff}}$ and draws Poisson-free $N = \mathrm{round}(d_{\mathrm{eff}} \cdot \Omega)$ hosts:

$$
d_{\mathrm{eff}} = \min\!\left(d_{\mathrm{req}},\ N(>S_{\mathrm{floor}})\right), \qquad
N = \min\!\left(N_{\max},\ \mathrm{round}(d_{\mathrm{eff}} \cdot \Omega)\right), \qquad
N_{\max} = 30{,}000
$$

When $d_{\mathrm{req}} > 76{,}702\,\mathrm{deg}^{-2}$, $S_{\min}$ is clamped at $S_{\mathrm{floor}} = 1\,\mu\mathrm{Jy}$. When the total count hits the hard cap $N_{\max} = 30{,}000$ (keeping catalogue generation and $512^2$ previews responsive), $S_{\min}$ is raised to solve $N(>S_{\min}, <1\,\mathrm{Jy}) = N_{\max} / \Omega$. Legacy API requests passing `n_sources` instead of `density_per_deg2` solve $N(>S_{\min}, <1\,\mathrm{Jy}) \cdot \Omega = N_{\mathrm{req}}$ clamped at $S_{\mathrm{floor}}$.

Star-forming galaxies and compact steep-spectrum AGN draw $\alpha \sim \mathcal{N}(-0.7, 0.2)$ with $S(\nu_{\mathrm{obs}}) = S_{1.4} (\nu_{\mathrm{obs}} / 1.4\,\mathrm{GHz})^\alpha$. Star-forming galaxies (and all hosts when `extended_agn=False`) draw elliptical Gaussian major-axis FWHMs around a sub-arcsecond faint-end floor combined in quadrature with mild flux scaling (Bondi et al. 2018; Cotton et al. 2018; Lindroos et al. 2018; Jiménez-Andrade et al. 2019; Muxlow et al. 2020), perturbed by log-normal scatter $\sigma_{\ln} = 0.50$ clipped to $[0.05'', 120'']$:

$$
\theta_{\mathrm{med,SFG}}(S_{1.4}) = \sqrt{(0.45'')^2 + \left(0.85'' \left(\frac{S_{1.4}}{1\,\mathrm{mJy}}\right)^{0.25}\right)^2}, \qquad
q \sim \mathcal{U}(0.3, 1.0), \quad \mathrm{PA} \sim \mathcal{U}(0^\circ, 180^\circ)
$$

### Extended radio galaxies

The count integral applies to whole galaxies. For each draw, the AGN probability increases linearly in $\log_{10} S_{1.4}$ between the following knots and stays constant outside them.

| Integrated flux at 1.4 GHz | 10 µJy | 100 µJy | 1 mJy | 10 mJy |
|---|---:|---:|---:|---:|
| Probability of an AGN | 0.10 | 0.40 | 0.75 | 0.95 |

These are planning priors. SDC1 (Bonaldi et al. 2021, §2.1) derives its mixture from the evolving T-RECS luminosity functions (Bonaldi et al. 2019, §3), with radio-loud AGN dominant above roughly 1 mJy. In VLA-COSMOS (Smolčić et al. 2017, §8), about 60% of faint 3 GHz sources were classified as clean SFGs. The classification includes multiwavelength information and depends on selection frequency.

Of the AGN, 76% are compact steep-spectrum single Gaussians split between 35% mas-scale core-dominated AGN (median major-axis FWHM $0.004''$, $\sigma_{\ln} = 0.60$, clipped to $[0.001'', 0.05'']$; reproducing the $\sim 20\text{--}30\%$ VLBI detection fractions of mJIVE-20, Deller & Middelberg 2014; VLBA-COSMOS, Herrera Ruiz et al. 2017; EVN GOODS-N, Radcliffe et al. 2018) and 65% sub-arcsecond compact AGN (median $0.25''$, $\sigma_{\ln} = 0.55$, clipped to $[0.03'', 1.5'']$; matching Bondi et al. 2018 radio-excess AGN and Guidetti et al. 2017 AGN). Another 10% have a flat index drawn uniformly between −0.3 and 0 and mas-scale synchrotron self-absorbed cores (median major-axis FWHM $0.003''$, $\sigma_{\ln} = 0.60$, clipped to $[0.001'', 0.03'']$). The remaining 14% have a point (mas-scale) core and two arms.

For extended hosts, the axial scale in arcseconds is

$$
D = \operatorname{clip}\!\left(12\,k\,(S_{1.4}/\mathrm{mJy})^{0.17}\exp(0.55Z),\,3,\,80\right),\quad Z\sim\mathcal N(0,1).
$$

Here $k=1.6$ for bent tails and 1 otherwise. $D$ sets the separation scale along the initial jet axis. The wings of the Gaussians and the curvature of a tail can extend past it. Position angle is random. The two arm lengths are $D(1\pm a)/2$ for a common $a\sim U(-0.15,0.15)$. A point core takes 12–30% of the 1.4 GHz flux and has $\alpha\sim U(-0.3,0)$. One arm takes 40–60% of the remainder and the other takes the balance.

| Morphology among extended AGN | Components on each side, ordered outwards | Position $t$ | FWHM / $D$ (major × minor) | Fraction of arm flux | Nominal $\alpha$ |
|---|---|---|---|---|---|
| FR I-like (45%) | Bright inner jet and broader outer plume | 0.26, 0.73 | 0.27 × 0.055, 0.49 × 0.18 | 0.62, 0.38 | −0.83, −1.02 |
| FR II-like (47%) | Diffuse lobe and compact terminal hotspot | 0.68, 1.00 | 0.36 × 0.16, 0.055 × 0.035 | 0.70, 0.30 | −1.00, −0.80 |
| Bent tail (8%) | Three overlapping Gaussians oriented along the curved arm | 0.24, 0.61, 1.00 | 0.24 × 0.060, 0.36 × 0.095, 0.48 × 0.140 | 0.42, 0.34, 0.24 | −0.80, −0.95, −1.10 |

Here $t$ is the axial distance from the core as a fraction of that arm's length, and the FWHMs are fractions of the full scale $D$.

Both tails bend to the same side. At fractional arm distance $t$, the downwind displacement is $b t^2$ times the arm length, with $b\sim U(0.55,1.35)$. Each host adds one uniform offset in $[-0.05,0.05]$ to its arm indices. Mingo et al. (2019), working from the LoTSS DR1 radio AGN of Hardcastle et al. (2019), studied 5,805 extended LoTSS radio AGN and identified 459 bent systems (7.9%), 1,256 clean FR I, 423 clean FR II and 427 hybrids, showing that low-luminosity FR IIs span the same luminosity range as FR Is while 6″ low-frequency selection blends smaller FR IIs. The planner keeps the ~8% bent-tail share, assigns FR class independently of luminosity, and adopts a nearly balanced 45% FR I / 47% FR II / 8% bent planning prior so edge-brightened doubles and hotspots are well represented in high-resolution previews.

For component $j$ with fraction $w_j$, the catalogue stores $S_j(\nu)=w_j S_{1.4}(\nu/1.4\,\mathrm{GHz})^{\alpha_j}$ at the observing frequency. Since $\sum_j w_j=1$, the original counts apply at 1.4 GHz. For a lobe with $\alpha=-1$ and a core with $\alpha=-0.15$, their flux ratio grows by a factor of 6.7 between 1.4 GHz and 150 MHz. A finer beam can separate the two while diluting the peak of a diffuse lobe. The catalogue contains one, five or seven rows per galaxy. The field boundary and flux floor apply to the host centre and integrated flux. Turning off **Include extended radio galaxies** restores the original single-Gaussian draw for the same seed.

---

## References

- **Bonaldi, A. et al. (2019)**, *The Tiered Radio Extragalactic Continuum Simulation (T-RECS)*, MNRAS 482, 2.
- **Bonaldi, A. et al. (2021)**, *Square Kilometre Array Science Data Challenge 1: analysis and results*, MNRAS 500, 3821.
- **Bondi, M. et al. (2018)**, *Linear radio size evolution of µJy populations*, A&A 618, L8.
- **Braun, R., Bonaldi, A., Bourke, T., Keane, E. & Wagg, J. (2019)**, *Anticipated Performance of the Square Kilometre Array — Phase 1 (SKA1)*, arXiv:1912.12699.
- **Bridle, A. H. & Schwab, F. R. (1999)**, *Bandwidth and Time-Average Smearing*, in *Synthesis Imaging in Radio Astronomy II*, ASP Conf. Ser. 180, Ch. 18.
- **Briggs, D. S. (1995)**, *High Fidelity Deconvolution of Moderately Resolved Sources*, PhD thesis, New Mexico Tech.
- **Cotton, W. D. et al. (2018)**, *The Angular Size Distribution of µJy Radio Sources*, ApJ 856, 67.
- **Deller, A. T. & Middelberg, E. (2014)**, *mJIVE-20: a survey for compact mJy radio objects with the Very Long Baseline Array*, AJ 147, 14.
- **Guidetti, D. et al. (2017)**, *The eMERGE Survey I: Very Large Array 5.5 GHz observations of the GOODS-North Field*, MNRAS 471, 210.
- **Hardcastle, M. J. et al. (2019)**, *Radio-loud AGN in the first LoTSS data release*, A&A 622, A12.
- **Herrera Ruiz, N. et al. (2017)**, *The faint radio sky: VLBA observations of the COSMOS field*, A&A 607, A132.
- **Jackson, J. I., Meyer, C. H., Nishimura, D. G. & Macovski, A. (1991)**, *Selection of a Convolution Function for Fourier Inversion Using Gridding*, IEEE TMI 10, 473.
- **Jiménez-Andrade, E. F. et al. (2019)**, *Radio continuum size evolution of star-forming galaxies over $0.35 < z < 2.25$*, A&A 625, A114.
- **Bock, D. C.-J. et al. (2006)**, *First results from CARMA: the Combined Array for Research in Millimeter-wave Astronomy*, Proc. SPIE 6267, 626713.
- **Cortes, P. C. et al. (2026)**, *ALMA Cycle 13 Technical Handbook*, ALMA Doc. 13.3, ver. 1.0 (DOI: 10.5281/zenodo.18793803).
- **Ho, P. T. P., Moran, J. M. & Lo, K. Y. (2004)**, *The Submillimeter Array*, ApJ 616, L1.
- **Lindroos, L. et al. (2018)**, *Measuring size evolution of distant, faint galaxies in the radio regime*, MNRAS 476, 3544.
- **Matthews, A. M., Condon, J. J., Cotton, W. D. & Mauch, T. (2021)**, *Source Counts Spanning Eight Decades of Flux Density at 1.4 GHz*, ApJ 909, 193.
- **Mauch, T. et al. (2020)**, *The 1.28 GHz MeerKAT DEEP2 Image*, ApJ 888, 61.
- **Mingo, B. et al. (2019)**, *Revisiting the Fanaroff–Riley dichotomy and radio-galaxy morphology with the LOFAR Two-Metre Sky Survey (LoTSS)*, MNRAS 488, 2701.
- **Muxlow, T. W. B. et al. (2005)**, *High-resolution studies of radio sources in the Hubble Deep and Flanking Fields*, MNRAS 358, 1159.
- **Muxlow, T. W. B. et al. (2020)**, *The e-MERGE Survey (e-MERLIN Galaxy Evolution Survey): overview and survey description*, MNRAS 495, 1188.
- **Owen, F. N. (2018)**, *Deep JVLA Imaging of GOODS-N at 20 cm*, ApJS 235, 34.
- **Perley, R. (2016)**, *VLA Primary Beam Measurements*, EVLA Memo 195.
- **Radcliffe, J. F. et al. (2018)**, *Nowhere to Hide: Radio-faint AGN in the GOODS-N field. I.*, A&A 619, A48.
- **Smolčić, V. et al. (2017)**, *The VLA-COSMOS 3 GHz Large Project: Multiwavelength counterparts and the composition of the faint radio population*, A&A 602, A2.
- **Thompson, A. R., Moran, J. M. & Swenson, G. W. (2017)**, *Interferometry and Synthesis in Radio Astronomy* (3rd ed.), Springer.
- **van Haarlem, M. P. et al. (2013)**, *LOFAR: The LOw-Frequency ARray*, A&A 556, A2.
- **Wilson, W. E. et al. (2011)**, *The Australia Telescope Compact Array Broad-band Backend: description and first results*, MNRAS 416, 832.
