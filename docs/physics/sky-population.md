# Synthetic sky population: models and the science behind them

`skasim-planner` can inject two kinds of built-in sky without any external catalogue:

- the **Demo field**: three hand-built test models (an FR II radio galaxy, a 160-component field catalogue and an HI disc galaxy);
- **Background sources**: a random extragalactic field drawn from measured 1.4 GHz source counts, with optional extended radio galaxies (FR I, FR II and bent tails).

This page lists every model, the equations and adopted numbers, where those numbers come from, and what each population looks like at different frequencies and resolutions. The values are those in `src/skasim_planner/models/demos.py` and `src/skasim_planner/models/background.py`. Where the background generator's research note describes a value as an illustrative planning choice rather than a survey measurement, this page says so.

All built-in models are generated in memory and are deterministic. Each preview, detectability readout and SKASim run bundle uses the same model: catalogues are exported as SKASim component JSON, and images and cubes as FITS. For the controls, see [Target & Sky Models](../user/sky-models.md). For the count equations in the context of the other physics, see [Physical & Mathematical Models](models.md#9-synthetic-background-source-counts).

| Model | SKASim model type | Reference frequency | Content | Main use |
| --- | --- | --- | --- | --- |
| Field component catalogue | `component_sky_model` | 1.4 GHz | 160 points and Gaussians, four spectral classes, out to 1.85° | Primary-beam attenuation, far sidelobes, spectral diversity |
| FR II radio galaxy | `continuum_i_alpha` (Stokes I + α FITS) | 1.4 GHz | 85 mJy core–jet–lobe–hotspot image with a spectral-index map | Resolution, largest angular scale, surface brightness |
| HI disc galaxy | `spectral_cube` | 1393.24 MHz (HI at $z = 0.0195$) | 128-channel rotating disc, 2 Jy km s⁻¹ | Spectral-line sensitivity, channel noise, velocity resolution |
| Synthetic background | `component_sky_model` | observing frequency | Density-selected galaxies (`10`–`30,000 deg⁻²`, up to 30,000 hosts) from Matthews et al. (2021) counts | Confusion, CLEAN residuals, calibration scatter, wide-field sidelobes |

---

## 1. The demo field

The planner starts with the three demo models centred on RA $= 150^\circ$, Dec $= -30^\circ$. **Add demo field** always places them at the current **Phase centre** (`config.center`; to put them elsewhere, change **Phase centre** first). If **Phase centre** is empty, it uses the current derived phase centre, or falls back to RA $= 150^\circ$, Dec $= -30^\circ$ with a status note. The FR II galaxy keeps its offset of $(+5', +3')$ (east, north) from the demo centre and the HI disc $(-5', -4')$; the catalogue is centred on it. Re-adding the demo field replaces the previous demo models and leaves uploads and the synthetic background untouched.

The demo models are synthetic test objects. They are not drawn from a survey and are not meant to represent a typical patch of sky.

### 1.1 Field component catalogue

The catalogue (`models/field_catalogue.json`) is generated with a fixed random seed (11). It has two radial populations with uniform surface density in each annulus:

| Population | Radius from demo centre | Sources | $S_{1.4}$ range | Steep / ultra-steep / flat / inverted |
| --- | --- | ---: | --- | --- |
| Inner | $0^\circ$–$0.55^\circ$ | 105 | 0.8–140 mJy | 57 / 16 / 16 / 16 |
| Outer | $0.55^\circ$–$1.85^\circ$ | 55 | 6–220 mJy | 31 / 8 / 8 / 8 |

Flux densities follow a truncated power law $N(>S) \propto S^{-0.85}$, i.e. $n(S) \propto S^{-1.85}$, sampled by inverting its cumulative distribution with $u \sim \mathcal{U}(0, 1)$:

$$
S = S_{\min}\left[1 - u\left(1 - (S_{\min}/S_{\max})^{0.85}\right)\right]^{-1/0.85}.
$$

The spectral index of each source is drawn uniformly within one of four classes:

| Class | $\alpha$ range | Sources |
| --- | --- | ---: |
| Steep | $-0.95$ to $-0.55$ | 88 |
| Ultra-steep | $-1.55$ to $-1.05$ | 24 |
| Flat | $-0.25$ to $+0.15$ | 24 |
| Inverted | $+0.30$ to $+1.25$ | 24 |

Each source has a 30% chance of being an elliptical Gaussian with major-axis FWHM $\theta_{\rm maj} \sim \mathcal{U}(2'', 12'')$ and minor axis $\theta_{\rm maj} \times \mathcal{U}(0.4, 1)$. The rest are point sources. Position angles are uniform in $[0^\circ, 180^\circ)$. Fluxes are stored to four significant figures and $\alpha$ to two decimals.

For the default seed, the catalogue contains 48 Gaussians and 112 points. Fluxes run from 0.88 to 197 mJy (median 3.5 mJy) and total 2.06 Jy at 1.4 GHz. Each source scales as $S_{1.4}(\nu/1.4\,\mathrm{GHz})^{\alpha}$, so the total is 15.8 Jy at 150 MHz and 1.50 Jy at 5 GHz. The 24 ultra-steep sources carry 62% of the flux at 150 MHz, and the 24 inverted sources carry 51% at 5 GHz and 74% at 10 GHz.

Compared with the Matthews et al. (2021) counts used by the background generator, the inner population has a similar density (about 92 sources above 0.8 mJy would be expected in $0.95\,\mathrm{deg}^2$). The outer annulus is about four times sparser than the real sky (236 sources expected between 6 and 220 mJy). The outer sources are there to test attenuation and sidelobes beyond the primary beam, not to reproduce the counts.

### 1.2 FR II radio galaxy

The FR II model is a $160 \times 160$ pixel Stokes-I image at $0.5''$ per pixel ($80'' \times 80''$, `models/frii_stokes_i.fits`). It comes with a matching spectral-index map (`models/frii_alpha.fits`). Its integrated flux density is 85 mJy at 1.4 GHz. The structure is a sum of elliptical Gaussians along a jet axis at $35^\circ$ to the image $x$ axis, mirrored about the core. With $p$ the distance along the axis and $q$ across it,

$$
I(p, q) = A\left[G(\lvert p\rvert; 23'', 5.5'', 4.0'') + 0.9\,G(\lvert p\rvert; 28'', 1.2'', 1.2'') + 0.18\,G(\lvert p\rvert; 12'', 10'', 1.1'') + 1.6\,G(p; 0, 0.6'', 0.6'')\right],
$$

$$
G(x; x_0, \sigma_p, \sigma_q) = \exp\!\left[-\tfrac{1}{2}\left(\frac{(x - x_0)^2}{\sigma_p^2} + \frac{q^2}{\sigma_q^2}\right)\right],
$$

where $A$ normalises the image to 85 mJy.

| Component | Centre (from core) | FWHM along × across axis | Share of 1.4 GHz flux | $\alpha$ |
| --- | --- | --- | ---: | --- |
| Core | 0 | $1.41''$ (circular) | 1.1% | $+0.25$ |
| Narrow inner jet/bridge (×2) | $\pm 12''$ | $23.5'' \times 2.6''$ | 6.9% | from map |
| Lobes (×2) | $\pm 23''$ | $13.0'' \times 9.4''$ | 86.8% | from map ($\approx -0.86$ at lobe centres) |
| Hotspots (×2) | $\pm 28''$ | $2.8''$ (circular) | 5.1% | $-0.75$ |

The spectral-index map is $+0.25$ in the 28 pixels where the core term exceeds the jet–lobe–hotspot terms. Elsewhere it steepens linearly from the hotspots back towards the core:

$$
\alpha(p) = -0.75 - 0.6\,\max\!\left(0,\ 1 - \frac{\lvert p\rvert}{28''}\right),
$$

so $\alpha = -0.75$ at and beyond the hotspots and $-1.35$ next to the core. This mimics spectral ageing: the youngest electrons are at the hotspots and older plasma has flowed back towards the host.

Integrated over the map, the source has 616 mJy at 150 MHz, 155 mJy at 700 MHz, 85 mJy at 1.4 GHz, 29.3 mJy at 5 GHz and 17.1 mJy at 10 GHz. The effective two-point indices are $-0.89$ (150 MHz–1.4 GHz) and $-0.84$ (1.4–5 GHz). The core region holds 0.1% of the flux at 150 MHz, 1.2% at 1.4 GHz, 5% at 5 GHz and 10% at 10 GHz.

The hotspots are $56''$ apart and the emission spans about $60''$. Use the model to compare this size with the array's largest angular scale, and to see how long baselines resolve out the lobes while keeping the hotspots and core.

### 1.3 HI disc galaxy

The HI model (`models/hi_disc_cube.fits`) is a $128 \times 64 \times 64$ cube at $3''$ per pixel ($3.2' \times 3.2'$). It represents a rotating, inclined disc at $z = 0.0195$. The line centre is $\nu_0 = 1420.405752\,\mathrm{MHz}/(1 + z) = 1393.238\,\mathrm{MHz}$, the tuning of the **MID AA\* HI** quick setup. Channels are 25 kHz wide (5.38 km s⁻¹ at $\nu_0$), so the cube covers $\pm 1.6$ MHz ($\pm 344$ km s⁻¹). The header declares `SPECSYS = BARYCENT`; the planner evaluates cubes in the topocentric frame (see [Assumptions & Limitations](assumptions.md)).

In the disc frame (pixel axes rotated by $30^\circ$, inclination $i = 60^\circ$) the deprojected radius is $r = \sqrt{x^2 + (y/\cos i)^2}$ and

$$
\Sigma(r) \propto e^{-r/30''} \times
\begin{cases}
0.5 + r/24'' & r < 12'' \\
1 & 12'' \le r \le 78'' \\
0 & r > 78''
\end{cases}
\qquad
v_{\rm rot}(r) = 180\,\mathrm{km\,s^{-1}}\left(1 - e^{-r/18''}\right).
$$

The line-of-sight velocity is $v_{\rm los} = v_{\rm rot}\sin i\,(x/r)$, at most 156 km s⁻¹. Each pixel has a Gaussian line profile with $\sigma_v = 10$ km s⁻¹, centred on $v_{\rm los}$, with channel velocities $v = c(\nu_0 - \nu)/\nu_0$. The cube is scaled so the integrated line flux is $2.0\,\mathrm{Jy\,km\,s^{-1}}$. The global profile is double-horned with a peak of 7.4 mJy and a width at 20% of peak of about 320 km s⁻¹.

For orientation only (not a model parameter): at $D = cz/H_0 \approx 84$ Mpc for $H_0 = 70\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $M_{\rm HI} = 2.356 \times 10^5\,D^2 \int S\,dv \approx 3 \times 10^9\,M_\odot$.

### 1.4 Moving a model to the phase centre

Any model, including the demo models and the synthetic background, can be moved onto the current phase centre with **Move model to phase centre**. This lets you, for example, put the FR II galaxy where the primary-beam response is 1. Component catalogues are moved by the rotation that carries the model centre to the target while keeping north up:

$$
R = B(\alpha_1, \delta_1)\,B(\alpha_0, \delta_0)^{\mathsf T},
$$

where $B$ is the local (east, north, radial) basis at the original centre $(\alpha_0, \delta_0)$ and the target $(\alpha_1, \delta_1)$. Angular separations are preserved exactly, and each component's position angle is rotated by the local change in the direction of north. Images, cubes and spectral-index maps keep their pixels: the WCS reference pixel is placed at the model centre and its reference value at the target. The move is applied in memory and can be undone. Files on disk are never modified, and exported run bundles contain the moved copies.

<figure markdown="span">
  ![Comparison before and after moving the FR II radio galaxy model to the phase centre](../assets/screenshots/annotated/compare-move-to-center.webp){ .screenshot }
  <figcaption>Moving the demo FR II radio galaxy onto the phase centre (SKA-MID AA*, Band 2, zoom 2×).</figcaption>
</figure>

1. **Before: FR II off-axis at `(+5′, +3′)`** — default demo field with the FR II galaxy offset from `(0′, 0′)`.
2. **After: Move model to phase centre** — FR II re-referenced onto `(0′, 0′)` where $P_{\mathrm{eff}} = 1$, leaving all other models untouched.

---

## 2. Synthetic extragalactic background

**Add background sources** draws a random extragalactic field around the current phase centre. The generator works with whole **galaxies** (hosts). Each galaxy's integrated 1.4 GHz flux density is drawn from the measured counts. Most become a single elliptical Gaussian. If **Include extended radio galaxies** is on (the default), a small fraction become a core with two arms, split into five or seven catalogue components whose fluxes sum to the host's 1.4 GHz flux.

### 2.1 Field, sampling and controls

Galaxy centres are uniform within a circular spherical cap around the phase centre, of diameter $d = f_{\rm PB}\,\mathrm{FWHM}_{\rm PB}(\nu)$ (in `% PB` mode) or an explicit diameter $d$ in degrees (`Degrees…` mode), with solid angle

$$
\Omega = 2\pi\left[1 - \cos(d/2)\right].
$$

| Control | UI values | API range |
| --- | --- | --- |
| Field diameter | `10%`, `25%`, `50%`, `100%`, `120%`, `150%`, `200%` (default) of PB FWHM, or `Degrees…` (`0.01°`–`10°`) | `pb_fraction` $\in (0, 2.0]$ or `field_diameter_deg` $\in (0, 179^\circ]$ |
| Source density $d_{\rm src}$ | `10`, `30`, `100`, `300`, `1,000` (default), `3,000`, `10,000`, `30,000 deg⁻²` | `density_per_deg2` $> 0$ (capped at $76{,}702\,\mathrm{deg}^{-2}$ floor and `30,000` hosts); legacy `n_sources` $\in [1, 30000]$ also accepted |
| Seed | 1–5 | 1–1,000,000 |
| Include extended radio galaxies | on (default) / off | `extended_agn` |

The same inputs and seed always give the same catalogue. Positions, 1.4 GHz fluxes, single-Gaussian spectral indices and sizes are drawn before the population classes. Switching extended galaxies off therefore gives the same galaxies at the same positions and fluxes, all as single Gaussians, for a like-for-like comparison.

Each component is stored with its own spectral index at `ref_freq` equal to the observing frequency. If you change frequency afterwards, the same sources are rescaled correctly. Regenerating at a new frequency with the same $f_{\rm PB}$ changes the field diameter (the primary beam scales roughly as $1/\nu$) and therefore the host count $N = \mathrm{round}(d_{\rm src}\,\Omega)$ (while $S_{\min}$ stays fixed at the chosen surface density unless the 30,000-host cap binds). Using `Degrees…` keeps both field area and $S_{\min}$ fixed across frequencies.

### 2.2 Source counts (Matthews et al. 2021)

The 1.4 GHz differential counts $n(S) = dN/(dS\,d\Omega)$ come from Matthews, Condon, Cotton & Mauch (2021), tabulated as brightness-weighted counts $S^2 n(S)$ in Jy sr⁻¹:

- **MeerKAT DEEP2** direct counts (their Table 5), 12 bins from $\log_{10}(S_{1.266}/\mathrm{Jy}) = -4.90$ to $-2.70$, measured at 1.266 GHz. They are shifted to 1.4 GHz with $\alpha = -0.7$: both $\log_{10} S$ and $\log_{10} S^2 n(S)$ change by $-0.7\log_{10}(1.4/1.266) = -0.0306$ dex. The faintest bin becomes $11.73\,\mu$Jy and the brightest 1.86 mJy.
- **NVSS** direct counts at 1.4 GHz (their Table 6), 13 bins from $\log_{10}(S/\mathrm{Jy}) = -2.50$ to $-0.10$.
- **Bright cap** $S_{\max} = 1$ Jy, with $\log_{10} S^2 n = 2.4925$ interpolated between the Table 6 bins at $-0.10$ (2.551) and $+0.10$ (2.434).
- **Faint end**: below $11.73\,\mu$Jy, the slope inferred from the DEEP2 confusion ($P(D)$) analysis (Matthews et al. 2021, §4), $S^2 n(S) \propto S^{1/2}$, i.e. $n(S) \propto S^{-3/2}$. It is used down to a floor $S_{\rm floor} = 1\,\mu$Jy, about one decade below the faintest direct bin. Deeper counts are not constrained.

Between knots $k$ and $k+1$, $S^2 n(S)$ is a power law, so integrals and the inverse cumulative distribution are exact:

$$
S^2 n(S) = A_k\left(\frac{S}{S_k}\right)^{\gamma_k}, \qquad
N(S_{\min} < S < S_{\max}) = \int_{S_{\min}}^{S_{\max}} n(S)\,dS .
$$

??? note "Adopted count knots (1.4 GHz)"

    | Source | $\log_{10}(S/\mathrm{Jy})$ at 1.4 GHz | $\log_{10}[S^2 n(S)/(\mathrm{Jy\,sr^{-1}})]$ |
    | --- | --- | --- |
    | Faint-end extension | $-9.000$ (internal knot) | 0.665 |
    | DEEP2 (shifted) | $-4.931, -4.731, -4.531, -4.331, -4.131, -3.931$ | 2.699, 2.770, 2.757, 2.771, 2.685, 2.608 |
    | DEEP2 (shifted) | $-3.731, -3.531, -3.331, -3.131, -2.931, -2.731$ | 2.532, 2.392, 2.335, 2.362, 2.274, 2.286 |
    | NVSS | $-2.50, -2.30, -2.10, -1.90, -1.70, -1.50, -1.30$ | 2.475, 2.498, 2.598, 2.676, 2.743, 2.793, 2.831 |
    | NVSS | $-1.10, -0.90, -0.70, -0.50, -0.30, -0.10$ | 2.849, 2.844, 2.822, 2.757, 2.670, 2.551 |
    | Bright cap | $0.00$ | 2.4925 |

    The unshifted DEEP2 values in the code are Table 5's $\log_{10} S^2 n$ = 2.730, 2.801, 2.788, 2.802, 2.716, 2.639, 2.563, 2.423, 2.366, 2.393, 2.305, 2.317.

Resulting cumulative surface densities (all below 1 Jy):

| $S_{1.4} >$ | 1 µJy | 3 µJy | 10 µJy | 100 µJy | 1 mJy | 10 mJy | 100 mJy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $N$ (deg⁻²) | 76,702 | 39,077 | 15,832 | 973 | 81.9 | 16.8 | 1.7 |

In density mode, the requested surface density $d_{\rm src}$ (deg⁻²) sets the 1.4 GHz faint flux limit $S_{\min}$ via $N(S_{\min} < S < 1\,\mathrm{Jy}) = d_{\rm src}$, clamped at the $1\,\mu$Jy floor ($N(>1\,\mu\mathrm{Jy}) = 76{,}702\,\mathrm{deg}^{-2}$), and draws Poisson-free $N = \mathrm{round}(d_{\rm eff}\,\Omega)$ hosts:

$$
d_{\rm eff} = \min\!\left(d_{\rm src},\ N(>S_{\rm floor})\right), \qquad N = \min\!\left(N_{\max},\ \mathrm{round}(d_{\rm eff}\,\Omega)\right), \qquad N_{\max} = 30{,}000.
$$

If $N$ hits the hard cap $N_{\max} = 30{,}000$ (chosen so catalogue generation plus a $512^2$ restored preview stays under $\sim 3\,$s), $S_{\min}$ is raised to solve $N(>S_{\min}, <1\,\mathrm{Jy}) = N_{\max}/\Omega$ and the status line warns that the catalogue was capped. If $d_{\rm src}$ exceeds $76{,}702\,\mathrm{deg}^{-2}$, the density is capped at the $1\,\mu$Jy floor and the status line says so. (Legacy API callers passing an explicit `n_sources` instead of `density_per_deg2` solve $N(>S_{\min})\,\Omega = N_{\rm req}$ clamped at $S_{\rm floor}$.) Fluxes are then drawn by exact inverse-CDF sampling on $[S_{\min}, 1\,\mathrm{Jy}]$.

Resulting 1.4 GHz flux limits and host counts across the UI density options:

| Density (deg⁻²) | $S_{\min}$ (1.4 GHz) | $d = 0.1^\circ$ | $0.25^\circ$ | $0.5^\circ$ | $1^\circ$ | $2^\circ$ | $5^\circ$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 18.6 mJy | 0 | 0 | 2 | 8 | 31 | 196 |
| 30 | 4.52 mJy | 0 | 1 | 6 | 24 | 94 | 589 |
| 100 | 782 µJy | 1 | 5 | 20 | 79 | 314 | 1,963 |
| 300 | 247 µJy | 2 | 15 | 59 | 236 | 942 | 5,890 |
| **1,000** | **98 µJy** | 8 | 49 | 196 | 785 | 3,142 | 19,632 |
| 3,000 | 44 µJy | 24 | 147 | 589 | 2,356 | 9,425 | cap (30,000) |
| 10,000 | 16 µJy | 79 | 491 | 1,963 | 7,854 | cap (30,000) | cap (30,000) |
| 30,000 | 4.42 µJy | 236 | 1,473 | 5,890 | 23,562 | cap (30,000) | cap (30,000) |

The status line under the controls reports the generated host count, effective density, and $S_{\min}$ actually used.

### 2.3 Single Gaussians: spectra

Every galaxy draws a spectral index $\alpha \sim \mathcal{N}(-0.7, 0.2)$ (rounded to three decimals) and is scaled to the observing frequency:

$$
S(\nu) = S_{1.4}\left(\frac{\nu}{1.4\,\mathrm{GHz}}\right)^{\alpha}.
$$

For $\alpha = -0.7$ this is a factor 4.78 at 150 MHz and 0.41 at 5 GHz. Galaxies keep this index unless they become flat-spectrum or extended AGN (Section 2.5).

### 2.4 Star-forming galaxies: angular sizes

Star-forming galaxies (and all hosts when **Include extended radio galaxies** is off) draw elliptical Gaussian major-axis FWHMs around a sub-arcsecond faint-end floor combined in quadrature with mild flux scaling:

$$
\theta_{\rm med,SFG}(S_{1.4}) = \sqrt{(0.45'')^2 + \left[0.85''\left(\frac{S_{1.4}}{1\,\mathrm{mJy}}\right)^{0.25}\right]^2}.
$$

This replaces the earlier Windhorst et al. (1990) plus $1.0''$ floor (which gave $1.12''$ at $10\,\mu$Jy and $1.42''$ at $100\,\mu$Jy), bringing faint star-forming disc sizes into line with modern multi-resolution deep-field studies: Bondi et al. (2018; VLA-COSMOS 3 GHz SFGs $\sim 4.5\text{–}5.0\,\mathrm{kpc} \approx 0.55''\text{–}0.62''$ at $z \sim 1$), Cotton et al. (2018; Lockman Hole 3 GHz median circular FWHM $0.3'' \pm 0.1''$, 92% recovery at $0.66''$), Lindroos et al. (2018; GOODS-N 1.4 GHz $uv$-stacked $R_e = 0.26'' \implies \mathrm{FWHM} \approx 0.63''$), Jiménez-Andrade et al. (2019; $R_{\rm eff} = 1.0\text{–}1.5\,\mathrm{kpc}$) and Muxlow et al. (2020; e-MERGE 1.5 GHz). The $0.45''$ term sets the faint-end median before scatter, not a per-source minimum.

| $S_{1.4}$ | 1 µJy | 10 µJy | 100 µJy | 1 mJy | 10 mJy | 100 mJy | 1 Jy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $\theta_{\rm med,SFG}$ | 0.47″ | 0.52″ | 0.66″ | 0.96″ | 1.58″ | 2.73″ | 4.80″ |

Individual SFG major axes are log-normal around $\theta_{\rm med,SFG}$ with $\sigma_{\ln} = 0.50$ (0.22 dex; 68% within a factor 0.61–1.65 of the median), clipped to $[0.05'', 120'']$. Axis ratios are $q \sim \mathcal{U}(0.3, 1.0)$ and position angles uniform in $[0^\circ, 180^\circ)$.

### 2.5 Star-forming galaxies and AGN

With extended galaxies on, each galaxy is classified by its 1.4 GHz flux. The AGN probability is linear in $\log_{10} S_{1.4}$ between four knots and constant outside them:

| $S_{1.4}$ | ≤ 10 µJy | 100 µJy | 1 mJy | ≥ 10 mJy |
| --- | ---: | ---: | ---: | ---: |
| $P(\mathrm{AGN})$ | 0.10 | 0.40 | 0.75 | 0.95 |

An AGN is then assigned a subclass:

| AGN subclass | Fraction of AGN | Model |
| --- | ---: | --- |
| Compact, steep (mas-scale core) | 26.6% (35% of compact) | $\alpha \sim \mathcal{N}(-0.7, 0.2)$; major-axis FWHM log-normal around $0.004''$ (4 mas, $\sigma_{\ln} = 0.60$, clipped to $[0.001'', 0.05'']$); same axis ratio and PA draws |
| Compact, steep (sub-arcsecond) | 49.4% (65% of compact) | $\alpha \sim \mathcal{N}(-0.7, 0.2)$; major-axis FWHM log-normal around $0.25''$ ($\sigma_{\ln} = 0.55$, clipped to $[0.03'', 1.5'']$); same axis ratio and PA draws |
| Compact, flat spectrum | 10% | $\alpha \sim \mathcal{U}(-0.3, 0)$; major-axis FWHM log-normal around $0.003''$ (3 mas, $\sigma_{\ln} = 0.60$, clipped to $[0.001'', 0.03'']$); same axis ratio and PA draws |
| Extended | 14% | Point (mas-scale) core plus two arms (Section 2.6) |

Among extended AGN, **45%** are FR I-like, **47%** FR II-like and **8%** bent tails, independently of luminosity.

!!! note "Single-component compact AGN and VLBI core fractions"
    Each compact steep-spectrum AGN remains a single catalogue row rather than a concentric core-plus-halo pair, avoiding double-counting of blended components at arcsecond resolution and preserving one row per non-extended host. The 35% milliarcsecond-scale share represents FR0, GPS and core-dominated compact AGN; together with flat-spectrum cores (10% of AGN) and extended-galaxy cores, it reproduces the $\sim 20\text{--}30\%$ VLBI detection fractions measured in mJIVE-20 (Deller & Middelberg 2014), VLBA-COSMOS (Herrera Ruiz et al. 2017) and EVN GOODS-N (Radcliffe et al. 2018), while the 65% sub-arcsecond share ($0.25''$ median) matches compact radio-excess AGN and radio-quiet AGN sizes (Bondi et al. 2018; Guidetti et al. 2017). Single-Gaussian axes are stored to $0.0001''$ (0.1 mas) so mas-scale minor axes stay strictly positive (`major_axis = 0` is reserved for extended-host point cores).

The fraction of all galaxies that are extended is $0.14\,P(\mathrm{AGN})$: 1.4% at ≤ 10 µJy, 5.6% at 100 µJy, 10.5% at 1 mJy and 13.3% at ≥ 10 mJy. Flat-spectrum compact AGN are $0.10\,P(\mathrm{AGN})$, from 1.0% to 9.5%. As a check, a $5^\circ$ draw at $300\,\mathrm{deg}^{-2}$ ($5{,}890$ galaxies, $S_{\min} = 247\,\mu$Jy, seed 1) gave 33% SFG (1,927), 51% compact steep AGN (3,013), 7% flat-spectrum AGN (401) and 9% extended (549: 242 FR I, 259 FR II, 48 bent). With the UI defaults on the default SKA-MID Band 2 continuum setup ($200\%$ of the $0.961^\circ$ PB at $1355\,\mathrm{MHz}$, i.e. a $1.92^\circ$ field, $1{,}000\,\mathrm{deg}^{-2}$, $S_{\min} = 98\,\mu$Jy, seed 1), 2,899 galaxies were drawn, of which 198 were extended, giving 3,727 catalogue components.

!!! warning "Illustrative priors"
    The research note behind the generator states that "these angular sizes, probabilities and component shares are illustrative choices for a fast planner. The surveys do not measure this particular joint distribution." Of the subtype fractions, the bent-tail share follows the LoTSS DR1 measurement (459 of 5,805 extended sources, 7.9%; Mingo et al. 2019). In that same 144 MHz, $6''$-resolution sample, Mingo et al. (2019) classified 1,256 clean FR I, 423 clean FR II and 427 hybrid systems while demonstrating a large population of low-luminosity FR II ("FRII-low") overlapping FR I across luminosity; the raw 144 MHz clean-sample FR I/FR II ratio is sensitive to $6''$ beam blending of compact doubles and low-frequency surface-brightness selection. The planner therefore adopts a nearly balanced planning prior weighted slightly toward FR II (45% FR I, 47% FR II, 8% bent) so edge-brightened doubles and their compact terminal hotspots are well represented in high-resolution planning previews. Use the background to explore resolution, crowding and surface brightness, not to forecast survey completeness or population fractions.

### 2.6 Extended radio galaxies

An extended galaxy keeps its drawn centre and its integrated 1.4 GHz flux $S_{1.4}$. Its single-Gaussian size and index are discarded. It is replaced by a point **core** at the centre and two **arms** along a jet axis with a random position angle.

**Size.** The axial scale $D$ (arcsec) is

$$
D = \operatorname{clip}\!\left(12''\,k\left(\frac{S_{1.4}}{1\,\mathrm{mJy}}\right)^{0.17} e^{0.55 Z},\ 3'',\ 80''\right), \qquad Z \sim \mathcal{N}(0, 1),
$$

with $k = 1.6$ for bent tails and $k = 1$ otherwise. The scatter is 0.24 dex.

| $S_{1.4}$ | 10 µJy | 100 µJy | 1 mJy | 10 mJy | 100 mJy | 1 Jy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median $D$, FR I / FR II | 5.5″ | 8.1″ | 12.0″ | 17.7″ | 26.3″ | 38.8″ |
| Median $D$, bent | 8.8″ | 13.0″ | 19.2″ | 28.4″ | 42.0″ | 62.1″ |

**Geometry.** The two arms have lengths $L_\pm = \tfrac{1}{2}D(1 \pm a)$ with a common asymmetry $a \sim \mathcal{U}(-0.15, 0.15)$. A component at fractional position $t$ along an arm sits at axial offset $\pm t L$ and transverse offset $b t^2 L$. Its distance from the core is $L\sqrt{t^2 + b^2 t^4}$, and the Gaussian's major axis follows the local tangent of the parabola, at angle $\arctan(2bt)$ from the jet axis. For FR I and FR II, $b = 0$ (straight arms). For bent tails, $b \sim \mathcal{U}(0.55, 1.35)$, and both tails bend to the same side, as when the host moves through the intracluster medium. Positions are exact spherical offsets from the core.

**Flux.** The core takes a fraction $c \sim \mathcal{U}(0.12, 0.30)$ of $S_{1.4}$. One arm takes $w \sim \mathcal{U}(0.40, 0.60)$ of the remainder and the other $1 - w$. Within an arm, component $j$ takes a fixed share $s_j$ (shares sum to 1), so

$$
S_{j}(1.4\,\mathrm{GHz}) = (1 - c)\,w_{\pm}\,s_j\,S_{1.4}, \qquad c + (1 - c)\sum_{\pm} w_{\pm} \sum_j s_j = 1,
$$

and the galaxy's components sum exactly to the counts-drawn flux at 1.4 GHz.

**Spectra.** The core has $\alpha \sim \mathcal{U}(-0.3, 0)$. Arm components have the nominal indices below plus one host-wide offset $\delta \sim \mathcal{U}(-0.05, 0.05)$, so effective arm indices range from $-0.75$ to $-1.15$. Each component scales independently:

$$
S_j(\nu) = S_j(1.4\,\mathrm{GHz})\left(\frac{\nu}{1.4\,\mathrm{GHz}}\right)^{\alpha_j}.
$$

**Component profiles.** Positions $t$ are fractions of the arm length $L$ (half of $D$ for a symmetric source); FWHMs are fractions of the full scale $D$.

| Morphology (share of extended) | Component, inner → outer | $t$ | FWHM major × minor ($\times D$) | Share of arm flux | Nominal $\alpha$ |
| --- | --- | ---: | --- | ---: | ---: |
| FR I-like (45%) | Bright inner jet | 0.26 | 0.27 × 0.055 | 0.62 | −0.83 |
|  | Broad outer plume | 0.73 | 0.49 × 0.18 | 0.38 | −1.02 |
| FR II-like (47%) | Diffuse lobe | 0.68 | 0.36 × 0.16 | 0.70 | −1.00 |
|  | Compact terminal hotspot | 1.00 | 0.055 × 0.035 | 0.30 | −0.80 |
| Bent tail (8%) | Inner tail | 0.24 | 0.24 × 0.060 | 0.42 | −0.80 |
|  | Middle tail | 0.61 | 0.36 × 0.095 | 0.34 | −0.95 |
|  | Outer tail | 1.00 | 0.48 × 0.140 | 0.24 | −1.10 |

For a median 1 mJy FR II ($D = 12''$), the hotspots are $12''$ apart with FWHM $0.66'' \times 0.42''$, and the lobes are $4.3'' \times 1.9''$ at $4.1''$ from the core. For a median 1 mJy FR I, the inner jets are $3.2'' \times 0.66''$ at $1.6''$ and the plumes $5.9'' \times 2.2''$ at $4.4''$. A median 1 mJy bent tail ($D = 19.2''$) has outer components of $9.2'' \times 2.7''$.

An FR I or FR II galaxy gives five catalogue rows and a bent tail seven. The requested count $N_{\rm req}$ and the flux floor refer to galaxies, and the field boundary applies to host centres, so arms of galaxies near the edge can extend outside the field. Component fluxes are stored to seven significant figures, indices to three decimals, axes to $0.001''$ and position angles to $0.1^\circ$.

**Integrated spectra.** With mid-range parameters ($c = 0.21$, core $\alpha = -0.15$, $\delta = 0$), extended galaxies have:

| Morphology | $S(150\,\mathrm{MHz})/S_{1.4}$ | $S(5\,\mathrm{GHz})/S_{1.4}$ | $\alpha_{0.15}^{1.4}$ | $\alpha_{1.4}^{5}$ | Core share at 150 MHz / 1.4 / 5 / 10 GHz |
| --- | ---: | ---: | ---: | ---: | --- |
| FR I | 6.35 | 0.43 | −0.83 | −0.67 | 5% / 21% / 41% / 53% |
| FR II | 6.87 | 0.41 | −0.86 | −0.69 | 4% / 21% / 42% / 55% |
| Bent | 6.73 | 0.42 | −0.85 | −0.68 | 4% / 21% / 41% / 54% |

Because the core is flatter than the arms, the arm-to-core flux ratio grows by $(1.4/0.15)^{\Delta\alpha}$ towards low frequency: a factor 6.7 for $\Delta\alpha = 0.85$. With these mid-range values, the arms carry 3.8 times the core flux at 1.4 GHz and about 20 times at 150 MHz.

<figure markdown="span">
  ![Comparison of synthetic background sources without and with extended radio galaxies at 150 MHz on SKA-LOW AA*](../assets/screenshots/annotated/compare-extended-galaxies.webp){ .screenshot }
  <figcaption>Synthetic background at 150 MHz on SKA-LOW AA* with Briggs −0.5, a field diameter of 25% PB, a density of 1,000 deg⁻², and seed 2. Both panels show 64× zoom.</figcaption>
</figure>

1. **Without extended radio galaxies** — the same draw rendered strictly as single elliptical Gaussians.
2. **With extended radio galaxies** — the central host splits into a flat-spectrum core and steep-spectrum arms spanning about 42″, with an integrated flux of 336 mJy at 150 MHz. The generator preserves the host's integrated 1.4 GHz flux and position; neighbouring positions and fluxes stay the same (compact AGN also become sub-arcsecond or mas-scale cores, unresolved at this resolution).

### 2.7 What each population looks like

For a Gaussian source of FWHM $\theta_s$ observed with a Gaussian beam of FWHM $\theta_b$, the peak brightness as a fraction of the integrated flux is

$$
\frac{S_{\rm peak}}{S_{\rm int}} = \frac{\theta_b^2}{\theta_b^2 + \theta_s^2}.
$$

| Beam FWHM $\theta_b$ | 0.15″ | 0.25″ | 0.5″ | 1″ | 2″ | 6″ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Faint SFG ($\theta_s = 0.52''$, 10 µJy median) | 8% | 19% | 48% | 79% | 94% | 99% |
| Sub-arcsec compact AGN ($\theta_s = 0.25''$ median) | 26% | 50% | 80% | 94% | 98% | 100% |
| Mas-scale compact / flat AGN ($\theta_s \approx 0.003''\text{–}0.004''$) | 100% | 100% | 100% | 100% | 100% | 100% |

This, together with the spectra above, sets what you see in the preview:

| Population | Low frequency (~150 MHz) | 1.4 GHz | High frequency (5–10 GHz) |
| --- | --- | --- | --- |
| Star-forming galaxies | 4.8× brighter than at 1.4 GHz (for $\alpha = -0.7$). Point-like with arcsecond-scale or coarser beams; with international LOFAR baselines ($0.3''$) faint discs are partially resolved. | Unresolved at $\gtrsim 1.3''$; marginally resolved at $0.4''\text{–}0.8''$; heavily resolved at $0.15''$. | 0.41× at 5 GHz. Mostly resolved out at $0.1''\text{–}0.2''$ unless starburst-compact. |
| Compact steep AGN | 4.8× brighter at 150 MHz. Mas-scale cores stay unresolved even on LOFAR ILT ($0.3''$) and e-MERLIN; $0.25''$ systems stay partly detectable on sub-arcsec baselines. | Dominate sub-arcsecond and VLBI detections alongside flat cores. | 0.41× at 5 GHz; compact cores stay unresolved. |
| Flat-spectrum compact AGN | 1–2× brighter than at 1.4 GHz, so they fade relative to the steep population. | Mas-scale point-like cores; unresolved even on e-MERLIN and mostly unresolved on VLBI. | Stand out: little dimming and completely unresolved even at $0.1''$. |
| FR I | Arms dominate (core about 5%); inner jets and plumes merge at coarse resolution. | Point core about 21%; jets and plumes separable at arcsecond resolution for typical $D \approx 5\text{–}40''$. | Core carries 40–55% of the flux; outer plumes fade and are resolved out first. |
| FR II | Lobes dominate; the source can look double without a visible core. | Point core and compact hotspots ($\sim 0.05D$) survive at high resolution. | Core and hotspots stand out; diffuse lobes are hard to see at high resolution. |
| Bent tail | Long, bright, curved tails; larger angular scale ($k = 1.6$). | Curvature visible when $D$ spans several beams. | Steepest outer tails ($-1.10$) fade most. |

A Gaussian taper blends nearby components and raises the surface-brightness sensitivity to lobes and plumes. Finer resolution separates compact knots but lowers the peak of diffuse emission. How much total flux an observation recovers still depends on the short-baseline coverage; compare $D$ with the array's largest angular scale in the results panel.

### 2.8 Validation against e-MERGE and wide-field VLBI surveys

To verify that the angular-size model yields realistic detection counts across arcsecond, sub-arcsecond and milliarcsecond resolutions, the generator was tested directly against the **e-MERGE DR1** 1.51 GHz survey of GOODS-N ($15' \times 15'$ field; Muxlow et al. 2020, Table 3), the independent VLA GOODS-N catalogue of Owen (2018), the $0.2''$ MERLIN+VLA catalogue (Wrigley 2016; Radcliffe et al. 2018), and wide-field VLBI surveys (Deller & Middelberg 2014; Herrera Ruiz et al. 2017; Radcliffe et al. 2018). Each simulated image uses the survey field geometry, frequency, beam, central rms and primary-beam response (10-seed medians at the $1\,\mu$Jy floor):

| Benchmark | Beam & central rms | Threshold | Planner model | Published survey |
| --- | --- | --- | ---: | --- |
| e-MERGE DR1 VLA-only ($15' \times 15'$) | $1.68'' \times 1.48''$, $2.04\,\mu\mathrm{Jy}$ | $4.8\sigma$ | **782** | 848 (Muxlow et al. 2020) |
| Owen (2018) VLA ($r \le 9'$) | $1.60''$, $2.20\,\mu\mathrm{Jy}$ | $5.0\sigma$ | **783** | 795 (Owen 2018) |
| e-MERGE Combined Max-Sens ($15' \times 15'$) | $0.89'' \times 0.78''$, $1.71\,\mu\mathrm{Jy}$ | $4.8\sigma$ | **760** | 479/848 (56%) resolved; 35% unres (model: 42% $< 0.4''$) |
| e-MERGE Combined Max-Res ($15' \times 15'$) | $0.28'' \times 0.26''$, $1.17\,\mu\mathrm{Jy}$ | $5.0\sigma$ | **484** | — |
| e-MERGE e-MERLIN-only ($15' \times 15'$) | $0.31'' \times 0.21''$, $2.50\,\mu\mathrm{Jy}$ | $5.0\sigma$ | **204** (26% of VLA) | — (up from 37 / 6% before) |
| MERLIN+VLA GOODS-N ($18' \times 16'$) | $0.20''$, $3.30\,\mu\mathrm{Jy}$ | $6.0\sigma$ | **129** | 155 (Wrigley 2016; Radcliffe et al. 2018) |
| EVN GOODS-N VLBI ($r \le 7.5'$) | $15\,\mathrm{mas}$, $9.0\,\mu\mathrm{Jy}$ | $6.0\sigma$ | **17 / 89** (19.1%) | 24 / 94 (25.5%; Radcliffe et al. 2018) |
| VLBA-COSMOS (1.4 GHz) | $10\,\mathrm{mas}$, $10\,\mu\mathrm{Jy}$ | $5.5\sigma$ | **17.6%** | $20\% \pm 1\%$ (Herrera Ruiz et al. 2017) |
| mJIVE-20 (FIRST $> 1\,\mathrm{mJy}$) | $10\,\mathrm{mas}$, $1\,\mathrm{mJy}$ | $6.75\sigma$ | **27% PB / 33% on-axis** | ~20% det, 30–35% mas-dom (Deller & Middelberg 2014) |
| Lockman Hole 3 GHz ($3'' \to 0.66''$) | $0.66''$, $1.0\,\mu\mathrm{Jy}$ | $3\sigma$ match | **91.3%**, med $\phi = 0.39''$ | 92%, med $\phi = 0.3'' \pm 0.1''$ (Cotton et al. 2018) |

All counts agree with the published surveys well within a factor of 1.5 (most within 10–20%). Remaining differences (e.g. 782 vs 848 in e-MERGE VLA-only, or 17 vs 24 in EVN GOODS-N) are consistent with GOODS-N cosmic variance—including the known $z \approx 2$ proto-cluster overdensity noted by Radcliffe et al. (2018)—and the distinction between analytical Gaussian peak attenuation and image-plane `PyBDSF` wavelet extraction.

### 2.9 Why these choices

The generator is a fast planning prior, not a sky simulation. Its choices draw on the following simulations and surveys (as summarised in the generator's research note):

- **SDC1 / T-RECS.** T-RECS draws steep-spectrum radio AGN, flat-spectrum quasars and BL Lacs from evolving luminosity functions, and star-forming galaxies from the evolving star-formation rate. Radio-loud AGN dominate above about 1 mJy at 1.4 GHz. It projects intrinsic AGN sizes at $0$–$5^\circ$ for flat and $5$–$90^\circ$ for steep sources, separates FR I and FR II by a luminosity-dependent hotspot separation, and starts from spectral slopes of $-0.8$ (steep) and $-0.1$ (flat). SKA Science Data Challenge 1 rendered sources smaller than three pixels as Gaussians. For resolved sources it used exponential SFG discs, Gaussian-plus-point flat AGN, and real radio images rescaled, rotated and reflected for steep AGN (Bonaldi et al. 2019, 2021). The planner keeps the flux-dependent mix and the flat-core/steep-lobe contrast, and replaces luminosity functions and image templates with a few Gaussians.
- **VLA-COSMOS & Lockman Hole.** At the faint end of the 3 GHz survey, clean SFGs contribute about 60% and the two AGN host classes about 20% each (Smolčić et al. 2017). Multi-resolution 3 GHz size measurements find an overall median major-axis FWHM of $0.45''$, with clean SFGs at $\sim 0.55''\text{–}0.62''$ ($z \sim 1$), radio-excess AGN compact at $0.25''$ and non-radio-excess AGN at $0.45''$ (Bondi et al. 2018), consistent with Jiménez-Andrade et al. (2019; $R_{\rm eff} = 1.0\text{–}1.5\,\mathrm{kpc}$) and Cotton et al. (2018; circular FWHM $0.3'' \pm 0.1''$, 92% recovery at $0.66''$).
- **e-MERGE & wide-field VLBI.** Combining e-MERLIN and VLA at 1.5 GHz, Muxlow et al. (2020) detect 848 VLA sources in $15' \times 15'$, finding 56% resolved at $0.8''$ (median Petrosian radius $0.90''$, 6.7–7.7 kpc at $z = 1.08$) and 35% consistent with unresolved point sources; Lindroos et al. (2018) measure $R_e = 0.26''$ ($\mathrm{FWHM} \approx 0.63''$) by $uv$-stacking 1.4 GHz SFGs; and at 5.5 GHz Guidetti et al. (2017) find medians of $0.2''\text{–}0.3''$ for AGN and $0.8''$ for SFGs. Wide-field VLBI surveys at 1.4–1.6 GHz—mJIVE-20 (Deller & Middelberg 2014), VLBA-COSMOS (Herrera Ruiz et al. 2017) and EVN GOODS-N (Radcliffe et al. 2018)—consistently detect 20–25% of theoretically detectable sources on milliarcsecond scales, motivating the mas-scale flat AGN and 35% mas-scale core-dominated compact AGN subsets.
- **LoTSS.** Hardcastle et al. (2019) selected 23,344 radio-loud AGN in LoTSS DR1 at 144 MHz. Mingo et al. (2019) studied 5,805 extended systems, identifying 459 bent sources (7.9%), 1,256 clean FR I, 423 clean FR II and 427 hybrids, and discovered an abundant low-luminosity FR II population overlapping FR I in luminosity. The planner uses the ~8% bent fraction as a guide, assigns FR class independently of luminosity, and adopts a nearly balanced 45% FR I / 47% FR II / 8% bent planning prior so edge-brightened doubles and hotspots are well represented in high-resolution previews (since the raw 144 MHz clean-sample FR I excess reflects $6''$ beam blending of smaller FR IIs and low-frequency surface-brightness cuts).

### 2.10 Limitations

- **Not a real sky.** Positions are uniform (no clustering or large-scale structure), redshifts are zero, there are no Galactic foregrounds, and there is no lookup of known sources or A-team objects.
- **Counts.** The counts are truncated at 1 Jy. Below the faintest DEEP2 bin ($11.73\,\mu$Jy) they follow the $P(D)$ slope, and below the $1\,\mu$Jy floor nothing is drawn.
- **Selection frequency.** Galaxies are selected at 1.4 GHz at every observing frequency. A 150 MHz-selected survey would contain very steep sources below the 1.4 GHz limit, and a high-frequency survey would contain inverted-spectrum sources absent from the 1.4 GHz counts.
- **Spectra.** Every component is a single power law with no curvature, turnover, peaked-spectrum sources or variability.
- **Polarisation.** None: $Q = U = V = 0$ and no rotation measure.
- **Morphology.** Gaussians only, with no internal lobe structure, jet knots, filaments or host-galaxy star formation in AGN. FR class is independent of luminosity and environment, and sizes, shares and subclass fractions are illustrative priors (Section 2.5).
- **Sizes.** Angular sizes are anchored at 1.4 GHz and do not change with frequency: the ~15–30% growth of SFG sizes towards low frequency (cosmic-ray diffusion), the $\nu^{-1}$ AGN core shift and low-frequency scattering broadening of mas-scale cores are omitted. This matters only for VLBI-scale planning at the lowest or highest frequencies.
- **Edges.** The field boundary and flux floor apply to host centres and integrated fluxes. Arms can cross the field edge, and diffuse components can fall below the noise.
- **Demo models** are hand-built test objects. The FR II spectral index jumps from $+0.25$ to the steep jet/lobe values at the edge of the core region. The HI cube's barycentric frequencies are evaluated without a Doppler correction to the topocentric frame.

---

## References

- **Bonaldi, A., Bonato, M., Galluzzi, V., et al. (2019)**, *The Tiered Radio Extragalactic Continuum Simulation (T-RECS)*, MNRAS 482, 2. [doi:10.1093/mnras/sty2603](https://doi.org/10.1093/mnras/sty2603)
- **Bonaldi, A., An, T., Brüggen, M., et al. (2021)**, *Square Kilometre Array Science Data Challenge 1: analysis and results*, MNRAS 500, 3821. [doi:10.1093/mnras/staa3023](https://doi.org/10.1093/mnras/staa3023)
- **Bondi, M., Zamorani, G., Ciliegi, P., et al. (2018)**, *Linear radio size evolution of µJy populations*, A&A 618, L8. [doi:10.1051/0004-6361/201834243](https://doi.org/10.1051/0004-6361/201834243)
- **Cotton, W. D., Condon, J. J., Kellermann, K. I., et al. (2018)**, *The Angular Size Distribution of µJy Radio Sources*, ApJ 856, 67. [doi:10.3847/1538-4357/aaaec4](https://doi.org/10.3847/1538-4357/aaaec4)
- **Deller, A. T. & Middelberg, E. (2014)**, *mJIVE-20: a survey for compact mJy radio objects with the Very Long Baseline Array*, AJ 147, 14. [doi:10.1088/0004-6256/147/1/14](https://doi.org/10.1088/0004-6256/147/1/14)
- **Fanaroff, B. L. & Riley, J. M. (1974)**, *The morphology of extragalactic radio sources of high and low luminosity*, MNRAS 167, 31P. [doi:10.1093/mnras/167.1.31P](https://doi.org/10.1093/mnras/167.1.31P)
- **Guidetti, D., Bondi, M., Prandoni, I., et al. (2017)**, *The eMERGE Survey – I: Very Large Array 5.5 GHz observations of the GOODS-North Field*, MNRAS 471, 210. [doi:10.1093/mnras/stx1162](https://doi.org/10.1093/mnras/stx1162)
- **Hardcastle, M. J., Williams, W. L., Best, P. N., et al. (2019)**, *Radio-loud AGN in the first LoTSS data release: the lifetimes and environmental impact of jet-driven sources*, A&A 622, A12. [doi:10.1051/0004-6361/201833893](https://doi.org/10.1051/0004-6361/201833893)
- **Herrera Ruiz, N., Middelberg, E., Deller, A., et al. (2017)**, *The faint radio sky: VLBA observations of the COSMOS field*, A&A 607, A132. [doi:10.1051/0004-6361/201731163](https://doi.org/10.1051/0004-6361/201731163)
- **Jiménez-Andrade, E. F., Magnelli, B., Karim, A., et al. (2019)**, *Radio continuum size evolution of star-forming galaxies over $0.35 < z < 2.25$*, A&A 625, A114. [doi:10.1051/0004-6361/201935178](https://doi.org/10.1051/0004-6361/201935178)
- **Lindroos, L., Knudsen, K. K., Stanley, F., et al. (2018)**, *Measuring size evolution of distant, faint galaxies in the radio regime*, MNRAS 476, 3544. [doi:10.1093/mnras/sty426](https://doi.org/10.1093/mnras/sty426)
- **Matthews, A. M., Condon, J. J., Cotton, W. D. & Mauch, T. (2021)**, *Source Counts Spanning Eight Decades of Flux Density at 1.4 GHz*, ApJ 909, 193. [doi:10.3847/1538-4357/abdd37](https://doi.org/10.3847/1538-4357/abdd37)
- **Mauch, T., Cotton, W. D., Condon, J. J., et al. (2020)**, *The 1.28 GHz MeerKAT DEEP2 Image*, ApJ 888, 61. [doi:10.3847/1538-4357/ab5d2d](https://doi.org/10.3847/1538-4357/ab5d2d)
- **Mingo, B., Croston, J. H., Hardcastle, M. J., et al. (2019)**, *Revisiting the Fanaroff–Riley dichotomy and radio-galaxy morphology with the LOFAR Two-Metre Sky Survey (LoTSS)*, MNRAS 488, 2701. [doi:10.1093/mnras/stz1901](https://doi.org/10.1093/mnras/stz1901)
- **Muxlow, T. W. B., Richards, A. M. S., Garrington, S. T., et al. (2005)**, *High-resolution studies of radio sources in the Hubble Deep and Flanking Fields*, MNRAS 358, 1159. [doi:10.1111/j.1365-2966.2005.08824.x](https://doi.org/10.1111/j.1365-2966.2005.08824.x)
- **Muxlow, T. W. B., Thomson, A. P., Radcliffe, J. F., et al. (2020)**, *The e-MERGE Survey (e-MERLIN Galaxy Evolution Survey): overview and survey description*, MNRAS 495, 1188. [doi:10.1093/mnras/staa1279](https://doi.org/10.1093/mnras/staa1279)
- **Owen, F. N. (2018)**, *Deep JVLA Imaging of GOODS-N at 20 cm*, ApJS 235, 34. [doi:10.3847/1538-4365/aab4a1](https://doi.org/10.3847/1538-4365/aab4a1)
- **Radcliffe, J. F., Garrett, M. A., Muxlow, T. W. B., et al. (2018)**, *Nowhere to Hide: Radio-faint AGN in the GOODS-N field. I. Initial catalogue and radio properties*, A&A 619, A48. [doi:10.1051/0004-6361/201833399](https://doi.org/10.1051/0004-6361/201833399)
- **SKA Observatory**, *SKA Data Challenges: data description*, SKA-TEL-SKO-0001001, §3. [PDF](https://www.skao.int/sites/default/files/documents/SKA-TEL-SKO-0001001-SKA_DataChallengesDataDescription-signed.pdf)
- **Smolčić, V., Delvecchio, I., Zamorani, G., et al. (2017)**, *The VLA-COSMOS 3 GHz Large Project: Multiwavelength counterparts and the composition of the faint radio population*, A&A 602, A2. [doi:10.1051/0004-6361/201630223](https://doi.org/10.1051/0004-6361/201630223)
- **Windhorst, R. A., Mathis, D. & Neuschaefer, L. (1990)**, *The Evolution of Weak Radio Galaxies at Radio and Optical Wavelengths*, in *Evolution of the Universe of Galaxies*, ASP Conf. Ser. 10, 389. [ADS](https://ui.adsabs.harvard.edu/abs/1990ASPC...10..389W)
- **Wrigley, N. H. (2016)**, *Deep Observations of the GOODS-North Field from the eMERGE Survey*, PhD thesis, University of Manchester.
