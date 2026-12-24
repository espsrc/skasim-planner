# Diagnostics & Checks

`skasim-planner` continuously validates your configuration against SKASim rules and physical observing limits. Checks appear in two places:

- The **Checks** section inside the right-hand **Results** column (filterable by **All**, **Errors**, **Warnings**, **Info**).
- The colour-coded **Checks chip** in the top header (green `Checks OK`, amber `N warnings`, or red `N errors`). Clicking it scrolls to **Checks** when the Results column is open, or opens a popover when collapsed.

Clicking any check row that targets a specific setting **jumps directly to that section and focuses the field**.

---

## Severity levels

| Severity | Meaning |
| --- | --- |
| **Error** (red) | Invalid configuration that prevents estimation or will fail in SKASim (e.g. target never rises, image exceeds `16,384 px`, malformed WSClean flag, missing required `sefd_file`). |
| **Warning** (amber) | Valid configuration with a physical limitation, imaging trade-off, or SKASim behavioural caveat you should review before running. |
| **Info** (blue) | Non-blocking context: implicit SKASim WSClean defaults, converted CSV catalogues, custom dump times, or planner-only station subsets. |

---

## Reference of diagnostic checks

### Track, elevation & timing

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `never_rises` | Error | Target transit elevation $90^\circ - \lvert\phi - \delta_0\rvert \le 0^\circ$ from the array site: no observable time, so the estimates stop with this message. Choose a reachable declination or another observatory. |
| `track_below_min_elevation` | Error | The target rises, but the whole track is below **Min elevation (°)**: no observable time. Lower the limit below the transit elevation, centre the track on transit, or pick a **Start time (UTC)** when the target is up. |
| `low_elevation` | Warning | Part of the track falls below **Min elevation (°)** (default `15°`). The planner excludes that time from every estimate (uv coverage, PSF, noise, preview) and reports the on-source time and the longest time per day above the limit. Shorten the track or adjust **Start time (UTC)** to keep the target up. |
| `skasim_low_elevation_dumps` | Warning (SKASim runtime) | Part of the track is below the minimum elevation. SKASim simulates every dump, so its images would include those dumps unless they are flagged before imaging. |
| `centred_track` | Warning | Without `observation.start_time`, the planner centres the track on transit. Set an explicit UTC **Start time** in **Beam & track** to choose the track start. |
| `custom_dump_time` | Info | `Dump τ` is outside `[7.5, 8.5] s`; the dump time differs from the default `8.0 s`. |
| `short_observation` | Warning | Observation duration $T < \tau$ (yields only 1 dump). |

### Frequency, receivers & SEFD

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `receiver_band_straddle` | Warning | The observed band does not fit in one receiver band of the telescope. Narrow $B$ or shift $\nu_{\mathrm{center}}$ into a single band. |
| `outside_receiver_bands` | Warning | The telescope has no receiver at the observed frequencies. The message lists its bands. |
| `sefd_band_mismatch` | Warning | Selected `sefd_file` belongs to a different band than $\nu_{\mathrm{center}}$ (loaded verbatim to match SKASim). Pick the matching band SEFD or regenerate one. |
| `missing_sefd_file` | Error | Local `sefd_file` path does not exist on disk (for observatories without a bundled SEFD table, switch to **OSKAR visibility noise range** or provide a valid JSON file). |
| `generated_sefd_file` | Info | SKASim has no SEFD table for this SKA array and band (for example MID AA2). The run bundle contains the planner's own estimate under that name. |
| `sefd_file_not_read` | Warning | A shared server does not read SEFD files by path. The table is not used and not bundled, so the sensitivity is not the one your table gives. |
| `no_noise` | Warning | No thermal noise is configured: SKASim simulates noiseless visibilities, and the planner shows no sensitivity. For **LOFAR**, **ATCA**, **ALMA**, **CARMA** and **SMA**, which have no SEFD table, give a station SEFD table or a noise level per visibility. |
| `fixed_visibility_noise` | Info | The noise is a fixed level per visibility. It does not follow the channel width or the dump time, so check that it suits them. |
| `external_paths_unchecked` | Info | Server is running with local path checks disabled (`--disable-local-paths` or non-loopback host); local file paths are not verified on disk. |

### Imaging geometry, weighting & WSClean flags

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| Under-sampled / over-sampled cell | Warning | $\theta_{\mathrm{ref}} / \mathrm{cell} < 3$ (under-sampled; use **Imaging passes → Fix (Cell = PSF/5)**) or $> 10$ (over-sampled). |
| `nyquist_dropped_visibilities` | Warning | More than `5%` of effective visibility weight falls beyond image pixel Nyquist $u_{\lim} = 1/(2\Delta)$ after taper/uv cuts, inflating thermal noise by $1/\sqrt{1 - f_{\mathrm{drop}}}$. Reduce cell size or raise pixel count. |
| `managed_wsclean_flag` | Warning | A flag is not used because SKASim adds its own value after it: `-size`, `-scale`, or `-name` in the extra flags, or any managed flag (such as `-weight` or `-niter`) inside `wsclean_command`. Use the imaging fields instead. |
| `wsclean_flags_not_in_estimates` | Warning | The extra flags or `wsclean_command` contain WSClean flags that the estimates do not include, or that WSClean does not know. |
| `unsupported_wsclean_weight` | Warning | `-weight` asks for something other than `briggs <R>`. SKASim always runs Briggs weighting, so the estimates use the pass `robust`. |
| `invalid_wsclean_flag` | Error | Unparseable flag or invalid value (e.g. non-numeric angle or `-primary-beam-limit` outside `(0, 1)`). |
| `ignored_wsclean_flags` | Warning | WSClean flags were provided on an `oskar-dirty` pass, which ignores them. |
| `wsclean_taper` / `mapped_wsclean_fields` | Info | Confirms that `-taper-gaussian` or structured flags (`-mgain`, `-auto-threshold`, `-auto-mask`, `-padding`, `-j`, `-multiscale-scales`) are mapped into planner calculations and SKASim fields. |
| `wsclean_defaults` | Info | Lists implicit flags SKASim adds automatically (`-local-rms`, `-join-channels`, `-multiscale`, `-auto-threshold 0.3`, `-auto-mask 3.0`). |

### Primary beam, smearing, sky models & fidelity

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `primary_beam_extrapolation` | Warning | At least one channel lies outside the active station model's validated frequency range (or inside a VLA/ATCA inter-band gap). |
| `widened_simulation_beam` | Warning | In **SKASim parity** mode, an imaging pass requests a FoV wider than $1.25\,\lambda/D$, causing SKASim to artificially widen its simulation primary beam. |
| `smearing` | Warning | Bandwidth or time-average peak retention drops below `95%` at the PB half-power radius or an imaging-pass edge. Narrow channel width $\Delta\nu$ (more channels) or shorten dump time $\tau$. |
| `shadowing` | Warning | Projected baseline shadowing fraction exceeds `0.1%` (`0.001`). |
| `outside_sources` | Info / Warning | Reports catalogue sources outside the imaged FoV and the brightest apparent flux (escalates to Warning when brightest outside source $\ge 1000\,\sigma$). |
| `cube_outside_band` | Error / Warning | Error: the spectral cube does not overlap the observing band, and SKASim stops on it. Warning: part of it lies outside the band (by more than $1\%$ of $B$) and is not simulated. Use **Spectral setup → Line → Match cube**. |
| `demo_left_out` | Info | A demo model has no emission in the observing band (the HI disc outside 1391–1395 MHz). It is left out of the estimates and of the exported config, because SKASim stops on a cube outside the band. |
| `cube_specsys_topocentric` | Warning | Input cube uses a non-`TOPOCENT` spectral frame (`BARYCENT`, `LSRK`); no Doppler conversion is applied. |
| `multiple_component_models` | Info | More than one component catalogue is active. SKASim accepts one `component_sky_model`, so the export merges them into `models/combined_catalogue.json` (with **Merge component catalogues** off, the export is refused). |
| `image_converted` | Info | The planner converted the image to Jy/pixel, or SKASim cannot read it in this form (axes of length 1, an image in a FITS extension, a compressed image, a CASA cube). Exports and the run bundle contain a new FITS file. |
| `skasim_cannot_read` | Error | The config names a file that the planner can read but SKASim cannot. Load it under **Sky models** and export a run bundle. |
| `csv_converted` | Info | SKASim cannot read this catalogue file (CSV, TXT, or a JSON object around the source list). Exports and the run bundle contain the same sources as SKASim JSON. |
| `large_measurement_set` | Warning | Estimated uncompressed CASA Measurement Set exceeds `200 GB`. |
| `low_ionosphere` | Warning | SKA-LOW observation with $\nu < 200\,\mathrm{MHz}$ and $B_{\max} > 10\,\mathrm{km}$; ionospheric phase screens require full simulation. |
| `wideband_mfs` | Warning | Continuum fractional bandwidth $B/\nu > 25\%$; wide-band spectral-PSF sidelobes require full MFS simulation. |
