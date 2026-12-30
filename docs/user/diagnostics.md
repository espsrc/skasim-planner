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

### Telescope & phase centre

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `unsupported_telescope` | Error | The planner does not know this telescope name. Choose one of the list, or add its `.tm` layout with `--tm-dir`. |
| `unexpected_telescope_version` | Error | The telescope has no such configuration. The message lists the accepted ones. |
| `incorrect_telescope_version` | Warning | An SKA array is given with another version than the one of its layout. Use the version in the message. |
| `skasim_no_layout` | Warning (SKASim runtime) | SKASim cannot simulate this telescope yet (**e-MERLIN**): Karabo has no station layout for it. The estimates use the planner's own layout. |
| `skasim_other_layout` | Warning (SKASim runtime) | SKASim would simulate another station layout than the one used here (**LOFAR**). The exported config names no configuration, because Karabo refuses it. |
| `legacy_low_site` | Warning | The old `SKA1LOW` layout has its site at longitude 0°, latitude −50°, so elevations and tracks are not those of the real telescope. Choose an `SKA-LOW` assembly. |
| `flagged_stations` | Info | Some stations are flagged. SKASim simulates the full array unless its `.tm` layout is modified. |
| `band_excludes_meerkat` | Info | The MeerKAT dishes of SKA-MID have no receiver in this band and are left out. |
| `band_excludes_ca06` | Info | ATCA antenna CA06 has no 3mm receiver and is left out of planner estimates (exported 6-antenna SEFD tables assign CA06 `1e12` Jy). |
| `emerlin_kband_antennas` | Info | Defford and Lovell have no K-band receiver. Exclude them in **Array & PSF**. |
| `lofar_lba_aperture` | Info | Below 100 MHz the station positions still come from the LOFAR HBA layout, with the beam of the LBA stations. |
| `skasim_phase_center` | Warning (SKASim runtime) | The plan has no phase centre, and SKASim would point somewhere else than the planner: it averages the RA of the catalogue as plain numbers, which fails across RA 0h. Set the **Phase centre**. |
| `preview_phase_center` | Info | The plan has no phase centre and no sky model to take it from. The preview uses the demo field. |
| `numeric_center_ra_hours` | Info | A phase centre written as two plain numbers: SKASim reads the first one as hours of RA, not degrees. |

### Track, elevation & timing

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `never_rises` | Error | Target transit elevation $90^\circ - \lvert\phi - \delta_0\rvert \le 0^\circ$ from the array site: no observable time, so the estimates stop with this message. Choose a reachable declination or another observatory. |
| `track_below_min_elevation` | Error | The target rises, but the whole track is below **Min elevation (°)**: no observable time. Lower the limit below the transit elevation, centre the track on transit, or pick a **Start time (UTC)** when the target is up. |
| `low_elevation` | Warning | Part of the track falls below **Min elevation (°)** (default `15°`). The planner excludes that time from every estimate (uv coverage, PSF, noise, preview) and reports the on-source time and the longest time per day above the limit. Shorten the track or adjust **Start time (UTC)** to keep the target up. |
| `skasim_low_elevation_dumps` | Warning (SKASim runtime) | Part of the track is below the minimum elevation. SKASim simulates every dump, so its images would include those dumps unless they are flagged before imaging. |
| `centred_track` | Warning | Without `observation.start_time`, the planner centres the track on transit. Set an explicit UTC **Start time** in **Beam & track** to choose the track start. |
| `custom_dump_time` | Info | `Dump τ` is outside `[7.5, 8.5] s`; the dump time differs from the default `8.0 s`. |
| `legacy_half_channel_offset` | Info | The channel centres are shifted down by half a channel, as older SKASim versions did. |
| `ignored_integration_time` | Warning | The opened config has `observation.integration_time_s`, which SKASim does not accept. The planner uses it as **Dump τ** and leaves it out of the exported config. |
| `short_observation` | Warning | Observation duration $T < \tau$ (yields only 1 dump). |

### Frequency, receivers & SEFD

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `receiver_band_straddle` | Warning | The observed band does not fit in one receiver band of the telescope. Narrow $B$ or shift $\nu_{\mathrm{center}}$ into a single band. |
| `outside_receiver_bands` | Warning | The telescope has no receiver at the observed frequencies. The message lists its bands. |
| `band_outside_coverage` | Error | The observing band goes beyond the frequencies the telescope can observe. Change the centre frequency or the bandwidth. |
| `placeholder_sefd` | Info | The sensitivity uses a Placeholder SEFD, for example an L-band value at another band. Give your own `sefd_file` for a proposal. |
| `low_flat_noise` | Info | SKASim's table for SKA-LOW has one value for all frequencies (200 MHz). The planner's sensitivity uses the frequency-dependent model named in the message. |
| `sefd_layout_mismatch` | Error | The chosen SKASim table is for another array: the number or order of its stations does not fit. |
| `invalid_noise_rms` | Error | The noise per visibility must be a positive number. |
| `oskar_noise` | Info | OSKAR's telescope model sets the noise, which the planner cannot predict. |
| `band5_oskar_dirty` | Warning | In Bands 5a and 5b the MeerKAT dishes only have a very high SEFD. The **OSKAR dirty** imager does not use those weights, so the image contains their noise. Use **WSClean**. |
| `atca_3mm_oskar_dirty` | Warning | ATCA 3mm assigns `1e12` Jy to CA06 (no 3mm receiver). The **OSKAR dirty** imager does not apply the post-simulation injection weights, so the image contains CA06 noise. Use **WSClean**. |
| `sefd_band_mismatch` | Warning | Selected `sefd_file` belongs to a different band than $\nu_{\mathrm{center}}$ (loaded verbatim to match SKASim). Pick the matching band SEFD or regenerate one. |
| `missing_sefd_file` | Error | Local `sefd_file` path does not exist on disk (for observatories without a bundled SEFD table, switch to **OSKAR visibility noise range** or provide a valid JSON file). |
| `generated_sefd_file` | Info | SKASim has no SEFD table for this SKA array and band (for example MID AA2). The run bundle contains the planner's own estimate under that name. |
| `sefd_file_not_read` | Warning | A shared server does not read SEFD files by path. The table is not used and not bundled, so the sensitivity is not the one your table gives. |
| `no_noise` | Warning | No thermal noise is configured: SKASim simulates noiseless visibilities, and the planner shows no sensitivity. For custom arrays without a bundled or literature SEFD table, give a station SEFD table or a noise level per visibility. |
| `fixed_visibility_noise` | Info | The noise is a fixed level per visibility. It does not follow the channel width or the dump time, so check that it suits them. |
| `external_paths_unchecked` | Info | Server is running with local path checks disabled (`--disable-local-paths` or non-loopback host); local file paths are not verified on disk. |

### Imaging geometry, weighting & WSClean flags

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `image_geometry` | Error / Warning | Error: field, pixels and cell do not agree, or the image is larger than SKASim allows. Warning: $\theta_{\mathrm{ref}} / \mathrm{cell} < 3$ (under-sampled; use **Imaging passes → Fix (Cell = PSF/5)**) or $> 10$ (over-sampled). |
| `ignored_robust` | Info | The **OSKAR dirty** imager ignores robust and uses natural weighting. |
| `nyquist_dropped_visibilities` | Warning | More than `5%` of effective visibility weight falls beyond image pixel Nyquist $u_{\lim} = 1/(2\Delta)$ after taper/uv cuts, inflating thermal noise by $1/\sqrt{1 - f_{\mathrm{drop}}}$. Reduce cell size or raise pixel count. |
| `managed_wsclean_flag` | Warning | A flag is not used because SKASim adds its own value after it: `-size`, `-scale`, or `-name` in the extra flags, or any managed flag (such as `-weight` or `-niter`) inside `wsclean_command`. Use the imaging fields instead. |
| `wsclean_flags_not_in_estimates` | Warning | The extra flags or `wsclean_command` contain WSClean flags that the estimates do not include, or that WSClean does not know. |
| `unsupported_wsclean_weight` | Warning | `-weight` asks for something other than `briggs <R>`. SKASim always runs Briggs weighting, so the estimates use the pass `robust`. |
| `invalid_wsclean_flag` | Error | Unparseable flag or invalid value (e.g. non-numeric angle or `-primary-beam-limit` outside `(0, 1)`). |
| `ignored_wsclean_flags` | Warning | WSClean flags were provided on an `oskar-dirty` pass, which ignores them. |
| `wsclean_taper` / `mapped_wsclean_fields` | Info | Confirms that `-taper-gaussian` or structured flags (`-mgain`, `-auto-threshold`, `-auto-mask`, `-padding`, `-j`, `-multiscale-scales`) are mapped into planner calculations and SKASim fields. |
| `wsclean_defaults` | Info | Lists implicit flags SKASim adds automatically (`-local-rms`, `-join-channels`, `-multiscale`, `-auto-threshold 0.3`, `-auto-mask 3.0`). |
| `cube_disables_multiscale` | Warning | `multiscale` or `multiscale_scales` was set on a cube-mode WSClean pass, but SKASim 0.5 forces `multiscale=False` and drops `multiscale_scales` when `spectral_mode="cube"`. |

### Primary beam, smearing, sky models & fidelity

| Code | Severity | Meaning & how to resolve |
| --- | --- | --- |
| `primary_beam_extrapolation` | Warning | At least one channel lies outside the active station model's validated frequency range (or inside a VLA/ATCA inter-band gap). |
| `widened_simulation_beam` | Warning (SKASim runtime) | An imaging pass is wider than $1.25\,\lambda/D$, and SKASim then widens the primary beam of its simulation to that field. The estimates include this only in **SKASim parity** mode; with the **physical** beam the simulated image will differ from them. |
| `smearing` | Warning | Bandwidth or time-average peak retention drops below `95%` at the PB half-power radius or an imaging-pass edge. Narrow channel width $\Delta\nu$ (more channels) or shorten dump time $\tau$. |
| `shadowing` | Warning | Projected baseline shadowing fraction exceeds `0.1%` (`0.001`). |
| `outside_sources` | Info / Warning | Reports catalogue sources outside the imaged FoV and the brightest apparent flux (escalates to Warning when brightest outside source $\ge 1000\,\sigma$). |
| `missing_model_file` | Error | The config names a sky model file that does not exist. Load it under **Sky models**. |
| `model_load_error` | Error | The file exists but cannot be read. The message gives the reason. |
| `image_bunit` | Error | The image has no unit that can be converted to Jy/pixel. Set `BUNIT` in the file. |
| `non_square_image` | Warning | The image is not square, and SKASim predicts from a square one. |
| `missing_alpha`, `alpha_bunit`, `alpha_shape`, `alpha_wcs` | Error | The spectral-index map is missing, has a unit, or does not have the same size and coordinates as the image. |
| `unsupported_stokes` | Warning | SKASim predicts only Stokes I from images. Use a component catalogue for polarised sources. |
| `model_footprint` | Error | Part of the image is more than 90° from the phase centre. |
| `model_beyond_field` | Warning (SKASim runtime) | The model reaches beyond the field that SKASim simulates. |
| `model_beyond_half_power` | Info | The model reaches beyond the half-power radius of the primary beam. |
| `model_frequency_extrapolation` | Warning | The fluxes are given at a frequency more than a factor of two away from the observed one. |
| `wideband_linear_taylor` | Warning (SKASim runtime) | SKASim uses a straight line for the spectrum of image + spectral-index models. In a wide band, or far from the reference frequency, the fluxes differ from the power law. |
| `cube_velocity_axis` | Error | The cube has a velocity axis. SKASim needs frequency: convert the cube first. |
| `cube_spatial_size` | Error | The cube has fewer than 64 pixels on a side, SKASim's minimum. |
| `cube_channel_smoothing` | Warning | The observed channels are wider than those of the cube, so the line is smoothed. |
| `ignored_cube_field` | Info | SKASim takes this value from the header of the cube, not from the config. |
| `legacy_sky_field` | Info | The config uses an old name for a sky model. The message gives the new one. |
| `deprecated_casa_ft` | Warning | The config asks for CASA `ft` to add the model, which SKASim has deprecated. |
| `default_point_source` | Info | The config has no sky model. SKASim then simulates one 10 Jy source. |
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
