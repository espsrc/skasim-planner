# What's New

Summary of recent feature milestones, physics improvements, and performance work in `skasim-planner`.

---

## Recent highlights

### Fixes from the December 2026 audit

- **Start times no longer expire:** A UTC start time is accepted whatever its date. Astropy's age limit on its packaged Earth-rotation table used to reject every date more than a few weeks after that package's release.
- **Run bundle with a CSV or TXT catalogue:** The bundle now contains the catalogue as SKASim JSON. It used to fail (upload) or point to a file that did not exist (server path) when that was the only catalogue.
- **Clear messages for files that cannot be read:** Damaged, truncated or unsupported sky-model files (a web page saved as `.fits`, a PNG, a VOTable, a DS9 region file) now get a message that names the file instead of "Internal Server Error". Messages no longer show raw pydantic or Python text.
- **`serve` checks its port first:** `listening on …` is printed, and the browser opened, only once the port is open; a port already in use gives a clear error. `--host ::1` works, also without `--port`.
- **`skasim-planner estimate` reports failed checks** (for example a missing sky-model file) on standard error.
- **No leftover numbers after a failed estimate:** When a plan cannot be computed, the results, plots and checks are cleared and say why, and the header shows **Not updated**. The numbers of the previous plan used to stay on screen under the new telescope's name, marked "Up to date". If the server stops answering, the message says so and offers **Try again**.
- **No made-up sensitivity:** LOFAR, ATCA, ALMA, CARMA and SMA have no noise data in SKASim. The planner used to assume 0.2 Jy per visibility for all of them, which made LOFAR look about eight times too sensitive. Their rms now shows `—` until you give a station SEFD table or a noise level per visibility, and a check says so. A level per visibility gets its own note and formula, and a noiseless plan shows `—` instead of 0 Jy/beam.
- **Sky models no longer vanish when the server session ends:** results and exports used to go on without them. The planner now rebuilds the demo, background and builder models, and names the uploaded files to load again. On your own machine sessions no longer expire (`--session-ttl`).
- **Importing a config no longer loses sky models without a word:** a config with an unknown telescope is refused and leaves the current models alone, and files that cannot be loaded are named with the reason.
- **Uploaded catalogues keep their file name** in the model list, without an internal prefix.
- **Run bundles contain the noise table (SEFD):** SKASim refused to load a bundle with thermal noise from the bundle's own folder, because the table was not in it. Custom tables and the planner's own tables (MID AA2, for example) are included too, and a table that cannot be read is reported.
- **Images in Jy/beam are converted to Jy/pixel:** they were used as if they were in Jy/pixel, which made the flux too high by the beam area in pixels. Files whose flux scale is unknown are refused. Exports now contain a FITS file that SKASim can read for converted images, images with extra axes, compressed images, images in a FITS extension, and CASA cubes.
- **Adding several files at once reports every file that failed,** by name. Only the last error used to be shown.
- **A session file keeps the moved position of uploaded and server-path sky models.** Add the file again after opening the session and it returns to its saved position and on/off state.
- **New option `--max-sessions`** for servers with many visitors (default 64, as before).
- **The estimates use the weighting SKASim runs.** `-weight natural` and `-weight uniform` changed the planner's numbers although SKASim always runs Briggs weighting; now the pass's robust value applies and Checks says so (use `-weight briggs 5` for natural weighting). Flags such as `-weight` or `-niter` inside an imported `wsclean_command`, which SKASim overrides, no longer change the plan either.
- **Checks lists the WSClean flags that the estimates do not include,** such as `-super-weight` or a misspelt flag. The double-dash forms (`--weight`) are read like the single-dash ones.
- **The smearing table shows the image edge of the active pass only.** The rows of the other passes were computed with the active pass's beam: the same edge read 61.7 % or 5.4 % depending on which pass was active.
- **Time for rms gives a plan that reaches the target.** It repeats the calculation with the weighting of the new track (the result used to miss the target by 9 % for a 39 h VLA-A track), and when 30 days are not enough it says which rms they give.
- **Real dish sizes for shadowing and on screen.** ALMA was treated as 25 m dishes (12 m), SMA as 6.5 m (6 m) and every CARMA dish as 10.4 m (nine are 6.1 m), which raised false shadowing warnings. SKA-LOW and LOFAR stations no longer count as shadowed: they lie flat on the ground. The simulated field and the default FoV keep SKASim's own diameters, now also for LOFAR (25 m), as a comparison with SKASim's code checks.
- **Receiver bands are checked for every telescope,** not only SKA-MID: VLA at 700 MHz or across L and S band, or MeerKAT with 2 GHz of bandwidth, now give a warning with the available bands.
- Beam and noise with Briggs weighting now follow WSClean's own weight grid: every channel, its cell size and its weight rank filter. They agree with WSClean 3.7 within 1% on five arrays; before, the beam was up to 10% and the noise up to 15% off. Cube passes use per-channel weights.
- Config editor: edits that are not applied yet survive a change of tab, and Apply keeps what was changed in the setup panel in the meantime.
- Spectrum: a click on empty space in the upper plot no longer retunes the observation. Drag the observed band, or click a receiver band.
- SEFD file: applied with Enter or on leaving the field. An empty field goes back to the telescope's own table instead of switching the noise off, and a path entered for a telescope without noise data turns the noise on.
- Spectrum: the 5σ line is always inside the plots.
- Phase centre: pressing Enter on an unknown name now looks it up online (CDS Sesame), as the docs said. Nothing is sent at any other time.
- When the first load fails, the page says so and offers "Try again".
- The keys `+`, `-`, `0` and `d` act only while the Sky tab is open.
- The light or dark theme is remembered.
- The SKA-LOW quick setup uses the Braun (2019) SEFD, the documented default, like the SKA-LOW button (10.1 instead of 9.21 µJy/beam).
- Quick setups no longer bring back demo models that were deleted or switched off.
- A spectral cube that is only partly outside the band gives a warning instead of an error: SKASim simulates the part inside and stops only when there is none.
- The demo HI galaxy is left out of plans outside its frequency range (with a note), instead of raising an error and making the exported config fail in SKASim.
- Checks lists errors first, then warnings, then information.
- The image-sampling check explains its number: SKASim compares the pixel with λ/Bmax, and the check now also gives the pixels across the fitted beam. It is only a note when that beam is well sampled.
- Beam & track: plain names in the smearing table and checks, and a UTC start time written as `YYYY-MM-DD HH:MM` whatever the language of the browser.
- The legend of the elevation plot no longer hides the track, and the primary-beam label no longer covers the N/E compass.
- A title written by the planner follows the telescope ("ALMA cycle11.1 plan"); a title you wrote stays.
- Array & PSF: the Briggs slider is disabled for OSKAR dirty passes, which always use natural weighting.
- No more numbers like "1.1719e+5 kHz", "1.00e+3 nJy" or "09h59m60.0s".
- Frequency, bandwidth and channel-width fields accept a unit ("1.4 GHz"). Text that is not a number is refused with a message instead of being dropped silently.
- Realistic smearing is much faster for resolved sources: 400 sources of 6″ × 3″ took 4 s on an idle machine and 33 s on a busy one, and now take 0.6 s; the preview changes by less than 0.02 % of the peak.
- Realistic smearing: the transformed sources are kept, so a new image of the same field (another noise seed, robust or colour scale) skips that step.
- Requests that the browser has already replaced are skipped when they are still waiting; the server never noticed them before.
- A preview that the browser replaces while it is being computed stops soon after, instead of delaying the next one.
- The plan survives a reload of the page, and a new visit offers the last plan.
- After a change of telescope or configuration, a note offers to fit the image to the new primary beam and resolution when it no longer suits them.
- Imaging passes can be renamed and duplicated.
- When the target is too low for the telescope, the message offers a declination it can see or a lower elevation limit.
- In windows of 1,080 px or less the view stays next to the setup panel instead of a full page below it.
- The file pickers and the station map can be used with the keyboard, and the images and remaining controls have names for screen readers.
- Exported LOFAR configs no longer name a configuration that SKASim refuses, and checks say when SKASim would use another station layout (LOFAR) or has none (e-MERLIN).
- A check warns when the plan has no phase centre and SKASim would point somewhere else, as it does for catalogues on both sides of RA 0h.
- JSON catalogues with one source per line, which SKASim accepts, can be loaded.

### Robustness

- **Planner sessions keep the display and sky models:** **Save session** now writes format version 2: besides the plan and station flags, the active tab, the whole sky-preview display (view, PB correction and cutoff, channel, resolution, zoom and pan, noise seed, residuals, smearing, calibration errors and their parameters, colour scale, overlays, contours, flux unit), the selected line, the Spectrum and Array & PSF view settings, the Setup panel form values, and a recipe for the sky models (demos with their moves and on/off state, builder catalogues, the synthetic background regenerated identically from its seed and centre). Uploaded and server-path models are saved by name, and a banner lists the ones to add again. Version 1 files still open. The Sky flux unit, **Show OH lines** and the Array & PSF zooms now also survive tab switches.
- **Hardening from the audit:** `import skasim_planner.skasim_adapter` and `skasim-planner validate` work in a fresh interpreter (projection helpers moved to `skasim_planner.projection`). Deeply nested or over-16 MiB import JSON, non-finite `robust`, and out-of-range `center_ra_deg` now return `422`; oversized uploads are refused with `413` from `Content-Length` before the body is read; unknown session IDs are replaced by a server-issued one instead of being adopted.

### Observation time

- **Minimum elevation excludes low-elevation time:** Track time below **Min elevation** (default `15°`, now also in **Observation time**; API `min_el_deg`, CLI `--min-el`) no longer adds uv coverage, PSF sharpness or sensitivity. The uv plot, weighting, PSF, noise (on-source time), smearing, sky preview, residuals, calibration errors and the aperture-array beam all use only the time above the limit; a 24 h SKA-MID track at Dec −30° now matches an 11.9 h centred track. The Beam & track plot draws the excluded part dashed, **Time for rms** solves for on-source time, and a track entirely below the limit stops with a clear error. The exported config is unchanged.

### Sky models & synthetic background

- **Demo field at the phase centre:** One-click **Add demo field** control in **Target & sky models** placing the three built-in demo models (FR II radio galaxy, field component catalogue, and HI disc galaxy) at the current phase centre (or the centre of the loaded non-demo models; RA 150°, Dec −30° when neither is set). To put it elsewhere, change the phase centre and add it again.
- **One-click synthetic background sources:** Generates a deterministic extragalactic radio source catalogue around the active phase centre using Matthews et al. (2021) 1.4 GHz source counts, literature-based elliptical Gaussian sizes (sub-arcsecond star-forming galaxies, compact and mas-scale AGN cores; validated against e-MERGE), configurable field diameter (`10%`–`200%` of the PB FWHM, default `200%`, or explicit degrees), surface density (`10`–`30,000 deg⁻²`, default `1,000 deg⁻²`), seed (`1–5`), and a physical `1 µJy` faint flux floor.

### Default start, receiver bands & UI polish

- **Export the WSClean commands:** The **Config** tab has a **WSClean commands** card, and **Export** has **WSClean commands (.sh)**. They show, copy, or save as `wsclean_commands.sh` the exact WSClean command SKASim runs for each imaging pass (<span class="prov-badge prov-skasim">SKASim rule</span>, ported from `build_wsclean_argv` with a parity test). The same output is available from `POST /api/wsclean-commands` and `skasim-planner wsclean-commands config.json`.

- **Continuum default start:** The planner opens on SKA-MID AA\* Band 2 continuum (`1355 MHz` centre, `810 MHz` bandwidth, 64 channels, one `cont` pass). The HI example moved to **Quick setup → MID AA\* HI** (`hi_state` in `GET /api/presets`; `default_state` is the continuum plan).
- **Band-aware observatory switching:** Switching observatory resets the bandwidth to the new observatory's continuum preset for the receiver band that holds the current frequency (e.g. VLA L-band `1000 MHz` instead of a carried-over `25 MHz`); **Spectrum**-tab band clicks use the active observatory's presets.
- **ATCA, ALMA, SMA & CARMA receiver bands:** Added official receiver bands and continuum presets for the four observatories (ten observatories now have receiver bands).
- **uv-coverage $B_{\max}/\lambda$ circle:** Drawn at the highest sampled sub-band frequency so wideband samples stay inside it; the legend reads `B_max/λ = … (at <freq>)`.
- **Briggs robust ticks:** The robust sliders on **Array & PSF** and **Imaging passes** show ticks from `−2` to `+2` every `0.5`.
- **Balanced empty-field colour scale:** Stokes I **Auto** uses `[−2.5σ, ≥ +4σ]` with the `asinh` stretch, so a noise-only preview no longer collapses to `[−2.5σ, ~0]`.

### Sky preview, overlays & primary beams

- **Zoom out below `1×` & PB cutoff (`61b46b9`, `9a183ff`):** Extended sky-preview zoom down to `1/16×` to inspect off-field sources outside the imaged FoV; added compact overlay chips, a **PB cutoff** selector including **None** (only $P < 10^{-6}$ blanked), and `-primary-beam-limit` flag support.
- **Physical primary beams & PB-corrected view (`ed1a726`, `d442004`):** Made cited physical per-station-type primary beams the default (with **SKASim parity** selectable), added heterogeneous imaging-weighted $P_{\mathrm{eff}}$ and planar aperture-array foreshortening, and introduced the **PB corrected** view with local $\sigma = \sigma_0 / P_{\mathrm{eff}}$ contours.
- **Experimental calibration errors & step-2 sidelobe ladder (`a164384`, `6524ccd`):** Added direction-independent scalar antenna amplitude/phase gain errors (`Good`/`Typical`/`Poor`/`Custom`), $K_{\mathrm{orth}}$ decorrelation-corrected full-resolution RMS, predicted vs measured dynamic range, and a multi-level sidelobe ladder.
- **Realistic anisotropic smearing & CLEAN residuals (`4d3ae5b`, `8c21420`):** Added experimental Högbom-like CLEAN residuals, zoom-independent CARTA-style Image $\sigma$ colour scaling, and 2-D anisotropic bandwidth/time smearing in previews and FITS exports.

### Arrays, receiver bands & physics accuracy

- **Headline time smearing from `SmearingModel` (`b25293a`, `1abcb95`):** Replaced the circumpolar quadratic rule of thumb with the 72-PA azimuthal mean of `SmearingModel`, capturing declination foreshortening, UV-velocity covariance, and elliptical PSF whitening without clamping to zero at heavy smearing.
- **e-MERLIN with & without Lovell (`aa68d80`):** Added named planner station subsets under **Configuration** (`with Lovell` 7 ant / `without Lovell` 6 ant).
- **Official receiver bands & LOFAR layouts (`e022a39`, `f1d2b67`):** Split LOFAR Dutch (62 st) and ILT (76 st) HBA layouts with 3-D ETRS coordinates and added official receiver bands and continuum presets for e-MERLIN, VLA, MeerKAT, and LOFAR.
- **Physics audit fixes (`7cacd89`, `29245ea`, `8db6064`–`40f6eff`):** Restored Nyquist-drop noise penalty and `nyquist_dropped_visibilities` warning; honoured `-weight briggs/natural/uniform` (including $|R| > 2$), true-wavelength uv cuts/tapers, explicit `channels_out < n_channels` in cube mode, bundled `sefd_file` overrides, unweighted heterogeneous `oskar-dirty` noise, discrete OSKAR noise ramps, unaliased long-baseline PSF fallback, per-channel PSF refitting under `-taper-gaussian`, and OSKAR effective dump intervals $\tau_{\mathrm{eff}} = T / N_t$.

### Performance, benchmarks & UI

- **CPU optimisations & benchmark suite (`e68549d`, `c597255`, `d892192`):** Added lazy NumPy imports, OpenBLAS thread cap (`--threads`), threaded 2-D real FFTs + cropped inverse FFTs, Morton-blocked L2-tiled UV gridding (`2.1×–3.0×` faster cold gridding/dirty/residual previews at 4 threads), and the repeatable `benchmarks/` suite with plots.
- **Interface refresh & run bundles (`797c69a`, `98119c3`):** Refreshed desktop UI with light/dark themes, collapsible Results rail/band, WebGL2 sky raster rendering, live editable JSON config tab, and portable `.zip` SKASim run bundles.
