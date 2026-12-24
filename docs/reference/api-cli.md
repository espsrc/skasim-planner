# HTTP API, CLI & Schema Reference

This page lists every HTTP endpoint exposed by `skasim-planner serve`, every CLI subcommand and flag, and pointers to the SKASim configuration schema models.

---

## HTTP API endpoints (`src/skasim_planner/api/routes.py`)

All endpoints are served under `/api` by FastAPI (`skasim_planner.api.app.create_app`). Compute endpoints are **stateless** (each request carries the full configuration and planner options), while uploaded/generated sky models are stored per session (`session_id`). By default sessions last as long as a server on localhost, and one idle hour on other hosts (`--session-ttl`). A request that names an ended session, or a model that is not in it, gets HTTP 410 with `"code": "session_gone"` and the `missing_models`. Leave out `session_id` to start a new session.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Health check returning server status, version, and local-path policy. |
| `GET` | `/api/telescopes` | Lists all packaged and `--tm-dir`-discovered telescope layouts, station subsets (`configurations`), and receiver bands. |
| `GET` | `/api/presets` | Returns the default planner state (`default_state`: SKA-MID AA\* Band 2 continuum), the HI worked example (`hi_state`, used by **Quick setup → MID AA\* HI**), receiver continuum presets, spectral lines, zoom widths, and channel widths. |
| `GET` | `/api/resolve-name` | Resolves coordinates, offline target aliases, or online CDS Sesame names to ICRS `(ra_deg, dec_deg)`. |
| `POST` | `/api/models/demos` | Loads or recentres the three built-in demo sky models (`demo_catalogue`, `demo_frii`, `demo_hi`) in a session. Accepts `center` (SKASim coordinate string), `config`, or explicit `center_ra_deg`/`center_dec_deg` (defaulting to RA `150°`, Dec `-30°`). With a `config` whose `center` is empty, the centre comes from the session's non-demo models (existing demos are ignored). Returns `center_ra_deg`, `center_dec_deg`, `fallback_center` (true when RA `150°`, Dec `-30°` was used because nothing fixed the centre), and `models`. |
| `POST` | `/api/models/background` | Draws galaxies from Matthews et al. (2021) counts with a 1 µJy floor (`76,702 deg⁻²`) and a hard cap of `30,000` hosts. The phase centre, frequency, and PB FWHM come from `config` or from explicit `center_ra_deg`, `center_dec_deg`, `frequency_mhz`, and `pb_fwhm_deg` (the last is not needed with `field_diameter_deg`). Accepts either `pb_fraction` (`(0, 2.0]`, default `2.0`) or `field_diameter_deg` (`(0, 179°]`), and either `density_per_deg2` (default `1000`, Poisson-free `N = round(d * Omega)`) or legacy `n_sources` (`1`–`30000`). Set `extended_agn: false` for the single-Gaussian catalogue. In `summary`, `n_galaxies` (and its compatibility alias `n_sources`) counts host galaxies, `n_requested` the unclamped hosts requested, `n_extended` the hosts with several components, `n_components` the catalogue rows, `density_per_deg2` and `requested_density_per_deg2` the effective/requested host surface densities, `field_size_mode` (`"pb"` or `"deg"`), and `cap_hit`/`max_hosts` whether the 30,000-host cap bound. `model.n_sources` and `model.footprint.n_sources` count catalogue rows (components). `brightest_obs_jy` is the largest integrated host flux. `median_major_arcsec` and `frac_below_*` use one size per host: the major-axis FWHM of a single Gaussian, or the largest separation between component centres of an extended host. |
| `POST` | `/api/models` | Uploads one or more FITS images/cubes, spectral-index maps, or JSON/CSV component catalogues into the session store. |
| `POST` | `/api/models/upload-dir` | Uploads a CASA image directory (`.model`, `.image`, `.tt0`, `.tt1`) preserving relative paths. |
| `POST` | `/api/models/local` | Attaches a FITS/CASA/catalogue model directly from server disk without copying (loopback-only unless `--disable-local-paths`). |
| `POST` | `/api/models/builder` | Creates or updates an inline point/Gaussian component catalogue from the Quick Source Builder. |
| `PATCH` | `/api/models/{model_id}` | Toggles a stored sky model's enabled/disabled state. |
| `POST` | `/api/models/{model_id}/move` | Re-centres a stored sky model on a target `(target_ra_deg, target_dec_deg)` or `center` coordinate string in memory (spherical rotation for catalogues; WCS re-centring for images/cubes/$\alpha$ maps), or restores its original position (`restore=true`). |
| `GET` | `/api/models?session_id=…` | Lists a session's models in load order. Each record has `origin` (`demo`, `builder`, `background`, `upload`, `local`, `other`), the exact moved centre, a builder's centre, and the background's `background_recipe`. |
| `DELETE` | `/api/models/{model_id}` | Removes a stored sky model from the session. |
| `GET` | `/api/models/{model_id}/catalogue` | Downloads a stored `component_sky_model` as formatted SKASim JSON. |
| `POST` | `/api/resolve` | Validates a configuration and returns resolved spectral grid, geometry, active stations, primary beam, and diagnostic checks. |
| `POST` | `/api/estimate` | Runs full observation estimation (sensitivity KPIs, PSF metrics, PB curve, elevation track, smearing, apparent spectra, detectability, checks). |
| `POST` | `/api/solve-time` | Solves for the observation duration (`1 s`–`30 d`) required to reach a target continuum or per-channel RMS; only time above `min_el_deg` integrates, and the response includes `on_source_time_s`, the rms of that duration (`reached_rms_jy`), and `reached`, which is `false` when 30 days are not enough. |
| `POST` | `/api/psf` | Computes the 512² synthesised PSF image, display patch, principal-axis cuts, fitted ellipse, and radial UV weight histogram. |
| `POST` | `/api/uv` | Computes the display `(u, v)` coverage sample set and active baseline range. |
| `POST` | `/api/preview` | Renders an interactive `float32` Fourier sky preview (`restored`, `dirty`, `apparent`, `model`) with optional smearing, CLEAN residuals, calibration errors, and PB correction. |
| `POST` | `/api/preview/fits` | Exports the current preview region as a 2-D FITS image or 3-D FITS spectral cube (with `BEAMS` table). |
| `POST` | `/api/sefd/generate` | Generates and returns a SKASim-compatible station SEFD JSON file for the active telescope, band, and LOW SEFD model. |
| `POST` | `/api/config/export` | Exports the validated SKASim JSON configuration plus the list of relative and external referenced files. |
| `POST` | `/api/config/bundle` | Builds and streams a self-contained `.zip` run bundle (`skasim-plan.json` + all relative sky-model files). |
| `POST` | `/api/config/import` | Imports and validates a SKASim JSON config (from uploaded text or local server path) into planner state + import checks. The models go into a new session that replaces `session_id`. If any cannot be loaded, `models_not_loaded` gives each `name` and `reason`, none is loaded, and `config` keeps its model list. |
| `POST` | `/api/export/summary` | Generates a formatted Markdown (`.md`) or structured JSON (`.json`) observation summary report. |
| `POST` | `/api/session/export` | Wraps `state` (plan), `ui` (display settings) and `sky_models` (how to rebuild the models) in a session JSON file (`format_version` 2). |
| `POST` | `/api/session/import` | Validates a saved session file (format version 1 or 2) and returns `format_version`, `state`, `ui` (`{}` when absent) and `sky_models` (`null` for version 1). |
| `POST` | `/api/wsclean-commands` | Returns the WSClean command SKASim runs for each imaging pass (<span class="prov-badge prov-skasim">SKASim rule</span>, ported from `build_wsclean_argv`). Takes the same body as `/api/estimate` plus `title`. Each entry of `passes` has `tag`, `imager`, `spectral_mode`, `work_dir`, `argv` (list, `null` for `oskar-dirty` passes), `command` (one shell-quoted line, `shlex.join`), `command_lines` (one flag per line), and `notes`. Also returns `text` (all commands, for the clipboard), `script` (`wsclean_commands.sh`), and `placeholders`: `<output_dir>` stands for the SKASim run directory. |

---

## Command-line interface (`src/skasim_planner/cli.py`)

Invoking `skasim-planner` with no subcommand (or only `serve` flags) defaults to `skasim-planner serve`. `python -m skasim_planner` is the same command, for environments where the script is not on the `PATH`.

### `skasim-planner serve`

```text
skasim-planner serve [--host HOST] [--port PORT] [--no-browser]
                     [--disable-local-paths] [--max-upload-mb MB]
                     [--session-ttl SECONDS] [--max-sessions N] [--log-level LEVEL]
                     [--threads N] [--tm-dir PATHS]
```

### `skasim-planner validate`

Validates a SKASim JSON configuration file and prints checks (exits `0` if valid, `1` on validation errors, `2` if file not found):

```text
skasim-planner validate [--json]
                        [--min-el DEG]
                        [--track-mode {centred,skasim_culmination_start}]
                        [--low-model {braun2019_anchored,skasim_flat,poc_v21}]
                        [--beam-model {physical,skasim}]
                        [--tm-dir PATHS]
                        config
```

### `skasim-planner estimate`

Computes sensitivity, PSF, PB FWHM, LAS, and MS size for a SKASim JSON config. `--min-el DEG` (default `15`, both commands) is the minimum elevation: track time below it is excluded from every estimate, and a track entirely below it is an error. Checks that fail (for example a sky-model file that does not exist) are printed on standard error, whatever the output format; they do not change the exit code, because the estimates are still valid. Use `validate` for a pass/fail answer:

```text
skasim-planner estimate [--pass TAG] [--exact]
                        [--gridding {kaiser_bessel,nearest}]
                        [--min-el DEG]
                        [--track-mode {centred,skasim_culmination_start}]
                        [--low-model {braun2019_anchored,skasim_flat,poc_v21}]
                        [--beam-model {physical,skasim}]
                        [--json | --markdown]
                        [--tm-dir PATHS]
                        config
```

### `skasim-planner wsclean-commands`

Prints the WSClean command SKASim runs for each imaging pass of a SKASim JSON config. By default it prints the `wsclean_commands.sh` script (exits `0` on success, `1` on errors, `2` if the file is not found):

```text
skasim-planner wsclean-commands [--json | --text] [-o FILE]
                                [--tm-dir PATHS]
                                config
```

- `--json`: the same JSON as `POST /api/wsclean-commands` (`argv` and `command` per pass).
- `--text`: only the commands, each under a comment naming its pass.
- `-o FILE`: write to `FILE` instead of standard output.

---

## Configuration schema pointers (`src/skasim_planner/skasim_adapter.py`)

The planner's Pydantic v2 configuration models mirror SKASim 0.5.0 (`espsrc/skasim`, revision `3c829e9`; compared with its code in `tests/test_skasim_parity.py`):

| Model class | Purpose | Key fields |
| --- | --- | --- |
| `SimConfig` | Top-level SKASim JSON document | `telescope`, `telescope_version`, `models`, `center`, `observation`, `imaging`, `noise_injection`, `rms`, `noise_rms_start`, `noise_rms_end`, `output_dir`, `seed`, `uv_coverage` |
| `ObsConfig` | Spectral & time setup | `frequency_mhz`, `bandwidth_mhz`, `n_channels`, `channel_width_mhz`, `observation_time_s`, `start_time` |
| `ImgConfig` | Per-pass imaging configuration | `tag`, `imager` (`"wsclean"` \| `"oskar-dirty"`), `spectral_mode` (`"auto"` \| `"continuum"` \| `"cube"`), `fov_deg`, `pixels`, `cell_size_arcsec`, `robust`, `clean_iterations`, `mgain`, `auto_threshold`, `auto_mask`, `channels_out`, `multiscale`, `multiscale_scales`, `join_channels`, `local_rms`, `padding`, `threads`, `wsclean_command` |
| `NoiseInjectionConfig` | SEFD thermal noise injection | `enabled`, `sefd_file`, `eta_c` |
| `ComponentSkyModelEntry` | JSON component catalogue entry | `type = "component_sky_model"`, `path` |
| `ContinuumIAlphaModelEntry` | Continuum + $\alpha$ FITS pair | `type = "continuum_i_alpha"`, `stokes_i`, `alpha`, `reference_frequency_hz` |
| `CasaTaylorTermsModelEntry` | CASA `.tt0` / `.tt1` pair | `type = "casa_taylor_terms"`, `tt0`, `tt1`, `reference_frequency_hz` |
| `SpectralCubeModelEntry` | 3-D/4-D spectral cube entry | `type = "spectral_cube"`, `cube` |
| `StaticStokesMapsModelEntry` | Static Stokes-I map entry | `type = "static_stokes_maps"`, `stokes_i` |

To inspect the full JSON Schema programmatically:

```bash
python -c "import json; from skasim_planner.skasim_adapter import SimConfig; print(json.dumps(SimConfig.model_json_schema(), indent=2))"
```
