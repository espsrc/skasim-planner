# Phase 1 RFC for a lightweight SKASim core

**To** Cristóbal Bordiú, maintainer of `espsrc/skasim`  
**Date** 1 December 2026

Cristóbal, we'd like SKASim and skasim-planner to use the same configuration schema, run resolver and telescope registry. The planner estimates sensitivity, PSF and sky appearance and exports validated SKASim JSON. A lightweight SKASim install would let it use the same rules as the simulation pipeline. We can prepare the PRs once we agree on the interfaces and the beam and noise questions below.

We audited `origin/fix/open-issues` at `fae01dc` (30 Nov 2026), 21 commits ahead of `main` at `3337b54`. Python paths below are relative to `src/skasim/`. [Commit comparison](https://github.com/espsrc/skasim/compare/3337b54...fae01dc)

## Already resolved on `fix/open-issues`

Thanks for the fixes already on the branch.

| Change | Reference |
| --- | --- |
| `ObsConfig.start_time` is honoured when supplied. | `abda08c` |
| OSKAR now starts at the first channel centre, `band_low + delta_freq/2`, fixing the half-channel offset. | `1294878` |
| `SimConfig.seed` is wired into `inject_noise()`. | `abda08c` |
| Unused `phase_center_ra_deg` and `phase_center_dec_deg` fields are rejected. | `config.py:290–305` |
| `center` is parsed strictly and a malformed value raises an error. | `9ba7f80` |
| Python compatibility is `>=3.11,<3.13`. | `b61decc` |

## Remaining Phase 1 requests

### A. Split core and simulation dependencies

Keep pydantic, numpy, astropy and loguru in `pip install skasim`. Move aplpy, cmasher, jinja2, reproject, xarray and shadems to `skasim[sim]`. Drop `radio_beam` from the package dependencies since only standalone scripts use it. Add a clean-install CI job that imports the config, resolver and registry from the core wheel without the simulation stack.

### B. Expose `resolve(config) -> ResolvedRun`

Extract run derivation from `pipeline.py` into `skasim.planning.resolve`. Return the channel grid, phase centre, start and dump times, simulation field and beam, effective per-pass image geometry and imaging settings, noise plan, model checks and diagnostics. Keep the resolver read-only and use core dependencies. Have `pipeline.py` and skasim-planner call the same function so a change in derivation reaches both. Test the pipeline against the resolver outputs.

### C. Package the telescope and `.tm` registry

The planner now syncs SKASim's `DIAMETERS` and `data/sefd/*.json` with Karabo's
OSKAR layouts via `scripts/sync_skasim_telescopes.py`. At runtime, `SKASIM_TM_DIR`
can supply additional layouts. SKASim has the e-MERLIN diameter and
`emerlin-sefd.json`, pending Karabo's `emerlin.tm` (SKASim `7770612`).
Karabo includes ASKAP, MKATPlus, NGVLA, VLBA, WSRT, ACA and PDBI, but
SKASim's `DIAMETERS` has no entries for them.

Use the ongoing `.tm` rework to package versioned station names, layouts, types and diameters, site coordinates, receiver bands and source metadata. Add a CI check against the corresponding Karabo `.tm` models so station geometry and identities stay in sync. Confirm the Karabo and upstream layout data licences permit redistribution in the wheel.

### D. Centre the default track on culmination

With `start_time=None`, `pipeline.py:855–865` still uses the computed culmination time `t_culm` as the start. For a duration `T`, resolve the start to `t_culm − T/2` and cover `[−T/2, +T/2]` around culmination. Continue honouring explicit start times. Test both cases.

### E. Evaluate `continuum_i_alpha` as an exact power law

Replace the linear Taylor calculation `tt0 + tt1*(nu-nu0)/nu0` in `loaders/wsclean_predict.py:1222–1224` with `I*(nu/nu0)^alpha` at each MS channel centre. Use the Stokes I and spectral-index FITS maps directly on the `wsclean_predict` path. Run CASA `importfits` only for the CASA backend. Test a wide band with a steep spectral index and run the WSClean path without CASA. [Taylor calculation at `fae01dc`](https://github.com/espsrc/skasim/blob/fae01dcd894f4911e359e0bd5f7cbb9935759bce/src/skasim/loaders/wsclean_predict.py#L1222-L1224)

### F. Confirm the primary-beam FWHM

Is OSKAR's Gaussian **voltage** FWHM of `max(1.25*lambda/D, image FoVs)` intentional? At the diffraction-field default it gives a **power** FWHM of about `0.884*lambda/D`. A larger imaging FoV widens the simulated beam and changes the attenuation at a fixed sky position. If the FoV coupling is unintended, set the beam from the physical dish or station model and derive the simulation field separately.

### G. Package and validate the SEFD inputs

- `fae01dc` marks `noise_injection` experimental. Is it moving to Karabo? Is there an unpushed SEFD-based RMS calculator we should align with, and where should the shared noise calculation live?
- Ship `data/sefd/*.json` as package data with telescope, array version, band, frequency or frequency range, and source metadata. Match by station name against the registry and reject missing or ambiguous matches. This matters when the `.tm` rework changes station names or ordering.
- What is the basis for SKASim's LOW station value of `5283.2 Jy` at 200 MHz? Braun et al. (2019) Table 9 gives `A_eff/T_sys = 1.223 m²/K`, equivalent to about `2258 Jy` per station. Confirm which assumptions explain the difference and whether the default `eta_c = 0.88` is appropriate for SKA. [Braun et al., Table 9](https://www.skao.int/sites/default/files/documents/Anticipated%20Performance%20of%20the%20SKA.pdf#page=24)
- Guard or warn when Band 5a/5b noise injection is used with unweighted `oskar-dirty`. The `1e12 Jy` MeerKAT sentinel gives those baselines extreme noise. WSClean downweights them through the injected MS weights, while the unweighted dirty path can be dominated by them.

### H. Publish a versioned schema and fix the examples

Ship the JSON Schema generated from `SimConfig` and add a top-level `schema_version`. Accept existing configs without the field and include it on export.

- Fix the `telescope_version` example in `docs/guide.rst` to pair `SKA-MID-AA4` with `ska-ost-array-config-2.3.1`.
- Document that WSClean adds `-local-rms` unless `local_rms` is explicitly false.
- Align the README spectral-cube rule with `validate_spectral_cube`. The current validator requires the cube to lie within the observing band and allows each edge to extend by up to 1% of the observing bandwidth.

### I. Make correlator dump / integration time configurable

`pipeline.py:787` currently hardcodes `7.997 s` per OSKAR visibility dump (`n_timesteps = max(1, int(observation_time_s / 7.997))`). Expose an optional `dump_time_s` (or `integration_time_s`) field on `ObsConfig` defaulting to `8.0` seconds so wide-field / long-baseline simulations can control time-averaging smearing and Measurement Set size without editing pipeline code.

Phase 1 is complete when a clean core install exposes the config schema, shared resolver and packaged registry, and SKASim's test suite passes with the pipeline using that resolver.
