# Sessions, Export & SKASim

`skasim-planner` separates **SKASim simulation inputs** (portable configs and run bundles for running OSKAR/WSClean) from **planner sessions** (which also remember planner-only settings like active pass, station flags, beam model, and display state). Both are accessible from the header **Export** dropdown and the **Config** tab (`5`).

<figure markdown="span">
  ![Annotated Config tab showing Open a file, Export for SKASim, Summary and session, Run commands, and live JSON editor](../assets/screenshots/annotated/tab-config.webp){ .screenshot }
  <figcaption><strong>Config</strong> tab: open files, configure the SKASim run bundle, export summaries or sessions, and edit <code>skasim-plan.json</code> live.</figcaption>
</figure>

1. **Open a file** — drop or browse a planner session or SKASim config JSON (auto-detected).
2. **Load from server path** — read a SKASim config directly from disk (localhost only).
3. **Output dir** — directory name written into `output_dir` in the config.
4. **Random seed** — optional SKASim visibility-noise random seed.
5. **Config options** — toggles stored in the config (uv-coverage plot, merge component catalogues).
6. **Run bundle contents** — live file manifest and sizes packaged into the `.zip`.
7. **Download run bundle / Config only** — download the complete `.zip` directory or `skasim-plan.json` alone.
8. **Observation summary** — download a human-readable `.md` or machine-readable `.json` report.
9. **Save planner session** — save full planner state (including planner-only settings) to reopen later.
10. **Commands to run SKASim** — ready-to-copy shell commands for running the downloaded bundle.
11. **Live SKASim config JSON** — editable, syntax-highlighted `skasim-plan.json`.
12. **Copy / Download JSON** — copy the config to clipboard or download it directly.

---

## Opening a file (auto-detected)

You can open either a **SKASim config (`.json`)** or a **Planner session (`.json`)** via **Export → Open…** or the **Config** tab's **Open a file** dropzone — the planner detects which format it is automatically:

- **SKASim config:** validates the JSON against SKASim's schema (`SimConfig`), populates telescope, observation, noise, imaging passes, and WSClean flags, and displays any import diagnostic notes.
- **Planner session:** restores the full planner state including title, active pass, dump time, flagged stations, `beam_model`, `low_model`, `gridding`, `exact`, and WSClean extra flags. Note that a saved planner session JSON **does not embed uploaded sky-model files** (re-attach or re-upload local sky models if needed).
- **Load from server path** *(localhost only, unless `--disable-local-paths`)*: enter a path on disk in the **Config** tab to load a SKASim config in place, automatically resolving and attaching relative sky-model paths next to it.
- **Paste a SKASim config:** expand **Paste a SKASim config instead**, paste raw JSON, and click **Validate & load**.

---

## Live JSON editor (`skasim-plan.json`)

The right pane of the **Config** tab shows the generated, syntax-highlighted SKASim JSON configuration:

- Edit directly in the text area (`Tab` inserts two spaces; syntax errors highlight the offending line immediately).
- Press **`Ctrl+S`** / **`Cmd+S`** (or **`Ctrl+Enter`**, or click **Apply to plan**) to validate your JSON edits and update the UI while preserving loaded sky models, station flags, and preview state.
- Press **`Esc`** (or click **Discard**) to revert unsaved edits.
- Edits under `"models"` are ignored by **Apply to plan** (manage sky models in **Target & sky models** so file references stay consistent).

---

## Exporting for SKASim

Under **Export for SKASim** (in the **Config** tab) — or from the top-right **Export** dropdown in the header — you can configure and download SKASim run options:

<figure markdown="span">
  ![Annotated Export dropdown menu showing run bundle, config, summary reports, save session, and open options](../assets/screenshots/annotated/menu-export.webp){ .screenshot }
  <figcaption>Header <strong>Export</strong> menu for one-click downloads and session management.</figcaption>
</figure>

1. **Export button** — opens this menu from any workspace tab.
2. **Run bundle (`.zip`)** — SKASim config plus every sky-model file.
3. **Config only (`.json`)** — the SKASim input file alone.
4. **WSClean commands (`.sh`)** — `wsclean_commands.sh`, the WSClean command SKASim runs for each imaging pass (see [Exporting the WSClean commands](imaging-passes.md#exporting-the-wsclean-commands)).
5. **Observation summary (`.md`)** — human-readable Markdown report.
6. **Observation summary (`.json`)** — machine-readable JSON report.
7. **Save session (`.json`)** — saves full planner state to reopen later.
8. **Open…** — loads a planner session or a SKASim config JSON.

<!-- -->

- **Output dir:** directory name written to `output_dir` in `skasim-plan.json` (default `skasim_output`).
- **Random seed:** optional non-negative integer for reproducible SKASim visibility noise.
- **Save uv-coverage plot:** maps to `uv_coverage` (default on).
- **Merge component catalogues:** SKASim accepts **at most one** `component_sky_model` per configuration. Keeping this enabled automatically combines all active component catalogues (for example, demo catalogue + uploaded catalogue + synthetic background) into a single `models/combined_catalogue.json` inside the bundle.

### Download options

| Action | Output | Best used for |
| --- | --- | --- |
| **Download run bundle (`.zip`)** | `skasim-plan.zip` containing `skasim-plan/skasim-plan.json` plus every relative sky-model file (`models/*.json`, `models/*.fits`, etc.) | Moving a complete, self-contained simulation to a cluster or workstation running `skasim[sim]`. |
| **Config only (`.json`)** | `skasim-plan.json` | Updating just the configuration when sky-model files are already on disk. |
| **WSClean commands (`.sh`)** | `wsclean_commands.sh` | Re-imaging the Measurement Set of a finished SKASim run by hand, or checking which WSClean flags SKASim will use. |

!!! warning "Server-local model files in bundles"
    Sky models attached via absolute **server-local paths** (rather than uploaded or generated in the session) are referenced by their absolute path in `skasim-plan.json` and marked **`not bundled`** in the bundle preview. Run SKASim on a machine that can read those paths, or upload the files into the session so they are packaged inside the `.zip`.

### Running the exported bundle with SKASim

Once downloaded to a machine with `skasim[sim]` (Karabo, OSKAR, WSClean) installed:

```bash
unzip skasim-plan.zip
cd skasim-plan
skasim --config skasim-plan.json
```

The **Run the full simulation** card in the **Config** tab also lists any items tagged <span class="prov-badge prov-fullsim">Full simulation needed</span> for your current plan (e.g. ionospheric screens or wide-band spectral structure).

---

## Reports & planner sessions

- **Observation summary (`.md`):** human-readable Markdown report recording the setup, every KPI with its provenance tag, smearing table, detectability table, and diagnostics — ideal for proposals or lab notebooks.
- **Observation summary (`.json`):** machine-readable structured JSON equivalent of the summary (same structure emitted by `skasim-planner estimate plan.json --json`).
- **Save planner session (`.json`):** saves your planner state (including planner-only options such as `beam_model`, `low_model`, `dump_time_s`, `flagged_stations`, `gridding`, and `exact`) so you can reopen it later with **Open…**. It is **not** a SKASim input file.
