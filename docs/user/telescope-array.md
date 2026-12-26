# Telescope & Array

The **Telescope** section at the top of the left setup panel selects the observatory, array assembly or configuration, and active station subset.

---

## Packaged telescope registry

`skasim-planner` ships with **59 station layouts across 10 observatories** (synced from SKASim and Karabo 0.34.0 OSKAR `.tm` models; all 59 include station coordinates and work offline):

| Observatory | Assemblies / Configurations | Stations | $B_{\max}$ range | Dish / station $D$ | Bundled SEFD |
| --- | --- | ---: | --- | --- | --- |
| **SKA-MID** | `AA0.5`, `AA1`, `AA2`, `AA*` (default), `AA4`, `SKA1MID` (legacy) | 4 – 197 | 1.4 – 159.6 km | 15 m (SKA) + 13.5 m (MeerKAT) | Bands 1, 2, 5a, 5b (<span class="prov-badge prov-skasim">SKASim rule</span>); Bands 3–4 (<span class="prov-badge prov-placeholder">Placeholder</span>) |
| **SKA-LOW** | `AA0.5`, `AA1`, `AA2`, `AA*`, `AA4`, `SKA1LOW` (legacy) | 4 – 512 | 5.6 – 73.4 km | 38 m stations | 200 MHz flat (<span class="prov-badge prov-skasim">SKASim rule</span>) / Braun 2019 anchored (<span class="prov-badge prov-placeholder">Placeholder</span>) |
| **MeerKAT** | `MeerKAT` | 64 | 7.7 km | 13.5 m | L-band (<span class="prov-badge prov-skasim">SKASim rule</span>) |
| **VLA** | `VLA-A`, `B`, `C`, `D`, `BnA`, `CnB`, `DnC` | 27 | 1.0 – 36.6 km | 25 m | L-band (<span class="prov-badge prov-skasim">SKASim rule</span>) |
| **e-MERLIN** | `with Lovell` (7 ant), `without Lovell` (6 ant) | 7 (6) | 217.5 km | 76.2 m (Lovell), 32 m, 31.1 m, 25 m | L-band (<span class="prov-badge prov-skasim">SKASim rule</span>) |
| **LOFAR** | `LOFAR Dutch` (62 st), `LOFAR ILT` (76 st) | 62 / 76 | 120.2 / 1,980.5 km | 30.75 m / 56.5 m (HBA); 81.34 m / 65 m (LBA) | LBA & HBA literature curves (<span class="prov-badge prov-estimate">Estimate</span>; van Haarlem et al. 2013) |
| **ALMA** | `cycle11.1` – `cycle11.10` (10 configs) | 43 | 0.16 – 16.2 km | 12 m (physical) | Bands 1, 3–10 literature SEFDs (<span class="prov-badge prov-estimate">Estimate</span>; ALMA Cycle 13 Technical Handbook) |
| **ATCA** | `1.5a–d`, `6a–d`, `750a–d`, `ew367`, `h75`, `h168`, `h214` (16 configs) | 6 | 3.75 – 6.0 km | 22 m | CABB 16 cm – 3 mm literature curves (<span class="prov-badge prov-estimate">Estimate</span>; ATCA Users Guide & ATNF Calculator) |
| **CARMA** | `a`, `b`, `c`, `d`, `e` | 15 | 0.06 – 1.68 km | 10.4 m (OVRO) + 6.1 m (BIMA) | 1 cm, 3 mm, 1 mm heterogeneous SEFDs (<span class="prov-badge prov-estimate">Estimate</span>; CARMA Memos #33, #49, #52, #61) |
| **SMA** | `subcompact`, `compact`, `compact.n`, `extended`, `vextended` | 7 | 0.07 – 0.47 km | 6 m (physical) | 230 & 345 GHz literature SEFDs (<span class="prov-badge prov-estimate">Estimate</span>; Ho et al. 2004 & Gurwell 2020) |

The six core observatories (**SKA-MID**, **SKA-LOW**, **MeerKAT**, **VLA**, **e-MERLIN**, **LOFAR**) appear as direct quick-select pills; the remaining observatories (**ALMA**, **ATCA**, **CARMA**, **SMA**, plus any custom `.tm` telescopes) live in the **Other…** dropdown.

<figure markdown="span">
  ![Annotated Telescope section showing observatory buttons, Other dropdown, and assembly selector](../assets/screenshots/annotated/setup-telescope.webp){ .screenshot }
  <figcaption><strong>Telescope</strong> section of the left setup panel.</figcaption>
</figure>

1. **Section header** — displays a summary of the active array; click to expand or fold.
2. **Observatory buttons** — quick-select pills for SKA-MID, SKA-LOW, MeerKAT, VLA, e-MERLIN, and LOFAR.
3. **Other observatories** — dropdown for ALMA, ATCA, CARMA, SMA, and any custom `.tm` layouts.
4. **Assembly / configuration** — selects the station subset or configuration, showing station count and maximum baseline.

!!! note "Switching observatories preserves your imaging passes"
    Switching observatory selects its default configuration, resets the spectral setup to the new observatory's continuum preset for the receiver band that holds your current frequency (e.g. VLA L-band `1500 MHz` / `1000 MHz`, e-MERLIN L-band `1510 MHz` / `512 MHz`; it retunes to a default band when no band holds the frequency), and picks an appropriate noise mode. It never overwrites your imaging passes, FoV, pixel count, or WSClean flags. If the image no longer suits the new telescope (field far from the primary beam, or too few or too many pixels per beam), a note under the telescope offers **Fit the image**, which does the same as **Imaging passes → Suggest**.

---

## e-MERLIN with and without Lovell

SKASim defines e-MERLIN as one telescope with 7 antennas, and `skasim-planner` exposes named planner station subsets under **Configuration**:

- **e-MERLIN with Lovell — 7 ant:** all 7 antennas including the 76.2 m Lovell Telescope (`SEFD = 40 Jy` in L-band). Lovell dominates natural sensitivity and sets the heterogeneous baseline beams (`PB FWHM ≈ 14.9′` at `1.51 GHz`).
- **e-MERLIN without Lovell — 6 ant:** automatically flags the Lovell station index, leaving the six 25–32 m dishes (`PB FWHM ≈ 27.1′` at `1.51 GHz`).

If you also flag or unflag individual stations manually in **Array & PSF**, the dropdown switches to `custom (N flagged)`.

!!! warning "SKASim export for station subsets"
    SKASim has no config-level station-flagging mechanism. Exported SKASim JSON always writes `"telescope": "e-MERLIN"` (the full 7-antenna layout), and the planner emits a diagnostic note reminding you that SKASim simulates all stations unless you edit its `.tm` layout file.

!!! warning "SKASim cannot simulate every layout"
    SKASim takes its station layouts from Karabo. Karabo 0.36.0 has none for **e-MERLIN**, so an exported e-MERLIN config cannot run yet. For **LOFAR** it has one layout without configurations, which mixes LBA and HBA stations. The planner's estimates use its own Dutch and ILT layouts, and the exported config leaves the configuration out because SKASim would otherwise stop with an error. The checks `skasim_no_layout` and `skasim_other_layout` say so.

---

## Band-excluded stations (automatic)

On **SKA-MID** assemblies that combine SKA 15 m dishes and MeerKAT 13.5 m dishes (`AA*`, `AA4`), MeerKAT dishes have receivers only in **Band 1** (`350–1050 MHz`) and **Band 2** (`950–1760 MHz`). When you tune into **Bands 3, 4, 5a, or 5b**, `skasim-planner` automatically excludes the MeerKAT stations from geometry, uv coverage, PSF, sensitivity, and effective primary beam calculations (matching SKASim's `1e12 Jy` sentinel in Bands 5a/5b).

In the **Array & PSF** station map, band-excluded stations appear as muted hollow rings and cannot be unflagged manually while tuned to that band.

---

## Interactive station flagging

Open the **Array & PSF** tab (`3`) to flag or unflag individual stations directly on the **Station layout** plot:

- **Hover** any station marker to see its index (`#i`), station type, distance from array centre, and status.
- **Click** a station to toggle its flagged state (flagged stations render as red `×` markers and are excluded from sensitivity, uv coverage, PSF, and effective primary beam). At least **2 stations** must remain active.
- **Keyboard:** move to the plot with ++tab++, go from station to station with the arrow keys, and press ++enter++ to flag or unflag the marked one.
- **Zoom** into dense cores with the **Full** / **Core** presets, **−** / **+** buttons, or the mouse wheel; clicking stacked markers at wide zoom toggles all co-located stations within `2.5 px` together.
- Click **Unflag all (N)** in the plot header to restore every manually flagged station.

---

## Receiver bands

`skasim-planner` defines official receiver bands for ten observatories (displayed both in **Spectral setup → Continuum** and on the **Spectrum** tab's top receiver strip):

| Observatory | Defined receiver bands (MHz) |
| --- | --- |
| **SKA-MID** | Band 1 (`350–1050`), Band 2 (`950–1760`), Band 3 (`1650–3050`), Band 4 (`2800–5180`), Band 5a (`4600–8500`), Band 5b (`8300–15400`) |
| **SKA-LOW** | LOW (`50–350`), with continuum presets `full` (`200 / 300 MHz`) and four `75 MHz` quarters `q1`–`q4` |
| **MeerKAT** | UHF (`544–1088`), L (`856–1712`), S (`1750–3500`, sub-band presets `S0`–`S4`) |
| **VLA** | 4 (`54–86`), P (`224–480`), L (`1000–2000`), S (`2000–4000`), C (`4000–8000`), X (`8000–12000`), Ku (`12000–18000`), K (`18000–26500`), Ka (`26500–40000`), Q (`40000–50000`) |
| **e-MERLIN** | L (`1250–1770`), C (`4300–7500`), K (`19000–25000`; 5 antennas, no Defford/Lovell) |
| **LOFAR** | LBA (`10–90`), HBA Low (`110–190`), HBA Mid (`170–230`), HBA High (`210–250`) |
| **ATCA** | 16cm (`1076–3124`), 4cm (`3900–11000`), 15mm (`16000–25000`), 7mm (`30000–50000`), 3mm (`83000–105000`); continuum presets are one `2048 MHz` CABB IF |
| **ALMA** | Band 1 (`35000–50000`), Band 3 (`84000–116000`), Band 4 (`125000–163000`), Band 5 (`163000–211000`), Band 6 (`211000–275000`), Band 7 (`275000–373000`), Band 8 (`385000–500000`), Band 9 (`602000–720000`), Band 10 (`787000–950000`); continuum presets are the standard tunings with the `7.5 GHz` aggregate as one contiguous band |
| **SMA** | 230 (`180000–280000`), 345 (`280000–420000`); continuum presets are one `12 GHz` sideband |
| **CARMA** | 1cm (`27000–35000`), 3mm (`85000–116000`), 1mm (`215000–270000`); continuum presets are one `4 GHz` sideband |

In SKA-MID band overlap regions (e.g. `950–1050 MHz`), bands with a bundled SKASim SEFD table take precedence, followed by nearest band centre. For every telescope, an observed band that does not fit in one receiver band triggers a `receiver_band_straddle` warning.

---

## Discovering custom OSKAR `.tm` layouts

You can add custom arrays at runtime without modifying the package by pointing `--tm-dir` (CLI) or the `SKASIM_TM_DIR` / `SKASIM_KARABO_ROOT` environment variables at directories containing OSKAR `.tm` folders (each `.tm` folder must contain `position.txt` and `layout.txt`):

```bash
skasim-planner serve --tm-dir /path/to/my-arrays:/another/path
```

Custom arrays without an entry in `data/primary_beams.json` fall back to a generic `1.13 λ/D` cosine-taper primary beam labelled <span class="prov-badge prov-placeholder">Placeholder</span>.
