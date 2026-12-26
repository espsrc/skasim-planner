"""Tests for VizieR-friendly CSV/TSV/pipe catalogues and VOTable (.vot/.xml) support (G6)."""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from skasim_planner.api.app import create_app
from skasim_planner.models import (
    load_catalogue,
    load_csv_catalogue,
    load_votable_catalogue,
)


class TestVizierCsvAndTsv:
    def test_vizier_tsv_with_units_row_sexagesimal_and_blank_optional(self):
        tsv = "\n".join(
            [
                "# VizieR-like TSV export",
                "RAJ2000\tDEJ2000\tSint\talpha\tMajAxis\tMinAxis\tPA",
                '"h:m:s"\t"d:m:s"\tmJy\t\tarcsec\tarcsec\tdeg',
                "---\t---\t---\t---\t---\t---\t---",
                "10 00 00.0\t-30 00 00.0\t12.5\t-0.85\t4.2\t2.1\t35.0",
                "10:04:00.0\t-29:30:00.0\t500.0\t\t\t\t",
                "10h08m00s\t-30d15m00s\t25.0\t---\t--\t-\tNaN",
            ]
        )
        model = load_csv_catalogue(tsv, name="vizier.tsv")
        assert model.kind == "component_sky_model"
        assert model.converted is True
        assert len(model.sources) == 3

        s0, s1, s2 = model.sources
        assert s0.ra == pytest.approx(150.0, abs=1e-6)
        assert s0.dec == pytest.approx(-30.0, abs=1e-6)
        assert s0.I == pytest.approx(0.0125, rel=1e-6)
        assert s0.spec_index == pytest.approx(-0.85)
        assert s0.major_axis == pytest.approx(4.2)
        assert s0.minor_axis == pytest.approx(2.1)
        assert s0.pa == pytest.approx(35.0)

        # Row 2: blank optional fields fall back cleanly to defaults
        assert s1.ra == pytest.approx(151.0, abs=1e-6)
        assert s1.dec == pytest.approx(-29.5, abs=1e-6)
        assert s1.I == pytest.approx(0.5, rel=1e-6)
        assert s1.spec_index == pytest.approx(-0.7)
        assert s1.major_axis == pytest.approx(0.0)
        assert s1.minor_axis == pytest.approx(0.0)
        assert s1.ref_freq == pytest.approx(1.4e9)

        # Row 3: dash/NaN optional fields fall back cleanly to defaults
        assert s2.ra == pytest.approx(152.0, abs=1e-6)
        assert s2.dec == pytest.approx(-30.25, abs=1e-6)
        assert s2.I == pytest.approx(0.025, rel=1e-6)
        assert s2.spec_index == pytest.approx(-0.7)

    def test_header_unit_suffixes_and_parentheses(self):
        csv_text = "\n".join(
            [
                "_RAJ2000 (deg),_DEJ2000 (deg),flux_ujy,freq_mhz,maj_arcmin,min_arcmin,spec_index",
                "150.25,-30.50,250.0,150.0,0.5,0.25,",
                "150.50,-30.25,1000.0,150.0,0.0,0.0,-0.9",
            ]
        )
        model = load_csv_catalogue(csv_text, name="lotss_cutout.csv")
        assert len(model.sources) == 2
        s0, s1 = model.sources
        assert s0.ra == pytest.approx(150.25)
        assert s0.dec == pytest.approx(-30.50)
        assert s0.I == pytest.approx(250e-6, rel=1e-6)
        assert s0.ref_freq == pytest.approx(150e6, rel=1e-6)
        assert s0.major_axis == pytest.approx(30.0, rel=1e-6)
        assert s0.minor_axis == pytest.approx(15.0, rel=1e-6)
        assert s0.spec_index == pytest.approx(-0.7)

        assert s1.I == pytest.approx(1e-3, rel=1e-6)
        assert s1.spec_index == pytest.approx(-0.9)

    def test_pipe_delimited_vizier_table(self):
        pipe_text = "\n".join(
            [
                "# Pipe-separated VizieR output",
                "RA_ICRS | DE_ICRS | S1.4 (mJy) | alpha",
                "--------|---------|------------|------",
                "10:00:00 | -30:00:00 | 42.0 | -0.6",
                "10:02:00 | -30:10:00 | 8.5 | ",
            ]
        )
        # Note: S1.4 isn't a generic alias unless flux/s_int/f1.4; verify S_int works with pipes:
        pipe_text = pipe_text.replace("S1.4 (mJy)", "S_int (mJy)")
        model = load_csv_catalogue(pipe_text, name="pipe.txt")
        assert len(model.sources) == 2
        assert model.sources[0].I == pytest.approx(0.042, rel=1e-6)
        assert model.sources[1].I == pytest.approx(0.0085, rel=1e-6)
        assert model.sources[1].spec_index == pytest.approx(-0.7)

    def test_negative_zero_declinations_and_gfm_pipe_table(self):
        gfm = "\n".join(
            [
                "| RAJ2000 | DEJ2000 | Sint (mJy/beam) | MajAxis (arcsec) | MinAxis (arcsec) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                "| 10 00 00.0 | -00 12 34.5 | 12.0 | 5.0 | |",
                "| 10:00:00.0 | -00:12:34.5 | 8.0 | 0.0 | 0.0 |",
                "| 10h00m00.0s | −00d12m34.5s | 4.0 | 6.0 | 3.0 |",
            ]
        )
        model = load_csv_catalogue(gfm, name="gfm.txt")
        expected_dec = -(12.0 / 60.0 + 34.5 / 3600.0)
        assert len(model.sources) == 3
        for src in model.sources:
            assert src.dec == pytest.approx(expected_dec, abs=1e-6)
            assert src.dec < 0.0
        # Row 0: blank MinAxis normalizes to circular Gaussian (minor == major)
        assert model.sources[0].I == pytest.approx(0.012, rel=1e-6)
        assert model.sources[0].major_axis == pytest.approx(5.0)
        assert model.sources[0].minor_axis == pytest.approx(5.0)
        assert model.sources[2].major_axis == pytest.approx(6.0)
        assert model.sources[2].minor_axis == pytest.approx(3.0)

    def test_cds_power_of_ten_and_beam_units_and_unknown_unit_rejected(self):
        cds_tsv = "\n".join(
            [
                "RAJ2000\tDEJ2000\tSint\tFreq",
                "deg\tdeg\t10-3Jy/beam\t10+6Hz",
                "---\t---\t---\t---",
                "150.0\t-30.0\t25.0\t1400.0",
            ]
        )
        model = load_csv_catalogue(cds_tsv, name="cds.tsv")
        assert model.sources[0].I == pytest.approx(0.025, rel=1e-6)
        assert model.sources[0].ref_freq == pytest.approx(1.4e9, rel=1e-6)

        # Unrecognized flux unit in header must raise ValueError, never silently default to 1.0
        bad_unit = "ra,dec,flux (K)\n150.0,-30.0,10.0\n"
        with pytest.raises(ValueError, match="Unrecognized flux unit"):
            load_csv_catalogue(bad_unit, name="bad_unit.csv")

        # minor_axis > major_axis must raise ValueError
        bad_gauss = "ra,dec,I,major_axis,minor_axis\n150.0,-30.0,1.0,2.0,5.0\n"
        with pytest.raises(ValueError, match="minor_axis"):
            load_csv_catalogue(bad_gauss, name="bad_gauss.csv")

    def test_whitespace_sexagesimal_triplets_and_bad_column_count_rejection(self):
        ws_ok = "\n".join(
            [
                "RAJ2000 DEJ2000 Sint_mJy alpha",
                "10 00 00.0 -00 12 34.5 15.0 -0.8",
                "10:04:00.0 -30:00:00.0 20.0 -0.7",
            ]
        )
        model = load_csv_catalogue(ws_ok, name="ws_sexagesimal.txt")
        assert len(model.sources) == 2
        assert model.sources[0].ra == pytest.approx(150.0, abs=1e-6)
        assert model.sources[0].dec == pytest.approx(-(12.0 / 60.0 + 34.5 / 3600.0), abs=1e-6)
        assert model.sources[0].I == pytest.approx(0.015, rel=1e-6)
        assert model.sources[0].spec_index == pytest.approx(-0.8)

        # Misaligned whitespace row (extra token in name/comment) must be rejected, not shifted
        ws_bad = "ra dec I alpha\n150.0 -30.0 1.0 -0.7 extra_garbage\n"
        with pytest.raises(ValueError, match="whitespace-separated columns"):
            load_csv_catalogue(ws_bad, name="ws_bad.txt")


_SAMPLE_VOTABLE = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="nvss_cutout">
      <FIELD name="col_ra" datatype="double" unit="deg" ucd="pos.eq.ra;meta.main"/>
      <FIELD name="col_dec" datatype="double" unit="deg" ucd="pos.eq.dec;meta.main"/>
      <FIELD name="col_flux" datatype="float" unit="mJy"
             ucd="phot.flux.density;em.radio.750-1500MHz"/>
      <FIELD name="col_alpha" datatype="float" ucd="spect.index"/>
      <FIELD name="col_maj" datatype="float" unit="arcsec" ucd="phys.angSize.smajAxis"/>
      <FIELD name="col_freq" datatype="float" unit="MHz" ucd="em.freq"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>150.0</TD><TD>-30.0</TD><TD>15.0</TD><TD>-0.8</TD><TD>6.0</TD><TD>1400.0</TD></TR>
          <TR><TD>150.1</TD><TD>-30.05</TD><TD>2.5</TD><TD></TD><TD></TD><TD>1400.0</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>
"""

_SEXAGESIMAL_VOTABLE = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="vizier_sexagesimal">
      <FIELD name="RAJ2000" datatype="char" arraysize="*"
             unit="&quot;h:m:s&quot;" ucd="pos.eq.ra"/>
      <FIELD name="DEJ2000" datatype="char" arraysize="*"
             unit="&quot;d:m:s&quot;" ucd="pos.eq.dec"/>
      <FIELD name="Fint" datatype="float" unit="uJy" ucd="phot.flux.density"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>10 00 00.0</TD><TD>-30 00 00.0</TD><TD>500.0</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>
"""

_HOUR_AND_BEAM_VOTABLE = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="ra_hours_mjy_beam">
      <FIELD name="RA" datatype="double" unit="h" ucd="pos.eq.ra"/>
      <FIELD name="Dec" datatype="double" unit="deg" ucd="pos.eq.dec"/>
      <FIELD name="Speak" datatype="float" unit="mJy/beam" ucd="phot.flux.density"/>
      <FIELD name="MajAxis" datatype="float" unit="arcsec" ucd="phys.angSize.smajAxis"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>10.0</TD><TD>-30.0</TD><TD>25.0</TD><TD>4.0</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>
"""


class TestVotableCatalogue:
    def test_votable_ucd_detection_units_and_masked_optionals(self):
        model = load_votable_catalogue(_SAMPLE_VOTABLE, name="nvss.vot")
        assert model.kind == "component_sky_model"
        assert model.converted is True
        assert len(model.sources) == 2

        s0, s1 = model.sources
        assert s0.ra == pytest.approx(150.0)
        assert s0.dec == pytest.approx(-30.0)
        assert s0.I == pytest.approx(0.015, rel=1e-6)
        assert s0.spec_index == pytest.approx(-0.8, rel=1e-6)
        assert s0.major_axis == pytest.approx(6.0, rel=1e-6)
        assert s0.ref_freq == pytest.approx(1.4e9, rel=1e-6)

        # Second row has empty alpha and major axis -> defaults
        assert s1.I == pytest.approx(0.0025, rel=1e-6)
        assert s1.spec_index == pytest.approx(-0.7)
        assert s1.major_axis == pytest.approx(0.0)
        # First row had major_axis=6.0 with no minor_axis column -> circular Gaussian
        assert s0.minor_axis == pytest.approx(6.0, rel=1e-6)

    def test_votable_ra_hours_and_mjy_per_beam(self):
        model = load_votable_catalogue(_HOUR_AND_BEAM_VOTABLE, name="hours.vot")
        assert len(model.sources) == 1
        s0 = model.sources[0]
        assert s0.ra == pytest.approx(150.0, abs=1e-6)
        assert s0.dec == pytest.approx(-30.0, abs=1e-6)
        assert s0.I == pytest.approx(0.025, rel=1e-6)
        assert s0.major_axis == pytest.approx(4.0, rel=1e-6)
        assert s0.minor_axis == pytest.approx(4.0, rel=1e-6)

    def test_votable_sexagesimal_and_microjansky(self, tmp_path):
        vot_path = tmp_path / "vizier.vot"
        vot_path.write_text(_SEXAGESIMAL_VOTABLE, encoding="utf-8")
        model = load_catalogue(vot_path)
        assert model.path.endswith(".json")
        assert len(model.sources) == 1
        s0 = model.sources[0]
        assert s0.ra == pytest.approx(150.0, abs=1e-6)
        assert s0.dec == pytest.approx(-30.0, abs=1e-6)
        assert s0.I == pytest.approx(5e-4, rel=1e-6)

    def test_api_upload_votable_and_tsv_and_bundle_export(self):
        client = TestClient(create_app())

        res_vot = client.post(
            "/api/models",
            files={"file": ("nvss.vot", _SAMPLE_VOTABLE.encode("utf-8"), "application/xml")},
        )
        assert res_vot.status_code == 200, res_vot.text
        sid = res_vot.json()["session_id"]
        vot_id = res_vot.json()["model"]["model_id"]
        assert res_vot.json()["model"]["n_sources"] == 2

        tsv = "RAJ2000\tDEJ2000\tSint (mJy)\talpha\n10:00:00\t-30:00:00\t10.0\t\n"
        res_tsv = client.post(
            "/api/models",
            data={"session_id": sid},
            files={"file": ("vizier.tsv", tsv.encode("utf-8"), "text/tab-separated-values")},
        )
        assert res_tsv.status_code == 200, res_tsv.text
        tsv_id = res_tsv.json()["model"]["model_id"]
        assert res_tsv.json()["model"]["n_sources"] == 1

        # Bundle export converts & merges both into valid SKASim JSON
        presets = client.get("/api/presets").json()
        bundle = client.post(
            "/api/config/bundle",
            json={
                "config": presets["default_state"]["config"],
                "session_id": sid,
                "model_ids": [vot_id, tsv_id],
                "merge_catalogues": True,
            },
        )
        assert bundle.status_code == 200, bundle.text
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            names = zf.namelist()
            cat_entries = [n for n in names if n.endswith("combined_catalogue.json")]
            assert len(cat_entries) == 1
            rows = json.loads(zf.read(cat_entries[0]))
            assert len(rows) == 3
            assert all(k in rows[0] for k in ("ra", "dec", "I", "spec_index", "ref_freq"))
