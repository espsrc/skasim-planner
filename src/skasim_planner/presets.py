"""Radio observing presets and coordinate/name resolution."""

from __future__ import annotations

import re
import unicodedata
from typing import NamedTuple

from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import NameResolveError

TARGETS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("Demo field", ("demo",), "10h00m00.00s -30d00m00.0s"),
    ("COSMOS", ("cosmos field",), "10h00m28.60s +02d12m21.0s"),
    (
        "ECDFS",
        ("cdfs", "goods-s", "goodss", "chandra deep field south"),
        "03h32m28.00s -27d48m30.0s",
    ),
    ("XMM-LSS", ("xmmlss",), "02h22m00.00s -04d48m00.0s"),
    ("Lockman Hole", ("lockman",), "10h45m00.00s +58d00m00.0s"),
    ("ELAIS-N1", ("en1", "elaisn1"), "16h11m00.00s +55d00m00.0s"),
    ("ELAIS-S1", ("es1", "elaiss1"), "00h38m30.00s -44d00m00.0s"),
    ("Boötes", ("bootes", "bootes field"), "14h32m00.00s +34d30m00.0s"),
    ("M87", ("virgo a", "3c 274", "3c274", "ngc 4486", "ngc4486"), "12h30m49.42s +12d23m28.0s"),
    ("Centaurus A", ("cen a", "cena", "ngc 5128", "ngc5128"), "13h25m27.60s -43d01m09.0s"),
    ("Fornax A", ("ngc 1316", "ngc1316", "forna"), "03h22m41.70s -37d12m30.0s"),
    ("Cygnus A", ("cyg a", "cyga", "3c 405", "3c405"), "19h59m28.36s +40d44m02.1s"),
    ("Hydra A", ("3c 218", "3c218"), "09h18m05.67s -12d05m44.0s"),
    ("Pictor A", ("pic a", "pica"), "05h19m49.70s -45d46m44.0s"),
    ("Perseus A", ("ngc 1275", "ngc1275", "3c 84", "3c84"), "03h19m48.16s +41d30m42.1s"),
    ("3C 273", ("3c273",), "12h29m06.70s +02d03m08.6s"),
    ("3C 286", ("3c286",), "13h31m08.29s +30d30m33.0s"),
    ("3C 48", ("3c48",), "01h37m41.30s +33d09m35.1s"),
    ("3C 147", ("3c147",), "05h42m36.14s +49d51m07.2s"),
    ("3C 138", ("3c138",), "05h21m09.89s +16d38m22.1s"),
    ("PKS 1934-638", ("pks1934-638", "pks 1934-63", "1934-638"), "19h39m25.03s -63d42m45.6s"),
    ("PKS 0408-65", ("pks0408-65", "0408-65"), "04h08m20.38s -65d45m09.1s"),
    ("M82", ("ngc 3034", "ngc3034"), "09h55m52.70s +69d40m46.0s"),
    ("M31", ("andromeda", "ngc 224", "ngc224"), "00h42m44.30s +41d16m09.0s"),
    ("M51", ("ngc 5194", "ngc5194", "whirlpool"), "13h29m52.70s +47d11m43.0s"),
    ("M83", ("ngc 5236", "ngc5236"), "13h37m00.90s -29d51m56.0s"),
    ("NGC 253", ("ngc253", "sculptor galaxy"), "00h47m33.10s -25d17m18.0s"),
    ("NGC 4945", ("ngc4945",), "13h05m27.50s -49d28m06.0s"),
    ("NGC 6946", ("ngc6946",), "20h34m52.30s +60d09m14.0s"),
    ("Arp 220", ("arp220", "ic 4553"), "15h34m57.10s +23d30m11.0s"),
    ("NGC 6240", ("ngc6240",), "16h52m58.90s +02d24m03.0s"),
    ("Arp 299", ("arp299", "ngc 3690"), "11h28m31.00s +58d33m41.0s"),
    (
        "Sgr A*",
        ("sgr a", "sgra*", "sgra", "galactic centre", "galactic center"),
        "17h45m40.04s -29d00m28.2s",
    ),
    ("LMC", ("large magellanic cloud",), "05h23m34.50s -69d45m22.0s"),
    ("SMC", ("small magellanic cloud",), "00h52m44.80s -72d49m43.0s"),
    ("47 Tuc", ("ngc 104", "ngc104", "47tuc"), "00h24m05.67s -72d04m52.6s"),
    ("Crab Nebula", ("m1", "crab", "taurus a"), "05h34m31.94s +22d00m52.2s"),
    ("Vela pulsar", ("psr b0833-45", "vela"), "08h35m20.61s -45d10m34.9s"),
    ("Coma Cluster", ("abell 1656", "a1656", "coma"), "12h59m48.70s +27d58m50.0s"),
)

CONT = {
    "MID": {
        "1": (700, 700),
        "2": (1355, 810),
        "3": (2350, 1400),
        "4": (3990, 2380),
        "5a": (6550, 3900),
        "5b": (11850, 5000),
    },
    "LOW": {
        "full": (200, 300),
        "q1": (87.5, 75),
        "q2": (162.5, 75),
        "q3": (237.5, 75),
        "q4": (312.5, 75),
    },
    "VLA": {
        "4": (76, 12),
        "P": (352, 256),
        "L": (1500, 1000),
        "S": (3000, 2000),
        "C": (6000, 4000),
        "X": (10000, 4000),
        "Ku": (15000, 6000),
        "K": (22000, 8000),
        "Ka": (33000, 8000),
        "Q": (44000, 8000),
    },
    "e-MERLIN": {
        "L": (1510, 512),
        "C": (5000, 512),
        "K": (22000, 512),
    },
    "MeerKAT": {
        "UHF": (816, 544),
        "L": (1284, 856),
        "S0": (2187.5, 875),
        "S1": (2406.25, 875),
        "S2": (2625, 875),
        "S3": (2843.75, 875),
        "S4": (3062.5, 875),
    },
    # One contiguous CABB IF (2048 MHz); the second IF is not modelled.
    "ATCA": {
        "16cm": (2100, 2048),
        "4cm": (5500, 2048),
        "15mm": (21200, 2048),
        "7mm": (33000, 2048),
        "3mm": (93000, 2048),
    },
    # Standard ALMA continuum tunings; 7.5 GHz is the 4 x 1.875 GHz aggregate,
    # modelled as one contiguous band.
    "ALMA": {
        "1": (43000, 7500),
        "3": (97500, 7500),
        "4": (145000, 7500),
        "5": (203000, 7500),
        "6": (233000, 7500),
        "7": (343500, 7500),
        "8": (405000, 7500),
        "9": (679000, 7500),
        "10": (870000, 7500),
    },
    # One SWARM sideband (12 GHz, IF 4-16 GHz).
    "SMA": {
        "230": (230000, 12000),
        "345": (345000, 12000),
    },
    # One CARMA sideband (~4 GHz).
    "CARMA": {
        "1cm": (31000, 4000),
        "3mm": (100000, 4000),
        "1mm": (230000, 4000),
    },
    "LOFAR": {
        "LBA": (54, 24),
        "HBA Low": (144, 48),
        "HBA Mid": (200, 48),
        "HBA High": (230, 32),
    },
}
LINEF = {
    "HI 21 cm": 1420.405752,
    "OH 1612": 1612.231,
    "OH 1665": 1665.402,
    "OH 1667": 1667.359,
    "OH 1720": 1720.53,
    "CH3OH 6.7 GHz": 6668.5192,
    "H2O 22 GHz": 22235.080,
    "NH3 (1,1)": 23694.4955,
    "SiO 43 GHz": 43122.027,
}
ZOOMW = (0.78125, 1.5625, 3.125, 6.25, 12.5, 25, 50, 100, 200)  # MHz
CHW = (0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000)  # kHz

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_SEXAGESIMAL = re.compile(
    r"(\d{1,2})h\s*(\d{1,2})m\s*(\d{1,2}(?:\.\d*)?)s?\s*"
    r"([+-]?\d{1,2})d\s*(\d{1,2})m\s*(\d{1,2}(?:\.\d*)?)s?",
    re.IGNORECASE,
)
_COORD_CHARS = str.maketrans("−–°º′’'\"″”,", "--ddmmmsss ")


class Coordinates(NamedTuple):
    ra_deg: float
    dec_deg: float


class ResolvedTarget(NamedTuple):
    ra_deg: float
    dec_deg: float
    source: str
    name: str | None = None


def parse_coords(text: str) -> Coordinates | None:
    """Parse RA/Dec, with plain numbers in degrees and sexagesimal RA in hours."""
    text = text.translate(_COORD_CHARS).strip()
    match = _SEXAGESIMAL.fullmatch(text)
    parts = match.groups() if match else text.replace(":", " ").split()
    if not all(re.fullmatch(_NUMBER, part) for part in parts):
        return None
    if len(parts) == 2:
        ra, dec = map(float, parts)
    elif len(parts) == 6:
        h, hm, hs, d, dm, ds = map(float, parts)
        if not (h >= 0 and all(0 <= value < 60 for value in (hm, hs, dm, ds))):
            return None
        ra = 15 * (h + hm / 60 + hs / 3600)
        dec = (-1 if parts[3].startswith("-") else 1) * (abs(d) + dm / 60 + ds / 3600)
    else:
        return None
    if 0 <= ra < 360 and -90 <= dec <= 90:
        return Coordinates(ra, dec)
    return None


def _normalise_name(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text.casefold())
        if not (unicodedata.combining(char) or char.isspace() or char in "_-*−–")
    )


_OFFLINE_TARGETS = {
    _normalise_name(alias): (name, center)
    for name, aliases, center in TARGETS
    for alias in (name, *aliases)
}


def parse_center(text: str) -> ResolvedTarget | None:
    """Parse coordinates or look up a built-in target alias without network access."""
    coordinates = parse_coords(text)
    if coordinates is not None:
        return ResolvedTarget(*coordinates, "coords")
    target = _OFFLINE_TARGETS.get(_normalise_name(text))
    if target is not None:
        name, center = target
        coordinates = parse_coords(center)
        assert coordinates is not None
        return ResolvedTarget(*coordinates, "list", name)
    return None


_COORDINATE_TEXT = re.compile(r"[\d\s+\-−–.,:;/hmsdº°'\"′″]*", re.IGNORECASE)


def resolve_target_name(query: str, allow_online: bool = True) -> ResolvedTarget | None:
    target = parse_center(query)
    # Mistyped coordinates are not a name to ask an online service for.
    if target is not None or not allow_online or _COORDINATE_TEXT.fullmatch(query):
        return target
    try:
        sky = SkyCoord.from_name(query.strip()).icrs
    except (NameResolveError, OSError, ValueError):
        return None
    return ResolvedTarget(float(sky.ra.deg), float(sky.dec.deg), "sesame", query.strip())
