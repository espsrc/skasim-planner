"""Write in-memory sky models (the built-in demos) as FITS files SKASim can read."""

from __future__ import annotations

import io

import numpy as np
from astropy.io import fits

from .schemas import SkyModelDescriptor


def model_fits_bytes(model: SkyModelDescriptor) -> bytes:
    """FITS bytes for an image model held in memory (2D map or a (channel, y, x) cube).

    2D maps keep their celestial WCS and BUNIT; spectral-index maps stay dimensionless. Cubes
    get a linear FREQ axis (channel centres in Hz) and SPECSYS, which is how the planner's
    loaders and SKASim read them back.
    """
    if model.data is None or model.wcs is None:
        raise ValueError(f"{model.name}: no image data to write.")
    header = model.wcs.celestial.to_header()
    data = np.asarray(model.data, dtype=np.float32)
    if model.kind == "spectral_cube":
        freqs = np.asarray(model.frequencies_hz, dtype=np.float64)
        if data.ndim != 3 or freqs.size != data.shape[0]:
            raise ValueError(f"{model.name}: cube data and channel frequencies disagree.")
        step = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
        if freqs.size > 2 and not np.allclose(np.diff(freqs), step, rtol=1e-9, atol=0):
            raise ValueError(f"{model.name}: only evenly spaced channels can be written.")
        if freqs.size == 1 and model.frequency_edges_hz is not None:
            edges = np.asarray(model.frequency_edges_hz, dtype=np.float64)
            step = float(edges[1] - edges[0])
        header["WCSAXES"] = 3
        header["CTYPE3"] = "FREQ"
        header["CUNIT3"] = "Hz"
        header["CRPIX3"] = 1.0
        header["CRVAL3"] = float(freqs[0])
        header["CDELT3"] = step
        if model.specsys:
            header["SPECSYS"] = model.specsys
    elif data.ndim != 2:
        raise ValueError(f"{model.name}: expected a 2D image, found shape {data.shape}.")
    if model.kind != "alpha" and model.bunit:
        header["BUNIT"] = model.bunit
    buf = io.BytesIO()
    fits.PrimaryHDU(data=data, header=header).writeto(buf)
    return buf.getvalue()
