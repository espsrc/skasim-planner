"""Sky-model loading, validation, and built-in demos."""

from .casa_image import is_casa_image_dir, load_casa_image
from .demos import DEMOS, demo_catalogue, demo_frii, demo_hi
from .loaders import (
    footprint_radius_deg,
    load_alpha_fits,
    load_catalogue,
    load_continuum_i_alpha,
    load_csv_catalogue,
    load_json_catalogue,
    load_spectral_cube,
    load_stokes_i_fits,
    validate_models,
)
from .schemas import CatalogSource, InlineSourceInput, SkyModelDescriptor, build_inline_catalogue

__all__ = [
    "DEMOS",
    "CatalogSource",
    "InlineSourceInput",
    "SkyModelDescriptor",
    "build_inline_catalogue",
    "demo_catalogue",
    "demo_frii",
    "demo_hi",
    "footprint_radius_deg",
    "is_casa_image_dir",
    "load_alpha_fits",
    "load_casa_image",
    "load_catalogue",
    "load_continuum_i_alpha",
    "load_csv_catalogue",
    "load_json_catalogue",
    "load_spectral_cube",
    "load_stokes_i_fits",
    "validate_models",
]
