"""Sky-model loading, validation, and built-in demos."""

from .background import (
    COUNTS_REFERENCE,
    COUNTS_SHORT_REF,
    S_FLOOR_JY,
    S_MAX_JY,
    BackgroundCatalogueResult,
    differential_counts_per_sr,
    flux_limit_for_density_sr,
    generate_background_catalogue,
    integral_counts_per_deg2,
    integral_counts_per_sr,
    median_angular_size_arcsec,
)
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
from .transform import (
    model_intrinsic_geometry,
    move_celestial_wcs,
    move_model_to_center,
    rotate_spherical_coords,
)

__all__ = [
    "COUNTS_REFERENCE",
    "COUNTS_SHORT_REF",
    "DEMOS",
    "S_FLOOR_JY",
    "S_MAX_JY",
    "BackgroundCatalogueResult",
    "CatalogSource",
    "InlineSourceInput",
    "SkyModelDescriptor",
    "build_inline_catalogue",
    "demo_catalogue",
    "demo_frii",
    "demo_hi",
    "differential_counts_per_sr",
    "flux_limit_for_density_sr",
    "footprint_radius_deg",
    "generate_background_catalogue",
    "integral_counts_per_deg2",
    "integral_counts_per_sr",
    "is_casa_image_dir",
    "load_alpha_fits",
    "load_casa_image",
    "load_catalogue",
    "load_continuum_i_alpha",
    "load_csv_catalogue",
    "load_json_catalogue",
    "load_spectral_cube",
    "load_stokes_i_fits",
    "median_angular_size_arcsec",
    "model_intrinsic_geometry",
    "move_celestial_wcs",
    "move_model_to_center",
    "rotate_spherical_coords",
    "validate_models",
]
