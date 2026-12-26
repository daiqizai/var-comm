"""Geometry-Aware 64-QAM Index Modulation and Dual-Path Discrete-KV / Soft-Reconstruction Demodulation."""

from .constellation_lattice import (
    balanced_2d_grid_assignment_64,
    build_3gpp_64qam_bit_tables,
    build_codebook_index_maps,
    build_square_16qam_gray,
    build_square_64qam_gray,
    compute_1step_qam_neighbor_distortion,
)
from .dualpath_posterior import (
    app_llrs_to_vq_loglik,
    centered_posterior_norm_ratio,
    dualpath_token_routing,
    pack_tokens_to_bits,
    posterior_risk_decomposition,
    simulate_64qam_channel_loglik,
)

__all__ = [
    "build_square_64qam_gray",
    "build_square_16qam_gray",
    "build_3gpp_64qam_bit_tables",
    "balanced_2d_grid_assignment_64",
    "build_codebook_index_maps",
    "compute_1step_qam_neighbor_distortion",
    "simulate_64qam_channel_loglik",
    "pack_tokens_to_bits",
    "app_llrs_to_vq_loglik",
    "centered_posterior_norm_ratio",
    "posterior_risk_decomposition",
    "dualpath_token_routing",
]
