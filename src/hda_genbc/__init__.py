"""3GPP 5G NR Superposition Hybrid Digital-Analog Generative Broadcasting (HDA-GenBC)."""

from .dct_residual import (
    build_dct_matrix,
    build_radial_frequency_order,
    dct2d_pack,
    dct2d_unpack,
    pack_55tokens_to_660bits,
    unpack_660bits_to_ms0to4,
)
from .safe_sic import (
    analog_lmmse_distortion_theory,
    compute_fusion_lambda,
    crc_gated_sic_analog_estimate,
    qpsk_mutual_information_bits,
)
from .waveform import (
    compose_orthogonal_waveform,
    compose_superposition_waveform,
    generate_subband_rayleigh_channel,
    qpsk_modulate_bits,
    superposition_qpsk_llrs,
)

__all__ = [
    "build_dct_matrix",
    "build_radial_frequency_order",
    "dct2d_pack",
    "dct2d_unpack",
    "pack_55tokens_to_660bits",
    "unpack_660bits_to_ms0to4",
    "qpsk_modulate_bits",
    "compose_superposition_waveform",
    "compose_orthogonal_waveform",
    "generate_subband_rayleigh_channel",
    "superposition_qpsk_llrs",
    "crc_gated_sic_analog_estimate",
    "compute_fusion_lambda",
    "qpsk_mutual_information_bits",
    "analog_lmmse_distortion_theory",
]
