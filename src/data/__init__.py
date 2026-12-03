"""Subpacote de ingestão, limpeza MNE/SSP + car_clean, banco Chebyshev e features Phinyomark/ruído."""

from .denoising import (  # noqa: F401
    CHEB_SUBBANDS_DEFAULT,
    FRONTAL_EOG_CANDIDATES,
    REF_EXCLUDE_ANATOMICAL,
    apply_frontal_eog_ssp_mne,
    butter_bandpass,
    butter_highpass,
    butter_lowpass,
    butter_notch,
    chebyshev_subband_filter,
    compute_subband_snrs_at_target,
    detect_bad_channels_robust,
    extract_explicit_noise_features,
    extract_time_domain_phinyomark,
    mec_inband_noise_variance,
    robust_z,
    suppress_transient_surges,
)
