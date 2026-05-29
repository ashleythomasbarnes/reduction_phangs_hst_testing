import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve_fft

from helpers import (
    get_bandpassinfo,
    get_electrons_2_ergcm2sA,
    get_hdu,
    get_contsub,
    anchor_hdu_dc_offset_to_reference,
)


def pixel_scale_arcsec(header):
    if "CDELT1" in header and "CDELT2" in header:
        scale_x = abs(header["CDELT1"])
        scale_y = abs(header["CDELT2"])
    if ("CD1_1" in header and "CD2_2" in header) or scale_x == 1 or scale_y == 1:
        cd11 = header["CD1_1"]
        cd12 = header.get("CD1_2", 0.0)
        cd21 = header.get("CD2_1", 0.0)
        cd22 = header["CD2_2"]
        scale_x = np.sqrt(cd11**2 + cd12**2)
        scale_y = np.sqrt(cd21**2 + cd22**2)
    else:
        raise ValueError("Header missing CDELT or CD matrix; cannot derive pixel scale.")
    return np.mean([abs(scale_x), abs(scale_y)]) * 3600.0


def smooth_hdu_gaussian(hdu, sigma_arcsec):
    pixscale = pixel_scale_arcsec(hdu.header)
    print(f"Pixel scale: {pixscale:.3f} arcsec/pixel")
    sigma_pix = sigma_arcsec / pixscale
    kernel = Gaussian2DKernel(sigma_pix)
    data = convolve_fft(
        hdu.data,
        kernel,
        normalize_kernel=True,
        nan_treatment="interpolate",
        preserve_nan=True,
        allow_huge=True,
    )
    out = hdu.copy()
    out.data = np.array(data, dtype=np.float32)
    return out, sigma_pix


rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"
dict_bp = get_bandpassinfo(rootdir_bp)

sigma_arcsec = 0.2
use_filter_nb = "F657N"  # or "F658N"

hdu_f555 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_f814 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
if use_filter_nb.upper() == "F658N":
    hdu_nb = get_hdu("./data/", "ngc2903_uvis_f658n_exp_drc_sci.fits")
    nb_key = "UVIS_F658N"
else:
    hdu_nb = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")
    nb_key = "UVIS_F657N"

hdu_f555 = get_electrons_2_ergcm2sA(hdu_f555)
hdu_f814 = get_electrons_2_ergcm2sA(hdu_f814)
hdu_nb = get_electrons_2_ergcm2sA(hdu_nb)

# Smooth with Gaussian (0.2 arcsec) before anchoring.
hdu_f555, sig_pix = smooth_hdu_gaussian(hdu_f555, sigma_arcsec)
hdu_f814, _ = smooth_hdu_gaussian(hdu_f814, sigma_arcsec)
hdu_nb, _ = smooth_hdu_gaussian(hdu_nb, sigma_arcsec)
print(f"[smooth] sigma_arcsec={sigma_arcsec}, sigma_pix={sig_pix:.3f}")

# Anchor F814 and NB to F555 via DC offset only.
hdu_f814, fit_f814 = anchor_hdu_dc_offset_to_reference(
    hdu_f814, hdu_f555, reference_label="F555W"
)
hdu_nb, fit_nb = anchor_hdu_dc_offset_to_reference(
    hdu_nb, hdu_f555, reference_label="F555W"
)

print(
    f"[anchor] F814W slope={fit_f814['slope']:.4g}, "
    f"offset={fit_f814['intercept']:.4g}, bins={fit_f814['bins_used']}"
)
print(
    f"[anchor] {nb_key.replace('UVIS_', '')} slope={fit_nb['slope']:.4g}, "
    f"offset={fit_nb['intercept']:.4g}, bins={fit_nb['bins_used']}"
)

# Continuum subtraction (linear space).
output_hst = get_contsub(
    hdu_nb,
    hdu_f555,
    hdu_f814,
    dict_bp[nb_key]["pivot"],
    dict_bp["UVIS_F555W"]["pivot"],
    dict_bp["UVIS_F814W"]["pivot"],
    contsub_space="linear",
)

hdu_contsub = output_hst[0]
hdu_cont = output_hst[1]

hdu_contsub.writeto(
    "./data_output/ngc2903_uvis_f657n_contsub_smooth_anchor.fits",
    overwrite=True,
)
hdu_cont.writeto(
    "./data_output/ngc2903_uvis_f657n_cont_smooth_anchor.fits",
    overwrite=True,
)
