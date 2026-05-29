from astropy.io import fits
import numpy as np

from helpers import (
    get_bandpassinfo,
    get_electrons_2_ergcm2sA,
    get_hdu,
    get_contsub,
    anchor_hdu_dc_offset_to_reference,
    scale_hdu_slope_only_to_reference,
)

rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"
dict_bp = get_bandpassinfo(rootdir_bp)

hdu_bb1 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_bb2 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
hdu_nb1 = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu_bb1 = get_electrons_2_ergcm2sA(hdu_bb1)
hdu_bb2 = get_electrons_2_ergcm2sA(hdu_bb2)
hdu_nb1 = get_electrons_2_ergcm2sA(hdu_nb1)

# 1) Anchor F814W and F657N to F555W using DC offset only.
hdu_bb2, fit_bb2 = anchor_hdu_dc_offset_to_reference(
    hdu_bb2, hdu_bb1, reference_label="F555W"
)
hdu_nb1, fit_nb1 = anchor_hdu_dc_offset_to_reference(
    hdu_nb1, hdu_bb1, reference_label="F555W"
)

print(
    f"[anchor-dc] F814W slope={fit_bb2['slope']:.4g}, "
    f"offset={fit_bb2['intercept']:.4g}, bins={fit_bb2['bins_used']}"
)
print(
    f"[anchor-dc] F657N slope={fit_nb1['slope']:.4g}, "
    f"offset={fit_nb1['intercept']:.4g}, bins={fit_nb1['bins_used']}"
)

# 2) Build the continuum image (no subtraction yet).
output_hst = get_contsub(
    hdu_nb1,
    hdu_bb1,
    hdu_bb2,
    dict_bp["UVIS_F657N"]["pivot"],
    dict_bp["UVIS_F555W"]["pivot"],
    dict_bp["UVIS_F814W"]["pivot"],
    contsub_space="linear",
)

hdu_contsub_lin = output_hst[0]
hdu_cont_lin = output_hst[1]

# 3) Scale the continuum to match the narrowband (slope only, through origin).
hdu_cont_scaled, fit_cont = scale_hdu_slope_only_to_reference(
    hdu_cont_lin,
    hdu_nb1,
    reference_label="F657N",
    bin_by="target",
)

print(
    f"[scale-slope] cont->F657N slope={fit_cont['slope']:.4g}, "
    f"bins={fit_cont['bins_used']} (bin_by={fit_cont['bin_by']})"
)

# 4) Subtract scaled continuum from the (anchored) narrowband image.
hdu_contsub_scaled = hdu_nb1.copy()
sub_data = hdu_nb1.data - hdu_cont_scaled.data
hdu_contsub_scaled.data = np.array(sub_data, dtype=np.float32)

fits.PrimaryHDU(hdu_cont_scaled.data, header=hdu_nb1.header).writeto(
    "./data_output/ngc2903_uvis_f657n_cont_scaled_slope.fits",
    overwrite=True,
)
hdu_contsub_scaled.writeto(
    "./data_output/ngc2903_uvis_f657n_contsub_linear_anchor_dc_then_slope.fits",
    overwrite=True,
)
