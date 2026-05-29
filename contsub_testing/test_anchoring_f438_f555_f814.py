import numpy as np

from helpers import (
    get_bandpassinfo,
    get_electrons_2_ergcm2sA,
    get_hdu,
    anchor_hdu_dc_offset_to_reference,
)


rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"
dict_bp = get_bandpassinfo(rootdir_bp)

hdu_f438 = get_hdu("./data/", "ngc2903_uvis_f438w_exp_drc_sci.fits")
hdu_f555 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_f814 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
hdu_f657n = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu_f438 = get_electrons_2_ergcm2sA(hdu_f438)
hdu_f555 = get_electrons_2_ergcm2sA(hdu_f555)
hdu_f814 = get_electrons_2_ergcm2sA(hdu_f814)
hdu_f657n = get_electrons_2_ergcm2sA(hdu_f657n)

# Anchor F438W, F814W, and F657N to F555W using DC offset only.
hdu_f438, fit_f438 = anchor_hdu_dc_offset_to_reference(
    hdu_f438, hdu_f555, reference_label="F555W"
)
hdu_f814, fit_f814 = anchor_hdu_dc_offset_to_reference(
    hdu_f814, hdu_f555, reference_label="F555W"
)
hdu_f657n, fit_f657n = anchor_hdu_dc_offset_to_reference(
    hdu_f657n, hdu_f555, reference_label="F555W"
)

print(
    f"[anchor-dc] F438W slope={fit_f438['slope']:.4g}, "
    f"offset={fit_f438['intercept']:.4g}, bins={fit_f438['bins_used']}"
)
print(
    f"[anchor-dc] F814W slope={fit_f814['slope']:.4g}, "
    f"offset={fit_f814['intercept']:.4g}, bins={fit_f814['bins_used']}"
)
print(
    f"[anchor-dc] F657N slope={fit_f657n['slope']:.4g}, "
    f"offset={fit_f657n['intercept']:.4g}, bins={fit_f657n['bins_used']}"
)

# Fit a linear continuum (flux vs wavelength) through F438W, F555W, F814W
# per pixel, then evaluate at Halpha to build the continuum prediction.
f438 = hdu_f438.data
f555 = hdu_f555.data
f814 = hdu_f814.data
nb = hdu_f657n.data

lam_438 = dict_bp["UVIS_F438W"]["pivot"]
lam_555 = dict_bp["UVIS_F555W"]["pivot"]
lam_814 = dict_bp["UVIS_F814W"]["pivot"]
lam_ha = dict_bp["UVIS_F657N"]["pivot"]

x1 = lam_438
x2 = lam_555
x3 = lam_814
x_ha = lam_ha

y1 = f438
y2 = f555
y3 = f814

mask = np.isfinite(y1) & np.isfinite(y2) & np.isfinite(y3)

sum_x = x1 + x2 + x3
sum_x2 = x1 * x1 + x2 * x2 + x3 * x3
denom = 3.0 * sum_x2 - sum_x * sum_x
if denom == 0:
    raise ValueError("Invalid wavelength configuration for linear fit.")

sum_y = y1 + y2 + y3
sum_xy = x1 * y1 + x2 * y2 + x3 * y3

slope = (3.0 * sum_xy - sum_x * sum_y) / denom
intercept = (sum_y - slope * sum_x) / 3.0

y_pred = intercept + slope * x_ha
cont_pred = np.full_like(nb, np.nan, dtype=float)
cont_pred[mask] = y_pred[mask]

cont_pred[~np.isfinite(cont_pred)] = np.nan
cont_pred_f32 = np.array(cont_pred, dtype=np.float32)

halpha_sub = nb - cont_pred
halpha_sub = np.array(halpha_sub, dtype=np.float32)

hdu_cont = hdu_f657n.copy()
hdu_cont.data = cont_pred_f32
hdu_cont.writeto(
    "./data_output/ngc2903_uvis_f657n_cont_pred_f438_f555_f814.fits",
    overwrite=True,
)

hdu_sub = hdu_f657n.copy()
hdu_sub.data = halpha_sub
hdu_sub.writeto(
    "./data_output/ngc2903_uvis_f657n_contsub_f438_f555_f814.fits",
    overwrite=True,
)
