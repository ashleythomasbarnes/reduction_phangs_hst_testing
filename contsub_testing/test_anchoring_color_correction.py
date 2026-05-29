import numpy as np
from astropy.stats import mad_std

from helpers import (
    get_bandpassinfo,
    get_electrons_2_ergcm2sA,
    get_hdu,
    get_contsub,
    anchor_hdu_dc_offset_to_reference,
)


def _median_bin_xy(x, y, n_bins=20, min_count=200):
    q = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(x, q))
    if edges.size <= 2:
        return x, y, 0
    bin_ids = np.digitize(x, edges[1:-1], right=False)
    x_med = []
    y_med = []
    used = 0
    for b in range(edges.size - 1):
        m = bin_ids == b
        if np.count_nonzero(m) < min_count:
            continue
        used += 1
        x_med.append(np.nanmedian(x[m]))
        y_med.append(np.nanmedian(y[m]))
    if used < 2:
        return x, y, 0
    return np.asarray(x_med), np.asarray(y_med), used


rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"
dict_bp = get_bandpassinfo(rootdir_bp)

hdu_bb1 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_bb2 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
hdu_nb1 = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu_bb1 = get_electrons_2_ergcm2sA(hdu_bb1)
hdu_bb2 = get_electrons_2_ergcm2sA(hdu_bb2)
hdu_nb1 = get_electrons_2_ergcm2sA(hdu_nb1)

# 1) DC-offset anchoring to F555W (no slope correction).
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

# 2) First-pass continuum prediction at Halpha.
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
hdu_cont_pred = output_hst[1]

f555 = hdu_bb1.data
f814 = hdu_bb2.data
nb = hdu_nb1.data
cont_pred = hdu_cont_pred.data

# 3) Colour map (F555W - F814W) in magnitudes.
colour = np.full_like(f555, np.nan, dtype=float)
mask_pos = (f555 > 0) & (f814 > 0)
colour[mask_pos] = -2.5 * np.log10(f555[mask_pos] / f814[mask_pos])

# 4) Identify continuum-dominated pixels by masking positive Halpha excess.
halpha_excess = nb - cont_pred
sigma_excess = mad_std(halpha_excess[np.isfinite(halpha_excess)])
n_sigma = 1.0
mask_cont = (halpha_excess <= n_sigma * sigma_excess)

# 5) Ratio r = NB / cont_pred as a function of colour.
valid = (
    mask_cont
    & np.isfinite(colour)
    & np.isfinite(nb)
    & np.isfinite(cont_pred)
    & (cont_pred > 0)
)
colour_vals = colour[valid]
ratio_vals = (nb[valid] / cont_pred[valid])

# 6) Bin in colour and compute robust median ratio per bin.
colour_bin, ratio_bin, bins_used = _median_bin_xy(
    colour_vals, ratio_vals, n_bins=20, min_count=200
)

# 7) Fit a smooth function s(colour).
poly_order = 2
coeff = np.polyfit(colour_bin, ratio_bin, poly_order)
scale_map = np.polyval(coeff, colour)

# 8) Apply the colour-dependent correction.
cont_scaled = cont_pred * scale_map
halpha_sub = nb - cont_scaled

print(f"[colour-fit] order={poly_order}, bins_used={bins_used}")
print(f"[colour-fit] coeff={coeff}")

hdu_out = hdu_nb1.copy()
hdu_out.data = np.array(halpha_sub, dtype=np.float32)
hdu_out.writeto(
    "./data_output/ngc2903_uvis_f657n_contsub_colour_scaled.fits",
    overwrite=True,
)
