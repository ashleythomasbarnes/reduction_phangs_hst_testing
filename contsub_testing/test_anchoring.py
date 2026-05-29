from helpers import get_bandpassinfo, get_electrons_2_ergcm2sA, get_hdu, get_contsub
from helpers import anchor_hdu_dc_offset_to_reference
import numpy as np

rootdir_bp = '/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/'
dict_bp = get_bandpassinfo(rootdir_bp)

galaxy = "ngc1365n"
filter = "f657n"

hdu_bb1 = get_hdu("./data/", f"{galaxy}_uvis_f438w_exp_drc_sci.fits")
hdu_bb2 = get_hdu("./data/", f"{galaxy}_uvis_f555w_exp_drc_sci.fits")
hdu_bb3 = get_hdu("./data/", f"{galaxy}_uvis_f814w_exp_drc_sci.fits")
hdu_nb1 = get_hdu("./data/", f"{galaxy}_uvis_{filter}_exp_drc_sci.fits")

hdu_bb1 = get_electrons_2_ergcm2sA(hdu_bb1)
hdu_bb2 = get_electrons_2_ergcm2sA(hdu_bb2)
hdu_bb3 = get_electrons_2_ergcm2sA(hdu_bb3)
hdu_nb1 = get_electrons_2_ergcm2sA(hdu_nb1)

hdu_bb1.data[hdu_bb1.data == 0] = np.nan
hdu_bb2.data[hdu_bb2.data == 0] = np.nan
hdu_bb3.data[hdu_bb3.data == 0] = np.nan
hdu_nb1.data[hdu_nb1.data == 0] = np.nan

# Subtract a DC offset so outskirts noise is centered on 0.
def subtract_dc_offset(hdu, mask, label):
    offset = np.nanmedian(hdu.data[mask])
    out = hdu.copy()
    out.data = np.array(out.data - offset, dtype=np.float32)
    print(f"[dc-offset] {label} median={offset:.4g}")
    return out, float(offset)


# Define "outskirts" as the faintest pixels in F555W.
finite = np.isfinite(hdu_bb2.data)
percentile = 20.0
threshold = np.nanpercentile(hdu_bb2.data[finite], percentile)
bg_mask = finite & (hdu_bb2.data <= threshold)

hdu_bb1, off_bb1 = subtract_dc_offset(hdu_bb1, bg_mask, "F438W")
hdu_bb2, off_bb2 = subtract_dc_offset(hdu_bb2, bg_mask, "F555W")
hdu_bb3, off_bb3 = subtract_dc_offset(hdu_bb3, bg_mask, "F814W")
hdu_nb1, off_nb1 = subtract_dc_offset(hdu_nb1, bg_mask, f"{filter.upper()}")

hdu_bb2, fit_bb2 = anchor_hdu_dc_offset_to_reference(
    hdu_bb2, hdu_bb1, reference_label="F438W"
)

hdu_bb3, fit_bb3 = anchor_hdu_dc_offset_to_reference(
    hdu_bb3, hdu_bb1, reference_label="F438W"
)

hdu_nb1, fit_nb1 = anchor_hdu_dc_offset_to_reference(
    hdu_nb1, hdu_bb1, reference_label="F438W"
)

print(
    f"[anchor] F555W slope={fit_bb2['slope']:.4g}, "
    f"offset={fit_bb2['intercept']:.4g}, bins={fit_bb2['bins_used']}"
)
print(
    f"[anchor] F814W slope={fit_bb3['slope']:.4g}, "
    f"offset={fit_bb3['intercept']:.4g}, bins={fit_bb3['bins_used']}"
)
print(
    f"[anchor] {filter.upper()} slope={fit_nb1['slope']:.4g}, "
    f"offset={fit_nb1['intercept']:.4g}, bins={fit_nb1['bins_used']}"
)

output_hst = get_contsub(
            hdu_nb1,
            hdu_bb2, 
            hdu_bb3,
            dict_bp[f"UVIS_{filter.upper()}"]["pivot"], 
            dict_bp["UVIS_F555W"]["pivot"], 
            dict_bp["UVIS_F814W"]["pivot"],
            contsub_space = 'linear'
            )

hdu_contsub_lin = output_hst[0]
hdu_cont_lin = output_hst[1]


output_hst = get_contsub(
            hdu_nb1,
            hdu_bb2, 
            hdu_bb3,
            dict_bp[f"UVIS_{filter.upper()}"]["pivot"], 
            dict_bp["UVIS_F555W"]["pivot"], 
            dict_bp["UVIS_F814W"]["pivot"],
            contsub_space = 'log'
            )

hdu_contsub_log = output_hst[0]
hdu_cont_log = output_hst[1]

hdu_bb1.writeto(f"./data_output/{galaxy}_uvis_f438w_anchor.fits", overwrite=True)
hdu_bb2.writeto(f"./data_output/{galaxy}_uvis_f555w_anchor.fits", overwrite=True)
hdu_bb3.writeto(f"./data_output/{galaxy}_uvis_f814w_anchor.fits", overwrite=True)
hdu_nb1.writeto(f"./data_output/{galaxy}_uvis_{filter}_anchor.fits", overwrite=True)

hdu_contsub_lin.writeto(f"./data_output/{galaxy}_uvis_{filter}_contsub_anchor_linear.fits", overwrite=True)
hdu_contsub_log.writeto(f"./data_output/{galaxy}_uvis_{filter}_contsub_anchor_log.fits", overwrite=True)
