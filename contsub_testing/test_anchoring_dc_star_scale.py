from astropy.io import fits
from astropy.stats import sigma_clipped_stats, SigmaClip
from photutils.detection import DAOStarFinder
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture
from scipy.ndimage import binary_erosion
import numpy as np

from helpers import (
    get_bandpassinfo,
    get_electrons_2_ergcm2sA,
    get_hdu,
    get_contsub,
    anchor_hdu_dc_offset_to_reference,
)


def _erosion(data, erosion_size=100):
    structure=np.ones((erosion_size,erosion_size))
    return binary_erosion(~np.isnan(data), structure=structure).astype(bool) * data


def _median_bin_xy(x, y, n_bins=20, min_count=5):
    q = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(x, q)
    edges = np.unique(edges)
    if edges.size <= 2:
        return x, y, 0

    bin_ids = np.digitize(x, edges[1:-1], right=False)
    x_med = []
    y_med = []
    used_bins = 0
    for b in range(edges.size - 1):
        m = bin_ids == b
        count = np.count_nonzero(m)
        if count < min_count:
            continue
        used_bins += 1
        x_med.append(np.nanmedian(x[m]))
        y_med.append(np.nanmedian(y[m]))
    if used_bins < 2:
        return x, y, 0
    return np.asarray(x_med), np.asarray(y_med), used_bins


def _fit_slope_offset_binned(x, y, n_bins=20, min_count=5):
    x_fit, y_fit, used_bins = _median_bin_xy(x, y, n_bins=n_bins, min_count=min_count)
    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    return float(slope), float(intercept), int(used_bins)


rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"
dict_bp = get_bandpassinfo(rootdir_bp)

hdu_bb1 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_bb2 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
hdu_nb1 = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu_bb1 = get_electrons_2_ergcm2sA(hdu_bb1)
hdu_bb2 = get_electrons_2_ergcm2sA(hdu_bb2)
hdu_nb1 = get_electrons_2_ergcm2sA(hdu_nb1)

def _replace_zeros_with_nan(hdu):
    data = hdu.data.copy()
    data[data == 0] = np.nan
    hdu.data = data
    return hdu

hdu_bb1 = _replace_zeros_with_nan(hdu_bb1)
hdu_bb2 = _replace_zeros_with_nan(hdu_bb2)
hdu_nb1 = _replace_zeros_with_nan(hdu_nb1)

# 1) DC-offset anchoring to F555W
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

# 2) Build the continuum image (linear space)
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

# 3) Detect compact stellar sources in the continuum image
cont_data = hdu_cont_lin.data.copy()
cont_data[cont_data==0] = np.nan
cont_masked = cont_data
valid = np.isfinite(cont_masked)
# cont_masked = _erosion(cont_data, erosion_size=150)

mean, median, std = sigma_clipped_stats(cont_masked, sigma=5.0)
daofind = DAOStarFinder(threshold=std * 10, fwhm=2.0, roundhi=0.1, roundlo=-0.1)
sources = daofind(cont_masked - median, mask=~valid)

if sources is None or len(sources) == 0:
    raise RuntimeError("No stellar sources found in continuum image.")
else: 
    print(f"Found {len(sources)} stellar sources in continuum image for scaling.")

positions = np.transpose((sources["xcentroid"], sources["ycentroid"]))
apertures_stellar = CircularAperture(positions, r=5.0)
apertures_annulus = CircularAnnulus(positions, r_in=9, r_out=12)

# 4) Aperture photometry for continuum and narrowband
cont_stats = ApertureStats(cont_masked, apertures_stellar, sigma_clip=None)
cont_bkg_stats = ApertureStats(
    cont_masked, apertures_annulus, sigma_clip=SigmaClip(sigma=3.0, maxiters=10)
)
cont_background = cont_bkg_stats.median * cont_stats.sum_aper_area.value
cont_flux = cont_stats.sum - cont_background

nb_data = hdu_nb1.data.copy()
nb_data[~valid] = np.nan
nb_stats = ApertureStats(nb_data, apertures_stellar, sigma_clip=None)
nb_bkg_stats = ApertureStats(
    nb_data, apertures_annulus, sigma_clip=SigmaClip(sigma=3.0, maxiters=10)
)
nb_background = nb_bkg_stats.median * nb_stats.sum_aper_area.value
nb_flux = nb_stats.sum - nb_background

# 5) Fit slope + offset (binned) between continuum and narrowband stellar fluxes
mask_flux = np.isfinite(cont_flux) & np.isfinite(nb_flux)
cont_flux = np.array(cont_flux[mask_flux])
nb_flux = np.array(nb_flux[mask_flux])

if cont_flux.size < 10:
    raise RuntimeError("Not enough sources with valid fluxes to fit scaling.")

slope, intercept, used_bins = _fit_slope_offset_binned(
    cont_flux, nb_flux, n_bins=20, min_count=5
)
print(
    f"[scale-stars] slope={slope:.4g}, intercept={intercept:.4g}, bins={used_bins}"
)

# 6) Scale continuum image to narrowband and subtract
hdu_cont_scaled = hdu_cont_lin.copy()
# hdu_cont_scaled.data = np.array(hdu_cont_lin.data * slope + intercept, dtype=np.float32)

hdu_contsub_scaled = hdu_nb1.copy()
hdu_contsub_scaled.data = np.array(
    hdu_nb1.data - hdu_cont_scaled.data, dtype=np.float32
)

fits.PrimaryHDU(hdu_cont_scaled.data, header=hdu_nb1.header).writeto(
    "./data_output/ngc2903_uvis_f657n_cont_scaled_stars.fits",
    overwrite=True,
)
hdu_contsub_scaled.writeto(
    "./data_output/ngc2903_uvis_f657n_contsub_linear_dc_star_scale.fits",
    overwrite=True,
)
