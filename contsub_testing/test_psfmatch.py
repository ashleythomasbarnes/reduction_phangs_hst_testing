from helpers import get_bandpassinfo, get_electrons_2_ergcm2sA, get_hdu, get_contsub
from astropy.io import fits
from astropy.convolution import convolve_fft
import numpy as np

rootdir_bp = '/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/'
dict_bp = get_bandpassinfo(rootdir_bp)

galaxy = "ngc2903"

hdu_bb1 = get_hdu("./data/", f"{galaxy}_uvis_f555w_exp_drc_sci.fits")
hdu_bb2 = get_hdu("./data/", f"{galaxy}_uvis_f814w_exp_drc_sci.fits")
hdu_nb1 = get_hdu("./data/", f"{galaxy}_uvis_f657n_exp_drc_sci.fits")

hdu_bb1 = get_electrons_2_ergcm2sA(hdu_bb1)
hdu_bb2 = get_electrons_2_ergcm2sA(hdu_bb2)
hdu_nb1 = get_electrons_2_ergcm2sA(hdu_nb1)

def _load_psf(path):
    psf = fits.getdata(path).astype(float)
    psf[~np.isfinite(psf)] = 0.0
    total = psf.sum()
    if total <= 0:
        raise ValueError(f"PSF has non-positive sum: {path}")
    return psf / total


def _combine_psfs(psf_a, psf_b):
    combined = convolve_fft(
        psf_a,
        psf_b,
        normalize_kernel=False,
        nan_treatment="fill",
        fill_value=0.0,
        preserve_nan=False,
        allow_huge=True,
    )
    combined[~np.isfinite(combined)] = 0.0
    total = combined.sum()
    if total <= 0:
        raise ValueError("Combined PSF has non-positive sum")
    return combined / total


def _convolve_hdu(hdu, kernel):
    data = convolve_fft(
        hdu.data,
        kernel,
        normalize_kernel=False,
        nan_treatment="interpolate",
        preserve_nan=True,
        allow_huge=True,
    )
    out = hdu.copy()
    out.data = np.array(data, dtype=np.float32)
    return out


# Match PSFs by convolving each band with the other two PSFs.
psf_f555w = _load_psf("./psfs/hst_wfc3_uvis_f555w_driz_psf_model.fits")
psf_f658n = _load_psf("./psfs/hst_wfc3_uvis_f658n_driz_psf_model.fits")
psf_f814w = _load_psf("./psfs/hst_wfc3_uvis_f814w_driz_psf_model.fits")

kernel_for_f555w = _combine_psfs(psf_f658n, psf_f814w)
kernel_for_f658n = _combine_psfs(psf_f555w, psf_f814w)
kernel_for_f814w = _combine_psfs(psf_f555w, psf_f658n)

hdu_bb1 = _convolve_hdu(hdu_bb1, kernel_for_f555w)
hdu_nb1 = _convolve_hdu(hdu_nb1, kernel_for_f658n)
hdu_bb2 = _convolve_hdu(hdu_bb2, kernel_for_f814w)


output_hst = get_contsub(
            hdu_nb1,
            hdu_bb1, 
            hdu_bb2,
            dict_bp["UVIS_F657N"]["pivot"], 
            dict_bp["UVIS_F555W"]["pivot"], 
            dict_bp["UVIS_F814W"]["pivot"],
            contsub_space = 'linear'
            )

hdu_contsub_lin = output_hst[0]
hdu_cont_lin = output_hst[1]

hdu_contsub_lin.writeto(f"./data_output/{galaxy}_uvis_f658n_contsub_linear_psfmatched.fits", overwrite=True)
