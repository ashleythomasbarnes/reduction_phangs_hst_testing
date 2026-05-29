from astropy.io import fits
import numpy as np
from glob import glob 
from synphot import SpectralElement, units
import os
import warnings 
from scipy.ndimage import binary_closing, binary_fill_holes
warnings.filterwarnings('ignore')
from astropy.wcs import WCS
from datetime import datetime

def get_hdu(rootdir, filename, hdu_id=0, return_filename=False, print_filename=True):

    filename_full = glob(os.path.join(rootdir, filename))[0]

    if hdu_id == 'all':
        hdu = fits.open(filename_full)
    else:
        hdu = fits.open(filename_full)[hdu_id]

    if print_filename: 
        print(filename_full)

    if return_filename: 
        return(hdu, filename_full)
    else:  
        return(hdu)


def write_hdu(hdu, rootdir, filename, appdir='hst_contsub/', compress=False):

    filename_full = rootdir+appdir+filename
    roodir_full = rootdir+appdir

    if not compress:
        print('Writing: %s' %filename_full)
        hdu.writeto(filename_full, overwrite=True)

    if compress:
        print('Compressing: %s' %filename_full)
        hdu.writeto(filename_full, overwrite=True)
        filename_full = filename_full
        os.system('tar czf %s.gz -C %s %s' %(filename_full, roodir_full, filename))
        os.system('rm %s' %filename_full)


def make_paths(rootdir, appdir='hst_contsub/'):
    
    full_path = os.path.join(rootdir, appdir)
    full_path_figs = os.path.join(rootdir, appdir, 'figs')
    print(f'[Info] Outputing to the following: {full_path}')
    
    if not os.path.isdir(full_path):
        os.mkdir(full_path)  
    if not os.path.isdir(full_path_figs):
        os.mkdir(full_path_figs)

def clean_paths(rootdir, appdir='hst_contsub/'):

    full_path = os.path.join(rootdir, appdir)

    os.system(f'rm -rf {full_path}/figs/')
    os.system(f'rm -rf {full_path}')
    os.system(f'mkdir {full_path}')
    os.system(f'mkdir {full_path}/figs/')

def get_bandpassinfo(rootdir_bp):

    files = glob('%s*.dat' %rootdir_bp)
    files.sort()

    bp = {}
    for file in files:

        print(file)

        area = 45238.93416 * units.AREA  # HST
        bp_ = SpectralElement.from_file(file)
        name = file.split('/')[-1].split('.dat')[0].replace('HST_', '').replace('.F', '_F')
        name = name.replace('WFC_', '')
        name = name.replace('WFC3_', '')
        name = name.replace('UVIS1', 'UVIS')
        name = name.replace('UVIS2', 'UVIS')

        bp[name] = {'equivwidth': bp_.equivwidth().value, 
                    'integrate': bp_.integrate().value, 
                    'rmswidth': bp_.rmswidth().value, 
                    'photbw': bp_.photbw().value, 
                    'fwhm': bp_.fwhm().value, 
                    'rectwidth': bp_.rectwidth().value, 
                    'pivot': bp_.pivot().value, 
                    'unit_response': bp_.unit_response(area).value}  

    return(bp)


def get_nanzeros(hdu):
    hdu.data[hdu.data == 0] = np.nan
    return(hdu)


def _sample_xy_for_fit(x, y, sample_size=200000, random_state=0):
    """
    Flatten, mask, and (optionally) downsample paired arrays for fitting.

    This keeps the regression lightweight on large images while preserving
    the overall flux distribution.
    """

    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        raise ValueError("No finite overlapping pixels available for anchoring.")

    x_flat = x[mask].ravel()
    y_flat = y[mask].ravel()

    if sample_size is None or x_flat.size <= sample_size:
        return x_flat, y_flat

    rng = np.random.default_rng(random_state)
    idx = rng.choice(x_flat.size, size=sample_size, replace=False)
    return x_flat[idx], y_flat[idx]


def _median_bin_xy(x, y, n_bins=50, min_count=100):
    """
    Median-bin paired samples as a function of x.

    Bins are constructed in x using quantiles to keep counts per bin
    roughly balanced, then we take the median x and median y per bin.
    """

    if n_bins is None or n_bins <= 1:
        return x, y, 0

    # Build quantile bins; fall back to linear bins if needed.
    q = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(x, q)
    edges = np.unique(edges)

    if edges.size <= 2:
        edges = np.linspace(np.nanmin(x), np.nanmax(x), n_bins + 1)
        edges = np.unique(edges)

    if edges.size <= 2:
        # Still not enough dynamic range to bin.
        return x, y, 0

    # Digitize into bins (ignore the last edge for digitize).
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
        # Not enough robust bins to fit a line.
        return x, y, 0

    return np.asarray(x_med), np.asarray(y_med), used_bins


def anchor_hdu_dc_offset_to_reference(
    hdu_target,
    hdu_reference,
    reference_label="F555W",
    sample_size=200000,
    random_state=0,
    min_reference_percentile=None,
    bin_by_reference=True,
    n_reference_bins=50,
    min_bin_count=100,
):
    """
    Anchor a target band to a reference band using a DC offset only.

    The offset is estimated from a linear fit of target vs reference:
        target ~= slope * reference + intercept
    and we subtract only the intercept so the relation passes through (0, 0),
    without correcting any slope.

    Parameters
    ----------
    hdu_target : fits.PrimaryHDU
        The band to be shifted by a constant offset.
    hdu_reference : fits.PrimaryHDU
        The reference band used for anchoring (e.g., F555W).
    reference_label : str, optional
        A short label written into the header to record the anchor reference.
    sample_size : int or None, optional
        Maximum number of pixels to use for the regression.
    random_state : int, optional
        RNG seed for reproducible sampling.
    min_reference_percentile : float or None, optional
        If provided, only use pixels with reference values above this percentile.
        This can suppress very low-level background-driven fits.
    bin_by_reference : bool, optional
        If True, median-bin in reference (x) before fitting.
    n_reference_bins : int, optional
        Number of reference bins to use when binning.
    min_bin_count : int, optional
        Minimum number of pixels required in a bin to include it.

    Returns
    -------
    hdu_anchored : fits.PrimaryHDU
        A copy of the target HDU with the intercept removed.
    fit_info : dict
        Dictionary with the fitted slope and intercept.
    """

    x = hdu_reference.data
    y = hdu_target.data

    if min_reference_percentile is not None:
        ref_mask = np.isfinite(x)
        if np.any(ref_mask):
            thresh = np.nanpercentile(x[ref_mask], min_reference_percentile)
            use_mask = x >= thresh
            x = np.where(use_mask, x, np.nan)
            y = np.where(use_mask, y, np.nan)

    x_fit, y_fit = _sample_xy_for_fit(
        x, y, sample_size=sample_size, random_state=random_state
    )

    used_bins = 0
    if bin_by_reference:
        x_fit, y_fit, used_bins = _median_bin_xy(
            x_fit, y_fit, n_bins=n_reference_bins, min_count=min_bin_count
        )

    slope, intercept = np.polyfit(x_fit, y_fit, 1)

    hdu_anchored = hdu_target.copy()
    anchored = hdu_anchored.data - intercept
    hdu_anchored.data = np.array(anchored, dtype=np.float32)

    # Record what we did for traceability.
    hdu_anchored.header["ANCHREF"] = (reference_label, "Reference band for DC anchor")
    hdu_anchored.header["ANCSLOPE"] = (float(slope), "Slope from target vs reference")
    hdu_anchored.header["ANCOFF"] = (float(intercept), "DC offset subtracted")
    hdu_anchored.header["ANCBIN"] = (bool(bin_by_reference), "Median-bin before fit")
    hdu_anchored.header["ANCBINS"] = (int(used_bins), "Number of bins used in fit")

    return hdu_anchored, {
        "slope": float(slope),
        "intercept": float(intercept),
        "binned": bool(bin_by_reference),
        "bins_used": int(used_bins),
    }


def anchor_hdu_linear_to_reference(
    hdu_target,
    hdu_reference,
    reference_label="F555W",
    sample_size=200000,
    random_state=0,
    min_reference_percentile=None,
    bin_by_reference=True,
    n_reference_bins=50,
    min_bin_count=100,
):
    """
    Anchor a target band to a reference band using both slope and DC offset.

    The offset and slope are estimated from a linear fit of target vs reference:
        target ~= slope * reference + intercept
    and we correct the target to:
        target_corr = (target - intercept) / slope
    so the relation becomes target_corr ~= reference.
    """

    x = hdu_reference.data
    y = hdu_target.data

    if min_reference_percentile is not None:
        ref_mask = np.isfinite(x)
        if np.any(ref_mask):
            thresh = np.nanpercentile(x[ref_mask], min_reference_percentile)
            use_mask = x >= thresh
            x = np.where(use_mask, x, np.nan)
            y = np.where(use_mask, y, np.nan)

    x_fit, y_fit = _sample_xy_for_fit(
        x, y, sample_size=sample_size, random_state=random_state
    )

    used_bins = 0
    if bin_by_reference:
        x_fit, y_fit, used_bins = _median_bin_xy(
            x_fit, y_fit, n_bins=n_reference_bins, min_count=min_bin_count
        )

    slope, intercept = np.polyfit(x_fit, y_fit, 1)

    if slope == 0 or not np.isfinite(slope):
        raise ValueError("Invalid slope from fit; cannot apply slope correction.")

    hdu_anchored = hdu_target.copy()
    anchored = (hdu_anchored.data - intercept) / slope
    hdu_anchored.data = np.array(anchored, dtype=np.float32)

    hdu_anchored.header["ANCHREF"] = (reference_label, "Reference band for anchor")
    hdu_anchored.header["ANCSLOPE"] = (float(slope), "Slope from target vs reference")
    hdu_anchored.header["ANCOFF"] = (float(intercept), "DC offset subtracted")
    hdu_anchored.header["ANCMODE"] = ("LINEAR", "Applied slope + offset correction")
    hdu_anchored.header["ANCBIN"] = (bool(bin_by_reference), "Median-bin before fit")
    hdu_anchored.header["ANCBINS"] = (int(used_bins), "Number of bins used in fit")

    return hdu_anchored, {
        "slope": float(slope),
        "intercept": float(intercept),
        "binned": bool(bin_by_reference),
        "bins_used": int(used_bins),
    }


def scale_hdu_slope_only_to_reference(
    hdu_target,
    hdu_reference,
    reference_label="F657N",
    sample_size=200000,
    random_state=0,
    min_reference_percentile=None,
    bin_by="reference",
    n_reference_bins=50,
    min_bin_count=100,
):
    """
    Scale a target band to a reference band using slope only (through origin).

    The slope is estimated from:
        reference ~= slope * target
    and we apply:
        target_scaled = slope * target
    so the relation becomes target_scaled ~= reference.
    """

    x = hdu_target.data
    y = hdu_reference.data

    if min_reference_percentile is not None:
        ref_mask = np.isfinite(y)
        if np.any(ref_mask):
            thresh = np.nanpercentile(y[ref_mask], min_reference_percentile)
            use_mask = y >= thresh
            x = np.where(use_mask, x, np.nan)
            y = np.where(use_mask, y, np.nan)

    x_fit, y_fit = _sample_xy_for_fit(
        x, y, sample_size=sample_size, random_state=random_state
    )

    used_bins = 0
    if bin_by == "reference":
        y_fit, x_fit, used_bins = _median_bin_xy(
            y_fit, x_fit, n_bins=n_reference_bins, min_count=min_bin_count
        )
    elif bin_by == "target":
        x_fit, y_fit, used_bins = _median_bin_xy(
            x_fit, y_fit, n_bins=n_reference_bins, min_count=min_bin_count
        )
    elif bin_by is not None:
        raise ValueError("bin_by must be 'reference', 'target', or None")

    denom = np.sum(x_fit**2)
    if denom == 0 or not np.isfinite(denom):
        raise ValueError("Invalid fit data; cannot compute slope-only scaling.")

    slope = np.sum(x_fit * y_fit) / denom
    if not np.isfinite(slope):
        raise ValueError("Invalid slope from fit; cannot apply slope-only scaling.")

    hdu_scaled = hdu_target.copy()
    scaled = hdu_scaled.data * slope
    hdu_scaled.data = np.array(scaled, dtype=np.float32)

    hdu_scaled.header["ANCHREF"] = (reference_label, "Reference band for scaling")
    hdu_scaled.header["ANCSLOPE"] = (float(slope), "Slope-only scale factor")
    hdu_scaled.header["ANCMODE"] = ("SLOPEONLY", "Applied slope-only scaling")
    hdu_scaled.header["ANCBIN"] = (bin_by is not None, "Median-bin before fit")
    hdu_scaled.header["ANCBINS"] = (int(used_bins), "Number of bins used in fit")
    hdu_scaled.header["ANCBINBY"] = (str(bin_by), "Binning axis for fit")

    return hdu_scaled, {
        "slope": float(slope),
        "binned": bin_by is not None,
        "bins_used": int(used_bins),
        "bin_by": str(bin_by),
    }


def remove_nan_padding(hdu):
    """
    Remove padding of NaN values from the edges of an HDU image.
    
    Parameters:
    - hdu (HDU): The input HDU.
    
    Returns:
    - HDU: A new HDU with padding removed.
    """
    
    print('[INFO] Remove NaN values around edge of image...')

    data = hdu.data
    
    # Check if the entire image is NaNs
    if np.all(np.isnan(data)):
        print("Warning: Entire image is NaNs. Returning the original image.")
        return hdu
    
    # Find valid data indices along each axis
    valid_x = np.where(np.nansum(data, axis=0)!=0)[0]
    valid_y = np.where(np.nansum(data, axis=1)!=0)[0]

    # In the rare case there's still no valid data
    if len(valid_x) == 0 or len(valid_y) == 0:
        print("Warning: No valid data found. Returning the original image.")
        return hdu
    
    # Crop the data array
    cropped_data = data[valid_y[0]:valid_y[-1]+1, valid_x[0]:valid_x[-1]+1]
    
    # Create a new header by copying the old one
    new_header = hdu.header.copy()
    
    # Update reference pixel (CRPIX) values in the header
    if 'CRPIX1' in new_header:
        new_header['CRPIX1'] -= valid_x[0]
    if 'CRPIX2' in new_header:
        new_header['CRPIX2'] -= valid_y[0]
    
    # Create a new HDU with cropped data and updated header
    new_hdu = fits.PrimaryHDU(cropped_data, new_header)
    
    return new_hdu

def get_covmask(hdu_hst_f555w, hdu_hst_f65Xn, hdu_hst_f814w):

    """Mask to same coverage..."""

    mask = ~(np.isnan(hdu_hst_f65Xn.data) | np.isnan(hdu_hst_f555w.data) | np.isnan(hdu_hst_f814w.data))

    mask = mask*1
    mask_close = binary_closing(mask, structure=np.ones((10,10)), iterations=5, border_value=1) 
    # mask_close = binary_fill_holes(mask, structure=np.ones((3,3))) #Better for filling holes in the mask with nans -- not fully tested...

    hdu_hst_f555w.data[~mask_close] = np.nan
    hdu_hst_f65Xn.data[~mask_close] = np.nan
    hdu_hst_f814w.data[~mask_close] = np.nan

    return(hdu_hst_f555w, hdu_hst_f65Xn, hdu_hst_f814w)


def clean_header(hdu):

    hdu = hdu.copy() 
    header = hdu.header
    wcs = WCS(header)

    header_new = wcs.to_header()

    header_new.set('SIMPLE', True, 'conforms to FITS standard', before=0)
    header_new.set('WCSAXES', 2, 'Number of coordinate axes', after=2)

    header_new['BUNIT'] = header['BUNIT']
    header_new.comments['BUNIT'] = header.comments['BUNIT']

    header_new['AUTHOR'] = 'Ashley Thomas Barnes (ESO)'

    now = datetime.now().strftime("%I:%M%p on %B %d, %Y")
    header_new['HISTORY'] = f'Created - {now}'

    hdu.header = header_new

    return(hdu)


from astropy.io import fits
import astropy.wcs as wcs
import astropy.units as u
from astropy.convolution import convolve_fft
from astropy.stats import mad_std
import numpy as np
from radio_beam import Beam
from reproject import reproject_interp
from matplotlib import pyplot as plt
from scipy.ndimage import binary_dilation
from astropy.modeling import models, fitting
from astropy.table import Table, vstack 
from glob import glob 
from synphot import SpectralElement, units
from matplotlib.ticker import (MultipleLocator)
import os
import warnings 
warnings.filterwarnings('ignore')

def get_electrons_2_ergcm2sA(hdu, photflam=None):

    data = hdu.data.copy()

    if photflam == None: 
        # Get the necessary header keywords for scaling and conversion
        photflam = hdu.header['PHOTFLAM']
    
    # Scale the data using photflam and photbw
    data_conv = data * photflam

    hdu.data = np.array(data_conv, dtype=np.float32) *1e20
    hdu.header['BUNIT'] = ('erg/s/cm2/A/pixel', '1e-20 erg/s/cm2/A/pixel')

    return(hdu)


def get_Jy_2_ergcm2sA(hdu, photplam):

    data = hdu.data.copy()
    
    w = photplam * u.AA
    a = 1. * u.Jy
    b = a.to(u.erg / u.cm**2 / u.s / u.AA, u.spectral_density(w))
    data_conv = data * b.value

    hdu.data = np.array(data_conv, dtype=np.float32) *1e20
    hdu.header['BUNIT'] = ('erg/s/cm2/A/pixel', '1e-20 erg/s/cm2/A/pixel')

    return(hdu)


def get_ergcm2sA_2_ergcm2s(hdu, photbw):

    hdu_new = hdu.copy()

    data = hdu_new.data
    data_conv = data * photbw

    hdu_new.data = np.array(data_conv, dtype=np.float32)
    hdu_new.header['BUNIT'] = ('erg/s/cm2/pixel', '1e-20 erg/s/cm2/pixel')

    return(hdu_new)


def convert_perpix_to_perarcsec(hdu):

    hdu = hdu.copy()  

    keys = list(hdu.header.keys())
    if 'CD1_1' in keys:
        keyword = 'CD1_1'
    elif 'PC1_1' in keys:
        keyword = 'PC1_1'
    else: 
        print('Warning - using CDELT!')
        keyword = 'CDELT1'    

    pix_size = (hdu.header[keyword]*u.deg).to('arcsec')
    pix_area = pix_size**2

    hdu.data = hdu.data / pix_area.value
    hdu.header['BUNIT'] =  ('erg/s/cm2/arcsec2', '10^-20 erg/s/cm2/arcsec2') 

    return(hdu)
