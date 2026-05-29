import os
import glob
import numpy as np
import matplotlib.pyplot as plt

from astropy import units as u
from astropy.stats import mad_std
from synphot import SourceSpectrum, SpectralElement, Observation, units as su
from synphot.models import Empirical1D, BlackBody1D

from helpers import get_hdu, get_contsub


def convert_to_flam(hdu):
    """Convert count-rate image to flux density using PHOTFLAM."""
    photflam = hdu.header["PHOTFLAM"]
    out = hdu.copy()
    out.data = np.array(out.data * photflam, dtype=np.float32)
    out.header["BUNIT"] = ("erg/s/cm2/A", "flux density from PHOTFLAM")
    return out


def find_bandpass_file(rootdir, filt):
    matches = sorted(glob.glob(os.path.join(rootdir, f"*{filt}*.dat")))
    if not matches:
        raise FileNotFoundError(f"No bandpass file found for {filt} in {rootdir}")
    return matches[0]


def make_stellar_sed(wave, teff, av=0.0, halpha_abs_depth=0.0, halpha_sigma=5.0):
    """
    Build a simple stellar SED using a blackbody with optional extinction
    and Halpha absorption.
    """
    bb = SourceSpectrum(BlackBody1D, temperature=teff * u.K)
    flux = bb(wave)  # PHOTLAM by default for synphot blackbody
    flux = su.convert_flux(wave, flux, su.FLAM)

    # Simple power-law extinction approximation (for diagnostics only).
    if av > 0:
        a_lambda = av * (wave.value / 5500.0) ** -1.3
        flux = flux * 10 ** (-0.4 * a_lambda)

    # Apply Gaussian Halpha absorption.
    if halpha_abs_depth > 0:
        line = 1.0 - halpha_abs_depth * np.exp(
            -0.5 * ((wave.value - 6563.0) / halpha_sigma) ** 2
        )
        flux = flux * line

    return SourceSpectrum(Empirical1D, points=wave, lookup_table=flux)


def synthetic_photometry(spec, bp):
    obs = Observation(spec, bp)
    return obs.effstim("flam").value


rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"

hdu_f555 = convert_to_flam(get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits"))
hdu_f814 = convert_to_flam(get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits"))
hdu_nb = convert_to_flam(get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits"))

# First-pass continuum prediction from F555W + F814W (linear).
contsub_out = get_contsub(
    hdu_nb,
    hdu_f555,
    hdu_f814,
    hdu_nb.header["PHOTPLAM"],
    hdu_f555.header["PHOTPLAM"],
    hdu_f814.header["PHOTPLAM"],
    contsub_space="linear",
)
hdu_cont_pred = contsub_out[1]

f555 = hdu_f555.data
f814 = hdu_f814.data
nb = hdu_nb.data
cont_pred = hdu_cont_pred.data

# Select compact, continuum-dominated pixels.
excess = nb - cont_pred
sigma_excess = mad_std(excess[np.isfinite(excess)])
n_sigma = 3.0

cont_thresh = np.nanpercentile(cont_pred, 99.0)
mask = (
    np.isfinite(f555)
    & np.isfinite(f814)
    & np.isfinite(nb)
    & np.isfinite(cont_pred)
    & (cont_pred > cont_thresh)
    & (excess <= n_sigma * sigma_excess)
    & (cont_pred > 0)
)

colour_obs = -2.5 * np.log10(f555[mask] / f814[mask])
r_obs = nb[mask] / cont_pred[mask]

# Full colour map for applying the correction.
colour = np.full_like(f555, np.nan, dtype=float)
mask_pos = (f555 > 0) & (f814 > 0)
colour[mask_pos] = -2.5 * np.log10(f555[mask_pos] / f814[mask_pos])

# Downsample for plotting if needed.
max_points = 20000
if colour_obs.size > max_points:
    rng = np.random.default_rng(0)
    idx = rng.choice(colour_obs.size, size=max_points, replace=False)
    colour_obs = colour_obs[idx]
    r_obs = r_obs[idx]

# Build model grid.
bp_f555 = SpectralElement.from_file(find_bandpass_file(rootdir_bp, "F555W"))
bp_f814 = SpectralElement.from_file(find_bandpass_file(rootdir_bp, "F814W"))
bp_f657 = SpectralElement.from_file(find_bandpass_file(rootdir_bp, "F657N"))

wave = np.linspace(3000, 10000, 5000) * u.AA
teff_grid = [3500, 4500, 5500, 6500, 8000, 10000, 15000]
av_grid = [0.0, 0.5, 1.0, 2.0]
abs_depth_grid = [0.0, 0.1, 0.2, 0.3]

model_points = []
for teff in teff_grid:
    for av in av_grid:
        for depth in abs_depth_grid:
            spec = make_stellar_sed(wave, teff, av=av, halpha_abs_depth=depth)
            f555_m = synthetic_photometry(spec, bp_f555)
            f814_m = synthetic_photometry(spec, bp_f814)
            f657_m = synthetic_photometry(spec, bp_f657)

            colour_m = -2.5 * np.log10(f555_m / f814_m)
            w1 = abs(hdu_f814.header["PHOTPLAM"] - hdu_nb.header["PHOTPLAM"]) / abs(
                hdu_f555.header["PHOTPLAM"] - hdu_f814.header["PHOTPLAM"]
            )
            w2 = abs(hdu_f555.header["PHOTPLAM"] - hdu_nb.header["PHOTPLAM"]) / abs(
                hdu_f555.header["PHOTPLAM"] - hdu_f814.header["PHOTPLAM"]
            )
            cont_pred_m = f555_m * w1 + f814_m * w2
            r_m = f657_m / cont_pred_m

            model_points.append((colour_m, r_m, teff, av, depth))

model_points = np.array(model_points, dtype=float)

# Plot diagnostics.
plt.figure(figsize=(9, 6))
plt.scatter(
    colour_obs,
    r_obs,
    s=4,
    alpha=0.25,
    color="gray",
    label="Observed (compact, cont-dominated)",
)

for depth in abs_depth_grid:
    sel = model_points[:, 4] == depth
    plt.plot(
        model_points[sel, 0],
        model_points[sel, 1],
        marker="o",
        linestyle="",
        markersize=4,
        label=f"Model abs depth={depth:.1f}",
    )

plt.axhline(1.0, color="k", lw=0.8, alpha=0.4)
plt.xlabel("F555W - F814W (mag)")
plt.ylabel(r"$r_{obs} = F_{NB} / F_{cont,pred}$")
plt.title("Observed vs Model Narrowband/Continuum Ratio")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("./data_output/sed_mismatch_diagnostic.png", dpi=200)

# --- Apply model-based colour correction to continuum subtraction ---
# Fit s(colour) from model grid (low-order polynomial).
poly_order_model = 2
coeff_model = np.polyfit(model_points[:, 0], model_points[:, 1], poly_order_model)
s_model = np.polyval(coeff_model, colour)

# Correct continuum prediction and subtract.
cont_corr = cont_pred * s_model
halpha_corr = nb - cont_corr

print(f"[model-scaling] order={poly_order_model}, coeff={coeff_model}")

hdu_cont_corr = hdu_nb.copy()
hdu_cont_corr.data = np.array(cont_corr, dtype=np.float32)
hdu_cont_corr.writeto(
    "./data_output/ngc2903_uvis_f657n_cont_pred_model_scaled.fits",
    overwrite=True,
)

hdu_sub_corr = hdu_nb.copy()
hdu_sub_corr.data = np.array(halpha_corr, dtype=np.float32)
hdu_sub_corr.writeto(
    "./data_output/ngc2903_uvis_f657n_contsub_model_scaled.fits",
    overwrite=True,
)
