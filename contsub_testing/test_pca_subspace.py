import numpy as np
import matplotlib.pyplot as plt
from astropy.stats import mad_std

from helpers import (
    get_hdu,
    get_electrons_2_ergcm2sA,
    get_contsub,
)


def initial_cont_pred(img_nb, img555, img814, lam_nb, lam555, lam814):
    """First-pass continuum prediction (linear space) using PHOTPLAM weights."""
    w1 = abs(lam814 - lam_nb) / abs(lam555 - lam814)
    w2 = abs(lam555 - lam_nb) / abs(lam555 - lam814)
    return (img555 * w1) + (img814 * w2)


def build_base_mask(
    img555,
    img814,
    img_nb,
    cont_pred,
    n_sigma=3.0,
    mask_compact=False,
    compact_percentile=99.0,
):
    """Continuum-dominated mask: finite pixels, no strong positive Halpha excess."""
    finite = (
        np.isfinite(img555)
        & np.isfinite(img814)
        & np.isfinite(img_nb)
        & np.isfinite(cont_pred)
    )
    resid = img_nb - cont_pred
    sigma = mad_std(resid[finite])
    mask = finite & (resid <= n_sigma * sigma)

    if mask_compact:
        thresh = np.nanpercentile(cont_pred[finite], compact_percentile)
        mask &= cont_pred <= thresh

    return mask


def solve_theta(img555, img814, img_nb, mask, sample_size=None, random_state=0):
    """Solve for theta in img_nb ~= a*img555 + b*img814 + c."""
    y = img_nb[mask].ravel()
    x1 = img555[mask].ravel()
    x2 = img814[mask].ravel()
    ones = np.ones_like(x1)

    if sample_size is not None and y.size > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(y.size, size=sample_size, replace=False)
        y = y[idx]
        x1 = x1[idx]
        x2 = x2[idx]
        ones = ones[idx]

    B = np.vstack([x1, x2, ones]).T
    theta, *_ = np.linalg.lstsq(B, y, rcond=None)
    return theta


def robust_fit(
    img555,
    img814,
    img_nb,
    base_mask,
    n_iter=3,
    clip_sigma=3.0,
    sample_size=2000000,
    random_state=0,
):
    """Iteratively fit with sigma clipping on residuals."""
    mask = base_mask.copy()
    theta = np.array([0.0, 0.0, 0.0])
    history = []

    for i in range(n_iter):
        theta_new = solve_theta(
            img555, img814, img_nb, mask, sample_size=sample_size, random_state=random_state
        )
        cont_hat = theta_new[0] * img555 + theta_new[1] * img814 + theta_new[2]
        resid = img_nb - cont_hat
        sigma = mad_std(resid[mask])
        new_mask = base_mask & (np.abs(resid) <= clip_sigma * sigma)

        history.append(
            {
                "iter": i,
                "theta": theta_new,
                "sigma": sigma,
                "mask_frac": np.mean(new_mask),
            }
        )

        if np.allclose(theta_new, theta, rtol=1e-4, atol=1e-6):
            theta = theta_new
            mask = new_mask
            break

        theta = theta_new
        mask = new_mask

    cont_hat = theta[0] * img555 + theta[1] * img814 + theta[2]
    resid = img_nb - cont_hat
    return theta, cont_hat, resid, mask, history


def _hann2d(ny, nx):
    wy = np.hanning(ny) if ny > 1 else np.ones(1)
    wx = np.hanning(nx) if nx > 1 else np.ones(1)
    return wy[:, None] * wx[None, :]


def fit_tiles(
    img555,
    img814,
    img_nb,
    base_mask,
    tile_size=256,
    overlap=64,
    min_pixels=5000,
    **fit_kwargs,
):
    """Tile-wise robust fit with overlap and blending."""
    ny, nx = img555.shape
    step = max(tile_size - overlap, 1)
    cont_sum = np.zeros_like(img_nb, dtype=float)
    weight_sum = np.zeros_like(img_nb, dtype=float)

    for y0 in range(0, ny, step):
        for x0 in range(0, nx, step):
            y1 = min(y0 + tile_size, ny)
            x1 = min(x0 + tile_size, nx)
            sl = (slice(y0, y1), slice(x0, x1))

            mask_tile = base_mask[sl]
            if np.count_nonzero(mask_tile) < min_pixels:
                continue

            theta, cont_hat, _, _, _ = robust_fit(
                img555[sl],
                img814[sl],
                img_nb[sl],
                mask_tile,
                **fit_kwargs,
            )

            window = _hann2d(y1 - y0, x1 - x0)
            cont_sum[sl] += cont_hat * window
            weight_sum[sl] += window

    cont_hat = np.full_like(img_nb, np.nan, dtype=float)
    valid = weight_sum > 0
    cont_hat[valid] = cont_sum[valid] / weight_sum[valid]
    return cont_hat


def plot_diagnostics(
    img_nb,
    cont_hat,
    ha_map,
    resid_mask,
    img555,
    img814,
    cont_pred_init,
    out_png,
):
    vmin = np.nanpercentile(img_nb, 5)
    vmax = np.nanpercentile(img_nb, 95)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes[0, 0].imshow(img_nb, origin="lower", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("NB")
    axes[0, 1].imshow(cont_hat, origin="lower", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Continuum (fit)")
    axes[0, 2].imshow(ha_map, origin="lower", vmin=vmin, vmax=vmax)
    axes[0, 2].set_title("Halpha (NB - cont)")

    resid = (img_nb - cont_hat)[resid_mask]
    axes[1, 0].hist(resid[np.isfinite(resid)], bins=100, histtype="step")
    axes[1, 0].set_title("Residuals (masked pixels)")

    colour = np.full_like(img555, np.nan, dtype=float)
    mask_pos = (img555 > 0) & (img814 > 0)
    colour[mask_pos] = -2.5 * np.log10(img555[mask_pos] / img814[mask_pos])

    r_before = img_nb / cont_pred_init
    r_after = img_nb / cont_hat
    scatter_mask = np.isfinite(colour) & np.isfinite(r_before) & np.isfinite(r_after)

    max_points = 30000
    if np.count_nonzero(scatter_mask) > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(np.where(scatter_mask.ravel())[0], size=max_points, replace=False)
        colour_flat = colour.ravel()[idx]
        r_before_flat = r_before.ravel()[idx]
        r_after_flat = r_after.ravel()[idx]
    else:
        colour_flat = colour[scatter_mask]
        r_before_flat = r_before[scatter_mask]
        r_after_flat = r_after[scatter_mask]

    axes[1, 1].scatter(colour_flat, r_before_flat, s=3, alpha=0.3)
    axes[1, 1].set_title("r = NB/cont_pred (before)")
    axes[1, 2].scatter(colour_flat, r_after_flat, s=3, alpha=0.3)
    axes[1, 2].set_title("r = NB/cont_fit (after)")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)


# --- Load images (count-rate) and convert to flux density ---
hdu_f555 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_f814 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
hdu_nb = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu_f555 = get_electrons_2_ergcm2sA(hdu_f555)
hdu_f814 = get_electrons_2_ergcm2sA(hdu_f814)
hdu_nb = get_electrons_2_ergcm2sA(hdu_nb)

img555 = hdu_f555.data
img814 = hdu_f814.data
img_nb = hdu_nb.data

cont_pred_init = initial_cont_pred(
    img_nb, img555, img814, hdu_nb.header["PHOTPLAM"], hdu_f555.header["PHOTPLAM"], hdu_f814.header["PHOTPLAM"]
)

base_mask = build_base_mask(
    img555,
    img814,
    img_nb,
    cont_pred_init,
    n_sigma=3.0,
    mask_compact=False,
)

use_tiles = False

if use_tiles:
    cont_hat = fit_tiles(
        img555,
        img814,
        img_nb,
        base_mask,
        tile_size=256,
        overlap=64,
        n_iter=3,
        clip_sigma=3.0,
        sample_size=500000,
    )
    theta = np.array([np.nan, np.nan, np.nan])
    resid = img_nb - cont_hat
    resid_mask = base_mask & np.isfinite(cont_hat)
    history = []
else:
    theta, cont_hat, resid, resid_mask, history = robust_fit(
        img555,
        img814,
        img_nb,
        base_mask,
        n_iter=3,
        clip_sigma=3.0,
        sample_size=2000000,
    )

ha_map = img_nb - cont_hat

print("[fit] theta =", theta)
for h in history:
    print(
        f"[iter {h['iter']}] theta={h['theta']}, sigma={h['sigma']:.4g}, mask_frac={h['mask_frac']:.3f}"
    )

plot_diagnostics(
    img_nb,
    cont_hat,
    ha_map,
    resid_mask,
    img555,
    img814,
    cont_pred_init,
    "./data_output/pca_subspace_diagnostic.png",
)
