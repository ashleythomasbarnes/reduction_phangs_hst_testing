import numpy as np
import matplotlib.pyplot as plt

from helpers import (
    get_bandpassinfo,
    get_electrons_2_ergcm2sA,
    get_hdu,
    get_contsub,
    anchor_hdu_dc_offset_to_reference,
)


import argparse

# --- User controls (CLI overrides) ---
DEFAULT_CENTER_X = 2000
DEFAULT_CENTER_Y = 2000
DEFAULT_SIZE = 400  # pixels (cutout is size x size)
DEFAULT_NB_FILTER = "F657N"  # or "F658N"
rootdir_bp = "/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactive anchoring viewer with SED readout."
    )
    parser.add_argument("--center-x", type=int, default=DEFAULT_CENTER_X)
    parser.add_argument("--center-y", type=int, default=DEFAULT_CENTER_Y)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument(
        "--nb-filter",
        type=str,
        default=DEFAULT_NB_FILTER,
        choices=["F657N", "F658N"],
    )
    return parser.parse_args()


args = parse_args()
center_x = args.center_x
center_y = args.center_y
size = args.size
use_filter_nb = args.nb_filter


def _cutout_slice(cx, cy, size, shape):
    half = size // 2
    x0 = max(cx - half, 0)
    x1 = min(cx + half, shape[1])
    y0 = max(cy - half, 0)
    y1 = min(cy + half, shape[0])
    return slice(y0, y1), slice(x0, x1)


def _display_limits(img):
    vmin = np.nanpercentile(img, 1)
    vmax = np.nanpercentile(img, 99)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = np.nanmin(img), np.nanmax(img)
    return vmin, vmax


# --- Load and prep data ---
dict_bp = get_bandpassinfo(rootdir_bp)

hdu_f438 = get_hdu("./data/", "ngc2903_uvis_f438w_exp_drc_sci.fits")
hdu_f555 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu_f814 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
if use_filter_nb.upper() == "F658N":
    hdu_nb = get_hdu("./data/", "ngc2903_uvis_f658n_exp_drc_sci.fits")
    nb_key = "UVIS_F658N"
else:
    hdu_nb = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")
    nb_key = "UVIS_F657N"

hdu_f438 = get_electrons_2_ergcm2sA(hdu_f438)
hdu_f555 = get_electrons_2_ergcm2sA(hdu_f555)
hdu_f814 = get_electrons_2_ergcm2sA(hdu_f814)
hdu_nb = get_electrons_2_ergcm2sA(hdu_nb)

# Anchor F814 and NB to F555 via DC offset only.
hdu_f814, _ = anchor_hdu_dc_offset_to_reference(
    hdu_f814, hdu_f555, reference_label="F555W"
)
hdu_nb, _ = anchor_hdu_dc_offset_to_reference(
    hdu_nb, hdu_f555, reference_label="F555W"
)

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

img438 = hdu_f438.data
img555 = hdu_f555.data
img814 = hdu_f814.data
imgnb = hdu_nb.data
imgcont = hdu_cont.data
imgsub = hdu_contsub.data

lam438 = dict_bp["UVIS_F438W"]["pivot"]
lam555 = dict_bp["UVIS_F555W"]["pivot"]
lam814 = dict_bp["UVIS_F814W"]["pivot"]
lamnb = dict_bp[nb_key]["pivot"]

w1 = abs(lam814 - lamnb) / abs(lam555 - lam814)
w2 = abs(lam555 - lamnb) / abs(lam555 - lam814)


# --- Interactive viewer ---
class InteractiveViewer:
    def __init__(self, cx, cy, size):
        self.cx = cx
        self.cy = cy
        self.size = size
        self.slice_y, self.slice_x = _cutout_slice(cx, cy, size, img555.shape)

        self.fig = plt.figure(figsize=(18, 8))
        gs = self.fig.add_gridspec(2, 5, height_ratios=[1.0, 0.8])
        self.ax_im = [
            self.fig.add_subplot(gs[0, 0]),
            self.fig.add_subplot(gs[0, 1]),
            self.fig.add_subplot(gs[0, 2]),
            self.fig.add_subplot(gs[0, 3]),
            self.fig.add_subplot(gs[0, 4]),
        ]
        self.ax_sed = self.fig.add_subplot(gs[1, :])

        self._init_images()
        self._init_sed()

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.update(self.cx, self.cy)

    def _init_images(self):
        cut_438 = img438[self.slice_y, self.slice_x]
        cut_555 = img555[self.slice_y, self.slice_x]
        cut_nb = imgnb[self.slice_y, self.slice_x]
        cut_814 = img814[self.slice_y, self.slice_x]
        cut_sub = imgsub[self.slice_y, self.slice_x]

        self.im = []
        for ax, data, title in zip(
            self.ax_im,
            [cut_438, cut_555, cut_nb, cut_814, cut_sub],
            ["F438W", "F555W", nb_key.replace("UVIS_", ""), "F814W", "Halpha (NB - cont)"],
        ):
            vmin, vmax = _display_limits(data)
            im = ax.imshow(data, origin="lower", vmin=vmin, vmax=vmax)
            ax.set_title(title)
            self.im.append(im)

        # Crosshair markers
        self.markers = []
        for ax in self.ax_im:
            mk = ax.plot([], [], marker="x", color="lime", markersize=8)[0]
            self.markers.append(mk)

    def _init_sed(self):
        self.sed_pts = self.ax_sed.plot([], [], "o-", label="SED")[0]
        self.cont_line = self.ax_sed.plot([], [], "k--", alpha=0.6, label="Cont interp")[0]
        self.nb_pt = self.ax_sed.plot([], [], "s", label="NB")[0]
        self.ax_sed.set_xlabel("Wavelength (A)")
        self.ax_sed.set_ylabel("Flux density")
        self.ax_sed.legend(frameon=False)
        self.stats_text = self.ax_sed.text(
            0.02, 0.95, "", transform=self.ax_sed.transAxes, va="top"
        )

    def _on_click(self, event):
        if event.inaxes not in self.ax_im:
            return
        if event.xdata is None or event.ydata is None:
            return
        x = int(round(event.xdata)) + self.slice_x.start
        y = int(round(event.ydata)) + self.slice_y.start
        if x < 0 or y < 0 or x >= img555.shape[1] or y >= img555.shape[0]:
            return
        self.update(x, y)

    def update(self, x, y):
        # Update markers
        px = x - self.slice_x.start
        py = y - self.slice_y.start
        for mk in self.markers:
            mk.set_data([px], [py])

        f438 = img438[y, x]
        f555 = img555[y, x]
        f814 = img814[y, x]
        fnb = imgnb[y, x]
        fcont = imgcont[y, x]
        fsub = imgsub[y, x]

        # Interpolated continuum line between 555 and 814.
        sed_x = np.array([lam438, lam555, lam814])
        sed_y = np.array([f438, f555, f814])

        cont_nb = (f555 * w1) + (f814 * w2)

        self.sed_pts.set_data([lam438, lam555, lam814], [f438, f555, f814])
        self.cont_line.set_data([lam555, lam814], [f555, f814])
        self.nb_pt.set_data([lamnb], [fnb])

        colour = np.nan
        if f555 > 0 and f814 > 0:
            colour = -2.5 * np.log10(f555 / f814)

        stats = (
            f"x={x}, y={y}\n"
            f"F438W={f438:.4g}\n"
            f"F555W={f555:.4g}\n"
            f"F814W={f814:.4g}\n"
            f"{nb_key.replace('UVIS_', '')}={fnb:.4g}\n"
            f"cont_pred={cont_nb:.4g}\n"
            f"cont_fit={fcont:.4g}\n"
            f"sub={fsub:.4g}\n"
            f"colour(F555-F814)={colour:.4g}"
        )
        self.stats_text.set_text(stats)

        self.ax_sed.relim()
        self.ax_sed.autoscale_view()
        self.fig.canvas.draw_idle()


viewer = InteractiveViewer(center_x, center_y, size)
plt.show()
