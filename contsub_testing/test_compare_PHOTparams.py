from helpers import get_bandpassinfo, get_electrons_2_ergcm2sA, get_hdu, get_contsub

rootdir_bp = '/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/'
dict_bp = get_bandpassinfo(rootdir_bp)

hdu1_bb1 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
hdu1_bb2 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
hdu1_nb1 = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu2_bb1 = get_hdu("./data/", "ngc5068_uvis_f555w_exp_drc_sci.fits")
hdu2_bb2 = get_hdu("./data/", "ngc5068_uvis_f814w_exp_drc_sci.fits")
hdu2_nb1 = get_hdu("./data/", "ngc5068_uvis_f658n_exp_drc_sci.fits")

hdu1_bb1 = get_electrons_2_ergcm2sA(hdu1_bb1)
hdu1_bb2 = get_electrons_2_ergcm2sA(hdu1_bb2)
hdu1_nb1 = get_electrons_2_ergcm2sA(hdu1_nb1)

hdu2_bb1 = get_electrons_2_ergcm2sA(hdu2_bb1)
hdu2_bb2 = get_electrons_2_ergcm2sA(hdu2_bb2)
hdu2_nb1 = get_electrons_2_ergcm2sA(hdu2_nb1)

hdu1_bb1.writeto("./data_output/ngc2903_uvis_f555w_exp_drc_sci_ergcm2sA.fits", overwrite=True)
hdu1_bb2.writeto("./data_output/ngc2903_uvis_f814w_exp_drc_sci_ergcm2sA.fits", overwrite=True)
hdu1_nb1.writeto("./data_output/ngc2903_uvis_f657n_exp_drc_sci_ergcm2sA.fits", overwrite=True)

hdu2_bb1.writeto("./data_output/ngc5068_uvis_f555w_exp_drc_sci_ergcm2sA.fits", overwrite=True)
hdu2_bb2.writeto("./data_output/ngc5068_uvis_f814w_exp_drc_sci_ergcm2sA.fits", overwrite=True)
hdu2_nb1.writeto("./data_output/ngc5068_uvis_f658n_exp_drc_sci_ergcm2sA.fits", overwrite=True)

def print_photcal(hdu, bp_info, label):
    print(f"{label:>12s} | "
          f"PHOTPLAM = {hdu.header['PHOTPLAM']:8.1f} Å "
          f"(pivot = {bp_info['pivot']:8.1f} Å) | "
          f"PHOTFLAM = {hdu.header['PHOTFLAM']:.3e} "
          f"(unit_response = {bp_info['unit_response']:.3e})")

print("\n=== NGC 2903 ===")
print_photcal(hdu1_bb1, dict_bp["UVIS_F555W"], "F555W")
print_photcal(hdu1_bb2, dict_bp["UVIS_F814W"], "F814W")
print_photcal(hdu1_nb1, dict_bp["UVIS_F657N"], "F657N")

print("\n=== NGC 5068 ===")
print_photcal(hdu2_bb1, dict_bp["UVIS_F555W"], "F555W")
print_photcal(hdu2_bb2, dict_bp["UVIS_F814W"], "F814W")
print_photcal(hdu2_nb1, dict_bp["UVIS_F658N"], "F658N")
