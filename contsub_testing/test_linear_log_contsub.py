from helpers import get_bandpassinfo, get_electrons_2_ergcm2sA, get_hdu, get_contsub

rootdir_bp = '/Users/abarnes/Library/CloudStorage/Dropbox/Data/Extragalactic/misc/hst_filters/'
dict_bp = get_bandpassinfo(rootdir_bp)

# hdu_bb1 = get_hdu("./data/", "ngc2903_uvis_f555w_exp_drc_sci.fits")
# hdu_bb2 = get_hdu("./data/", "ngc2903_uvis_f814w_exp_drc_sci.fits")
# hdu_nb1 = get_hdu("./data/", "ngc2903_uvis_f657n_exp_drc_sci.fits")

hdu_bb1 = get_hdu("./data/", "ngc5068_uvis_f555w_exp_drc_sci.fits")
hdu_bb2 = get_hdu("./data/", "ngc5068_uvis_f814w_exp_drc_sci.fits")
hdu_nb1 = get_hdu("./data/", "ngc5068_uvis_f658n_exp_drc_sci.fits")

hdu_bb1 = get_electrons_2_ergcm2sA(hdu_bb1)
hdu_bb2 = get_electrons_2_ergcm2sA(hdu_bb2)
hdu_nb1 = get_electrons_2_ergcm2sA(hdu_nb1)


output_hst = get_contsub(
            hdu_nb1,
            hdu_bb1, 
            hdu_bb2,
            dict_bp["UVIS_F658N"]["pivot"], 
            dict_bp["UVIS_F555W"]["pivot"], 
            dict_bp["UVIS_F814W"]["pivot"],
            contsub_space = 'linear'
            )

hdu_contsub_lin = output_hst[0]
hdu_cont_lin = output_hst[1]

output_hst = get_contsub(
            hdu_nb1,
            hdu_bb1, 
            hdu_bb2,
            dict_bp["UVIS_F658N"]["pivot"], 
            dict_bp["UVIS_F555W"]["pivot"], 
            dict_bp["UVIS_F814W"]["pivot"],
            contsub_space = 'log'
            )

hdu_contsub_log = output_hst[0]
hdu_cont_log = output_hst[1]

hdu_contsub_lin.writeto("./data_output/ngc5068_uvis_f658n_contsub_linear.fits", overwrite=True)
hdu_contsub_log.writeto("./data_output/ngc5068_uvis_f658n_contsub_log.fits", overwrite=True)

