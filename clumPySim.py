import os
os.environ["KMP_WARNINGS"] = "0"

"""Simulate lensed star-clump populations and telescope images.

This script runs one simulation at a time. It can either generate a new clump catalogue or reuse a previously saved catalogue, then simulate a selected JWST instrument/filter combination.

Configuration is read from input/input_file.txt. Input and output paths are defined relative to the project directory. Both GLAFIC and Lenstool lens models are supported. The lens modelling software and the corresponding input files are specified in input/input_file.txt.
"""

import multiprocessing
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm
import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates
from skimage.transform import resize
from photutils.psf.matching import resize_psf

from astropy.io import fits
from astropy.coordinates import Distance
from astropy import units as u

from clumPyLib.catalog_io import read_input_file, save_host_parameters, save_host_photometry, save_unlensed_clumps, read_unlensed_clumps, save_clump_photometry, save_lensed_clumps, read_lensed_clumps
from clumPyLib.photometry import formatHeader, attribute_mag, calzetti_attenuation, mag2counts, microJy2mag, counts2_10nJy, add_patch_to_image, init_worker, render_patch, render_unlensed_clumps
from clumPyLib.sampling import create_clumps
from clumPyLib.menu import menu_main, include_observed_clumps, choose_telescope, choose_filter
from clumPyLib.plot_clumps import plot_clumps, plot_unlensed, plot_mass_surface_density
from clumPyLib.deflector_clumPyLen import create_deflector
from clumPyLib.perlin_parall import generate_perlin_noise

from clumPyLib.observation_mod import observation
from clumPyLib.spiral_mod import spiral
from clumPyLib.sersic_numba_mod import sersic
from clumPyLib.pointsrc_mod import pointsrc

np.random.seed(1234)

# Resolve input and output paths relative to the project directory
BASE_DIR = Path(__file__).resolve().parent

PATH_TO_input = BASE_DIR/"input"
PATH_TO_input_file = PATH_TO_input/"input_file.txt"

PATH_TO_def_angle = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_def_angle")
PATH_TO_psf = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_psf")
PATH_TO_photometry = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_photometry")

PATH_TO_clumps = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_clumps")
PATH_TO_fits = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_fits")
PATH_TO_host = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_host")
PATH_TO_images = BASE_DIR/read_input_file(PATH_TO_input_file, "PATH_TO_images")

for path in [PATH_TO_clumps, PATH_TO_fits, PATH_TO_host, PATH_TO_images]:
    path.mkdir(parents=True, exist_ok=True)
    
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')
    
    cluster = read_input_file(PATH_TO_input_file, "cluster")
    zl = read_input_file(PATH_TO_input_file, "zl")
    zs = read_input_file(PATH_TO_input_file, "zs")
    print('We are using the cluster', cluster)

    # Load the selected lens model
    lens_model = read_input_file(PATH_TO_input_file, "lens_model").strip().lower()

    print("Lens model:", lens_model)

    if lens_model == "glafic":

        df, theta = create_deflector(
            lens_model=lens_model,
            filecube=PATH_TO_def_angle / read_input_file(
                PATH_TO_input_file, "glafic_file"
            ),
            zl=zl,
            zs=zs
        )

    elif lens_model == "lenstool":

        df, theta = create_deflector(
            lens_model=lens_model,
            parfile=PATH_TO_def_angle / read_input_file(
                PATH_TO_input_file, "lenstool_parfile"
            ),
            filex=PATH_TO_def_angle / read_input_file(
                PATH_TO_input_file, "lenstool_filex"
            ),
            filey=PATH_TO_def_angle / read_input_file(
                PATH_TO_input_file, "lenstool_filey"
            ),
            zl=zl,
            zs=zs,
            zsnorm=read_input_file(
                PATH_TO_input_file, "zsnorm"
            )
        )

    else:
        raise ValueError(f"Unknown lens model: {lens_model}")

    # Get the cosmology and compute the source luminosity distance
    co = df.co
    dl_pc = Distance(z=zs, unit=u.pc, cosmology=co)

    # Define the image dimensions and pixel scales
    size = read_input_file(PATH_TO_input_file, "size")
    pix_scale = read_input_file(PATH_TO_input_file, "pix_scale")
    npix = int(size / pix_scale)

    try:
        sizex = read_input_file(PATH_TO_input_file, "sizex")
    except KeyError:
        sizex = None

    try:
        sizey = read_input_file(PATH_TO_input_file, "sizey")
    except KeyError:
        sizey = None

    if sizex is None and sizey is None:

        size_x = size
        size_y = size

        npix_x = npix
        npix_y = npix

        grid_kwargs = {
            'size': size,
            'Npix': npix
        }

    elif sizex is not None and sizey is not None:

        size_x = sizex[1] - sizex[0]
        size_y = sizey[1] - sizey[0]

        if size_x <= 0 or size_y <= 0:
            raise ValueError("Invalid image boundaries.")

        npix_x = int(round(size_x / pix_scale))
        npix_y = int(round(size_y / pix_scale))

        if min(npix_x, npix_y) < 2:
            raise ValueError("Invalid image dimensions.")

        pcx = sizex[0] + (np.arange(npix_x) + 0.5) * pix_scale
        pcy = sizey[0] + (np.arange(npix_y) + 0.5) * pix_scale

        if not np.isclose(pcx[1] - pcx[0],
                          pcy[1] - pcy[0], atol=1e-6, rtol=0):
            raise ValueError("Pixels must be square.")

        grid_kwargs = {
            'pcx': pcx,
            'pcy': pcy
        }

    else:
        raise ValueError("Both sizex and sizey must be provided.")

    if sizex is None and sizey is None:
        pixel_hr = size / (npix - 1)
    else:
        pixel_hr = pix_scale

    size_unl = read_input_file(PATH_TO_input_file, "size_unl")
    pix_scale_unl = read_input_file(PATH_TO_input_file, "pix_scale_unl")
    npix_unl = int(size_unl/pix_scale_unl)
    
    gal_x = read_input_file(PATH_TO_input_file, "gal_x")
    gal_y = read_input_file(PATH_TO_input_file, "gal_y")
    
    # Oversample clump patches to better resolve their profiles before flux-conserving rebinning
    oversample = read_input_file(PATH_TO_input_file, "overs")
    patch_size = read_input_file(PATH_TO_input_file, "patch_size")
    npix_patch = int(patch_size/pix_scale)
    npix_patch_hr = npix_patch * oversample

    telescope = read_input_file(PATH_TO_input_file, "telescope")
    filters_JWST_SW = read_input_file(PATH_TO_input_file, "filters_JWST_SW")
    filters_JWST_LW = read_input_file(PATH_TO_input_file, "filters_JWST_LW")
    
    ZP_J_SW = read_input_file(PATH_TO_input_file, "ZP_J_SW")
    ZP_J_LW = read_input_file(PATH_TO_input_file, "ZP_J_LW")
    PIX_scale_ins = read_input_file(PATH_TO_input_file, "pix_scl_instr")
    
    mass_source = read_input_file(PATH_TO_input_file, "mass_source")
    fsub = read_input_file(PATH_TO_input_file, "fsub")
    
    ask_disk = read_input_file(PATH_TO_input_file, "ask_disk") == "yes"
    ask_bulge = read_input_file(PATH_TO_input_file, "ask_bulge") == "yes"
    
    if ask_disk and ask_bulge:
        B_T = read_input_file(PATH_TO_input_file, "B_T")
        mass_bulge = mass_source * B_T
        mass_disk_total = mass_source * (1-B_T)

    elif ask_disk:
        mass_bulge = 0.0
        mass_disk_total = mass_source

    elif ask_bulge:
        mass_bulge = mass_source
        mass_disk_total = 0.0

    else:
        raise ValueError("At least one host component must be included.")

    mass_disk = mass_disk_total * (1-fsub)

    # Read the structural parameters of the host components

    if ask_disk:
        mass_disk_ref = read_input_file(PATH_TO_input_file, "mass_disk_ref")
        n_disk = read_input_file(PATH_TO_input_file, "n_disk")
        re_disk = read_input_file(PATH_TO_input_file, "Re_disk")
        q_disk = read_input_file(PATH_TO_input_file, "q_disk")
        pa_disk = read_input_file(PATH_TO_input_file, "pa_disk")
        if isinstance(pa_disk, str):
            pa_disk = eval(pa_disk)

    if ask_bulge:
        mass_bulge_ref = read_input_file(PATH_TO_input_file, "mass_bulge_ref")
        n_bulge = read_input_file(PATH_TO_input_file, "n_bulge")
        re_bulge = read_input_file(PATH_TO_input_file, "Re_bulge")
        q_bulge = read_input_file(PATH_TO_input_file, "q_bulge")
        pa_bulge = read_input_file(PATH_TO_input_file, "pa_bulge")
        if isinstance(pa_bulge, str):
            pa_bulge = eval(pa_bulge)

    print('Do you want to create new clumps?')
    answer_cl = menu_main()
    
    # Choose whether to include literature-observed clumps
    if answer_cl == 'yes':
        print('Do you want to include observed clumps?')
        include_observed = include_observed_clumps() == 'yes'
    
    scenario = read_input_file(PATH_TO_input_file, "scenario")
    
    try:
        region = read_input_file(PATH_TO_input_file, "region")
    except KeyError:
        region = None
    
    # Define the output paths for the simulation catalogues
    catalog_dir = PATH_TO_clumps / cluster / scenario
    catalog_dir.mkdir(parents=True, exist_ok=True)

    host_catalog = PATH_TO_host / cluster / scenario / 'host_parameters.h5'
    unlensed_catalog = catalog_dir / 'clumps_unlensed.h5'
    lensed_catalog = catalog_dir / 'clumps_lensed.h5'
    
    if answer_cl == 'yes':
        print('Creating new clumps...')
        
        reference_telescope = read_input_file(PATH_TO_input_file, "ref_telescope")
        reference_filter = read_input_file(PATH_TO_input_file, "ref_filter")

        filters = filters_JWST_SW
        filter_idx = filters.index(reference_filter)
        print('The reference filter for the clumps positions is', reference_filter, reference_telescope)
        zp = ZP_J_SW[filter_idx]
        ob = observation(size=size_x, Npix=npix_x, zp=zp, shape=(npix_y, npix_x))
    
        # Select the host component used to sample clump positions

        if ask_disk:
            mag_disk_ref_SW = read_input_file(PATH_TO_input_file, "mag_disk_ref_SW")
            mag_disk_ref = mag_disk_ref_SW[filter_idx]

            delta_mag_disk = -2.5 * np.log10(mass_disk_ref / mass_disk)
            mag_disk = mag_disk_ref - delta_mag_disk
            fl_disk = ob.mag2counts(mag_disk)

            kwargs_disk = {
                'n': n_disk,
                're': re_disk,
                'q': q_disk,
                'pa': pa_disk,
                'ys1': gal_x,
                'ys2': gal_y,
                'flux': fl_disk,
                'zs': zs
            }

            se_disk = sersic(gl=df, **grid_kwargs, save_unlensed=True, size_unlensed=size_unl, y1_unlensed=gal_x, y2_unlensed=gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_disk)

            se = se_disk.image.copy()
            se_unl = se_disk.image_unlensed.copy()

        else:
            mag_bulge_ref_SW = read_input_file(PATH_TO_input_file, "mag_bulge_ref_SW")
            mag_bulge_ref = mag_bulge_ref_SW[filter_idx]

            delta_mag_bulge = -2.5 * np.log10(mass_bulge_ref / mass_bulge)
            mag_bulge = mag_bulge_ref - delta_mag_bulge
            fl_bulge = ob.mag2counts(mag_bulge)

            kwargs_bulge = {
                'n': n_bulge,
                're': re_bulge,
                'q': q_bulge,
                'pa': pa_bulge,
                'ys1': gal_x,
                'ys2': gal_y,
                'flux': fl_bulge,
                'zs': zs
            }

            se_bulge = sersic(gl=df, **grid_kwargs, save_unlensed=True, size_unlensed=size_unl, y1_unlensed=gal_x, y2_unlensed=gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_bulge)

            se = se_bulge.image.copy()
            se_unl = se_bulge.image_unlensed.copy()
        
        if ask_disk and read_input_file(PATH_TO_input_file, "ask_spiral") == 'yes':
            print('Adding the spiral arms to the disk')

            A=read_input_file(PATH_TO_input_file, "A_spiral")
            Na=read_input_file(PATH_TO_input_file, "Na_spiral")
            Phid=read_input_file(PATH_TO_input_file, "Phid_spiral")
            alpha_spiral=read_input_file(PATH_TO_input_file, "alpha_spiral")
            phi=read_input_file(PATH_TO_input_file, "phi_spiral")

            sp = spiral(se_disk, A=A, Na=Na, Phid=Phid, alpha=alpha_spiral, phi=phi)
            se = sp.brightness_lens().copy()
            se_unl = sp.brightness_unlens().copy()
            
        else:
            print('Attention: no spiral arms added!')
       
        seGAL = se
        seGAL_unl = se_unl
        
        # Read the clump mass function parameters
        alpha = read_input_file(PATH_TO_input_file, "alpha")
        mass_min = read_input_file(PATH_TO_input_file, "mass_min")
        mass_max = read_input_file(PATH_TO_input_file, "mass_max")
        
        print('Generating the clump population...')
        
        # Generate the clump population and sample its intrinsic properties and positions
        N_cl, pos_x, pos_y, pos_x_arcsec, pos_y_arcsec, reff_arcsec, reff_pc, se_ind, pos_ang, ax_rat, mass_cl, ages, n_observed = create_clumps(
            npix_unl=npix_unl,
            size_unl=size_unl,
            seGAL_unl=seGAL_unl,
            zs=zs,
            gal_x=gal_x,
            gal_y=gal_y,
            fsub=fsub,
            mass_source = mass_disk_total,
            alpha=alpha,
            mass_min=mass_min,
            mass_max=mass_max,
            co=co,
            PATH_TO_input_file=PATH_TO_input_file,
            include_observed=include_observed
        )

        # Plot the intrinsic properties of the clumps
        plot_clumps(mass_cl, reff_pc, ages, cluster, scenario, PATH_TO_images)

        # Plot the stellar mass surface density of the clumps
        plot_mass_surface_density(mass_cl, reff_pc, cluster, scenario, PATH_TO_images, n_observed=n_observed)
        
        # Find the lensed image positions and magnifications of each clump
        pos_lensed_x = []
        pos_lensed_y = []
        magnification = []
        tg_magnification = []
        
        for i in tqdm(range(N_cl), desc="Computing lensing properties", unit="clump"):
            kwargs_cl={
                'ys1': pos_x_arcsec[i],
                'ys2': pos_y_arcsec[i],
                'flux': 1.0,
                'zs': zs
            }

            # Compute image positions and magnifications without rendering
            ps = pointsrc(size=size, Npix=npix, gl=df, positions_only=True, **kwargs_cl)

            xi_ = ps.xi1
            yi_ = ps.xi2
            mui_ = ps.mui
            mui_tg_ = ps.mui_tg
            
            pos_lensed_x.append(xi_)
            pos_lensed_y.append(yi_)
            magnification.append(mui_)
            tg_magnification.append(mui_tg_)
        
        sersic_index = se_ind
        position_angle = pos_ang
        axis_ratio = ax_rat
                
        print('Saving clump parameters...')

        # Save intrinsic clump properties
        save_unlensed_clumps(unlensed_catalog, sersic_index=sersic_index, reff_arcsec=reff_arcsec, reff_pc=reff_pc, axis_ratio=axis_ratio, position_angle=position_angle, pos_x_arcsec=pos_x_arcsec, pos_y_arcsec=pos_y_arcsec, mass_cl=mass_cl, ages=ages, include_observed=include_observed, n_observed=n_observed)

        # Save lensed image positions and magnifications
        save_lensed_clumps(lensed_catalog, pos_lensed_x, pos_lensed_y, magnification, tg_magnification)
        
    else:
        # Read previously created clumps
        print('Reading existing HDF5 clump catalogues...')
        
        data = read_unlensed_clumps(unlensed_catalog)

        # Restore observed clump metadata
        include_observed = data['include_observed']
        n_observed = data['n_observed']

        sersic_index = data['Sersic_Index']
        reff_arcsec = data['Effective_Radius_arcsec']
        reff_pc = data['Effective_Radius_pc']
        axis_ratio = data['Axis_Ratio']
        position_angle = data['Position_Angle']
        pos_x_arcsec = data['Pos_x_arcsec']
        pos_y_arcsec = data['Pos_y_arcsec']
        mass_cl = data['Stellar_Mass']
        
        ages = data['Age_yr']

        N_cl = len(mass_cl)

        (pos_lensed_x, pos_lensed_y, magnification, tg_magnification) = read_lensed_clumps(lensed_catalog, N_cl)
        
    # Load observed clump photometry only when required
    mag_corr_dict = {}
    flux_input_dict = {}

    if include_observed:

        observed_catalog = BASE_DIR / read_input_file(
            PATH_TO_input_file, "PATH_TO_observed_clumps"
        )

        observed_data = np.genfromtxt(
            observed_catalog,
            delimiter=',',
            names=True,
            dtype=float,
            ndmin=1
        )

        Av = observed_data['Av']
        magnif = observed_data['magnif']

        # Read the filters from the input configuration
        observed_filters = filters_JWST_SW + filters_JWST_LW

        # Remove lensing magnification from the observed fluxes
        mag_input_dict = {
            filt: microJy2mag(
                observed_data[f'flux_{filt}_uJy'] / magnif
            )
            for filt in observed_filters
        }

        lambda_obs_SW = read_input_file(
            PATH_TO_input_file, "lambda_obs_SW"
        )
        lambda_obs_LW = read_input_file(
            PATH_TO_input_file, "lambda_obs_LW"
        )

        lambda_obs_dict = dict(zip(
            observed_filters,
            lambda_obs_SW + lambda_obs_LW
        ))

        # Correct observed magnitudes for dust attenuation
        mag_corr_dict = {
            filt: calzetti_attenuation(
                mag_array, lambda_obs_dict[filt], zs, Av
            )
            for filt, mag_array in mag_input_dict.items()
        }

        ZP_dict = dict(zip(
            observed_filters,
            ZP_J_SW + ZP_J_LW
        ))

        # Convert intrinsic magnitudes to counts
        flux_input_dict = {
            filt: mag2counts(ZP_dict[filt], mag_array)
            for filt, mag_array in mag_corr_dict.items()
        }
        
        if len(magnif) != n_observed:
            raise ValueError(
                "Observed clump count does not match the saved catalogue"
            )
    
    # Select the instrument and load its filter-dependent observational parameters
    print('Choosing the telescope...')
    answer_tel = choose_telescope(telescope)
    ntel = telescope.index(answer_tel)
        
    if answer_tel == 'JWST_SW':
        tel_params = {'filters': filters_JWST_SW, 'ZP': ZP_J_SW, 'mag_disk_ref': 'mag_disk_ref_SW', 'mag_bulge_ref': 'mag_bulge_ref_SW', 'Texp': 'Texp_J_SW', 'Sigma_real_10nJy': 'Sigma_real_10nJy_J_SW', 'pix_scale_psf': 'pix_scl_PSF_J_SW'}

    elif answer_tel == 'JWST_LW':
        tel_params = {'filters': filters_JWST_LW, 'ZP': ZP_J_LW, 'mag_disk_ref': 'mag_disk_ref_LW', 'mag_bulge_ref': 'mag_bulge_ref_LW', 'Texp': 'Texp_J_LW', 'Sigma_real_10nJy': 'Sigma_real_10nJy_J_LW', 'pix_scale_psf': 'pix_scl_PSF_J_LW'}
    
    else:
        raise ValueError(f"Unsupported telescope: {answer_tel}")
                      
    filters = tel_params['filters']
    ZP = tel_params['ZP']
    
    if ask_disk:
        mag_disk_ref_all = read_input_file(PATH_TO_input_file, tel_params['mag_disk_ref'])
    if ask_bulge:
        mag_bulge_ref_all = read_input_file(PATH_TO_input_file, tel_params['mag_bulge_ref'])
        
    Texp = read_input_file(PATH_TO_input_file, tel_params['Texp'])
    Sigma_real_10nJy = read_input_file(PATH_TO_input_file, tel_params['Sigma_real_10nJy'])
    pix_scale_psf = read_input_file(PATH_TO_input_file, tel_params['pix_scale_psf'])

    print('The telescope chosen is', telescope[ntel])
           
    print('Choosing the filter...')
    answer_fil = choose_filter(answer_tel, filters)
    filter_idx = filters.index(answer_fil)

    print('The filter chosen is', answer_fil)
        
    if include_observed:
        flux_input = flux_input_dict[filters[filter_idx]]
        mag_input = mag_corr_dict[filters[filter_idx]]
    else:
        flux_input = np.array([])
        mag_input = np.array([])

    zp = ZP[filter_idx]
    ob = observation(size=size_x, Npix=npix_x, zp=zp, shape=(npix_y, npix_x))
        
    # Build the host galaxy in the selected observational filter

    seGAL = np.zeros((npix_y, npix_x))
    seGAL_unl = np.zeros((npix_unl, npix_unl))
    
    if ask_disk:

        mag_disk_ref = mag_disk_ref_all[filter_idx]

        delta_mag_disk = -2.5 * np.log10(mass_disk_ref / mass_disk)
        mag_disk = mag_disk_ref - delta_mag_disk
        fl_disk = ob.mag2counts(mag_disk)
        
        save_host_parameters(host_catalog, 'disk', {
            'Stellar_Mass': mass_disk,
            'Sersic_Index': n_disk,
            'Effective_Radius': re_disk,
            'Axis_Ratio': q_disk,
            'Position_Angle': pa_disk,
            'Pos_x_arcsec': gal_x,
            'Pos_y_arcsec': gal_y
        })

        save_host_photometry(
            host_catalog, 'disk', telescope[ntel],
            filters[filter_idx], mag_disk, flux_counts=fl_disk
        )

        kwargs_disk = {
            'n': n_disk,
            're': re_disk,
            'q': q_disk,
            'pa': pa_disk,
            'ys1': gal_x,
            'ys2': gal_y,
            'flux': fl_disk,
            'zs': zs
        }

        se_disk = sersic(gl=df, **grid_kwargs, save_unlensed=True, size_unlensed=size_unl, y1_unlensed=gal_x, y2_unlensed=gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_disk)

        se = se_disk.image.copy()
        se_unl = se_disk.image_unlensed.copy()

        if read_input_file(PATH_TO_input_file, "ask_spiral") == 'yes':

            print('Adding the spiral arms to the disk')

            A = read_input_file(PATH_TO_input_file, "A_spiral")
            Na = read_input_file(PATH_TO_input_file, "Na_spiral")
            Phid = read_input_file(PATH_TO_input_file, "Phid_spiral")
            alpha_spiral = read_input_file(PATH_TO_input_file, "alpha_spiral")
            phi = read_input_file(PATH_TO_input_file, "phi_spiral")

            sp = spiral(se_disk, A=A, Na=Na, Phid=Phid,
                        alpha=alpha_spiral, phi=phi)

            se = sp.brightness_lens().copy()
            se_unl = sp.brightness_unlens().copy()

        if read_input_file(PATH_TO_input_file, "ask_Perlin") == 'yes':

            print('Adding Perlin noise to the disk')

            PERLIN_PARAMS = {
                'scale': 10,
                'octaves': 4,
                'persistence': 1.5,
                'lacunarity': 2.0,
                'seed': 42
            }

            # Generate the Perlin noise map in the source plane
            noise_map_unlens = generate_perlin_noise(
                npix_unl, npix_unl, **PERLIN_PARAMS
            )

            # Convert ray-traced source coordinates to source-plane pixels
            px_unl = size_unl / (npix_unl - 1)

            x_noise = (se_disk.y1 - gal_x) / px_unl + (npix_unl - 1) / 2
            y_noise = (se_disk.y2 - gal_y) / px_unl + (npix_unl - 1) / 2

            # Ray-trace the Perlin noise map
            noise_map_lens = map_coordinates(
                noise_map_unlens,
                [y_noise, x_noise],
                order=1,
                mode='nearest'
            )

            # Apply the noise to the intrinsic disk
            se_unl *= noise_map_unlens

            # Compute the normalization in the source plane
            norm = fl_disk / np.sum(se_unl)

            # Apply the same normalization to both images
            se_unl *= norm
            se *= noise_map_lens * norm

        seGAL += se
        seGAL_unl += se_unl

    if ask_bulge:

        mag_bulge_ref = mag_bulge_ref_all[filter_idx]

        delta_mag_bulge = -2.5 * np.log10(mass_bulge_ref / mass_bulge)
        mag_bulge = mag_bulge_ref - delta_mag_bulge
        fl_bulge = ob.mag2counts(mag_bulge)
        
        save_host_parameters(host_catalog, 'bulge', {
            'Stellar_Mass': mass_bulge,
            'Sersic_Index': n_bulge,
            'Effective_Radius': re_bulge,
            'Axis_Ratio': q_bulge,
            'Position_Angle': pa_bulge,
            'Pos_x_arcsec': gal_x,
            'Pos_y_arcsec': gal_y
        })

        save_host_photometry(
            host_catalog, 'bulge', telescope[ntel],
            filters[filter_idx], mag_bulge, flux_counts=fl_bulge
        )

        kwargs_bulge = {
            'n': n_bulge,
            're': re_bulge,
            'q': q_bulge,
            'pa': pa_bulge,
            'ys1': gal_x,
            'ys2': gal_y,
            'flux': fl_bulge,
            'zs': zs
        }

        se_bulge = sersic(gl=df, **grid_kwargs, save_unlensed=True, size_unlensed=size_unl, y1_unlensed=gal_x, y2_unlensed=gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_bulge)

        seGAL += se_bulge.image
        seGAL_unl += se_bulge.image_unlensed

    # Assign photometry to synthetic and observed clumps
    mag_cl, flux_sed = attribute_mag(
        telescope=telescope[ntel],
        filter_name=filters[filter_idx],
        filters=filters,
        ages=ages,
        mass_cl=mass_cl,
        zp=zp,
        cluster=cluster,
        PATH_TO_photometry=PATH_TO_photometry,
        include_observed=include_observed,
        mag_input=mag_input if include_observed else None,
        flux_input=flux_input if include_observed else None,
        observed_indices=np.arange(n_observed) if include_observed else None
    )
        
    # Save intrinsic clump magnitudes for the selected telescope and filter
    save_clump_photometry(unlensed_catalog, telescope[ntel], filters[filter_idx], mag_cl)
    
    # Divide the lensed image plane into patches for parallel rendering
    if sizex is None and sizey is None:

        x_edges = np.arange(-size/2, size/2 + patch_size, patch_size)
        y_edges = np.arange(-size/2, size/2 + patch_size, patch_size)

    else:

        x_edges = np.arange(sizex[0], sizex[1] + patch_size, patch_size)
        y_edges = np.arange(sizey[0], sizey[1] + patch_size, patch_size)

    # Collect the positions of all lensed clump images
    image_catalog = []

    for i in tqdm(range(N_cl), desc="Collecting lensed images", unit="clump"):
        ximgs = pos_lensed_x[i]
        yimgs = pos_lensed_y[i]

        for ximg, yimg in zip(ximgs, yimgs):

            image_catalog.append({
                    "clump_id": i,
                    "x": ximg,
                    "y": yimg
                })
          
    patch_jobs = []
        
    for ix in range(len(x_edges)-1):
        for iy in range(len(y_edges)-1):
            
            xmin = x_edges[ix]
            xmax = x_edges[ix+1]
            ymin = y_edges[iy]
            ymax = y_edges[iy+1]
                
            imgs_in_patch = [
                img for img in image_catalog
                if (xmin <= img["x"] < xmax) and (ymin <= img["y"] < ymax)
            ]
                        
            if len(imgs_in_patch) == 0:
                continue
                        
            patch_jobs.append((xmin, xmax, ymin, ymax, imgs_in_patch))
    
    # Prepare one rendering job per non-empty patch
    args = []

    for xmin, xmax, ymin, ymax, imgs_in_patch in patch_jobs:

        sizex_patch = (xmin, xmax)
        sizey_patch = (ymin, ymax)

        # Include each clump only once per patch
        clump_ids = list(dict.fromkeys(img["clump_id"] for img in imgs_in_patch))

        args.append((clump_ids, sizex_patch, sizey_patch))

    # Parameters shared by all rendering workers
    worker_params = (
        sersic_index,
        reff_arcsec,
        axis_ratio,
        position_angle,
        pos_x_arcsec,
        pos_y_arcsec,
        flux_sed,
        zs,
        patch_size,
        npix_patch_hr,
        oversample,
        df
    )

    print(f"Number of non-empty patches: {len(args)}")

    total_clump_patch = sum(len(job[0]) for job in args)

    print(f"Number of clump-patch calculations: {total_clump_patch}")

    num_processes = 8
    numba_threads = 3
    chunksize = 1

    # Render patches in parallel and accumulate their contributions
    with Pool(
        processes=num_processes,
        initializer=init_worker,
        initargs=(worker_params, numba_threads)
    ) as pool:

        for patch_img, x_patch_center, y_patch_center in tqdm(
            pool.imap(render_patch, args, chunksize=chunksize),
            total=len(args),
            desc="Rendering lensed patches",
            unit="patch"
        ):

            seGAL = add_patch_to_image(
                seGAL,
                patch_img,
                x_patch_center,
                y_patch_center,
                size,
                npix,
                sizex=sizex,
                sizey=sizey
            )

    print("Finished rendering lensed clumps.")

    # Render clumps directly on local source-plane grids
    seGAL_unl = render_unlensed_clumps(
        seGAL_unl=seGAL_unl,
        sersic_index=sersic_index,
        reff_arcsec=reff_arcsec,
        axis_ratio=axis_ratio,
        position_angle=position_angle,
        pos_x_arcsec=pos_x_arcsec,
        pos_y_arcsec=pos_y_arcsec,
        flux_sed=flux_sed,
        zs=zs,
        size_unl=size_unl,
        npix_unl=npix_unl,
        gal_x=gal_x,
        gal_y=gal_y
    )

    print("Finished rendering unlensed clumps.")

    # Plot the unlensed galaxy with the clump positions
    plot_unlensed(seGAL_unl, pos_x_arcsec, pos_y_arcsec, gal_x, gal_y, npix_unl, size_unl, cluster, scenario, PATH_TO_images)
                                                    
    ra_c = read_input_file(PATH_TO_input_file, "ra_c")
    dec_c = read_input_file(PATH_TO_input_file, "dec_c")
        
    output_dir = PATH_TO_fits / cluster / scenario

    if region is not None:
        output_dir = output_dir / str(region)

    output_dir.mkdir(parents=True, exist_ok=True)

    hdu = fits.PrimaryHDU(seGAL)
    formatHeader(hdu,ra_c,dec_c,pixel_hr / 3600,npix_x,sizex=sizex,sizey=sizey)
    hdu.header['BUNIT'] = 'count/s'
    hdu.writeto(output_dir / f'{filters[filter_idx]}_{telescope[ntel]}_HR.fits', overwrite=True)
    
    hdu = fits.PrimaryHDU(seGAL_unl)
    formatHeader(hdu, ra_c, dec_c, size_unl/((npix_unl-1)*3600), npix_unl)
    hdu.header['BUNIT'] = 'count/s'
    hdu.writeto(output_dir / f'{filters[filter_idx]}_{telescope[ntel]}_HR_unl.fits', overwrite=True)

    print('Saved HR images.')

    pix_scale_ins = PIX_scale_ins[ntel]
    npix_ins_x = int(round(size_x / pix_scale_ins))
    npix_ins_y = int(round(size_y / pix_scale_ins))
    npix_ins_unl = int(size_unl / pix_scale_ins)
    
    texp = Texp[filter_idx]
    sigma_real_10nJy = Sigma_real_10nJy[filter_idx]
    
    conv = counts2_10nJy(1.0, zp)
    sigma_real_counts = sigma_real_10nJy / conv
    flux_sky = sigma_real_counts**2 * texp
        
    # Set up the observational parameters and background noise
    ob_inst = observation(size=size_x,Npix=npix_ins_x,zp=zp,texp=texp,bkg=flux_sky,bkg_counts_in=True,shape=(npix_ins_y, npix_ins_x))
    ob_inst_unl = observation(size=size_unl, Npix=npix_ins_unl, zp=zp, texp=texp, bkg=flux_sky, bkg_counts_in = True)
    
    # Load and resample the PSF to the lensed and unlensed image pixel scales
    psf_path = PATH_TO_psf / f'{telescope[ntel]}_PSF_{filters[filter_idx]}.fits'

    with fits.open(psf_path) as hdul:
        PSF_true = hdul[0].data.copy()
    PSF_true_lens = resize_psf(PSF_true, pix_scale_psf[filter_idx], pix_scale, order=1)
    PSF_true_lens /= PSF_true_lens.sum()
    PSF_true_unlens = resize_psf(PSF_true, pix_scale_psf[filter_idx], pix_scale_unl, order=1)
    PSF_true_unlens /= PSF_true_unlens.sum()
    
    # Convolve the high-resolution images with the corresponding PSFs
    with_psf = signal.convolve(seGAL, PSF_true_lens, mode='same')
    with_psf_unl = signal.convolve(seGAL_unl, PSF_true_unlens, mode='same')
        
    del seGAL
    del seGAL_unl
        
    hdu = fits.PrimaryHDU(with_psf)
    formatHeader(hdu,ra_c,dec_c,pixel_hr / 3600,npix_x,sizex=sizex,sizey=sizey)
    hdu.header['BUNIT'] = 'count/s'
    hdu.writeto(output_dir / f'{filters[filter_idx]}_{telescope[ntel]}_psf.fits', overwrite=True)
    print('Saved PSF images.')
    
    # Resample the PSF-convolved images to the instrument pixel scale, conserving total flux
    factor = int(round(pix_scale_ins / pix_scale))

    if (npix_y != npix_ins_y * factor or npix_x != npix_ins_x * factor):
        raise ValueError("Image dimensions are incompatible with rebinning.")

    with_psf_telescope = with_psf.reshape(npix_ins_y,factor,npix_ins_x,factor).sum(axis=(1, 3))
    
    with_psf_telescope_unl = resize(with_psf_unl, (npix_ins_unl, npix_ins_unl))
    flux_tot_unl = with_psf_unl.sum()
    with_psf_telescope_unl *= flux_tot_unl / with_psf_telescope_unl.sum()

    with_psf_telescope = np.maximum(with_psf_telescope, 0.0)
    with_psf_telescope_unl = np.maximum(with_psf_telescope_unl, 0.0)

    print("ZP:", zp)
    print("Conversion factor:", conv)
    print("Sigma real 10nJy:", sigma_real_10nJy)
    print("Sigma real counts:", sigma_real_counts)

    print("Total flux HR:", with_psf.sum())
    print("Total flux rebinned:", with_psf_telescope.sum())

    signal_10nJy = counts2_10nJy(with_psf_telescope, zp)

    print("Maximum signal 10nJy:", signal_10nJy.max())
    print("Maximum S/N:", signal_10nJy.max() / sigma_real_10nJy)
    
    print("Pixels above 1 sigma:", np.sum(signal_10nJy > sigma_real_10nJy))
    print("Pixels above 2 sigma:", np.sum(signal_10nJy > 2 * sigma_real_10nJy))
    print("Pixels above 3 sigma:", np.sum(signal_10nJy > 3 * sigma_real_10nJy))

    # Add Poisson noise from the source and background, without the mean sky level
    toshow_counts = with_psf_telescope + (ob_inst.makeNoise(with_psf_telescope))
    toshow_counts_unl = with_psf_telescope_unl +(ob_inst_unl.makeNoise(with_psf_telescope_unl))

    # Convert the simulated images to 10 nJy units and save the final FITS files
    toshow_10nJy = counts2_10nJy(toshow_counts, zp)
    
    hdu = fits.PrimaryHDU(toshow_10nJy)
    formatHeader(hdu,ra_c,dec_c,factor * pixel_hr / 3600,npix_ins_x,sizex=sizex,sizey=sizey)
    hdu.header['BUNIT'] = '10**1 nJy'
    hdu.writeto(output_dir / f'{filters[filter_idx]}_{telescope[ntel]}.fits', overwrite=True)

    toshow_10nJy_unl = counts2_10nJy(toshow_counts_unl, zp)

    hdu = fits.PrimaryHDU(toshow_10nJy_unl)
    formatHeader(hdu, ra_c, dec_c, (npix_unl/npix_ins_unl)*size_unl/((npix_unl-1)*3600), npix_ins_unl)
    hdu.header['BUNIT'] = '10**1 nJy'
    hdu.writeto(output_dir / f'{filters[filter_idx]}_{telescope[ntel]}_unl.fits', overwrite=True)

    print('Saved simulated images.')
