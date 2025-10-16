import os
import sys
import numpy as np
import multiprocessing
from multiprocessing import Pool
import time
from astropy.coordinates import SkyCoord, Distance
from astropy import units as u
from astropy.io import fits
from tqdm import tqdm
from scipy import signal
from photutils.psf.matching import resize_psf
from skimage.transform import resize

from clumPyLib.menu import menu_main, HR_instrument, choose_color, choose_telescope, choose_filter
from clumPyLib.plot_clumps import plot_clumps
from clumPyLib.sampling import create_clumps
from clumPyLib.io_utils import read_input_file, save_clumps_param, read_column, save_mag
from clumPyLib.photometry import formatHeader, attribute_mag, normalize_sed, calculate_sersic
from clumPyLib.perlin_parall import generate_perlin_noise
from clumPyLib.spiral_mod import spiral
from clumPyLib.sersic_numba_mod import sersic

import pyLensLib.lenstool as lst
from pyLensLib.observation import observation

#reproducibility
np.random.seed(1234)

#paths
PATH_TO_input = '/Users/irenemini/Documents/software/clumPyLen-master/input'
PATH_TO_input_file = '/Users/irenemini/Documents/software/clumPyLen-master/input/input_file.txt'
PATH_TO_def_angle = read_input_file(PATH_TO_input_file, 'PATH_TO_def_angle')
PATH_TO_sed = read_input_file(PATH_TO_input_file, 'PATH_TO_sed')
PATH_TO_psf = read_input_file(PATH_TO_input_file, 'PATH_TO_psf')
PATH_TO_clumps = read_input_file(PATH_TO_input_file, 'PATH_TO_clumps')
PATH_TO_fits = read_input_file(PATH_TO_input_file, 'PATH_TO_fits')
PATH_TO_host = read_input_file(PATH_TO_input_file, 'PATH_TO_host')

for path in [PATH_TO_clumps, PATH_TO_fits, PATH_TO_host]:
    os.makedirs(path, exist_ok=True)

if __name__ == "__main__":
    # --- Set multiprocessing start method ---
    multiprocessing.set_start_method('spawn')

    # --- Read main parameters from input file ---
    cluster = read_input_file(PATH_TO_input_file, 'cluster')
    print('We are using the cluster', cluster)
    
    zl = read_input_file(PATH_TO_input_file, 'zl')
    coords = read_input_file(PATH_TO_input_file, 'coords')
    position = SkyCoord(coords, frame='fk5', unit="deg")
    z_s = read_input_file(PATH_TO_input_file, 'z_s')

    # --- Create deflector and get cosmology ---
    df = lst.create_deflector(
        parfile=f'{PATH_TO_def_angle}/{cluster}.par',
        filex=f'{PATH_TO_def_angle}/{cluster}_angx.fits',
        filey=f'{PATH_TO_def_angle}/{cluster}_angy.fits',
        zl=zl, zs=z_s, zsnorm=1.0, resc_fact=1.0
    )
    co = df.co
    dl_pc = Distance(z=z_s, unit=u.pc, cosmology=co)
    d_A = co.angular_diameter_distance(z=z_s)

    # --- Determine image size and pixel scale ---
    sizex = read_input_file(PATH_TO_input_file, 'sizex')
    sizey = read_input_file(PATH_TO_input_file, 'sizey')
    diffx, diffy = np.abs(sizex[1]-sizex[0]), np.abs(sizey[1]-sizey[0])
    size = diffx if diffx == diffy else 50
    if diffx != diffy:
        print('The sizes are different: the image has to be a square... size set to 50 arcsec')

    pix_scale = read_input_file(PATH_TO_input_file, 'pix_scale')
    npix = int(size / pix_scale)
    print('The high resolution images will have', pix_scale, 'arcsec/pix')

    # --- Galaxy center coordinates and unlensed image parameters ---
    gal_x = read_input_file(PATH_TO_input_file, 'gal_x')
    gal_y = read_input_file(PATH_TO_input_file, 'gal_y')
    pix_scale_unl = read_input_file(PATH_TO_input_file, 'pix_scale_unl')
    size_unl = read_input_file(PATH_TO_input_file, 'size_unl')
    npix_unl = int(size_unl / pix_scale_unl)
    
    # --- Telescope and filters definitions ---
    telescope = ['HST_ACS', 'HST_WFC3', 'JWST_SW', 'JWST_LW']
    filters_JWST_SW = ['F090W', 'F150W', 'F200W', 'F115W']
    filters_JWST_LW = ['F277W', 'F356W', 'F444W', 'F410M']
    filters_WFC3 = ['F105W', 'F125W', 'F160W']
    filters_ACS = ['F435W', 'F606W', 'F814W']
    
    # --- Photometric zero points ---
    ZP_J_SW = read_input_file(PATH_TO_input_file, 'ZP_J_SW')
    ZP_J_LW = read_input_file(PATH_TO_input_file, 'ZP_J_LW')
    ZP_H_ACS = read_input_file(PATH_TO_input_file, 'ZP_H_ACS')
    ZP_H_WFC3 = read_input_file(PATH_TO_input_file, 'ZP_H_WFC3')
    PIX_scale_ins = read_input_file(PATH_TO_input_file, 'pix_scl_instr')
    
    # --- Galaxy masses and clump fraction ---
    mass_total = read_input_file(PATH_TO_input_file, 'mass_total')
    Mass_bul = read_input_file(PATH_TO_input_file, 'Mass_bul')
    Mass_disk = read_input_file(PATH_TO_input_file, 'Mass_disk')
    Mass_bul_Y = read_input_file(PATH_TO_input_file, 'Mass_bul_Y')
    Mass_disk_Y = read_input_file(PATH_TO_input_file, 'Mass_disk_Y')
    fsub = read_input_file(PATH_TO_input_file, 'fsub')
    print('The clumps mass fraction is', fsub)

    # --- Ask user if new clumps should be created ---
    print('Do you want to create new clumps?')
    answer_cl = menu_main()
    
    # ensure output directories exist
    os.makedirs(f'{PATH_TO_clumps}/{cluster}', exist_ok=True)

    if answer_cl == "yes":
        # --- Create clumps using the library ---
        print('Let us create new clumps!')
        ntel = 1
        filters = filters_WFC3
        filter_idx = 0
        print('The reference filter for the clumps positions is', filters[filter_idx], telescope[ntel])
        zp = 26.2687
        ob = observation(size=size, Npix=npix, zp=zp)
        
        print('We start from the host galaxy: building the disk...')
        
        # --- Disk flux scaling ---
        mag_Y_05Gy_H_WFC3 = read_input_file(PATH_TO_input_file, 'Mag_Y_05Gy_H_WFC3')
        mag_Y_05Gy = mag_Y_05Gy_H_WFC3[filter_idx]
        Mass_disk = Mass_disk *(1-fsub)
        delta_mag_disk = -2.5 * np.log10(Mass_disk_Y / Mass_disk)
        mag_05Gy_disk = mag_Y_05Gy - delta_mag_disk
        fl_disk = ob.mag2counts(mag_05Gy_disk)
        
        #host galaxy: building the circular disc...
        n_disk = read_input_file(PATH_TO_input_file, 'n_disk')
        re_disk = read_input_file(PATH_TO_input_file, 'Re_disk')
        q_disk = read_input_file(PATH_TO_input_file, 'q_disk')
        pa_disk = eval(read_input_file(PATH_TO_input_file, 'pa_disk'))
        
        kwargs_disk={
            'n': n_disk,
            're': re_disk,
            'q': q_disk,
            'pa': pa_disk,
            'ys1': gal_x,
            'ys2': gal_y,
            'flux': fl_disk,
            'zs': z_s
        }

        se_disk = sersic(size=size, Npix=npix, gl=df, sizex=sizex, sizey=sizey, save_unlensed=True, size_unlensed=size_unl, y1_unlensed = gal_x, y2_unlensed = gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_disk)
        se = se_disk.image.copy()
        se_unl = se_disk.image_unlensed.copy()
        
        # --- Optional spiral arms ---
        
        if read_input_file(PATH_TO_input_file, 'ask_spiral') == 'yes':
            #host galaxy: building the spiral arms...
            print('Adding the spiral arms to the disk')

            A=5.0
            Na=read_input_file(PATH_TO_input_file, 'Na')
            Phid=100.0
            alpha=10.0
            phi = 0 #inclination, 0 = face on

            sp = spiral(se_disk, A=A, Na=Na, Phid=Phid, alpha=alpha, phi=phi)
            sp_image_lens = sp.brightness_lens()
            sp_image_unlens = sp.brightness_unlens()
            se = sp_image_lens.copy()
            se_unl = sp_image_unlens.copy()
            
        else:
            print('Attention: no spiral arms added!')

        # --- Optional Perlin noise ---
        PERLIN_PARAMS = {'scale': 10, 'octaves': 4, 'persistence': 1.5, 'lacunarity': 2.0, 'seed': 42}
        if read_input_file(PATH_TO_input_file, 'ask_Perlin') == 'yes':
            print('Adding the Perling noise to the disk')
            noise_map_lens = generate_perlin_noise(npix, npix, **PERLIN_PARAMS)
            noise_map_unlens = generate_perlin_noise(npix_unl, npix_unl, **PERLIN_PARAMS)
            
            se*=noise_map_lens
            se=se/np.sum(se)*kwargs_disk['flux']
            se_unl*=noise_map_unlens
            se_unl=se_unl/np.sum(se_unl)*kwargs_disk['flux']
        else:
            print('Attention: no Perlin noise added!')
          
        # --- Bulge component ---
        print('We start from the host galaxy: building the spherical bulge...')
        n_bul = read_input_file(PATH_TO_input_file, 'n_bul')
        re_bul = read_input_file(PATH_TO_input_file, 'Re_bul')
        q_bul = read_input_file(PATH_TO_input_file, 'q_bul')
        pa_bul = eval(read_input_file(PATH_TO_input_file, 'pa_bul'))
        
        mag_Y_1Gy_H_WFC3 = read_input_file(PATH_TO_input_file, 'Mag_Y_1Gy_H_WFC3')
        mag_Y_1Gy = mag_Y_1Gy_H_WFC3[filter_idx]
        delta_mag_bul = -2.5 * np.log10(Mass_bul_Y / Mass_bul)
        mag_1Gy_bul = mag_Y_1Gy - delta_mag_bul
        fl_bul = ob.mag2counts(mag_1Gy_bul)

        kwargs_bulge ={
            'n': n_bul,
            're': re_bul,
            'q': q_bul,
            'pa': pa_bul,
            'ys1': gal_x,
            'ys2': gal_y,
            'flux': fl_bul,
            'zs': z_s
        }
        se_bul = sersic(size=size, Npix=npix, gl=df, sizex=sizex, sizey=sizey, save_unlensed=True, size_unlensed=size_unl, y1_unlensed = gal_x, y2_unlensed = gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_bulge)
        
        seGAL = se_bul.image.copy() + se
        seGAL_unl = se_bul.image_unlensed.copy() + se_unl
        
        # --- Mass-function parameters ---
        alpha = read_input_file(PATH_TO_input_file, 'alpha')
        gamma = read_input_file(PATH_TO_input_file, 'gamma')
        delta = read_input_file(PATH_TO_input_file, 'delta')
        mass_min = read_input_file(PATH_TO_input_file, 'mass_min')
        mass_max = read_input_file(PATH_TO_input_file, 'mass_max')
        trunc_mass = read_input_file(PATH_TO_input_file, 'trunc_mass')

        print('Let us create the clumps!')
        N_cl, pos_x, pos_y, pos_x_arcsec, pos_y_arcsec, reff_arcsec, reff_pc, se_ind, pos_ang, ax_rat, mass_cl, ages_cl, ages = create_clumps(
            npix_unl=npix_unl,
            size_unl=size_unl,
            seGAL_unl=seGAL_unl,
            dl_pc=dl_pc,
            zp=zp,
            zs=z_s,
            gal_x=gal_x,
            gal_y=gal_y,
            fsub=fsub,
            mass_bulge=Mass_bul,
            mass_disk=Mass_disk,
            mass_total=mass_total,
            alpha=alpha,
            gamma=gamma,
            delta=delta,
            mass_min=mass_min,
            mass_max=mass_max,
            trunc_mass=trunc_mass,
            co=co,
            cluster=cluster,
            PATH_TO_input_file=PATH_TO_input_file
        )

        # --- Plot clumps using the library ---
        plot_clumps(mass_cl, reff_pc, np.array([float(age) for age in ages]), cluster, PATH_TO_input_file)

        # --- Prepare arrays for saving ---
        sersic_index = se_ind
        position_angle = pos_ang
        axis_ratio = ax_rat
        
        print('Created: saving the clumps parameters...')

        N_cl_array = np.arange(N_cl)
        save_clumps_param(N_cl_array, 'ID', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(N_cl_array, 'ID', f'{PATH_TO_clumps}/{cluster}/clumps_mag_column.txt')
        save_clumps_param(sersic_index, 'Sersic_Index', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(reff_arcsec.value, 'Effective_Radius_arcsec', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(reff_pc.value, 'Effective_Radius_pc', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(axis_ratio, 'Axis_Ratio', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(position_angle, 'Position_Angle', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(pos_x_arcsec, 'Pos_x_arcsec', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(pos_y_arcsec, 'Pos_y_arcsec', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(mass_cl, 'Stellar_Mass', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(mass_cl, 'Stellar_Mass', f'{PATH_TO_clumps}/{cluster}/clumps_mag_column.txt')
        save_clumps_param(ages_cl, 'Age_yr', f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt')
        save_clumps_param(ages_cl, 'Age_yr', f'{PATH_TO_clumps}/{cluster}/clumps_mag_column.txt')
        
    else:
        # --- Read previously created clumps ---
        print('Already created: reading txt file.')
        
        sersic_index = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Sersic_Index')
        reff_arcsec = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Effective_Radius_arcsec') * u.arcsec
        reff_pc = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Effective_Radius_pc')
        axis_ratio = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Axis_Ratio')
        position_angle = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Position_Angle')
        pos_x_arcsec = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Pos_x_arcsec')
        pos_y_arcsec = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Pos_y_arcsec')
        mass_cl = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Stellar_Mass')
        ages_cl = read_column(f'{PATH_TO_clumps}/{cluster}/clumps_parameters_column.txt', 'Age_yr')
        N_cl = np.size(mass_cl)
           
        # --- Read previously created clumps from disk ---
        ages_cl = np.array(['%.0e' % age for age in ages_cl])

    ### Ask the user whether to create High-Resolution (HR) or instrumental observations
    print('Do you want to create HR or instrumental observations?')
    answer_instr = HR_instrument()
    
    if answer_instr == 'HR':
        ### Begin High-Resolution simulation branch
        print('Let us create HR simulation!')
 
        ### Build the host galaxy: start from the disk component
        print('We start from the host galaxy: building the disk...')
 
        ### Load the SED (Spectral Energy Distribution) of the arms
        lam0 = np.loadtxt(f'{PATH_TO_sed}/sed_arms.sed', usecols = (0))
        lam = lam0 * (z_s + 1)
        lum = np.loadtxt(f'{PATH_TO_sed}/sed_arms.sed', usecols = (1))
        ### Normalize the SED using stellar masses and luminosity distance.
        ### The normalize_sed() function likely converts luminosity into flux and scales it.
        sed_disk, sed_Ygg_disk = normalize_sed(lam, lum, Mass_disk_Y, Mass_disk, dl_pc.value)

        ### Retrieve RGB wavelength values from the input file
        blue = read_input_file(PATH_TO_input_file, 'blue_')
        green = read_input_file(PATH_TO_input_file, 'green_')
        red = read_input_file(PATH_TO_input_file, 'red_')

        ### Map flux for each RGB channel using the nearest wavelength
        flux_rgb = {}
        for band, wl in zip(['B','G','R'], [blue, green, red]):
            index = (np.abs(lam - wl)).argmin()
            flux_rgb[band] = sed_disk[index]
        
        ### Ask the user to select the color channel
        print(f'Which color? B = {blue}\AA, G = {green}\AA, R = {red}\AA')
        answer_color = choose_color()
        fl_disk = flux_rgb[answer_color]
 
        ### Define Sersic parameters for the disk
        n_disk = read_input_file(PATH_TO_input_file, 'n_disk')
        re_disk = read_input_file(PATH_TO_input_file, 'Re_disk')
        q_disk = read_input_file(PATH_TO_input_file, 'q_disk')
        pa_disk = eval(read_input_file(PATH_TO_input_file, 'pa_disk'))
        
        kwargs_disk={
            'n': n_disk,
            're': re_disk,
            'q': q_disk,
            'pa': pa_disk,
            'ys1': gal_x,
            'ys2': gal_y,
            'flux': fl_disk,
            'zs': z_s
        }

        se_disk = sersic(size=size, Npix=npix, gl=df, sizex=sizex, sizey=sizey, save_unlensed=True, size_unlensed=size_unl, y1_unlensed = gal_x, y2_unlensed = gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_disk)

        se = se_disk.image.copy()
        se_unl = se_disk.image_unlensed.copy()

        ### Optionally add spiral arms
        if read_input_file(PATH_TO_input_file, 'ask_spiral') == 'yes':
            print('Adding the spiral arms to the disk')
            A=1.0
            Na=read_input_file(PATH_TO_input_file, 'Na')
            Phid=1.0
            alpha=10.0
            phi = 0 #inclination, 0 = face on

            sp = spiral(se_disk, A=A, Na=Na, Phid=Phid, alpha=alpha, phi=phi)
            se = sp.brightness_lens()
            se_unl = sp.brightness_unlens()
        else:
            print('Attention: no spiral arms added!')
                
        ### Optionally add Perlin noise
        PERLIN_PARAMS = {'scale': 10, 'octaves': 4, 'persistence': 1.5, 'lacunarity': 2.0, 'seed': 42}
        if read_input_file(PATH_TO_input_file, 'ask_Perlin') == 'yes':
            print('Adding the Perling noise to the disk')
            noise_map_lens = generate_perlin_noise(npix, npix, **PERLIN_PARAMS)
            noise_map_unlens = generate_perlin_noise(npix_unl, npix_unl, **PERLIN_PARAMS)
            se*=noise_map_lens
            se=se/np.sum(se)*kwargs_disk['flux']
            se_unl*=noise_map_unlens
            se_unl=se_unl/np.sum(se_unl)*kwargs_disk['flux']
        else:
            print('Attention: no Perlin noise added!')
        
        ### Build the bulge component
        print('We start from the host galaxy: building the spherical bulge...')

        n_bul = read_input_file(PATH_TO_input_file, 'n_bul')
        re_bul = read_input_file(PATH_TO_input_file, 'Re_bul')
        q_bul = read_input_file(PATH_TO_input_file, 'q_bul')
        pa_bul = eval(read_input_file(PATH_TO_input_file, 'pa_bul'))

        lam0_b = np.loadtxt(f'{PATH_TO_sed}/sed_bulge.sed', usecols = (0))
        lam_b = lam0_b * (z_s + 1)
        lum = np.loadtxt(f'{PATH_TO_sed}/sed_bulge.sed', usecols = (1))
        sed_bul, sed_Ygg_bul = normalize_sed(lam_b, lum, Mass_bul_Y, Mass_bul, dl_pc.value)

        flux_rgb_bul = {}
        ### Map flux for bulge RGB channels
        for band, wl in zip(['B','G','R'], [blue, green, red]):
            index = (np.abs(lam_b - wl)).argmin()
            flux_rgb_bul[band] = sed_bul[index]
        fl_bul = flux_rgb_bul[answer_color]

        ### Build bulge Sersic model and combine with disk
        kwargs_bulge ={
            'n': n_bul,
            're': re_bul,
            'q': q_bul,
            'pa': pa_bul,
            'ys1': gal_x,
            'ys2': gal_y,
            'flux': fl_bul,
            'zs': z_s
        }
        se_bul = sersic(size=size, Npix=npix, gl=df, sizex=sizex, sizey=sizey, save_unlensed=True, size_unlensed=size_unl, y1_unlensed = gal_x, y2_unlensed = gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_bulge)

        seGAL = se_bul.image.copy() + se
        seGAL_unl = se_bul.image_unlensed.copy() + se_unl

        ### Add clumps (star-forming regions) efficiently using a list
        print('Let us add the clumps!')
        
        ### Define reference masses for clumps based on ages
        mass_cl_Ygg = [1e5,2e5,3e5,3.98e5,4.93e5,5.87e5,6.79e5,7.7e5,8.61e5,9.5e5,8.71e5,8.37e5,8.21e5,8.17e5,8.17e5,8.17e5,8.17e5,8.16e5,8.16e5,8.09e5,8.08e5,8.08e5,8.06e5,8.04e5]
        ages_cl_Ygg = ['1e+06','2e+06','3e+06','4e+06','5e+06','6e+06','7e+06','8e+06','9e+06','1e+07','2e+07','3e+07','4e+07','5e+07','6e+07','7e+07','8e+07','9e+07','1e+08','2e+08','3e+08','4e+08','5e+08']

        ### Match the masses of each clump to the reference mass
        mass_cl_ref = np.zeros(len(mass_cl))
        for i in range(N_cl):
            if ages_cl[i] in ages_cl_Ygg:
                j = ages_cl_Ygg.index(ages_cl[i])
                mass_cl_ref[i] = mass_cl_Ygg[j]
                    
        ### Pre-allocate clump fluxes
        flux_cl_list = []
        for i in tqdm(range(N_cl), desc='Calculating clump fluxes'):
            ### Load SED for each clump age and apply redshift
            lam0_cl = np.loadtxt(f'{PATH_TO_sed}/sed_cl_{ages_cl[i]}.sed', usecols = (0))
            lam_cl = lam0 * (z_s + 1)
            lum_cl = np.loadtxt(f'{PATH_TO_sed}/sed_cl_{ages_cl[i]}.sed', usecols = (1))
            sed_cl, _ = normalize_sed(lam, lum, mass_cl_ref[i], mass_cl[i], dl_pc.value)
            
            ### Map flux for RGB bands
            flux_rgb_cl = {band: sed_cl[(np.abs(lam - wl)).argmin()] for band, wl in zip(['B','G','R'], [blue, green, red])}
            flux_cl_list.append(flux_rgb_cl[answer_color])
        
        flux_cl = np.array(flux_cl_list)
                        
        ### Parallel processing setup
        num_processes = 8
        chunksize = 1
        batch_size = 16
            
        x_tot = np.array([])
        y_tot = np.array([])
        mui_tot = np.array([])
        mui_tg_tot = np.array([])
        im_x_cl = np.array([])
        total_clump_count = 0

        start_time_tot = time.time()

        print('Starting the parallel processing in batches...')
            
        ### Process clumps in batches
        for start in range(0, N_cl, batch_size):
            end = min(start + batch_size, N_cl)
            batch_indices = range(start, end)
            print(f'Doing the batch {start}-{end-1}')

            ### Prepare arguments for parallel Sersic calculation
            args = [
                (
                    i,
                    sersic_index,
                    reff_arcsec,
                    axis_ratio,
                    position_angle,
                    pos_x_arcsec,
                    pos_y_arcsec,
                    flux_cl,
                    z_s,
                    size,
                    npix,
                    df,
                    sizex,
                    sizey,
                    size_unl,
                    gal_x,
                    gal_y,
                    npix_unl
                )
                for i in batch_indices
            ]
       
            ### Execute Sersic calculation in parallel
            with Pool(processes=num_processes) as pool:
                batch_results = list(tqdm(pool.starmap(calculate_sersic, args, chunksize=chunksize), total=len(args)))
            
            ### Aggregate results from this batch
            for seGAL_part, seGAL_unl_part, xi, yi, mui, mui_tg, size_xi in tqdm(batch_results,  desc="Processing clumps", leave=False):
                seGAL += seGAL_part
                seGAL_unl += seGAL_unl_part
                x_tot = np.append(x_tot, xi)
                y_tot = np.append(y_tot, yi)
                mui_tot = np.append(mui_tot, mui)
                mui_tg_tot = np.append(mui_tg_tot, mui_tg)
                im_x_cl = np.append(im_x_cl, size_xi)
                total_clump_count += 1
            print(f'Finished processing batch {start}-{end-1}. Total clumps processed so far: {total_clump_count} (Expected: {N_cl})')

        stop_time_tot = time.time()
        print(f'Total time for processing: {(stop_time_tot-start_time_tot)/60} min')

        ### Verification
        print(f'Total clumps added: {total_clump_count} (Expected: {N_cl})')
        
        ### Save final HR images to FITS
        hdu = fits.PrimaryHDU(seGAL)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size/((npix-1)*3600), npix)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{answer_color}_HR.fits', overwrite=True)

        hdu = fits.PrimaryHDU(seGAL_unl)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size_unl/((npix_unl-1)*3600), npix_unl)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{answer_color}_HR_unl.fits', overwrite=True)

    elif answer_instr == 'Instrument':
        print('Let us create real simulation!')
 
        ###Choose telescope
        print('Let us choose the telescope!')
        answer_tel = choose_telescope()
        
        tel_params = {}
        if answer_tel == 'JWST_SW':
            ntel = 2
            tel_params = {'filters': filters_JWST_SW, 'ZP': ZP_J_SW,
                      'Mag_Y_1Gy': 'Mag_Y_1Gy_J_SW', 'Mag_Y_05Gy': 'Mag_Y_05Gy_J_SW',
                      'Texp': 'Texp_J_SW', 'Flux_sky': 'Flux_sky_J_SW', 'pix_scale_psf': 'pix_scl_PSF_J_SW'}
        elif answer_tel == 'JWST_LW':
            ntel = 3
            tel_params = {'filters': filters_JWST_LW, 'ZP': ZP_J_LW,
                      'Mag_Y_1Gy': 'Mag_Y_1Gy_J_LW', 'Mag_Y_05Gy': 'Mag_Y_05Gy_J_LW',
                      'Texp': 'Texp_J_LW', 'Flux_sky': 'Flux_sky_J_LW', 'pix_scale_psf': 'pix_scl_PSF_J_LW'}
        elif answer_tel == 'HST_ACS':
            ntel = 0
            tel_params = {'filters': filters_ACS, 'ZP': ZP_H_ACS,
                          'Mag_Y_1Gy': 'Mag_Y_1Gy_H_ACS', 'Mag_Y_05Gy': 'Mag_Y_05Gy_H_ACS',
                          'Texp': 'Texp_H_ACS', 'Flux_sky': 'Flux_sky_H_ACS', 'pix_scale_psf': 'pix_scl_PSF_H_ACS'}
        elif answer_tel == 'HST_WFC3':
            ntel = 1
            tel_params = {'filters': filters_WFC3, 'ZP': ZP_H_WFC3,
                          'Mag_Y_1Gy': 'Mag_Y_1Gy_H_WFC3', 'Mag_Y_05Gy': 'Mag_Y_05Gy_H_WFC3',
                          'Texp': 'Texp_H_WFC3', 'Flux_sky': 'Flux_sky_H_WFC3', 'pix_scale_psf': 'pix_scl_PSF_H_WFC3'}

        ### Read input parameters for the chosen telescope
        filters = tel_params['filters']
        ZP = tel_params['ZP']
        Mag_Y_1Gy = read_input_file(PATH_TO_input_file, tel_params['Mag_Y_1Gy'])
        Mag_Y_05Gy = read_input_file(PATH_TO_input_file, tel_params['Mag_Y_05Gy'])
        Texp = read_input_file(PATH_TO_input_file, tel_params['Texp'])
        Flux_sky = read_input_file(PATH_TO_input_file, tel_params['Flux_sky'])
        pix_scale_psf = read_input_file(PATH_TO_input_file, tel_params['pix_scale_psf'])

        print('The telescope chosen is', telescope[ntel])
            
        ### Choose filter
        print('Let us choose the filter!')
        answer_fil = choose_filter(telescope[ntel])
        filter_map = {'F090W':0,'F105W':0,'F435W':0,'F277W':0,
                  'F150W':1,'F125W':1,'F606W':1,'F356W':1,
                  'F200W':2,'F160W':2,'F814W':2,'F444W':2,
                  'F115W':3,'F410M':3}
        filter_idx = filter_map[answer_fil]
        print('The filter chosen is', filters[filter_idx])

        zp = ZP[filter_idx]
        ob = observation(size=size, Npix=npix, zp=zp)
        
        ### Build host galaxy disk
        print('We start from the host galaxy: building the disk...')
        Mass_disk = Mass_disk *(1-fsub)
        
        mag_Y_05Gy = Mag_Y_05Gy[filter_idx]
        delta_mag_disk = -2.5 * np.log10(Mass_disk_Y / Mass_disk)
        mag_05Gy_disk = mag_Y_05Gy - delta_mag_disk
        save_mag(f'{PATH_TO_host}/{cluster}/disk_mag.txt', filters[filter_idx], mag_05Gy_disk)
        fl_disk = ob.mag2counts(mag_05Gy_disk)

        ### Disk Sersic parameters
        kwargs_disk = {key: eval(read_input_file(PATH_TO_input_file, key)) if key=='pa_disk' else read_input_file(PATH_TO_input_file, key)
                   for key in ['n_disk','Re_disk','q_disk','pa_disk']}
        kwargs_disk.update({'ys1':gal_x,'ys2':gal_y,'flux':fl_disk,'zs':z_s})
        se_disk = sersic(size=size, Npix=npix, gl=df, sizex=sizex, sizey=sizey, save_unlensed=True, size_unlensed=size_unl, y1_unlensed = gal_x, y2_unlensed = gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_disk)

        se = se_disk.image.copy()
        se_unl = se_disk.image_unlensed.copy()

        ### Optional: spiral arms
        if read_input_file(PATH_TO_input_file, 'ask_spiral') == 'yes':
            print('Adding the spiral arms to the disk')
            A=1.0
            Na = read_input_file(PATH_TO_input_file, 'Na')
            Phid=1.0
            alpha=10.0
            phi = 0 #inclination, 0 = face on

            sp = spiral(se_disk, A=A, Na=Na, Phid=Phid, alpha=alpha, phi=phi)
            se = sp.brightness_lens()
            se_unl = sp.brightness_unlens()
        else:
            print('Attention: no spiral arms added!')

        ### Optional: Perlin noise
        PERLIN_PARAMS = {'scale': 10, 'octaves': 4, 'persistence': 1.5, 'lacunarity': 2.0, 'seed': 42}
        if read_input_file(PATH_TO_input_file, 'ask_Perlin') == 'yes':
            print('Adding the Perling noise to the disk')
            noise_map_lens = generate_perlin_noise(npix, npix, **PERLIN_PARAMS)
            noise_map_unlens = generate_perlin_noise(npix_unl, npix_unl, **PERLIN_PARAMS)
            se*=noise_map_lens; se=se/np.sum(se)*kwargs_disk['flux']
            se_unl*=noise_map_unlens; se_unl=se_unl/np.sum(se_unl)*kwargs_disk['flux']
        else:
            print('Attention: no Perlin noise added!')

        ### Build bulge
        print('We start from the host galaxy: building the spherical bulge...')
        kwargs_bulge = {key: eval(read_input_file(PATH_TO_input_file,key)) if key=='pa_bul' else read_input_file(PATH_TO_input_file,key)
                    for key in ['n_bul','Re_bul','q_bul','pa_bul']}
        
        mag_Y_1Gy = Mag_Y_1Gy[filter_idx]
        delta_mag_bul = -2.5 * np.log10(Mass_bul_Y / Mass_bul)
        mag_1Gy_bul = mag_Y_1Gy - delta_mag_bul
        save_mag(f'{PATH_TO_host}/{cluster}/bulge_mag.txt', filters[filter_idx], mag_1Gy_bul)
        fl_bul = ob.mag2counts(mag_1Gy_bul)
        kwargs_bulge.update({'ys1':gal_x,'ys2':gal_y,'flux':fl_bul,'zs':z_s})
        se_bul = sersic(size=size, Npix=npix, gl=df, sizex=sizex, sizey=sizey, save_unlensed=True, size_unlensed=size_unl, y1_unlensed = gal_x, y2_unlensed = gal_y, npix_unlensed=npix_unl, save_unlensed_recenter=True, **kwargs_bulge)

        seGAL = se_bul.image + se
        seGAL_unl = se_bul.image_unlensed + se_unl

        ### Build clumps
        print('Building the clumps...')
        mag_cl, flux_sed = attribute_mag(size_unl, npix_unl, ntel, filter_idx, ages_cl, N_cl, mass_cl, zp, reff_pc, cluster, PATH_TO_input, PATH_TO_clumps, dl_pc)

        ### Parallel processing setup
        num_processes = 8
        chunksize = 1
        batch_size = 16
        
        x_tot = np.array([])
        y_tot = np.array([])
        mui_tot = np.array([])
        mui_tg_tot = np.array([])
        im_x_cl = np.array([])
        total_clump_count = 0
        
        start_time_tot = time.time()

        print('Starting the parallel processing in batches...')
        
        ### Process clumps in batches
        for start in range(0, N_cl, batch_size):
            end = min(start + batch_size, N_cl)
            batch_indices = range(start, end)
            print(f'Doing the batch {start}- {end-1}')

            ### Prepare arguments for parallel Sersic calculation
            args = [
                (
                    i,
                    sersic_index,
                    reff_arcsec,
                    axis_ratio,
                    position_angle,
                    pos_x_arcsec,
                    pos_y_arcsec,
                    flux_sed,
                    z_s,
                    size,
                    npix,
                    df,
                    sizex,
                    sizey,
                    size_unl,
                    gal_x,
                    gal_y,
                    npix_unl
                )
                for i in batch_indices
            ]
            
            ### Execute Sersic calculation in parallel
            with Pool(processes=num_processes) as pool:
                batch_results = list(tqdm(pool.starmap(calculate_sersic, args, chunksize=chunksize), total=len(args)))
            
            ### Aggregate results from this batch
            for seGAL_part, seGAL_unl_part, xi, yi, mui, mui_tg, size_xi in tqdm(batch_results,  desc="Processing clumps", leave=False):
                seGAL += seGAL_part
                seGAL_unl += seGAL_unl_part
                x_tot = np.append(x_tot, xi)
                y_tot = np.append(y_tot, yi)
                mui_tot = np.append(mui_tot, mui)
                mui_tg_tot = np.append(mui_tg_tot, mui_tg)
                im_x_cl = np.append(im_x_cl, size_xi)
                total_clump_count += 1
            print(f'Finished processing batch {start}-{end-1}. Total clumps processed so far: {total_clump_count} (Expected: {N_cl})')

        stop_time_tot = time.time()
        print(f'Total time for processing: {(stop_time_tot-start_time_tot)/60} min')

        print(f'Total clumps added: {total_clump_count} (Expected: {N_cl})')
        
        if filters[filter_idx] == 'F150W':
            ### Convert clump multiplicities to integers
            im_x_cl = im_x_cl.astype(int)
            
            ### Prepare arrays for multiple images parameters
            ages_cl = np.array(ages_cl, dtype=float)
            size_imm_mul = np.concatenate([np.full(im_x_cl[i], reff_pc[i]) for i in range(N_cl)])
            ages_imm_mul = np.concatenate([np.full(im_x_cl[i], ages_cl[i]) for i in range(N_cl)])
            mag_imm_mul  = np.concatenate([np.full(im_x_cl[i], mag_cl[i]) for i in range(N_cl)])
            
            ### Repeat x, y, mui arrays according to multiplicities
            x_expanded = np.concatenate([x_tot[sum(im_x_cl[:i]):sum(im_x_cl[:i+1])] for i in range(N_cl)])
            y_expanded = np.concatenate([y_tot[sum(im_x_cl[:i]):sum(im_x_cl[:i+1])] for i in range(N_cl)])
            mui_expanded = np.concatenate([mui_tot[sum(im_x_cl[:i]):sum(im_x_cl[:i+1])] for i in range(N_cl)])
            mui_tg_expanded = np.concatenate([mui_tg_tot[sum(im_x_cl[:i]):sum(im_x_cl[:i+1])] for i in range(N_cl)])

            ### Mask to select only positions inside the image boundaries
            mask = (x_expanded >= sizex[0]) & (x_expanded <= sizex[1]) & \
                   (y_expanded >= sizey[0]) & (y_expanded <= sizey[1])

            ### Apply mask
            x_tot_fil = x_expanded[mask]
            y_tot_fil = y_expanded[mask]
            mui_tot_fil = mui_expanded[mask]
            mui_tg_tot_fil = mui_tg_expanded[mask]
            size_imm_mul_fil = size_imm_mul[mask]
            ages_fil = ages_imm_mul[mask]
            mag_fil = mag_imm_mul[mask]
            
            ### Save to CSV
            full_array = np.stack([x_tot_fil, y_tot_fil, ages_fil, size_imm_mul_fil, mui_tot_fil, mui_tg_tot_fil, mag_fil], axis=0)
            np.savetxt(f'{PATH_TO_clumps}/{cluster}/multiple_images_param.txt', full_array, fmt='%s', delimiter=',')
            full_array = np.stack([im_x_cl], axis=0)
            np.savetxt(f'{PATH_TO_clumps}/{cluster}/multiple_images_number.txt', full_array, fmt='%s', delimiter=',')
        
        hdu = fits.PrimaryHDU(seGAL)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size/((npix-1)*3600), npix)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{filters[filter_idx]}_{telescope[ntel]}_HR.fits', overwrite=True)
        
        hdu = fits.PrimaryHDU(seGAL_unl)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size_unl/((npix_unl-1)*3600), npix_unl)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{filters[filter_idx]}_{telescope[ntel]}_HR_unl.fits', overwrite=True)

        ### Instrumental simulation (PSF, pixel scale, exposure, sky, noise)
        pix_scale_ins = PIX_scale_ins[ntel]
        npix_ins = int(size/pix_scale_ins)
        npix_ins_unl = int(size_unl/pix_scale_ins)

        texp = Texp[filter_idx]
        flux_sky = Flux_sky[filter_idx] #e-/s/pix
        
        ob_inst = observation(size=size, Npix=npix_ins, zp=zp, texp=texp, bkg=flux_sky, bkg_counts_in = True)
        ob_inst_unl = observation(size=size_unl, Npix=npix_ins_unl, zp=zp, texp=texp, bkg=flux_sky, bkg_counts_in = True)
        
        ### PSF convolution
        hdul = fits.open(f'{PATH_TO_psf}/{telescope[ntel]}_PSF_{filters[filter_idx]}.fits')
        PSF_true = hdul[0].data
        PSF_true_lens = resize_psf(PSF_true, pix_scale_psf[filter_idx], pix_scale, order=1)
        PSF_true_lens /= PSF_true_lens.sum()
        with_psf = signal.convolve(seGAL, PSF_true_lens, mode='same')
        PSF_true_unlens = resize_psf(PSF_true, pix_scale_psf[filter_idx], pix_scale_unl, order=1)
        PSF_true_unlens /= PSF_true_unlens.sum()
        with_psf_unl = signal.convolve(seGAL_unl, PSF_true_unlens, mode='same')
        
        hdu = fits.PrimaryHDU(with_psf)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size/((npix-1)*3600), npix)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{filters[filter_idx]}_{telescope[ntel]}_psf.fits', overwrite=True)
    
        ### Resize to telescope pixels
        with_psf_telescope = resize(with_psf, (npix_ins, npix_ins)).squeeze()
        with_psf_telescope_unl = resize(with_psf_unl, (npix_ins_unl, npix_ins_unl)).squeeze()
        
        flux_tot = with_psf.sum()
        flux_tot_unl = with_psf_unl.sum()
        with_psf_telescope *= flux_tot / with_psf_telescope.sum()
        with_psf_telescope_unl *= flux_tot_unl / with_psf_telescope_unl.sum()

        with_psf_sky = with_psf_telescope + flux_sky
        with_psf_sky_unl = with_psf_telescope_unl + flux_sky
        
        toshow = with_psf_sky + ob_inst.makeNoise(with_psf_sky)
        toshow_unl = with_psf_sky_unl + ob_inst_unl.makeNoise(with_psf_sky_unl)

        hdu = fits.PrimaryHDU(toshow)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size/((npix_ins-1)*3600), npix_ins)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{filters[filter_idx]}_{telescope[ntel]}.fits', overwrite=True)
        
        hdu = fits.PrimaryHDU(toshow_unl)
        formatHeader(hdu, position.ra.degree, position.dec.degree, size_unl/((npix_ins_unl-1)*3600), npix_ins_unl)
        hdul = fits.HDUList([hdu])
        hdul.writeto(f'{PATH_TO_fits}/{cluster}/{filters[filter_idx]}_{telescope[ntel]}_unlensed.fits', overwrite=True)

