from typing import Tuple, Any
import numpy as np
from astropy.io.fits import PrimaryHDU
from pyLensLib.observation import observation
from clumPyLib.sersic_numba_mod import sersic
from clumPyLib.pointsrc_mod import pointsrc

from .io_utils import save_clumps_param

def formatHeader(hdu: PrimaryHDU, ra_c: float, dec_c: float, pix: float, npix: int) -> None:
    """
    Set up the FITS header with standard WCS parameters for a 2D image.
    """
    header = hdu.header

    # WCS coordinate system
    header['RADESYS'] = 'ICRS'
    header['CTYPE1'] = 'RA---TAN'
    header['CUNIT1'] = 'deg'
    header['CTYPE2'] = 'DEC--TAN'
    header['CUNIT2'] = 'deg'

    # Pixel scale and rotation (CD matrix)
    header['CD1_1'] = -pix
    header['CD1_2'] = 0.0
    header['CD2_1'] = 0.0
    header['CD2_2'] = pix

    # Image size and reference pixel
    header['NAXIS'] = 2
    header['CRPIX1'] = npix // 2
    header['CRPIX2'] = npix // 2
    header['CRVAL1'] = ra_c
    header['CRVAL2'] = dec_c
    header['NAXIS1'] = npix
    header['NAXIS2'] = npix

def attribute_mag(
    size_unl: float,
    npix_unl: int,
    ntel: int,
    filter_idx: int,
    ages_cl: np.ndarray,
    N_cl: int,
    mass_cl: np.ndarray,
    zp: float,
    r_eff: np.ndarray,
    cluster: str,
    PATH_TO_needed: str,
    PATH_TO_clumps: str,
    dl_pc: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assign magnitudes to clumps for a given filter and telescope, using reference Yggdrasil models.
    """
    telescope = ['HST_ACS', 'HST_WFC3', 'JWST_SW', 'JWST_LW']
    filter_sets = {
        2: (['F090W', 'F150W', 'F200W', 'F115W'], [2, 3, 4, 5]),
        3: (['F277W', 'F356W', 'F444W', 'F410M'], [2, 3, 4, 5]),
        1: (['F105W', 'F125W', 'F160W'], [2, 3, 4]),
        0: (['F435W', 'F606W', 'F814W'], [2, 3, 4])
    }
    filters, ncol = filter_sets[ntel]

    # Load Yggdrasil reference values
    file_path = f"{PATH_TO_needed}/Ygg_{cluster}_{telescope[ntel]}.txt"
    mag_ref = np.loadtxt(file_path, usecols=(ncol[filter_idx]))
    mass_ref = np.loadtxt(file_path, usecols=(1))
    age_Ygg = np.loadtxt(file_path, usecols=(0))
    
    # Convert ages to string scientific notation for matching
    age_Ygg_str = np.array(['%.0e' % a for a in age_Ygg])

    mass_Ygg = np.zeros(N_cl)
    mag_Ygg = np.zeros(N_cl)

    # Match clump ages to Yggdrasil ages
    for i, age in enumerate(ages_cl):
        match_idx = np.where(age_Ygg_str == age)[0]
        if match_idx.size > 0:
            j = match_idx[0]
            mass_Ygg[i] = mass_ref[j]
            mag_Ygg[i] = mag_ref[j]

    delta_mag = -2.5 * np.log10(mass_Ygg / mass_cl)
    mag_cl = mag_Ygg - delta_mag

    # Save to file
    save_clumps_param(mag_cl, filters[filter_idx], f'{PATH_TO_clumps}/{cluster}/clumps_mag_column.txt')

    # Compute absolute magnitudes
    MAG_cl = mag_cl - 5 * (np.log10(dl_pc.value) - 1)

    # Convert magnitudes to counts
    ob = observation(size=size_unl, Npix=npix_unl, zp=zp)
    flux_cl = ob.mag2counts(mag_cl)

    return mag_cl, flux_cl


def normalize_sed(lam: np.ndarray, lum: np.ndarray, mass_Ygg: np.ndarray, mass_cl: np.ndarray, DL: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize Yggdrasil SEDs to the clump masses and distance.
    """
    flux_Ygg = lum / (4 * np.pi * DL**2)
    flux_cl_norm = flux_Ygg * mass_cl / mass_Ygg

    return flux_cl_norm, flux_Ygg

def calculate_sersic(
    i: int,
    sersic_index: np.ndarray,
    arcsec: np.ndarray,
    axis_ratio: np.ndarray,
    position_angle: np.ndarray,
    pos_x_arcsec: np.ndarray,
    pos_y_arcsec: np.ndarray,
    flux_sed: np.ndarray,
    z_s: float,
    size: float,
    npix: int,
    df: Any,
    sizex: int,
    sizey: int,
    size_unl: float,
    gal_x: float,
    gal_y: float,
    npix_unl: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Calculate the Sersic distribution for a given clump.
    """
    kwargs = {
        'n': sersic_index[i],
        're': arcsec[i].value,
        'q': axis_ratio[i],
        'pa': position_angle[i],
        'ys1': pos_x_arcsec[i],
        'ys2': pos_y_arcsec[i],
        'flux': flux_sed[i],
        'zs': z_s
    }

    # Sersic profile
    sec = sersic(
        size=size,
        Npix=npix,
        gl=df,
        sizex=sizex,
        sizey=sizey,
        save_unlensed=True,
        size_unlensed=size_unl,
        y1_unlensed=gal_x,
        y2_unlensed=gal_y,
        npix_unlensed=npix_unl,
        save_unlensed_recenter=True,
        **kwargs
    )
    seGAL_part = sec.image.copy()
    seGAL_unl_part = sec.image_unlensed.copy()

    # Point source images
    ps = pointsrc(size=size, sizex=sizex, sizey=sizey, Npix=npix, gl=df, **kwargs)
    xi, yi, mui, mui_tg = ps.find_images()

    n_images = xi.size

    return seGAL_part, seGAL_unl_part, xi, yi, mui, mui_tg, n_images
