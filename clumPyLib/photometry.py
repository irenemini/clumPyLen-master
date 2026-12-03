import numpy as np
from astropy.io.fits import PrimaryHDU
from clumPyLib.sersic_numba_mod import sersic
from astropy import units as u
from tqdm import tqdm
from numba import set_num_threads

_worker_params = None


def init_worker(params, numba_threads):
    """
    Initialize shared rendering parameters and limit
    the number of Numba threads for each worker.
    """

    global _worker_params
    _worker_params = params

    set_num_threads(numba_threads)


def formatHeader(hdu: PrimaryHDU, ra_c: float, dec_c: float,
                 pix: float, npix: int,
                 sizex=None, sizey=None) -> None:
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
    ny, nx = hdu.data.shape

    header['NAXIS'] = 2
    header['CRPIX1'] = (nx + 1) / 2
    header['CRPIX2'] = (ny + 1) / 2

    if sizex is not None and sizey is not None:
        x_center = np.mean(sizex)
        y_center = np.mean(sizey)

        header['CRPIX1'] -= x_center / (pix * 3600)
        header['CRPIX2'] -= y_center / (pix * 3600)

    header['CRVAL1'] = ra_c
    header['CRVAL2'] = dec_c
    header['NAXIS1'] = nx
    header['NAXIS2'] = ny

def attribute_mag(
    telescope,
    filter_name,
    filters,
    ages,
    mass_cl,
    zp,
    cluster,
    PATH_TO_photometry,
    include_observed=False,
    mag_input=None,
    flux_input=None,
    observed_indices=None
):
    """
    Assign magnitudes and fluxes to clumps using stellar population models.

    Match clump ages to reference models, rescale magnitudes according to stellar mass, and convert magnitudes to instrumental counts.

    Parameters
    ----------
    include_observed : bool
        Whether to include observed clumps from the literature.
    mag_input, flux_input : array-like, optional
        Observed magnitudes and fluxes.
    observed_indices : array-like, optional
        Indices of the observed clumps.

    Returns
    -------
    mag_cl, flux_cl : ndarray
        Clump AB magnitudes and instrumental counts.
    """

    # Validate the selected instrument and filter
    if telescope not in ("JWST_SW", "JWST_LW"):
        raise ValueError(f"Unknown telescope: {telescope}")

    if filter_name not in filters:
        raise ValueError(f"Unknown filter {filter_name} for {telescope}")

    # Load the selected stellar population reference table
    file_path = PATH_TO_photometry / f"{cluster}_{telescope}.txt"

    reference = np.loadtxt(file_path, ndmin=2)

    age_ref = reference[:, 0]
    mass_ref = reference[:, 1]

    filter_idx = filters.index(filter_name)
    mag_ref = reference[:, filter_idx + 2]

    ages = np.asarray(ages, dtype=float)
    mass_cl = np.asarray(mass_cl, dtype=float)

    if len(ages) != len(mass_cl):
        raise ValueError("Ages and masses must have the same length.")

    if np.any(mass_cl <= 0) or np.any(mass_ref <= 0):
        raise ValueError("Clump and reference masses must be positive.")

    mag_cl = np.empty(len(mass_cl), dtype=float)

    # Match each clump to the closest reference age
    for i, age in enumerate(ages):

        j = np.argmin(np.abs(age_ref - age))

        # Rescale reference magnitudes to the stellar mass of each clump
        mag_cl[i] = mag_ref[j] - 2.5 * np.log10(
            mass_cl[i] / mass_ref[j]
        )

    # Convert synthetic magnitudes to instrumental counts
    flux_cl = mag2counts(zp, mag_cl)

    # Optionally replace synthetic photometry with observed values
    if include_observed:

        if mag_input is None or flux_input is None:
            raise ValueError(
                "Observed magnitudes and fluxes must be provided."
            )

        if observed_indices is None:
            raise ValueError(
                "Observed clump indices must be provided."
            )

        observed_indices = np.atleast_1d(
            np.asarray(observed_indices, dtype=int)
        )
        mag_input = np.atleast_1d(np.asarray(mag_input))
        flux_input = np.atleast_1d(np.asarray(flux_input))

        if not (
            len(observed_indices)
            == len(mag_input)
            == len(flux_input)
        ):
            raise ValueError(
                "Observed indices, magnitudes and fluxes must have equal lengths."
            )

        if np.any(observed_indices < 0) or np.any(observed_indices >= len(mag_cl)):
            raise ValueError("Observed clump indices are out of range.")

        # Preserve literature photometry for the selected clumps
        mag_cl[observed_indices] = mag_input
        flux_cl[observed_indices] = flux_input

    return mag_cl, flux_cl

def render_patch(args):
    """
    Render all clumps belonging to the same image-plane patch.

    Reuse the ray-traced grid for subsequent clumps when
    the lens model is not perturbed. Downsample each clump
    before accumulating its contribution to the patch.
    """

    clump_ids, sizex, sizey = args

    (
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
    ) = _worker_params

    npix_patch = npix_patch_hr // oversample

    patch_sum = np.zeros((npix_patch, npix_patch))

    sec = None

    for i in clump_ids:

        # Define the intrinsic properties of the clump
        kwargs = {
            'n': sersic_index[i],
            're': u.Quantity(
                reff_arcsec[i], u.arcsec
            ).to_value(u.arcsec),
            'q': axis_ratio[i],
            'pa': position_angle[i],
            'ys1': pos_x_arcsec[i],
            'ys2': pos_y_arcsec[i],
            'flux': flux_sed[i],
            'zs': zs
        }

        if sec is None or df.perturbed:

            # Compute the ray-traced grid
            sec = sersic(
                size=patch_size,
                Npix=npix_patch_hr,
                gl=df,
                sizex=sizex,
                sizey=sizey,
                save_unlensed=False,
                **kwargs
            )

            image = sec.image

        else:

            # Update the intrinsic clump properties
            sec.n = kwargs['n']
            sec.re = kwargs['re']
            sec.q = kwargs['q']
            sec.pa = kwargs['pa']
            sec.ys1 = kwargs['ys1']
            sec.ys2 = kwargs['ys2']
            sec.flux = kwargs['flux']

            sec.bn = 1.992 * sec.n - 0.3271
            sec._brightness_cache_key = None

            # Render on the existing ray-traced grid
            image = sec.render_on_grid(
                sec.y1,
                sec.y2,
                rmaxf=100
            )

        # Downsample while conserving the total flux
        image_lowres = image.reshape(
            npix_patch,
            oversample,
            npix_patch,
            oversample
        ).sum(axis=(1, 3))

        patch_sum += image_lowres

    # Compute the patch center
    x_patch_center = 0.5 * (sizex[0] + sizex[1])
    y_patch_center = 0.5 * (sizey[0] + sizey[1])

    return patch_sum, x_patch_center, y_patch_center
    
def render_unlensed_clumps(seGAL_unl, sersic_index, reff_arcsec, axis_ratio, position_angle, pos_x_arcsec, pos_y_arcsec, flux_sed, zs, size_unl, npix_unl, gal_x, gal_y):
    """
    Render clumps directly on local regions of the source-plane grid.

    Preserve the original pixel scale, Sersic normalization
    and radial cutoff without performing ray tracing.
    """

    # Define the global source-plane coordinates
    x_grid = np.linspace(
        gal_x - size_unl / 2,
        gal_x + size_unl / 2,
        npix_unl
    )

    y_grid = np.linspace(
        gal_y - size_unl / 2,
        gal_y + size_unl / 2,
        npix_unl
    )

    pixel_scale = size_unl / (npix_unl - 1)
    pixel_area = pixel_scale**2

    rmaxf = 100

    for i in tqdm(
        range(len(sersic_index)),
        desc="Rendering unlensed clumps",
        unit="clump"
    ):

        re = u.Quantity(
            reff_arcsec[i], u.arcsec
        ).to_value(u.arcsec)

        xc = pos_x_arcsec[i]
        yc = pos_y_arcsec[i]

        # Define a bounding box enclosing the radial cutoff
        radius = rmaxf * re * max(1.0, axis_ratio[i])

        # Find the corresponding global pixel indices
        x0 = np.searchsorted(
            x_grid, xc - radius, side="left"
        )

        x1 = np.searchsorted(
            x_grid, xc + radius, side="right"
        )

        y0 = np.searchsorted(
            y_grid, yc - radius, side="left"
        )

        y1 = np.searchsorted(
            y_grid, yc + radius, side="right"
        )

        # Skip clumps entirely outside the source-plane image
        if x0 >= x1 or y0 >= y1:
            continue

        # Extract the local source-plane grid
        xx, yy = np.meshgrid(
            x_grid[x0:x1],
            y_grid[y0:y1]
        )

        # Initialize the Sersic profile without ray tracing
        sec = sersic(
            size=pixel_scale,
            Npix=2,
            gl=None,
            save_unlensed=False,
            n=sersic_index[i],
            re=re,
            q=axis_ratio[i],
            pa=position_angle[i],
            ys1=xc,
            ys2=yc,
            flux=flux_sed[i],
            zs=zs
        )

        # Evaluate the profile on the local grid
        patch = sec.render_on_grid(
            xx,
            yy,
            rmaxf=rmaxf,
            pixel_area=pixel_area
        )

        # Accumulate the contribution directly
        seGAL_unl[y0:y1, x0:x1] += patch

    return seGAL_unl


def calzetti_attenuation(mag_intr, lambda_obs_micron, z, A_V, R_V=4.05):
    mag_intr = np.array(mag_intr)
    A_V = np.array(A_V)
    
    lambda_rest = lambda_obs_micron / (1 + z)
    E_BV = A_V / R_V

    if np.all(lambda_rest <= 0.63):
        k_lambda = 2.659 * (-2.156 + 1.509/lambda_rest - 0.198/lambda_rest**2 + 0.011/lambda_rest**3) + R_V
    elif np.all(lambda_rest > 0.63) & np.all(lambda_rest <= 2.2):
        k_lambda = 2.659 * (-1.857 + 1.040/lambda_rest) + R_V
    else:
        k_lambda = np.where(lambda_rest <= 0.63,
                            2.659 * (-2.156 + 1.509/lambda_rest - 0.198/lambda_rest**2 + 0.011/lambda_rest**3) + R_V,
                            2.659 * (-1.857 + 1.040/lambda_rest) + R_V)

    A_lambda = k_lambda * E_BV
    mag_corr = mag_intr - A_lambda
    return mag_corr
    
def microJy2mag(flux):
    return 23.9 - 2.5 * np.log10(flux)
    
def mag2counts(zp, mag):
    return 10**((zp - mag) / 2.5)
    
def counts2_10nJy(counts, zp_instr):
    return counts * 10**(-0.4*(zp_instr - 28.9))

def add_patch_to_image(global_img, patch_img, xi, yi,
                       size, npix, sizex=None, sizey=None):
    """
    Add a rendered patch to the global image.

    Preserve the portion of the patch falling inside
    the image boundaries.
    """

    ph, pw = patch_img.shape
    ny, nx = global_img.shape

    if sizex is None and sizey is None:

        pix_scale = size / npix

        # Compute the patch boundaries in global pixel coordinates
        x0 = int(round((xi + size / 2) / pix_scale - pw / 2))
        y0 = int(round((yi + size / 2) / pix_scale - ph / 2))

    elif sizex is not None and sizey is not None:

        pix_x = (sizex[1] - sizex[0]) / nx
        pix_y = (sizey[1] - sizey[0]) / ny

        x0 = int(round((xi - sizex[0]) / pix_x - pw / 2))
        y0 = int(round((yi - sizey[0]) / pix_y - ph / 2))

    else:
        raise ValueError("Both sizex and sizey must be provided.")

    x1 = x0 + pw
    y1 = y0 + ph

    # Clip the patch to the global image boundaries
    gx0 = max(0, x0)
    gy0 = max(0, y0)
    gx1 = min(nx, x1)
    gy1 = min(ny, y1)

    # Skip patches entirely outside the image
    if gx0 >= gx1 or gy0 >= gy1:
        return global_img

    # Compute the corresponding patch indices
    px0 = gx0 - x0
    py0 = gy0 - y0

    px1 = px0 + (gx1 - gx0)
    py1 = py0 + (gy1 - gy0)

    # Accumulate the patch contribution
    global_img[gy0:gy1, gx0:gx1] += patch_img[py0:py1, px0:px1]

    return global_img
