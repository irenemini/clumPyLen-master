"""
Utilities for creating deflectors from different lens modelling software.

Currently supported:
    - Lenstool
    - GLAFIC

All functions return a pyLensLib deflector object and its angular grid.
"""

import numpy as np
from astropy.io import fits
from astropy.cosmology import w0waCDM
from skimage.transform import rescale

from pyLensLib.deflector import deflector
import pyLensLib.lenstool as lst


def create_deflector_lenstool(
    parfile,
    filex,
    filey,
    zl,
    zs,
    zsnorm=1.0,
    resc_fact=1.0,
    compute_potential=False
):
    """
    Create a deflector from Lenstool deflection angle maps.

    Parameters
    ----------
    parfile : str or Path
        Lenstool parameter file containing the cosmology.
    filex, filey : str or Path
        FITS files containing the deflection angle components.
    zl : float
        Lens redshift.
    zs : float
        Source redshift.
    zsnorm : float
        Source redshift at which the maps are normalized.
    resc_fact : float
        Rescaling factor for the deflection maps.
    compute_potential : bool
        Whether to compute the lensing potential.

    Returns
    -------
    df : deflector
        Deflector object.
    theta : ndarray
        One-dimensional angular grid in arcsec.
    """

    if zsnorm <= zl or zs <= zl:
        raise ValueError(
            "Source redshift must be larger than lens redshift."
        )

    # The original pyLensLib implementation does not update
    # the grid dimensions after rescaling the maps.
    if resc_fact != 1.0:
        raise NotImplementedError(
            "Lenstool map rescaling is currently not supported."
        )

    df = lst.create_deflector(
        parfile=str(parfile),
        filex=str(filex),
        filey=str(filey),
        zl=zl,
        zs=zs,
        zsnorm=zsnorm,
        resc_fact=resc_fact,
        compute_potential=compute_potential
    )

    theta = df.thetax

    return df, theta


def create_deflector_glafic(
    filecube,
    zl,
    zs=None,
    resc_fact=1.0,
    compute_potential=False,
    co=None,
    allow_redshift_scaling=False
):
    """
    Create a deflector from GLAFIC deflection angle maps.

    Parameters
    ----------
    filecube : str or Path
        FITS cube containing the GLAFIC lensing maps.
        The first two layers must contain alpha_x and alpha_y.
    zl : float
        Lens redshift.
    zs : float or None
        Source redshift. If None, use the FITS header value.
    resc_fact : float
        Rescaling factor for the deflection maps.
    compute_potential : bool
        Whether to compute the lensing potential.
    co : astropy.cosmology.Cosmology or None
        Cosmology adopted by the lens model.
        If None, use a flat LambdaCDM cosmology with
        H0=70 km/s/Mpc and Om0=0.3.
    allow_redshift_scaling : bool
        Allow redshift scaling under the single-plane
        lensing approximation.

    Returns
    -------
    df : deflector
        Deflector object.
    theta : ndarray
        One-dimensional angular grid in arcsec.
    """

    # Set the cosmology
    if co is None:
        co = w0waCDM(
            H0=70.0,
            Om0=0.3,
            Ode0=0.7,
            w0=-1.0,
            wa=0.0
        )

    # Read the deflection angle maps
    with fits.open(filecube, memmap=True) as hdul:

        cube = hdul[0].data
        hdr = hdul[0].header.copy()

        if cube.ndim != 3 or cube.shape[0] < 2:
            raise ValueError(
                "The FITS cube must contain at least two layers."
            )

        a1 = cube[0].copy()
        a2 = cube[1].copy()

    # Read the normalization redshift
    zsnorm = hdr.get("ZS")

    if zsnorm is None:
        raise ValueError(
            "Missing source redshift ZS in FITS header."
        )

    if zs is None:
        zs = zsnorm

    if zsnorm <= zl or zs <= zl:
        raise ValueError(
            "Source redshift must be larger than lens redshift."
        )

    # Check whether redshift scaling is required
    change_zs = not np.isclose(
        zs, zsnorm, rtol=0, atol=1e-8
    )

    if change_zs and not allow_redshift_scaling:
        raise ValueError(
            f"Requested zs={zs}, but maps are normalized "
            f"at zs={zsnorm}. Enable allow_redshift_scaling "
            "only for single-plane lens models."
        )

    # Check map dimensions
    if a1.shape != a2.shape or a1.shape[0] != a1.shape[1]:
        raise ValueError(
            "Deflection maps must have matching square dimensions."
        )

    # Read the pixel scales in arcsec
    pixels_x = abs(hdr["CDELT1"]) * 3600.0
    pixels_y = abs(hdr["CDELT2"]) * 3600.0

    if not np.isclose(pixels_x, pixels_y, rtol=1e-6, atol=0):
        raise ValueError(
            "Different pixel scales along x and y."
        )

    pixels = pixels_x

    # Rescale the deflection maps
    if resc_fact <= 0:
        raise ValueError("resc_fact must be positive.")

    if resc_fact != 1.0:

        npix_original = a1.shape[0]

        a1 = rescale(
            a1, resc_fact, anti_aliasing=False
        )

        a2 = rescale(
            a2, resc_fact, anti_aliasing=False
        )

        pixels *= npix_original / a1.shape[0]

    # Define the angular grid
    npix = a1.shape[0]

    if npix < 2:
        raise ValueError(
            "Deflection maps must contain at least "
            "two pixels per axis."
        )

    fov_ray = pixels * (npix - 1)

    theta = np.linspace(
        -fov_ray / 2.,
        fov_ray / 2.,
        npix
    )

    # Initialize the deflector at the normalization redshift
    df = deflector(
        co,
        angx=a1,
        angy=a2,
        zl=zl,
        zs=zsnorm
    )

    df.setGrid(
        theta=theta,
        compute_potential=compute_potential
    )

    # Rescale the lensing quantities to the requested redshift
    if change_zs:
        df.change_redshift(zs)

    return df, theta


def create_deflector(lens_model, **kwargs):
    """
    Create a deflector using the selected lens modelling software.

    Parameters
    ----------
    lens_model : str
        Lens modelling software: 'lenstool' or 'glafic'.
    **kwargs
        Parameters required by the selected function.

    Returns
    -------
    df : deflector
        Deflector object.
    theta : ndarray
        One-dimensional angular grid in arcsec.
    """

    lens_model = lens_model.strip().lower()

    if lens_model == "lenstool":
        return create_deflector_lenstool(**kwargs)

    elif lens_model == "glafic":
        return create_deflector_glafic(**kwargs)

    else:
        raise ValueError(
            f"Unknown lens model: {lens_model}. "
            "Supported models are 'lenstool' and 'glafic'."
        )

