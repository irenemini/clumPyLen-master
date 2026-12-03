import numpy as np
from pathlib import Path
from astropy import units as u
from pyLensLib.samplers import sample2Dimage
from clumPyLib.catalog_io import read_input_file
    
def sample_mass_dist_powerlaw(alpha: float = 2.0, xmin: float = 1e4, xmax: float = 1e13, masstotlim: float = 1e8, nrx: int = 999) -> np.ndarray:
    """
    Sample clump masses from a power-law mass function.

    Masses are drawn from dN/dM proportional to M^(-alpha), between xmin and xmax, until the cumulative mass reaches masstotlim.
    """
    # Define logarithmically spaced mass bins and evaluate the power-law PDF
    f=np.zeros(nrx)
    lxmin=np.log10(xmin)
    lxmax=np.log10(xmax)
    ldx=(lxmax-lxmin)/nrx
    seq=np.arange(nrx)
    lx=(lxmax-lxmin)*seq/(nrx) + lxmin + 0.5*ldx
    
    for ix in range(nrx):
        xtmp=10.**lx[ix]
        f[ix]=xtmp**(-alpha)
        
    # Normalize the PDF by integrating over the mass bins
    A=0
    for ix in range(nrx):
        dx=10.**(lx[ix]+0.5*ldx)-10.**(lx[ix]-0.5*ldx)
        cum=f[ix]*dx
        A+=cum
    A=1/A
    
    # Apply the normalization factor
    PDF=A*f
    
    # Compute the cumulative distribution function (CDF)
    CDF=np.zeros(nrx)
    dx=10.**(lx[0]+0.5*ldx)-10.**(lx[0]-0.5*ldx)
    CDF[0]=PDF[0]*dx
    for ix in range(1,nrx):
        dx=10.**(lx[ix]+0.5*ldx)-10.**(lx[ix]-0.5*ldx)
        CDF[ix]=CDF[ix-1]+PDF[ix]*dx
        
    # Draw masses by inverse transform sampling until the mass budget is reached
    xs, summass = [], 0
    while summass < masstotlim:
        cran=np.random.uniform(size=1)[0]
        cmin=np.where(CDF < cran)
        cmax=np.where(CDF > cran)
        if len(cmin[0]) == 0:
            cmass=10.**lx[0]
        else:
            idx_min = cmin[0][-1]
            idx_max = cmax[0][0]
            cdfmin = CDF[idx_min]
            cdfmax = CDF[idx_max]
            frac = (cran - cdfmin) / (cdfmax - cdfmin)
            xsmin = lx[idx_min]
            xsmax = lx[idx_max]
            cmass = 10.**(xsmin + frac * (xsmax - xsmin))
        xs.append(cmass)
        summass+=cmass
    
    xs=np.asarray(xs)
    return xs

def sample_ages(alpha_t, t_min, t_max, N_cl, nrx=999):
    """Sample clump ages on a logarithmic grid."""

    ltmin = np.log10(t_min)
    ltmax = np.log10(t_max)

    ldx = (ltmax - ltmin) / nrx
    lx = ltmin + (np.arange(nrx) + 0.5) * ldx

    xtmp = 10.0**lx

    f = xtmp**(-alpha_t)
    f /= f.sum()

    return np.random.choice(xtmp, size=N_cl, p=f)


def create_clumps(
    npix_unl,
    size_unl,
    seGAL_unl,
    zs,
    gal_x,
    gal_y,
    fsub,
    mass_source,
    alpha,
    mass_min,
    mass_max,
    co,
    PATH_TO_input_file,
    include_observed=True
):
    """
    Generate synthetic clumps, optionally including observed clumps.

    Synthetic masses follow a power-law distribution, effective radii follow a lognormal distribution, and positions are sampled from the unlensed host-galaxy light distribution.

    Synthetic ages are either fixed or uniformly sampled within a specified interval. Observed clump properties are read from an external catalogue specified in the input file.

    Return the intrinsic properties of the complete clump population.
    """

    # Define the total stellar mass allocated to clumps
    mass_clumps = mass_source * fsub

    # Load the literature-derived clump properties
    if include_observed:
        catalogue_path = Path(read_input_file(
            PATH_TO_input_file, "PATH_TO_observed_clumps"
        ))

        if not catalogue_path.is_absolute():
            catalogue_path = Path(PATH_TO_input_file).resolve().parent.parent / catalogue_path

        observed = np.genfromtxt(
            catalogue_path,
            delimiter=",",
            names=True,
            dtype=float,
            ndmin=1
        )

        required_columns = (
            "mass", "reff_pc", "age_yr", "x_arcsec", "y_arcsec"
        )

        if observed.size == 0:
            raise ValueError("The observed clump catalogue is empty.")

        if observed.dtype.names is None or not all(
            col in observed.dtype.names for col in required_columns
        ):
            raise ValueError(
                "The observed clump catalogue must contain: "
                + ", ".join(required_columns)
            )

        mass_input = np.atleast_1d(observed["mass"])
        reff_input = np.atleast_1d(observed["reff_pc"])
        ages_input = np.atleast_1d(observed["age_yr"])
        pos_x_input = np.atleast_1d(observed["x_arcsec"])
        pos_y_input = np.atleast_1d(observed["y_arcsec"])

        if any(
            not np.all(np.isfinite(values))
            for values in (
                mass_input, reff_input, ages_input,
                pos_x_input, pos_y_input
            )
        ):
            raise ValueError(
                "The observed clump catalogue contains invalid values."
            )

        if (
            np.any(mass_input <= 0)
            or np.any(reff_input <= 0)
            or np.any(ages_input <= 0)
        ):
            raise ValueError(
                "Observed masses, radii, and ages must be positive."
            )

        n_observed = len(mass_input)

        # Reserve the observed mass before sampling synthetic clumps
        mass_synthetic = mass_clumps - mass_input.sum()

        if mass_synthetic < 0:
            raise ValueError(
                "Observed clump masses exceed the total clump mass budget."
            )

    else:
        n_observed = 0
        mass_synthetic = mass_clumps

    # Sample synthetic masses from a power-law mass function
    if mass_synthetic > 0:
        mass_random = sample_mass_dist_powerlaw(
            alpha=alpha,
            xmin=mass_min,
            xmax=mass_max,
            masstotlim=mass_synthetic
        )
    else:
        mass_random = np.array([], dtype=float)

    n_synthetic = len(mass_random)

    # Combine observed and synthetic masses
    if include_observed:
        mass_cl = np.concatenate((mass_input, mass_random))
    else:
        mass_cl = mass_random

    N_cl = len(mass_cl)

    print(
        f"Simulating {N_cl} clumps "
        f"({n_observed} observed, {n_synthetic} synthetic)."
    )

    # Sample synthetic effective radii from a lognormal distribution
    reff_median = read_input_file(PATH_TO_input_file, "reff_median")
    reff_sigma = read_input_file(PATH_TO_input_file, "reff_sigma")

    reff_random = (
        np.random.lognormal(
            np.log(reff_median),
            reff_sigma,
            n_synthetic
        ) * u.pc
    )

    if include_observed:
        r_eff = np.concatenate((
            reff_input * u.pc,
            reff_random
        ))
    else:
        r_eff = reff_random

    # Convert physical radii to angular radii
    d_A = co.angular_diameter_distance(zs)
    arcsec = (r_eff / d_A).to(
        u.arcsec, u.dimensionless_angles()
    )

    # Sample clump positions from the unlensed host light distribution
    pos_x, pos_y = sample2Dimage(
        seGAL_unl.T, n=N_cl
    )

    pos_x_arcsec = ((pos_x - (npix_unl - 1) / 2) * (size_unl / (npix_unl - 1)) + gal_x)
    pos_y_arcsec = ((pos_y - (npix_unl - 1) / 2) * (size_unl / (npix_unl - 1)) + gal_y)

    # Assign measured positions to the observed clumps
    if include_observed:
        pos_x_arcsec[:n_observed] = pos_x_input
        pos_y_arcsec[:n_observed] = pos_y_input

    # Assign structural parameters
    n_clump = read_input_file(PATH_TO_input_file, "n_clump")
    q_clump = read_input_file(PATH_TO_input_file, "q_clump")

    se_ind = np.full(N_cl, n_clump)
    pos_ang = np.random.rand(N_cl) * np.pi
    ax_rat = np.full(N_cl, q_clump)

    # Read the synthetic clump age configuration
    other_ages = read_input_file(
        PATH_TO_input_file, "other_ages"
    )
    age_min = read_input_file(
        PATH_TO_input_file, "age_min"
    )
    age_max = read_input_file(
        PATH_TO_input_file, "age_max"
    )
    
    try:
        alpha_t = read_input_file(PATH_TO_input_file, "alpha_t")
    except KeyError:
        alpha_t = None

    # Assign fixed, uniform, or power-law ages to synthetic clumps
    if other_ages is not None:

        if age_min is not None or age_max is not None:
            raise ValueError(
                "Set either other_ages or age_min/age_max, not both."
            )

        if not np.isfinite(other_ages) or other_ages <= 0:
            raise ValueError(
                "other_ages must be positive and finite."
            )

        ages_random = np.full(n_synthetic, other_ages)

    else:

        if age_min is None or age_max is None:
            raise ValueError(
                "Both age_min and age_max are required "
                "when other_ages is None."
            )

        if (
            not np.isfinite(age_min)
            or not np.isfinite(age_max)
            or age_min <= 0
            or age_max < age_min
        ):
            raise ValueError(
                "Age limits must be finite, positive, "
                "and age_max >= age_min."
            )

        if alpha_t is None:
            ages_random = np.random.uniform(
                age_min, age_max, n_synthetic
            )
        else:
            ages_random = sample_ages(
                alpha_t=alpha_t,
                t_min=age_min,
                t_max=age_max,
                N_cl=n_synthetic
            )

    # Combine observed and synthetic ages
    if include_observed:
        ages = np.concatenate((ages_input, ages_random))
    else:
        ages = ages_random

    return (N_cl, pos_x, pos_y, pos_x_arcsec, pos_y_arcsec, arcsec, r_eff, se_ind, pos_ang, ax_rat, mass_cl, ages, n_observed)
