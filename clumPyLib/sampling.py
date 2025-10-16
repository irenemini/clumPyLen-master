import numpy as np
from astropy import units as u
from typing import List, Tuple
from pyLensLib.samplers import sample2Dimage
from clumPyLib.io_utils import read_input_file

def sample_mass_dist_sch(
    alpha: float = 2.0,
    gamma: float = 1.0,
    delta: float = 1.0,
    xstar: float = 8.5e12,
    xmin: float = 1e4,
    xmax: float = 1e13,
    masstotlim: float = 1e8,
    nrx: int = 999
) -> np.ndarray:
    """
    Sample clump masses from a Schechter-like mass distribution.
    """
    #CALCULATE VALUES of PDF (not normalized)
    f=np.zeros(nrx)
    lxmin=np.log10(xmin)
    lxmax=np.log10(xmax)
    ldx=(lxmax-lxmin)/nrx
    seq=np.zeros(nrx)
    for i in range(0,nrx):seq[i]=i
    lx=(lxmax-lxmin)*seq/(nrx) + lxmin + 0.5*ldx
    for ix in range(0,nrx):
        xtmp=10.**lx[ix]
        f[ix]=xtmp**(-alpha)*np.exp(-delta*(xtmp/xstar)**gamma)
    #calc normalisation
    A=0
    for ix in range(0,nrx):
        dx=10.**(lx[ix]+0.5*ldx)-10.**(lx[ix]-0.5*ldx)
        cum=f[ix]*dx
        A+=cum
    A=1/A
    #CALCULATE NORM + PDF
    PDF=A*f
    #CALCULATE CDF
    CDF=np.zeros(nrx)
    dx=10.**(lx[0]+0.5*ldx)-10.**(lx[0]-0.5*ldx)
    CDF[0]=PDF[0]*dx
    for ix in range(1,nrx):
        dx=10.**(lx[ix]+0.5*ldx)-10.**(lx[ix]-0.5*ldx)
        CDF[ix]=CDF[ix-1]+PDF[ix]*dx
    #NOW SAMPLE FROM THE CDF
    xs,summass=[],0
    while summass<masstotlim:
        #
        cran=np.random.uniform(size=1)[0]
        #
        cmin=np.where(CDF < cran)
        cmax=np.where(CDF > cran)
        cdfmin=CDF[0]
        if len(cmin[0]) == 0: cmass=10.**lx[0]
        elif cmin[0][0] >= 0:
            cdfmin=CDF[cmin[0][np.size(cmin[0])-1]]
            cdfmax=CDF[cmax[0][0]]
            frac=(cran-cdfmin)/(cdfmax-cdfmin)
            xsmin=lx[np.where(CDF == cdfmin)]
            xsmax=lx[np.where(CDF == cdfmax)]
            cmass=10.**(frac*(xsmax-xsmin)+xsmin)[0]
        xs.append(cmass)
        summass+=cmass
    xs=np.asarray(xs)
    return xs

def sample_ages(
    alpha_t: float = 0.5,
    t_min: float = 1e6,
    t_max: float = 5e8,
    nrx: int = 999,
    N_cl: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample clump ages from a power-law distribution
    """
    f=np.zeros(nrx)
    xtmp = np.zeros(nrx)
    ltmin=np.log10(t_min)
    ltmax=np.log10(t_max)
    ldx=(ltmax-ltmin)/nrx
    seq=np.zeros(nrx)
    
    for i in range(0,nrx):seq[i]=i
    lx=(ltmax-ltmin)*seq/(nrx) + ltmin + 0.5*ldx
    for ix in range(0,nrx):
        xtmp[ix]=10.**lx[ix]
        f[ix]=xtmp[ix]**(-alpha_t)
    
    f = f/np.sum(f)
    
    ages = np.random.choice(xtmp,N_cl,p=f)
    eta = []
    for i in range(N_cl):
        eta.append('%.0e' % ages[i])
    ages_cl = np.array(eta)
    
    return ages, ages_cl

def create_clumps(
    npix_unl: int,
    size_unl: float,
    seGAL_unl: np.ndarray,
    dl_pc: float,
    zp: float,
    zs: float,
    gal_x: float,
    gal_y: float,
    fsub: float,
    mass_bulge: float,
    mass_disk: float,
    mass_total: float,
    alpha: float,
    gamma: float,
    delta: float,
    mass_min: float,
    mass_max: float,
    trunc_mass: float,
    co,
    cluster: str,
    PATH_TO_input_file: str
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate clump properties: position, radius, Sersic index, position angle, axis ratio, masses, and ages.
    """

    # Total mass in clumps
    mass_clumps = mass_disk * fsub
    print('Mass chosen: total:', f"{mass_total:e}", '; bulge:', f"{mass_bulge:e}", '; disc:', f"{mass_disk:e}", '; clumps:', f"{mass_clumps:e}", 'M_sun')

    # Sample clump masses
    mass_cl = sample_mass_dist_sch(alpha=alpha, gamma=gamma, delta=delta, xstar=trunc_mass, xmin=mass_min, xmax=mass_max, masstotlim=mass_clumps)
    N_cl = len(mass_cl)
    print(f'Simulating {N_cl} clumps.')

    # Compute effective radii
    r_eff = np.zeros(N_cl)
    r_eff_mean = np.zeros(N_cl)
    dist_min = np.zeros(N_cl)
    dist_max = np.zeros(N_cl)
    
    r_eff_mean = 2.55 * (mass_cl/1e4)**0.24  # pc
    sigma = 0.3
    r_eff = r_eff_mean * np.random.lognormal(0, sigma, N_cl) * u.pc
    d_A = co.angular_diameter_distance(zs)
    arcsec = (r_eff / d_A).to(u.arcsec, u.dimensionless_angles())

    # Sample clump positions
    pos_x, pos_y = sample2Dimage(seGAL_unl.T, n=N_cl)
    pos_x_arcsec = (pos_x - npix_unl/2) * (size_unl / npix_unl) + gal_x
    pos_y_arcsec = (pos_y - npix_unl/2) * (size_unl / npix_unl) + gal_y

    # Other clump parameters
    se_ind = np.full(N_cl, 0.5)
    pos_ang = np.random.rand(N_cl) * np.pi
    ax_rat = np.random.rand(N_cl) * 0.7 + 0.3

    # Sample ages
    alpha_t = read_input_file(PATH_TO_input_file, 'alpha_t')
    t_min = read_input_file(PATH_TO_input_file, 't_min')
    t_max = read_input_file(PATH_TO_input_file, 't_max')
    ages, ages_cl = sample_ages(alpha_t=alpha_t, t_min=t_min, t_max=t_max, N_cl=N_cl)

    return N_cl, pos_x, pos_y, pos_x_arcsec, pos_y_arcsec, arcsec, r_eff, se_ind, pos_ang, ax_rat, mass_cl, ages_cl, ages
