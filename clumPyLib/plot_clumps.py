import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from astropy import units as u

def plot_clumps(
    mass_cl: np.ndarray,
    r_eff: np.ndarray,
    ages: np.ndarray,
    cluster: str,
    scenario: str,
    PATH_TO_images
) -> None:
    """
    Plot clump properties: Mass vs R_eff and Mass vs Age with histogram.
    """

    output_dir = PATH_TO_images / cluster / scenario / 'clumps'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    r_eff = r_eff.to_value(u.pc) if hasattr(r_eff, 'to_value') else np.asarray(r_eff, dtype=float)

    fig = plt.figure(figsize=(6,5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3,5])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax2.plot(mass_cl, r_eff, 'D', color='magenta')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(mass_cl.min() * 0.8, mass_cl.max() * 1.2)
    ax2.set_ylim(r_eff.min() * 0.8, r_eff.max() * 1.2)
    ax2.set_ylabel(r'$\rm R_{eff}~[pc]$', fontsize=14)
    ax2.set_xlabel(r'$\rm M_\star~[M_\odot]$', fontsize=14)

    ax1.hist(mass_cl, bins=10**np.arange(np.log10(mass_cl.min()), np.log10(mass_cl.max())+0.25, 0.25),
             color='Magenta')
    ax1.set_ylabel(r'$\rm N_{clumps}$', fontsize=17)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(ax2.get_xlim())
    ax1.set_ylim(bottom=1)
    ax1.set_xticklabels([])

    plt.tight_layout()
    plt.subplots_adjust(hspace=0)
    fig.savefig(output_dir / 'Reff_Mass_with_Hist.pdf', bbox_inches='tight', dpi=300)
    plt.close(fig)

    # Plot Mass vs Ages with histogram
    fig = plt.figure(figsize=(6,5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3,5])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax2.plot(ages, mass_cl, 'o', color='magenta')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(ages.min() * 0.8, ages.max() * 1.2)
    ax2.set_ylim(mass_cl.min() * 0.8, mass_cl.max() * 1.2)
    ax2.set_ylabel(r'$\rm M_\star~[M_\odot]$', fontsize=14)
    ax2.set_xlabel(r'$\rm Ages~[yr]$', fontsize=14)

    if ages.min() == ages.max():
        age_bins = [ages.min() * 0.8, ages.max() * 1.2]
    else:
        age_bins = 10**np.arange(np.log10(ages.min()), np.log10(ages.max()) + 0.25, 0.25)

    ax1.hist(ages, bins=age_bins, color='Magenta')
    
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel(r'$\rm N_{clumps}$', fontsize=17)
    ax1.set_xlim(ax2.get_xlim())
    ax1.set_ylim(bottom=1)
    ax1.set_xticklabels([])

    plt.tight_layout()
    plt.subplots_adjust(hspace=0)
    fig.savefig(output_dir / 'Ages_Mass_with_Hist.pdf', bbox_inches='tight', dpi=300)
    plt.close(fig)
    
def plot_unlensed(seGAL_unl, pos_x_arcsec, pos_y_arcsec, gal_x, gal_y, npix_unl, size_unl, cluster, scenario,  PATH_TO_images):
    """
    Plot unlensed galaxy image with cluster positions overlaid.

    """
    cmap = mpl.colormaps['magma']
    pos_x_arcsec = np.array(pos_x_arcsec)
    pos_y_arcsec = np.array(pos_y_arcsec)

    fig, ax = plt.subplots()
    ax.imshow(np.sqrt(seGAL_unl), cmap=cmap, origin='lower', vmin=0.0, vmax=np.sqrt(seGAL_unl.max()))
    pos_x_pix = ((pos_x_arcsec - gal_x) * (npix_unl - 1) / size_unl) + (npix_unl - 1) / 2
    pos_y_pix = ((pos_y_arcsec - gal_y) * (npix_unl - 1) / size_unl) + (npix_unl - 1) / 2

    ax.scatter(pos_x_pix, pos_y_pix, c='white', s=20, marker='.')

    for i, (x, y) in enumerate(zip(pos_x_pix, pos_y_pix)):
        ax.text(x + 2, y + 2, str(i), color='green', fontsize=8)
        
    margin_x = 0.1 * np.ptp(pos_x_pix)
    margin_y = 0.1 * np.ptp(pos_y_pix)
    ax.set_xlim(pos_x_pix.min() - margin_x,
                pos_x_pix.max() + margin_x)
    ax.set_ylim(pos_y_pix.min() - margin_y,
                pos_y_pix.max() + margin_y)
    
    output_dir = PATH_TO_images / cluster / scenario / 'clumps'
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_dir / 'unlensed_points.pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_mass_surface_density(mass_cl, reff_pc, cluster, scenario, PATH_TO_images, n_observed: int = 0):
    """
    Plot stellar mass versus stellar mass surface density.

    The first n_observed clumps are assumed to be observed, while the remaining ones are randomly generated.
    """
    reff_pc_values = reff_pc.to_value(u.pc) if hasattr(reff_pc, 'to_value') else np.asarray(reff_pc, dtype=float)
    mass_cl_values = np.asarray(mass_cl, dtype=float)

    sigma_mass = mass_cl_values / (2.0 * np.pi * reff_pc_values**2)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        sigma_mass[n_observed:],
        mass_cl_values[n_observed:],
        s=35,
        label='Random clumps'
    )

    if n_observed > 0:
        ax.scatter(
            sigma_mass[:n_observed],
            mass_cl_values[:n_observed],
            marker='*',
            s=140,
            label='Observed clumps'
        )

    ax.set_xscale('log')
    ax.set_yscale('log')

    ax.set_xlabel(r'$\Sigma_{M_\star}\ [M_\odot\,\mathrm{pc}^{-2}]$')
    ax.set_ylabel(r'$M_\star\ [M_\odot]$')
    ax.legend()
    fig.tight_layout()

    output_dir = PATH_TO_images / cluster / scenario / 'clumps'
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_dir / 'mass_surface_density.pdf',
                bbox_inches='tight', dpi=300)
    plt.close(fig)
