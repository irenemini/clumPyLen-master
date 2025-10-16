import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np
import os
from clumPyLib.io_utils import read_input_file


def plot_clumps(
    mass_cl: np.ndarray,
    r_eff: np.ndarray,
    ages: np.ndarray,
    cluster: str,
    PATH_TO_input_file
) -> None:
    """
    Plot clump properties: Mass vs R_eff and Mass vs Age with histogram.
    """

    # Plot Mass vs R_eff with histogram
    Mass_brown = np.arange(1e2, 1e6, 1e2)
    R_eff_brown = 2.55 * (Mass_brown/1e4)**0.24
    
    PATH_TO_images = read_input_file(PATH_TO_input_file, 'PATH_TO_images')
    os.makedirs(f'{PATH_TO_images}/{cluster}', exist_ok=True)

    fig = plt.figure(figsize=(6,5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3,5])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax2.plot(mass_cl, r_eff, 'D', color='magenta')
    ax2.plot(Mass_brown, R_eff_brown, '-', color='b')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(7e3, 1e6)
    ax2.set_ylim(5e-1, 5e1)
    ax2.set_ylabel(r'$\rm R_{eff}~[pc]$', fontsize=14)
    ax2.set_xlabel(r'$\rm M_\star~[M_\odot]$', fontsize=14)

    ax1.hist(mass_cl, bins=10**np.arange(np.log10(mass_cl.min()), np.log10(mass_cl.max())+0.25, 0.25),
             color='Magenta')
    ax1.set_ylabel(r'$\rm N_{clumps}$', fontsize=17)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(7e3,1e6)
    ax1.set_ylim(1,3e2)
    ax1.set_xticklabels([])

    plt.tight_layout()
    plt.subplots_adjust(hspace=0)
    plt.savefig(f'{PATH_TO_images}/{cluster}/Reff_Mass_with_Hist.pdf', bbox_inches='tight', dpi=300)
    plt.show()

    # Plot Mass vs Ages with histogram
    fig = plt.figure(figsize=(6,5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3,5])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax2.plot(ages, mass_cl, 'o', color='magenta')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(7e5, 7e8)
    ax2.set_ylabel(r'$\rm M_\star~[M_\odot]$', fontsize=14)
    ax2.set_xlabel(r'$\rm Ages~[yr]$', fontsize=14)

    ax1.hist(ages, bins=10**np.arange(np.log10(ages.min()), np.log10(ages.max())+0.25, 0.25), color='Magenta')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel(r'$\rm N_{clumps}$', fontsize=17)
    ax1.set_xlim(7e5, 7e8)
    ax1.set_ylim(1,2e2)
    ax1.set_xticklabels([])

    plt.tight_layout()
    plt.subplots_adjust(hspace=0)
    plt.savefig(f'{PATH_TO_images}/{cluster}/Ages_Mass_with_Hist.pdf', bbox_inches='tight', dpi=300)
    plt.show()

