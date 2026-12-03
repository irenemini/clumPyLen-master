"""
clumPyLib: library for simulating clumpy galaxies in strongly lensed systems.

Submodules:
    sampling: generation of clump populations and distributions.
    catalog_io: input/output operations and catalogue management.
    photometry: photometric calculations.
    menu: user interaction and simulation configuration.
    plot_clumps: visualization of clump properties and distributions.
    deflector_clumPyLen: initialization of GLAFIC and Lenstool lens models.
    pointsrc_mod: point-source lensing and image identification.
    perlin_parall: parallel generation of Perlin noise.
    spiral_mod: generation of spiral structures.
    sersic_numba_mod: optimized Sersic profile rendering.
    observation_mod: simulation of observational effects.
"""

from .sampling import *
from .catalog_io import *
from .photometry import *
from .menu import *
from .plot_clumps import *
from .deflector_clumPyLen import *
from .pointsrc_mod import *
from .perlin_parall import *
from .spiral_mod import *
from .sersic_numba_mod import *
from .observation_mod import *

__author__ = 'Irene Mini'
__email__ = 'irene.mini2@unibo.it'
__version__ = '0.0.1'
__credits__ = 'Unibo-DIFA'
