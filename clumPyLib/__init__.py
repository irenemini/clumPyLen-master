"""
Package initialization for clumPyLib.

This file exposes the main submodules for convenient imports:
- sampling: functions for generating distributions of clumps
- io_utils: input/output helper functions
- photometry: photometric calculations
- simulation: simulation routines
"""

from .sampling import *
from .io_utils import *
from .photometry import *
from .menu import *
from .plot_clumps import *
from .pointsrc_mod import *
from .perlin_parall import *
from .spiral_mod import *
from .sersic_numba_mod import *

__author__ = 'Irene Mini'
__email__ = 'irene.mini2@unibo.it'
__version__ = '0.0.1'
__credits__ = 'Unibo-DIFA'
