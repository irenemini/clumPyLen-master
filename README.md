# clumPyLen

**clumPyLen** is a Python package for simulating clumpy galaxies and their appearance under gravitational lensing.
It allows users to build realistic models of high-redshift galaxies (including disks, bulges, and star-forming clumps) and produce mock observations that reproduce instrumental effects from telescopes such as JWST and HST.
It combines an interactive simulation script with a dedicated library, **clumPyLib**, which provides some physical and photometric functions.

## Repository structure

clumPyLen-master/
├── clumPyLib/ # Core library with the main functions
│ ├── __init__.py #
│ ├── io_utils.py
│ ├── photometry.py
│ ├── sampling.py
│ ├── plot_clumps.py
│ ├── menu.py
│ ├── pointsrc_mod.py
│ ├── perlin_parall.py
│ ├── spiral_mod.py
│ └── sersic_numba_mod.py
│
├── scripts_clumPyLib/ 
│ └── simulazioni/ # Output directory (FITS files, images, txt files)
│    ├── cl_catalogue/      # Properties of the simulated clumps
│    ├── fits/              # FITS files of the final lensed images
│    ├── host_catalogue/    # Properties of the host galaxy
│    └── immagini/          # Plots
│
├── clumPyLen.py # Main code to run the simulations
│
├── input # Input directory 
│ ├── def_ang/
│ ├── PSF/
│ ├── SED_Ygg/
│ ├── input_file.txt
│ ├── Ygg_M0416_HST_ACS.txt
│ ├── Ygg_M0416_HST_WFC3.txt
│ ├── Ygg_M0416_JWST_SW.txt
│ └── Ygg_M0416_JWST_LW.txt
│
├── requirements.txt
├── setup.py
└── README.md

### Note
Some functions in clumPyLib (e.g., pointsrc_mod.py, perlin_parall.py, spiral_mod.py, sersic_numba_mod.py) are adapted from the private package pyLensLib. 
These modified versions are included directly in this repository, but the code still depends on pyLensLib for other functions.

## Requirements

The code requires Python ≥ 3.9 and the following packages: 
- numpy
- scipy
- astropy
- matplotlib
- photutils
- pyLensLib (private package)
All the other dependencies can be installed automatically via:

<pre><code>pip install -r requirements.txt
</code></pre>

## Installation

You can install the package by going into the **clumPyLen-master** directory and typing:

<pre><code>pip install .
</code></pre>

This will make the clumPyLib library accessible from anywhere in your system.

To run clumPyLen, you must first prepare the **input file** (located in the input/ folder) which specifies the parameters and paths to all required data:
- deflection angle maps (generated with Lenstool); 
- SEDs and magnitudes (from Yggdrasil models); 
- PSF images (for HST and JWST instruments). 

Before running, open clumPyLen.py and update only two lines (lines 31–32) to set the correct paths.

Then, run the main script from the clumPyLen-master/ directory:

<pre><code>python clumPyLen.py
</code></pre>

The code will guide you step by step, thanks to the interactive terminal workflow:
1. Create new clumps? 
    - If this is the first run, you must select Yes to generate clump parameters according to the input file.
2. Choose simulation type:
    - HR images: after selection, choose the color channel (R, G, or B);
    - Observational images: after selection, choose the telescope/instrument and then the filter.

## Output structure

All simulation outputs are automatically saved in:

├── scripts_clumPyLib/simulazioni/

Several subdirectories are created automatically during runtime.

## Citation

If you use clumPyLen in your work, please cite:

    Mini, I. et al. (2025), A&A, aa55682-25

## Contact

For questions, suggestions, or bug reports, please contact:
    Irene Mini, irene.mini2@unibo.it
