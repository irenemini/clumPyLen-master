# clumPyLen

## Introduction

**clumPyLen** is a Python package designed to simulate strongly lensed galaxies hosting populations of star clusters and stellar clumps.

The code generates synthetic galaxies consisting of a diffuse stellar component (a disk, a bulge, or both) and a population of stellar clumps. The structural, physical, and photometric properties of the galaxy and its clumps can be specified by the user.

The simulated sources are gravitationally lensed using a user-provided lens model. High-resolution images are then convolved with the instrumental point spread function (PSF), resampled to the instrument pixel scale, and combined with observational noise to produce realistic JWST images.

The current implementation supports:

- GLAFIC and Lenstool lens models.
- Sérsic disk and bulge components.
- Optional spiral arms and Perlin noise in the disk.
- Synthetic populations of stellar clumps.
- Inclusion of previously observed stellar clumps.
- User-provided stellar population photometry.
- JWST NIRCam short- and long-wavelength filters.
- High-resolution and realistic observational images in both the source and image planes.
- HDF5 catalogues containing the physical, photometric, and lensing properties of the simulated sources.

**Note:** clumPyLen relies on the pyLensLib package for gravitational lensing calculations.

## 1. Installation

### Requirements

Python 3.9 or later is recommended.

The main Python dependencies are:

- NumPy
- SciPy
- Astropy
- Matplotlib
- Photutils
- scikit-image
- Numba
- h5py
- tqdm
- noise
- Shapely
- simple-term-menu
- pyLensLib

The Python dependencies can be installed from the main project directory using:

```bash
pip install -r requirements.txt
```

The pyLensLib package must be obtained and installed separately if it is not already available in your Python environment.

To install clumPyLen, run:

```bash
pip install .
```

For development purposes, the package can also be installed in editable mode:

```bash
pip install -e .
```

## 2. Project structure

The project is organized as follows:

```text
clumPyLen/
├── clumPyLib/
├── input/
│   ├── input_file.txt
│   ├── def_ang/
│   ├── photometry/
│   ├── PSF/
│   └── clumps_observed.txt
├── output/
│   ├── cl_catalogue/
│   ├── host_catalogue/
│   ├── fits/
│   └── immagini/
├── clumPySim.py
├── requirements.txt
├── setup.py
└── README.md
```

The `clumPyLib/` directory contains the Python modules used by the simulation pipeline.

All input and output paths are specified in `input/input_file.txt` and are resolved relative to the main project directory.

Output directories are automatically created when running the code.

## 3. Input files

Before running a simulation, the user must provide the lens model, stellar population photometry, instrumental PSFs, and simulation parameters.

### 3.1. Lens model

Lens model files should be placed in:

```text
input/def_ang/
```

Two lens modelling software packages are supported.

#### GLAFIC

The current implementation requires a three-dimensional FITS cube containing the lensing maps in the primary HDU, with shape 
`(N_layers, N_pix, N_pix)`.

The first two layers must contain:

- `cube[0]`: x-component of the deflection angle (in arcsec).
- `cube[1]`: y-component of the deflection angle (in arcsec).

Additional layers may be present but are not used by clumPyLen.

The deflection angle maps must be square and have the same pixel scale along both spatial axes.

The FITS header must contain the following keywords:

- `CDELT1`: pixel scale along the x-axis (in degrees).
- `CDELT2`: pixel scale along the y-axis (in degrees).
- `ZS`: source redshift at which the deflection maps are normalized.

The center of the maps is assumed to correspond to the origin of the angular coordinate system.

To use a GLAFIC lens model, specify the following parameters 
in `input_file.txt`:

```text
glafic      # Lens modelling software       lens_model
filename.fits       # GLAFIC FITS cube      glafic_file
```

The source redshift `zs` specified in the configuration file 
must match the normalization redshift `ZS` in the FITS header, 
as redshift rescaling is currently disabled in the main pipeline.

The default cosmology adopted for GLAFIC models is a flat 
LambdaCDM cosmology with H0 = 70 km/s/Mpc, Omega_m = 0.3 
and Omega_Lambda = 0.7. The input lens model must be consistent 
with this cosmology.

#### Lenstool

For a Lenstool lens model, provide the parameter file and the two deflection angle maps.

Specify the following parameters:

```text
lens_model = lenstool
lenstool_parfile
lenstool_filex
lenstool_filey
zsnorm
```

The lens and source redshifts must also be specified in the configuration file through the parameters `zl` and `zs`, respectively.

The parameter `zsnorm` specifies the source redshift at which the Lenstool deflection angle maps are normalized.

### 3.2. Stellar population photometry

The photometric properties of synthetic stellar clumps are assigned using user-provided photometric tables.

These files should be placed in:

```text
input/photometry/
```

For each simulated system, two photometric tables are required, following the naming convention:

```text
<cluster>_JWST_SW.txt
<cluster>_JWST_LW.txt
```

For example:

```text
SPT0615_JWST_SW.txt
SPT0615_JWST_LW.txt
```

Each table must contain:

1. Stellar population age in years.
2. Reference stellar mass in solar masses.
3. AB magnitudes in the corresponding filters.

For the currently configured filters, the expected column order is:

**JWST_SW**

```text
Age_yr  Mass_Msun  F150W  F200W
```

**JWST_LW**

```text
Age_yr  Mass_Msun  F277W  F356W  F410M  F444W
```

The column order must match the filter order specified in `input_file.txt`.

The tables can be obtained from any stellar population synthesis model, provided that they follow the required format.

For each synthetic clump, the code selects the stellar population with the closest available age and rescales its magnitude according to the stellar mass of the clump:

```text
m = m_ref - 2.5 log10(M / M_ref)
```

The photometric tables must therefore cover the relevant age range of the simulated stellar populations.

### 3.3. Point spread functions

The instrumental PSFs should be placed in:

```text
input/PSF/
```

The PSF files must be provided in FITS format and follow the naming convention:

```text
<telescope>_PSF_<filter>.fits
```

For example:

```text
JWST_SW_PSF_F150W.fits
JWST_SW_PSF_F200W.fits
JWST_LW_PSF_F277W.fits
JWST_LW_PSF_F356W.fits
JWST_LW_PSF_F410M.fits
JWST_LW_PSF_F444W.fits
```

The original pixel scale of each PSF must be specified in the configuration file.

The code automatically resamples and normalizes the PSFs before convolving the simulated images.

### 3.4. Observed stellar clumps (optional)

The code allows the user to include previously observed stellar clumps alongside a synthetic clump population.

The observed clumps must be provided in a comma-separated file containing the following columns:

| Column | Description | Unit |
|---|---|---|
| `mass` | Stellar mass | Solar masses |
| `reff_pc` | Effective radius | pc |
| `age_yr` | Stellar population age | yr |
| `x_arcsec` | Source-plane x coordinate | arcsec |
| `y_arcsec` | Source-plane y coordinate | arcsec |
| `flux_<filter>_uJy` | Observed flux density in each filter | µJy |
| `Av` | Dust attenuation | mag |
| `magnif` | Lensing magnification | Dimensionless |

For the currently configured filters, the header is:

```text
mass,reff_pc,age_yr,x_arcsec,y_arcsec,flux_F150W_uJy,flux_F200W_uJy,flux_F277W_uJy,flux_F356W_uJy,flux_F410M_uJy,flux_F444W_uJy,Av,magnif
```

The file must contain photometric measurements for all filters specified in the configuration file.

The observed fluxes are corrected for lensing magnification and dust attenuation before being used in the simulations.

When observed clumps are included, their stellar mass is subtracted from the total stellar mass allocated to the synthetic clump population.

## 4. Simulation configuration

All simulation parameters are specified in:

```text
input/input_file.txt
```

The user does not need to modify the main Python script to configure a standard simulation.

The configuration file contains the following groups of parameters.

### 4.1. General parameters

| Parameter | Description |
|---|---|
| `cluster` | Name of the simulated system |
| `scenario` | Name of the simulation scenario |
| `zl` | Lens redshift |
| `zs` | Source redshift |
| `ra_c`, `dec_c` | Reference sky coordinates in degrees |
| `gal_x`, `gal_y` | Galaxy center in the source plane, in arcsec |
| `mass_source` | Total stellar mass of the galaxy, in solar masses |

The combination of `cluster` and `scenario` determines the location of the simulation outputs.

Different physical configurations should be assigned different scenario names to avoid overwriting existing results or mixing incompatible catalogues.

### 4.2. Image configuration

| Parameter | Description |
|---|---|
| `size` | Image-plane field of view in arcsec |
| `pix_scale` | High-resolution image-plane pixel scale in arcsec/pixel |
| `size_unl` | Source-plane field of view in arcsec |
| `pix_scale_unl` | High-resolution source-plane pixel scale in arcsec/pixel |
| `overs` | Oversampling factor used to render stellar clumps |
| `patch_size` | Size of the image-plane rendering patches in arcsec |

The source-plane image is centered on the intrinsic galaxy position specified by `gal_x` and `gal_y`.

### 4.3. Host galaxy

The diffuse stellar component can consist of a disk, a bulge, or both.

The desired configuration is selected through:

| Parameter | Description |
|---|---|
| `ask_disk` | Include a disk (`yes` or `no`) |
| `ask_bulge` | Include a bulge (`yes` or `no`) |
| `B_T` | Bulge-to-total stellar mass ratio of the diffuse component |
| `fsub` | Fraction of the total stellar mass allocated to stellar clumps |

At least one diffuse component must be included.

The total stellar mass of the galaxy is divided between the diffuse host and the clump population:

```text
M_host = M_source × (1 - fsub)
M_clumps = M_source × fsub
```

When both the disk and bulge are included, the diffuse stellar mass is divided as follows:

```text
M_disk = M_host × (1 - B_T)
M_bulge = M_host × B_T
```

When only one component is included, the entire diffuse stellar mass is assigned to that component.

The parameter `B_T` refers to the diffuse stellar component only, excluding the stellar clumps.

#### Structural and photometric parameters

Both components are described by Sérsic profiles.

| Disk parameter | Bulge parameter | Description |
|---|---|---|
| `mass_disk_ref` | `mass_bulge_ref` | Reference stellar mass |
| `n_disk` | `n_bulge` | Sérsic index |
| `Re_disk` | `Re_bulge` | Effective radius in arcsec |
| `q_disk` | `q_bulge` | Axis ratio |
| `pa_disk` | `pa_bulge` | Position angle in radians |
| `mag_disk_ref_SW` | `mag_bulge_ref_SW` | Reference AB magnitudes in SW filters |
| `mag_disk_ref_LW` | `mag_bulge_ref_LW` | Reference AB magnitudes in LW filters |

The reference magnitudes are rescaled according to the stellar mass assigned to each component.

The order of the reference magnitudes must match the corresponding filter list.

Parameters associated with an inactive component can be set to `None`.

#### Spiral arms (optional)

Spiral arms can be added to the disk by setting `ask_spiral` to `yes`.

The spiral structure follows the implementation based on Metcalf et al. (2019).

The corresponding parameters are:

| Parameter | Description |
|---|---|
| `A_spiral` | Spiral amplitude parameter |
| `Na_spiral` | Number of spiral arms |
| `Phid_spiral` | Disk phase |
| `alpha_spiral` | Spiral winding parameter |
| `phi_spiral` | Disk inclination angle |

Spiral arms affect both the spatial distribution of synthetic stellar clumps and the morphology of the final simulated disk.

#### Perlin noise (optional)

Additional small-scale brightness fluctuations can be introduced into the disk by setting `ask_Perlin` to `yes`.

The Perlin noise map is generated in the source plane and mapped to the image plane using the ray-traced source coordinates.

A common normalization factor is applied to the lensed and unlensed images to preserve the intrinsic disk flux without imposing a fixed lensing magnification.

Perlin noise affects only the morphology of the disk in the final simulated images. It does not affect the spatial distribution of stellar clumps.

Neither spiral arms nor Perlin noise are applied to the bulge.

### 4.4. Stellar clump population

The physical properties of synthetic stellar clumps are controlled through the following parameters:

| Parameter | Description |
|---|---|
| `mass_min` | Minimum stellar mass in solar masses |
| `mass_max` | Maximum stellar mass in solar masses |
| `alpha` | Power-law index of the stellar clump mass function |
| `age_min` | Minimum stellar population age in years |
| `age_max` | Maximum stellar population age in years |
| `other_ages` | Optional alternative age specification |
| `reff_median` | Median effective radius in pc |
| `reff_sigma` | Standard deviation of the natural logarithm of the effective radius |
| `n_clump` | Sérsic index of the clumps |
| `q_clump` | Axis ratio of the clumps |

The stellar clump mass function is described by a power law:

```text
dN/dM ∝ M^(-alpha)
```

The effective radii are sampled from a lognormal distribution.

The spatial distribution of synthetic clumps is sampled according to the intrinsic surface brightness of the host galaxy in a reference filter.

When a disk is included, the clump positions are sampled from the disk surface brightness distribution, including spiral arms if enabled.

When only a bulge is included, the clump positions are sampled from the bulge surface brightness distribution.

The reference filter is specified through:

```text
ref_telescope
ref_filter
```

The reference filter must currently belong to the JWST short-wavelength filter list.

### 4.5. Observational parameters

The observational configuration is defined separately for the JWST NIRCam short- and long-wavelength channels.

| Parameter | Description |
|---|---|
| `telescope` | Available instrument configurations |
| `filters_JWST_SW` | Short-wavelength filters |
| `filters_JWST_LW` | Long-wavelength filters |
| `ZP_J_SW`, `ZP_J_LW` | Photometric zero points |
| `Texp_J_SW`, `Texp_J_LW` | Exposure times in seconds |
| `Sigma_real_10nJy_J_SW`, `Sigma_real_10nJy_J_LW` | Background RMS per pixel in units of 10 nJy |
| `lambda_obs_SW`, `lambda_obs_LW` | Observed filter wavelengths in µm |
| `pix_scl_instr` | Instrument pixel scales in arcsec/pixel |
| `pix_scl_PSF_J_SW`, `pix_scl_PSF_J_LW` | Original PSF pixel scales in arcsec/pixel |

All filter-dependent lists must follow the same order as the corresponding filter list.

The background RMS can be estimated from real observational images to reproduce the desired observational conditions.

## 5. Running the code

Once all input files and simulation parameters have been prepared, run the main script from the project directory:

```bash
python clumPySim.py
```

The code uses an interactive terminal menu to configure each run.

### Step 1 — Generate or reuse a clump population

The user is asked whether to generate a new stellar clump population.

- **Yes:** generate a new population and compute its lensed image positions and magnifications.
- **No:** load the previously generated HDF5 catalogues for the selected cluster and scenario.

When generating a new population, the user is also asked whether to include previously observed stellar clumps.

### Step 2 — Select the instrument

Select one of the available instrument configurations:

```text
JWST_SW
JWST_LW
```

### Step 3 — Select the filter

Select one of the filters associated with the chosen instrument.

The code then constructs the host galaxy, assigns photometric properties to the clumps, renders the lensed and unlensed images, and simulates the corresponding observations.

Each run produces images in one selected filter.

To simulate the same galaxy in multiple filters, generate the clump population during the first run and reuse the saved catalogues in subsequent runs.

This ensures that the intrinsic physical properties, spatial distribution, and lensed positions of the clumps remain unchanged across filters.

## 6. Output files

The simulation outputs are organized according to the selected cluster and scenario.

### 6.1. Stellar clump catalogues

The stellar clump catalogues are saved in:

```text
output/cl_catalogue/<cluster>/<scenario>/clumps/
```

Two HDF5 files are generated.

#### `clumps_unlensed.h5`

Contains the intrinsic properties of the stellar clumps, including:

- Stellar masses.
- Stellar population ages.
- Effective radii in pc and arcsec.
- Sérsic indices.
- Axis ratios.
- Position angles.
- Source-plane positions.
- Intrinsic AB magnitudes in the simulated filters.
- Information about the inclusion of observed clumps.

#### `clumps_lensed.h5`

Contains the lensing properties of the stellar clumps, including:

- Clump identifiers.
- Lensed image positions.
- Total lensing magnifications.
- Tangential lensing magnifications.

A single intrinsic clump can be associated with multiple lensed images.

### 6.2. Host galaxy catalogue

The host galaxy properties are saved in:

```text
output/host_catalogue/<cluster>/<scenario>/host_parameters.h5
```

The disk and bulge properties are stored separately.

The HDF5 file follows this structure:

```text
host_parameters.h5
├── disk/
│   ├── parameters/
│   └── photometry/
│       ├── JWST_SW/
│       └── JWST_LW/
└── bulge/
    ├── parameters/
    └── photometry/
        ├── JWST_SW/
        └── JWST_LW/
```

Only the components included in the simulation are saved in a newly created catalogue.

The photometry is stored separately for each instrument and filter, allowing additional filters to be simulated without removing previously saved photometric information.

### 6.3. Simulated FITS images

The simulated images are saved in:

```text
output/fits/<cluster>/<scenario>/
```

For each instrument and filter, five FITS files are produced:

| Filename suffix | Description | Unit |
|---|---|---|
| `_HR.fits` | High-resolution lensed image | count/s |
| `_HR_unl.fits` | High-resolution unlensed image | count/s |
| `_psf.fits` | PSF-convolved high-resolution lensed image | count/s |
| `.fits` | Final simulated lensed observation | 10 nJy |
| `_unl.fits` | Final simulated unlensed observation | 10 nJy |

For example, a simulation in the F150W filter produces:

```text
F150W_JWST_SW_HR.fits
F150W_JWST_SW_HR_unl.fits
F150W_JWST_SW_psf.fits
F150W_JWST_SW.fits
F150W_JWST_SW_unl.fits
```

The final simulated observations include PSF convolution, resampling to the instrument pixel scale, and observational noise.

### 6.4. Diagnostic plots

Diagnostic plots are saved in:

```text
output/immagini/<cluster>/<scenario>/
```

These include:

- Stellar clump mass distributions.
- Effective radius distributions.
- Stellar population age distributions.
- Stellar mass surface density distributions.
- Intrinsic galaxy morphology and stellar clump positions.

## 7. Recommended workflow

To simulate a strongly lensed galaxy in multiple filters:

1. Prepare the lens model files.
2. Prepare the stellar population photometric tables.
3. Provide the instrumental PSFs.
4. Configure the galaxy, clump population, and observational parameters in `input_file.txt`.
5. Assign a unique scenario name.
6. Run the code and generate a new clump population.
7. Select the first instrument and filter.
8. Run the code again for each additional filter, reusing the existing clump catalogues.

A new clump population should be generated whenever the intrinsic galaxy configuration, clump population parameters, source position, or lens model is changed.

## 8. Citation

If you use clumPyLen in your research, please cite the associated publication:

Mini, I., et al. (2025), *Astronomy & Astrophysics*, aa55682-25.

## 9. Contact

For questions, suggestions, or issues related to clumPyLen, please contact the developer or open an issue in the project repository.
