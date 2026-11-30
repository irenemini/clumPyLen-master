"""
Module: catalog_io

Utilities for reading simulation parameters and managing HDF5 catalogues of host galaxies and clumps.
"""

import ast
import h5py
import numpy as np
from typing import Any
from pathlib import Path
from astropy import units as u

def _array(value, unit=None):
    """
    Convert a value to a NumPy array.
    If the value is an Astropy Quantity, convert it to the
    specified unit (if provided) and remove the units.
    """
    if isinstance(value, u.Quantity):
        return np.asarray(value.to_value(unit) if unit else value.value)
    return np.asarray(value)


def _replace(group, key, value, unit=None):
    """
    Create or replace an HDF5 dataset within a group.
    Convert the input to a NumPy array and store the unit,
    if provided, as a dataset attribute.
    """
    arr = _array(value, unit)
    if key in group:
        del group[key]
    ds = group.create_dataset(key, data=arr)
    if unit:
        ds.attrs['unit'] = unit
        
def read_input_file(file_name: str, parameter: str) -> Any:
    """
    Read a parameter from a configuration text file.
    Each parameter is identified by the last whitespace-separated element following '#', using the format:

        value   #description    parameter_name

    Values are interpreted as Python literals when possible. Otherwise,
    they are converted to floats or returned as strings.

    Parameters
    ----------
    file_name : str
        Path to the configuration file.
    parameter : str
        Keyword identifying the requested parameter.

    Returns
    -------
    Any
        Parsed parameter value.

    Raises
    ------
    KeyError
        If the requested parameter is not found.
    """

    with open(file_name, 'r') as file:
        for line in file:
            line = line.strip()
            # Skip empty lines or full-line comments
            if not line or line.startswith('#'):
                continue
            
            if '#' in line:
                value_part, description = line.split('#', 1)
                value_part = value_part.strip()

                if description.split() and description.split()[-1] == parameter:
                    try:
                        # Try to interpret as Python literal (int, list, dict, etc.)
                        return ast.literal_eval(value_part)
                    except (ValueError, SyntaxError):
                        try:
                            return float(value_part)
                        except ValueError:
                            return value_part
                            
    raise KeyError(f"Parameter '{parameter}' not found in {file_name}")



def save_host_parameters(path, component, parameters):
    """
    Save or update the physical and structural parameters
    of a host galaxy component (disk or bulge).

    Preserve existing photometry and other components.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, 'a') as h5:
        group = h5.require_group(f'{component}/parameters')

        for key, value in parameters.items():
            _replace(group, key, value)


def save_host_photometry(path, component, telescope, filter_name,
                         magnitude, flux_counts=None):
    """
    Save or update the intrinsic photometry of a host
    galaxy component for a given telescope and filter.

    Preserve existing parameters, other components,
    and photometry in other filters.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, 'a') as h5:
        group = h5.require_group(
            f'{component}/photometry/{telescope}/{filter_name}'
        )

        _replace(group, 'magnitude_ab', magnitude)

        if flux_counts is not None:
            _replace(group, 'flux_counts', flux_counts)

def save_unlensed_clumps(path, *, sersic_index, reff_arcsec, reff_pc,
                         axis_ratio, position_angle, pos_x_arcsec,
                         pos_y_arcsec, mass_cl, ages, include_observed=False, n_observed=0):
    """
    Save the intrinsic properties of unlensed clumps to an HDF5 catalogue.

    Store clump IDs, structural parameters, positions, masses, and ages
    in the 'parameters' group. 

    Check that all input arrays have the same length and store physical
    units as dataset attributes where applicable.

    Overwrite the entire file if it already exists.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mass = _array(mass_cl)
    values = {
        'ID': np.arange(len(mass)),
        'Sersic_Index': sersic_index,
        'Effective_Radius_arcsec': _array(reff_arcsec, 'arcsec'),
        'Effective_Radius_pc': _array(reff_pc, 'pc'),
        'Axis_Ratio': axis_ratio,
        'Position_Angle': position_angle,
        'Pos_x_arcsec': pos_x_arcsec,
        'Pos_y_arcsec': pos_y_arcsec,
        'Stellar_Mass': mass,
        'Age_yr': ages,
    }

    for key, value in values.items():
        if len(_array(value)) != len(mass):
            raise ValueError(f'{key} has a different length from mass_cl')
            
    # Validate observed clump metadata
    if not 0 <= n_observed <= len(mass):
        raise ValueError("Invalid number of observed clumps")

    if include_observed != (n_observed > 0):
        raise ValueError("Inconsistent observed clump metadata")
        
    with h5py.File(path, 'w') as h5:
        group = h5.create_group('parameters')
        # Store observed clump metadata
        h5.attrs['include_observed'] = bool(include_observed)
        h5.attrs['n_observed'] = int(n_observed)
        for key, value in values.items():
            unit = (
                'pc' if key == 'Effective_Radius_pc' else
                'arcsec' if key in ('Effective_Radius_arcsec', 'Pos_x_arcsec', 'Pos_y_arcsec') else
                'solMass' if key == 'Stellar_Mass' else
                'yr' if key == 'Age_yr' else
                'rad' if key == 'Position_Angle' else
                None
            )
            _replace(group, key, value, unit)


def read_unlensed_clumps(path):
    """Return intrinsic clump properties and observed clump metadata."""
    with h5py.File(path, 'r') as h5:
        result = {
            key: ds[()]
            for key, ds in h5['parameters'].items()
        }

        if 'include_observed' not in h5.attrs or 'n_observed' not in h5.attrs:
            raise ValueError(
                "Catalogue is missing observed clump metadata"
            )

        result['include_observed'] = bool(h5.attrs['include_observed'])
        result['n_observed'] = int(h5.attrs['n_observed'])

    result['Effective_Radius_arcsec'] *= u.arcsec
    result['Effective_Radius_pc'] *= u.pc

    return result


def save_clump_photometry(path, telescope, filter_name, magnitudes):
    """
    Save or update clump magnitudes for a given telescope and filter.
    Verify that the intrinsic clump catalogue exists and that the
    number of magnitudes matches the number of clumps.
    Store magnitudes under 'photometry/telescope/filter', preserving
    intrinsic properties and photometry in other filters.
    """
    with h5py.File(path, 'a') as h5:
        if 'parameters' not in h5:
            raise ValueError('Save the intrinsic clump catalogue first')
        n = len(h5['parameters/ID'])
        if len(magnitudes) != n:
            raise ValueError('Magnitude array length does not match catalogue')
        group = h5.require_group(f'photometry/{telescope}')
        _replace(group, filter_name, magnitudes)


def save_lensed_clumps(path, pos_lensed_x, pos_lensed_y,
                       magnification, tg_magnification):
    """
    Save the positions and magnifications of lensed clump images.
    Flatten the image arrays into a catalogue containing one entry
    per lensed image, associated with its original source clump ID.
    Store image positions, total magnifications, and tangential
    magnifications. Validate array lengths before saving.
    Overwrite the entire file if it already exists.
    """
    n = len(pos_lensed_x)
    if not all(len(v) == n for v in (pos_lensed_y, magnification, tg_magnification)):
        raise ValueError('Lensed catalogue lists must have equal lengths')
    ids, xs, ys, mus, mut = [], [], [], [], []
    for i, (x, y, mu, mu_t) in enumerate(zip(pos_lensed_x, pos_lensed_y,
                                             magnification, tg_magnification)):
        x, y, mu, mu_t = [np.atleast_1d(_array(v)).ravel() for v in (x, y, mu, mu_t)]
        if len({len(x), len(y), len(mu), len(mu_t)}) != 1:
            raise ValueError(f'Image arrays have different lengths for clump {i}')
        ids.extend([i] * len(x))
        xs.extend(x)
        ys.extend(y)
        mus.extend(mu)
        mut.extend(mu_t)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as h5:
        for key, values in {'clump_id': ids, 'x_arcsec': xs, 'y_arcsec': ys,
                            'magnification': mus, 'tangential_magnification': mut}.items():
            unit = 'arcsec' if key in ('x_arcsec', 'y_arcsec') else None
            _replace(h5, key, np.asarray(values), unit)


def read_lensed_clumps(path, n_clumps):
    """
    Read a lensed clump catalogue and reconstruct per-clump arrays.
    Group lensed image positions and magnifications by their original
    source clump IDs, validating that all IDs are within the expected
    range.
    Return four lists of NumPy arrays containing x positions,
    y positions, total magnifications, and tangential magnifications,
    respectively. Each list contains one array per source clump.
    """
    with h5py.File(path, 'r') as h5:
        ids = h5['clump_id'][()]
        if len(ids) and (ids.min() < 0 or ids.max() >= n_clumps):
            raise ValueError('Lensed image catalogue has invalid clump IDs')
        names = ('x_arcsec', 'y_arcsec', 'magnification', 'tangential_magnification')
        columns = [h5[name][()] for name in names]
    return tuple([col[ids == i] for i in range(n_clumps)] for col in columns)
