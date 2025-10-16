"""
Module: io_utils
I/O and FITS header utilities for ClumPyLen.
- save_clumps_param
- read_column
- read_input_file
- save_mag
"""

import os
import ast
import numpy as np
from typing import List, Union, Any

def save_clumps_param(array: List[Union[int, float, str]], column_name: str, file_path: str) -> None:
    """
    Save an array of values to a column in a text file. If the file exists, the function
    updates or adds the specified column; otherwise, it creates a new file.
    """
    file_exists = os.path.exists(file_path)
    
    if file_exists:
        with open(file_path, 'r') as f:
            rows = f.readlines()
        
        headers = rows[0].strip().split()
        num_cols = len(headers)
        
        # Check if the column exists; if not, add it
        if column_name in headers:
            col_idx = headers.index(column_name)
        else:
            headers.append(column_name)
            col_idx = len(headers) - 1
            rows[0] = ' '.join(headers) + '\n'
        
        num_rows_file = len(rows) - 1
        num_rows_data = len(array)
        
        # Adjust the number of rows
        if num_rows_file < num_rows_data:
            for _ in range(num_rows_data - num_rows_file):
                rows.append(' '.join([''] * num_cols) + '\n')
        elif num_rows_file > num_rows_data:
            rows = rows[:num_rows_data + 1]
        
        # Update the values in the column
        for i in range(1, len(rows)):
            values = rows[i].strip().split()
            while len(values) <= col_idx:
                values.append('')
            values[col_idx] = str(array[i - 1]) if i - 1 < len(array) else ''
            rows[i] = ' '.join(values) + '\n'
    else:
        # Create a new file
        rows = [column_name + '\n']
        for value in array:
            rows.append(str(value) + '\n')
    
    # Write the updated or new file
    with open(file_path, 'w') as f:
        f.writelines(rows)

def read_column(file_path: str, column_name: str) -> List[float]:
    """
    Read a specific column from a text file and return its values as floats.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file '{file_path}' does not exist.")
    
    with open(file_path, 'r') as f:
        rows = f.readlines()
    
    headers = rows[0].strip().split()
    
    if column_name not in headers:
        print(f"Column '{column_name}' not found.")
        return []
    
    col_idx = headers.index(column_name)
    column_values = [row.strip().split()[col_idx] for row in rows[1:] if len(row.strip().split()) > col_idx]

    
    # Convert all values to float
    column_values_float = [float(x) for x in column_values]
    
    return column_values_float


def read_input_file(file_name: str, parameter: str) -> Any:
    """
    Read a specific parameter from an input text file. The file can contain comments starting with '#'.

    Each line can be in the format:
        value # description
    and the function will return the value corresponding to the description containing the parameter.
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

                if parameter in description:
                    try:
                        # Try to interpret as Python literal (int, list, dict, etc.)
                        return ast.literal_eval(value_part)
                    except (ValueError, SyntaxError):
                        try:
                            return float(value_part)
                        except ValueError:
                            return value_part
    return None
    
def save_mag(file_name: str, filter_name: str, mag: Union[float, np.ndarray, List[float]]) -> None:
    """
    Save a magnitude (single value or array) to a text file. If the filter exists, update it;
    otherwise, append a new line.

    Parameters
    ----------
    file_name : str
        Path to the text file.
    filter_name : str
        Name of the filter.
    mag : float, numpy.ndarray, or list of floats
        Magnitude(s) to save.
    """
    try:
        with open(file_name, 'r+') as file:  # If the file exists
            lines = file.readlines()
            filter_found = False

            for i, line in enumerate(lines):
                if filter_name in line:
                    if isinstance(mag, (float, np.float64)):  # Single value
                        lines[i] = f"{filter_name}: {mag}\n"
                    else:  # Array or list
                        lines[i] = f"{filter_name}: {', '.join(map(str, mag))}\n"
                    filter_found = True
                    break

            # If the filter is not in the file, append it
            if not filter_found:
                if isinstance(mag, (float, np.float64)):
                    lines.append(f"{filter_name}: {mag}\n")
                else:
                    lines.append(f"{filter_name}: {', '.join(map(str, mag))}\n")

            file.seek(0)
            file.writelines(lines)
    except FileNotFoundError:
        # If the file does not exist, create it
        with open(file_name, 'w') as file:
            if isinstance(mag, (float, np.float64)):
                file.write(f"{filter_name}: {mag}\n")
            else:
                file.write(f"{filter_name}: {', '.join(map(str, mag))}\n")
