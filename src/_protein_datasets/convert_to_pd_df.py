"""
LMDB-to-DataFrame conversion for the TAPE-format datasets.

The stability, secondary-structure and solubility datasets are distributed as LMDB
databases of pickled records rather than as flat files. `lmdb_to_dataframe` reads one
and returns a `pandas.DataFrame`, which is the form every dataset class in this package
exposes.

Implementation notes
--------------------
* Values are decoded by trying pickle, then JSON, then a plain string (`decode_values`
  selects a specific codec instead). TAPE records are pickled dicts.
* `expand_dicts=True` lifts the keys of a dict-valued record into columns, which is how
  the callers get `primary`, `ss3`, `stability_score` and `solubility` as real columns.
  All three callers read their databases that way.
* The `num_examples` key that TAPE writes alongside the records is skipped, so the row
  count of the frame is the record count.
* `max_records` bounds the read, for inspecting a database without materialising it.
  No caller sets it, nor `decode_values`, `key_column` or `value_column`.

Used by `stability_dataset.py`, `secondary_structure_dataset.py` and
`solubility_dataset.py`.
"""
import pickle
from typing import Any, Optional

import pandas as pd
import lmdb
import json


def lmdb_to_dataframe(
    lmdb_path: str,
    key_column: str = 'id',
    value_column: str = 'value',
    decode_values: str = 'auto',
    max_records: Optional[int] = None,
    expand_dicts: bool = False
) -> pd.DataFrame:
    """
    Read an LMDB file and convert it to a pandas DataFrame.

    Parameters:
    -----------
    lmdb_path : str
        Path to the LMDB database directory
    key_column : str, default 'key'
        Name for the key column in the resulting DataFrame
    value_column : str, default 'value'  
        Name for the value column in the resulting DataFrame
    decode_values : str, default 'auto'
        How to decode values. Options:
        - 'auto': Try pickle first, then JSON, then string
        - 'pickle': Decode using pickle
        - 'json': Decode as JSON
        - 'string': Decode as UTF-8 string
        - 'bytes': Keep as raw bytes
    max_records : int, optional
        Maximum number of records to read (useful for large databases)
    expand_dicts : bool, default False
        If True, expand dictionary values into separate columns

    Returns:
    --------
    pd.DataFrame
        DataFrame with keys and values from the LMDB database
    """

    data = []

    # Open LMDB environment in read-only mode
    with lmdb.open(lmdb_path, readonly=True, lock=False) as env:
        with env.begin() as txn:
            cursor = txn.cursor()

            count = 0
            for key, value in cursor:
                # Skip the special 'num_examples' key if it exists
                if key == b'num_examples':
                    continue

                # Decode key (usually UTF-8 string)
                try:
                    decoded_key = key.decode('utf-8')
                except UnicodeDecodeError:
                    decoded_key = key.hex()  # Fallback to hex representation

                # Decode value based on specified method
                decoded_value = _decode_value(value, decode_values)

                if expand_dicts and isinstance(decoded_value, dict):
                    # Create a row with expanded dictionary values
                    row = {key_column: decoded_key}
                    row.update(decoded_value)
                    data.append(row)
                else:
                    data.append({key_column: decoded_key, value_column: decoded_value})

                count += 1
                if max_records and count >= max_records:
                    break

    return pd.DataFrame(data)


def _decode_value(value: bytes, decode_method: str) -> Any:
    """Helper function to decode LMDB values."""

    if decode_method == 'bytes':
        return value

    elif decode_method == 'string':
        try:
            return value.decode('utf-8')
        except UnicodeDecodeError:
            return value.hex()

    elif decode_method == 'json':
        try:
            return json.loads(value.decode('utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return value.decode('utf-8', errors='replace')

    elif decode_method == 'pickle':
        try:
            return pickle.loads(value)
        except (pickle.UnpicklingError, EOFError):
            return value.decode('utf-8', errors='replace')

    elif decode_method == 'auto':
        # Try pickle first
        try:
            return pickle.loads(value)
        except (pickle.UnpicklingError, EOFError):
            pass

        # Try JSON
        try:
            return json.loads(value.decode('utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

        # Fallback to string
        try:
            return value.decode('utf-8')
        except UnicodeDecodeError:
            return value.hex()

    else:
        raise ValueError(f"Unknown decode_method: {decode_method}")
