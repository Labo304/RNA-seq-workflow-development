"""
Module: preprocessing_and_io

This module provides a comprehensive set of utilities for loading, inspecting,
preprocessing, and saving tabular datasets, with a focus on RNA-seq workflows.
It includes robust file detection and reading functions, automatic delimiter
detection, Google Colab environment support, advanced column renaming and
normalization, column reordering, structured dataset reporting, and
incremental, safe saving of DataFrames in multiple formats.

The functions are designed to be flexible, reproducible, and compatible with
both local and cloud-based Python environments, allowing users to preprocess
their datasets in a consistent and programmatic manner before downstream
analysis.

Key functionalities include:
- Environment detection and Google Drive mounting in Colab
- File type detection and MIME type inspection
- Robust file reading with automatic separator detection
- Advanced column renaming, normalization, and reordering
- Structured summary reporting of DataFrames
- Safe, incremental saving of processed datasets in CSV, TSV, Excel, or Parquet formats
"""

# ========================================
# DEPENDENCIES
# ========================================

# Standard libraries
import sys
import csv
import re
from pathlib import Path
from collections.abc import Iterable, Mapping
from os import PathLike

# Data libraries
import pandas as pd

# Type hints
from typing import Union

# ========================================
# ENVIRONMENT UTILITIES
# ========================================

def is_colab() -> bool:
    """
    Detect whether the current Python runtime is executed inside Google Colab.

    Returns
    -------
    bool
        True if running in a Google Colab environment, False otherwise.

    Raises
    ------
    RuntimeError
        If the runtime module registry cannot be accessed.

    Notes
    -----
    Detection is performed by checking whether the module name
    ``"google.colab"`` is present in ``sys.modules``. This method is
    lightweight and avoids importing environment-specific packages.

    This approach is robust for standard environments but may fail in
    custom notebook runtimes that mimic Colab without exposing its
    module namespace.

    See Also
    --------
    mount_drive_if_colab : Mount Google Drive if running in Colab.

    Examples
    --------
    >>> is_colab()
    False
    """
    try:
        return "google.colab" in sys.modules
    except Exception as e:
        raise RuntimeError("Unable to determine runtime environment.") from e


def mount_drive_if_colab(verbose: bool = True) -> bool:
    """
    Mount Google Drive if running inside Google Colab.

    Parameters
    ----------
    verbose : bool, default=True
        Whether to print status messages.

    Returns
    -------
    bool
        True if Google Drive was mounted successfully,
        False if not running in Colab or mounting failed.

    Notes
    -----
    This function checks whether the runtime environment is Google Colab
    using :func:`is_colab`. The Google Drive module is imported only if
    necessary, ensuring compatibility with non-Colab environments.

    Examples
    --------
    >>> mount_drive_if_colab()
    False
    """
    if not is_colab():
        if verbose:
            print("Local execution detected. Google Drive not mounted.")
        return False

    try:
        from google.colab import drive
        drive.mount("/content/drive")
        return True
    except Exception:
        if verbose:
            print("Drive mount failed.")
        return False

# ========================================
# FILE DETECTION
# ========================================

def detect_file_type(file_path: str) -> tuple[str, str]:
    """
    Detect file extension and MIME type.

    Parameters
    ----------
    file_path : str
        Path to the file.

    Returns
    -------
    tuple[str, str]
        A tuple containing:
        - file extension (lowercase, including dot)
        - MIME type string if detected, otherwise "Not detected".

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.

    Notes
    -----
    MIME type detection requires the optional dependency
    ``python-magic``. If it is not installed, MIME detection
    will be skipped and reported as "Not detected".

    Examples
    --------
    >>> detect_file_type("data.csv")
    ('.csv', 'text/csv')
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    try:
        import magic
        mime = magic.Magic(mime=True)
        mime_type = mime.from_file(str(path))
    except Exception:
        mime_type = "Not detected"

    return extension, mime_type

# ========================================
# ROBUST FILE READING
# ========================================

def read_file(
    file_path: str,
    index_col=None,
    compression: str = "infer",
    verbose: bool = True
) -> pd.DataFrame:
    """
    Automatically detect delimiter and load a tabular file into a DataFrame.

    Parameters
    ----------
    file_path : str
        Path to the input file.
    index_col : int, str or None, default=None
        Column to use as row labels.
    compression : str, default="infer"
        Compression type passed to pandas.read_csv.
    verbose : bool, default=True
        Whether to print detected delimiter.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If delimiter detection fails or only one column is detected.

    Notes
    -----
    Delimiter detection is performed using ``csv.Sniffer`` on a small
    sample of the file. Detection may fail for very small files or
    files with inconsistent formatting.

    Examples
    --------
    >>> df = read_file("counts.tsv")
    >>> df.shape
    (1000, 6)
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Detect delimiter
    with open(path, "r", newline="") as f:
        sample = f.read(5000)
        sniffer = csv.Sniffer()
        try:
            dialect = sniffer.sniff(sample)
            separator = dialect.delimiter
        except Exception:
            raise ValueError("Delimiter detection failed.")

    if verbose:
        print(f"Detected separator: {repr(separator)}")

    df = pd.read_csv(
        path,
        sep=separator,
        index_col=index_col,
        compression=compression
    )

    if df.shape[1] == 1:
        raise ValueError(
            "Only one column detected. Delimiter detection may have failed."
        )

    return df

# ========================================
# PREPROCESSING
# ========================================

def rename_columns(
    df: pd.DataFrame,
    *,
    clean_prefix: bool = True,
    rename_map: Mapping[str, str] | None = None,
    strict: bool = False,
    case: str = "none",
    replace_spaces: str | None = "_",
    strip: bool = True,
    regex_replace: tuple[str, str] | None = None,
    normalize_name: bool = False
) -> pd.DataFrame:
    """
    Perform advanced, configurable column renaming and normalization.

    This function standardizes column names using a flexible pipeline that can:
    normalize prefixes, apply case formatting, replace spaces, perform regex
    substitutions, normalize_name names, and apply explicit renaming rules.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame whose columns will be renamed.
    clean_prefix : bool, default=True
        If True, move leading non-alphabetic prefixes to the end of column
        names and retain only numeric characters from them.
    rename_map : Mapping[str, str] or None, default=None
        Explicit renaming dictionary. Keys must be existing column names.
    strict : bool, default=False
        If True, raises an error if any keys in `rename_map`
        do not exist in the DataFrame.
    case : {"lower", "upper", "title", "none"}, default="none"
        Convert column names to a specific case.
    replace_spaces : str or None, default="_"
        Replacement string for whitespace. If None, spaces are preserved.
    strip : bool, default=True
        Whether to strip leading/trailing whitespace from column names.
    regex_replace : tuple[str, str] or None, default=None
        Regex substitution applied as (pattern, replacement).
    normalize_name : bool, default=False
        If True, converts names to lowercase alphanumeric + underscores.
        Overrides `case` and `replace_spaces`.

    Returns
    -------
    pandas.DataFrame
        DataFrame with transformed column names.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    TypeError
        If rename_map is not a mapping.
    ValueError
        If invalid `case` value.
    KeyError
        If strict=True and rename_map contains invalid columns.

    Notes
    -----
    Transformation order:
        1. Prefix normalization
        2. Strip whitespace
        3. Space replacement
        4. Regex substitution
        5. Case normalization
        6. Slugify (optional override)
        7. Explicit renaming map

    The original DataFrame is not modified.

    Examples
    --------
    >>> rename_columns_pro(df, case="lower")

    >>> rename_columns_pro(df,
    ...     rename_map={"gene": "gene_symbol"},
    ...     normalize_name=True
    ... )

    >>> rename_columns_pro(df,
    ...     regex_replace=(r"[^a-zA-Z0-9_]", "")
    ... )
    """

    # =========================
    # Validation
    # =========================
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if rename_map is not None and not isinstance(rename_map, Mapping):
        raise TypeError("rename_map must be a mapping or None")

    if case not in {"lower", "upper", "title", "none"}:
        raise ValueError("case must be 'lower', 'upper', 'title', or 'none'")

    df = df.copy()

    # =========================
    # Prefix normalization
    # =========================
    def normalize_prefix(col: str) -> str:
        match = re.match(r"^([^a-zA-Z]+)(.+)$", col)
        if match:
            prefix, rest = match.groups()
            if clean_prefix:
                prefix = re.sub(r"\D+", "", prefix)
            return f"{rest}_{prefix}" if prefix else rest
        return col

    cols = [normalize_prefix(str(c)) for c in df.columns]

    # =========================
    # Strip whitespace
    # =========================
    if strip:
        cols = [c.strip() for c in cols]

    # =========================
    # Replace spaces
    # =========================
    if replace_spaces is not None:
        cols = [re.sub(r"\s+", replace_spaces, c) for c in cols]

    # =========================
    # Regex replace
    # =========================
    if regex_replace is not None:
        pattern, repl = regex_replace
        cols = [re.sub(pattern, repl, c) for c in cols]

    # =========================
    # Case normalization
    # =========================
    if case == "lower":
        cols = [c.lower() for c in cols]
    elif case == "upper":
        cols = [c.upper() for c in cols]
    elif case == "title":
        cols = [c.title() for c in cols]

    # =========================
    # Slugify override
    # =========================
    if normalize_name:
        cols = [
            re.sub(r"_+", "_",
                re.sub(r"[^a-z0-9_]", "",
                    re.sub(r"\s+", "_", c.lower())
                )
            ).strip("_")
            for c in cols
        ]

    df.columns = cols

    # =========================
    # Explicit renaming
    # =========================
    if rename_map:
        invalid = set(rename_map) - set(df.columns)

        if invalid and strict:
            raise KeyError(f"Columns not found: {sorted(invalid)}")

        valid_map = {k: v for k, v in rename_map.items() if k in df.columns}
        df = df.rename(columns=valid_map)

    return df



def reorder_columns(
    df: pd.DataFrame,
    new_order: Iterable,
    strict: bool = True
) -> pd.DataFrame:
    """
    Reorder DataFrame columns according to a specified order.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.
    new_order : iterable
        Desired column order.
    strict : bool, default=True
        If True, raise an error if any column in ``new_order`` is missing.

    Returns
    -------
    pandas.DataFrame
        DataFrame with reordered columns.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame or new_order is not iterable.
    ValueError
        If strict=True and requested columns are missing.

    Notes
    -----
    When ``strict=False``, only columns present in both ``df`` and
    ``new_order`` are used. Missing columns are silently ignored.

    Examples
    --------
    >>> df = pd.DataFrame(columns=["A", "B", "C"])
    >>> reorder_columns(df, ["C", "A"]).columns.tolist()
    ['C', 'A']
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if not isinstance(new_order, Iterable):
        raise TypeError("new_order must be an iterable")

    if strict:
        missing = set(new_order) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

    return df.loc[:, [col for col in new_order if col in df.columns]]

# ========================================
# REPORTING
# ========================================

def dataframe_info(df: pd.DataFrame, n: int = 5) -> dict[str, pd.DataFrame]:
    """
    Generate structured summary information about a pandas DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame to inspect.
    n : int, default=5
        Number of initial rows to include in the preview table.
        Must be greater than or equal to zero.

    Returns
    -------
    dict of pandas.DataFrame
        Dictionary containing structured DataFrame summaries:

        - "preview" : First `n` rows of the DataFrame.
        - "columns" : DataFrame listing column names.
        - "shape" : Single-row DataFrame with row/column counts.
        - "info" : Table summarizing column dtype, non-null counts,
          and null counts.

    Raises
    ------
    TypeError
        If `df` is not a pandas DataFrame.
    ValueError
        If `n` is negative.

    Notes
    -----
    This function is designed for programmatic inspection,
    reporting pipelines, and logging systems where structured
    metadata is preferable to printed console output.

    Unlike `DataFrame.info()`, this function returns the
    information in tabular format so it can be saved, exported,
    or further analyzed.

    Examples
    --------
    >>> summary = dataframe_info(df, n=3)
    >>> summary["info"]
    >>> summary["shape"]
    """

    # =========================
    # Validation
    # =========================
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if n < 0:
        raise ValueError("n must be >= 0")

    # =========================
    # Preview
    # =========================
    preview_df = df.head(n).copy()

    # =========================
    # Columns
    # =========================
    columns_df = pd.DataFrame({"column_name": df.columns})

    # =========================
    # Shape
    # =========================
    shape_df = pd.DataFrame(
        {"rows": [df.shape[0]], "columns": [df.shape[1]]}
    )

    # =========================
    # Info table (structured df.info)
    # =========================
    info_df = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str),
        "non_null_count": df.notna().sum().values,
        "null_count": df.isna().sum().values
    })

    # =========================
    # Return structured output
    # =========================
    return {
        "preview": preview_df,
        "columns": columns_df,
        "shape": shape_df,
        "info": info_df
    }

# ========================================
# MAIN LOADER FUNCTION
# ========================================

def load_dataset(
    # =========================
    # 1. File & reading options
    # =========================
    file_path: str,
    *,
    index_col=None,
    compression: str = "infer",
    mount_drive: bool = False,
    verbose: bool = True,

    # =========================
    # 2. Column ordering
    # =========================
    column_order: Iterable | None = None,
    strict_order: bool = True,

    # =========================
    # 3. Column renaming & normalization
    # =========================
    clean_prefix: bool = True,
    rename_map: Mapping[str, str] | None = None,
    strict_rename: bool = False,
    case: str = "none",  # options: "lower", "upper", "title", "none"
    replace_spaces: str | None = "_",
    strip: bool = True,
    regex_replace: tuple[str, str] | None = None,
    normalize_name: bool = False,

    # =========================
    # 4. Output & summary
    # =========================
    return_summary: bool = False,
    preview_rows: int = 5
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Load and preprocess a tabular dataset using a fully configurable pipeline.

    This function integrates file detection, robust loading, column
    normalization, optional renaming, column reordering, and structured
    reporting into a single reproducible workflow.

    Parameters
    ----------
    file_path : str or path-like
        Path to input file. Accepts string paths or pathlib-compatible objects.
    column_order : iterable or None, default=None
        Optional desired column order.
    strict_order : bool, default=True
        Whether to raise an error if requested columns in
        `column_order` are missing.
    mount_drive : bool, default=False
        Mount Google Drive if running in Google Colab.
    verbose : bool, default=True
        Print progress and detection information.
    index_col : int, str or None, default=None
        Column to use as row labels.
    compression : str, default="infer"
        Compression type passed to pandas.read_csv.
    clean_prefix : bool, default=True
        Move leading non-alphabetic prefixes to the end of column names.
    rename_map : Mapping[str, str] or None, default=None
        Explicit column renaming dictionary.
    strict_rename : bool, default=False
        Raise error if rename_map contains missing columns.
    case : {"lower", "upper", "title", "none"}, default="none"
        Case transformation applied to column names.
    replace_spaces : str or None, default="_"
        Replacement string for whitespace.
    strip : bool, default=True
        Strip leading/trailing whitespace from column names.
    regex_replace : tuple[str, str] or None, default=None
        Regex substitution applied to column names.
    normalize_name : bool, default=False
        Normalize names to lowercase alphanumeric + underscores.
        Overrides case and replace_spaces.
    return_summary : bool, default=False
        Whether to return structured dataset metadata.
    preview_rows : int, default=5
        Number of preview rows included in summary output.

    Returns
    -------
    pandas.DataFrame
        Processed dataset.

    OR

    tuple (DataFrame, dict[str, DataFrame])
        Returned if `return_summary=True`.

    Raises
    ------
    TypeError
        If input argument types are invalid.
    FileNotFoundError
        If file does not exist.
    ValueError
        If delimiter detection or column ordering fails.
    KeyError
        If strict renaming fails.

    Pipeline Steps
    --------------
    1. Optional Google Drive mount
    2. File type detection
    3. Automatic delimiter detection and loading
    4. Column normalization
    5. Explicit renaming
    6. Column reordering
    7. Structured summary generation

    Notes
    -----
    The original file is never modified. All operations are performed
    on an in-memory copy.

    Examples
    --------
    >>> df = load_dataset("counts.tsv")

    >>> df = load_dataset(
    ...     "counts.tsv",
    ...     case="lower",
    ...     normalize_name=True
    ... )

    >>> df, summary = load_dataset(
    ...     "data.csv",
    ...     column_order=["gene", "count"],
    ...     return_summary=True
    ... )
    """

    # =========================
    # Validation
    # =========================

    if not isinstance(file_path, (str, PathLike)):
        raise TypeError("file_path must be str or path-like")
    
    file_path = str(file_path)
    if column_order is not None and not isinstance(column_order, Iterable):
        raise TypeError("column_order must be iterable or None")
    if not isinstance(strict_order, bool):
        raise TypeError("strict_order must be bool")
    if not isinstance(preview_rows, int) or preview_rows < 0:
        raise ValueError("preview_rows must be >= 0")

    # =========================
    # Optional Colab mount
    # =========================
    if mount_drive and is_colab():
        mount_drive_if_colab(verbose=verbose)

    # =========================
    # Detect file type
    # =========================
    extension, mime_type = detect_file_type(file_path)
    if verbose:
        print(f"Extension: {extension}")
        print(f"MIME type: {mime_type}")

    # =========================
    # Read file
    # =========================
    df = read_file(file_path, index_col=index_col, compression=compression, verbose=verbose)

    # =========================
    # Rename / normalize columns
    # =========================
    df = rename_columns(
        df,
        clean_prefix=clean_prefix,
        rename_map=rename_map,
        strict=strict_rename,
        case=case,
        replace_spaces=replace_spaces,
        strip=strip,
        regex_replace=regex_replace,
        normalize_name=normalize_name
    )

    # =========================
    # Reorder columns (optional)
    # =========================
    if column_order is not None:
        df = reorder_columns(df, column_order, strict=strict_order)

    # =========================
    # Generate structured summary
    # =========================
    summary = None
    if verbose or return_summary:
        if column_order is not None:
            # Respect column_order but include all columns
            ordered_cols = [c for c in column_order if c in df.columns]
            remaining_cols = [c for c in df.columns if c not in ordered_cols]
            preview_cols = ordered_cols + remaining_cols
        else:
            preview_cols = list(df.columns)

        summary = {
            "preview": df[preview_cols].head(preview_rows),
            "columns": pd.DataFrame({"column_name": df[preview_cols].columns}),
            "shape": pd.DataFrame({"rows": [df.shape[0]], "columns": [df.shape[1]]}),
            "info": pd.DataFrame({
                "column": df[preview_cols].columns,
                "dtype": df[preview_cols].dtypes.astype(str),
                "non_null_count": df[preview_cols].notna().sum().values,
                "null_count": df[preview_cols].isna().sum().values
            })
        }

    # =========================
    # Return
    # =========================
    if return_summary:
        return df, summary

    return df


# ========================================
# SAVE AND EXPORT
# ========================================

def _generate_incremental_path(path: Union[str, Path]) -> Path:
    """
    Return a non-existing file path by appending an incremental numeric suffix.

    If the given path already exists, the function generates a new path by
    appending " (n)" before the file extension, where *n* is the smallest
    positive integer that produces a path that does not exist.

    Parameters
    ----------
    path : str or pathlib.Path
        Original file path.

    Returns
    -------
    pathlib.Path
        A path guaranteed not to exist at call time.

    Notes
    -----
    - The original path is returned unchanged if it does not exist.
    - The function does not create any files or directories.
    - Only the filename is modified; the parent directory is preserved.

    Examples
    --------
    >>> _generate_incremental_path("file.csv")
    PosixPath('file.csv')  # if file does not exist

    >>> _generate_incremental_path("file.csv")
    PosixPath('file (1).csv')  # if file.csv already exists
    """

    path = Path(path)

    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    i = 1
    while True:
        new_path = parent / f"{stem} ({i}){suffix}"
        if not new_path.exists():
            return new_path
        i += 1


def save_dataframe(
    df: pd.DataFrame,
    path: str | Path,
    format: str | None = None,
    overwrite: bool = False,
    index: bool = False,
    verbose: bool = True
) -> Path:
    """
    Save a pandas DataFrame to disk in a specified format.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame to save.
    path : str or pathlib.Path
        Output file path.
    format : str or None, default=None
        File format. If None, it is inferred from the file extension.
        Supported formats are:

        - "csv"
        - "tsv"
        - "xlsx"
        - "parquet"

    overwrite : bool, default=False
        Whether to overwrite an existing file.

        - True  → overwrite file
        - False → generate incremental filename automatically

    index : bool, default=False
        Whether to write row indices to file.

    verbose : bool, default=True
        Whether to print save information.

    Returns
    -------
    pathlib.Path
        Final path where the file was saved.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If format cannot be determined or is unsupported.

    Notes
    -----
    If overwrite=False and the file already exists, a new filename is
    automatically generated by appending a numeric suffix:

    example.csv → example (1).csv → example (2).csv

    This behavior prevents accidental overwriting and improves reproducibility.

    Examples
    --------
    >>> save_dataframe(df, "results.csv")
    PosixPath('results.csv')

    >>> save_dataframe(df, "results.csv", overwrite=False)
    PosixPath('results (1).csv')

    >>> save_dataframe(df, "data", format="tsv")
    PosixPath('data')
    """

    # =========================
    # Validation
    # =========================
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    path = Path(path)

    # =========================
    # Determine format
    # =========================
    if format is None:
        if path.suffix == "":
            raise ValueError("Format could not be inferred. Provide format parameter.")
        format = path.suffix.lower().replace(".", "")

    format = format.lower()

    # =========================
    # Handle overwrite logic
    # =========================
    if path.exists() and not overwrite:
        path = _generate_incremental_path(path)

    # =========================
    # Saving logic
    # =========================
    if format == "csv":
        df.to_csv(path, index=index)

    elif format == "tsv":
        df.to_csv(path, sep="\t", index=index)

    elif format == "xlsx":
        df.to_excel(path, index=index)

    elif format == "parquet":
        df.to_parquet(path, index=index)

    else:
        raise ValueError(
            "Unsupported format. Supported formats: csv, tsv, xlsx, parquet."
        )

    if verbose:
        print(f"Saved DataFrame → {path}")

    return path