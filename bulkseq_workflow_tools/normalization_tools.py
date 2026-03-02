"""
This module provides functions for normalization, transformation, and 
preprocessing of RNA-seq count data. It includes methods to calculate 
FPKM and TPM, apply log-transformation and row-wise Z-score scaling, 
normalize counts by library size (CPM), and perform DESeq2-based 
normalization using PyDESeq2. Additionally, it provides tools to construct 
DESeq2-compatible metadata tables for downstream analyses. These functions 
preserve non-count metadata columns and are designed to integrate 
seamlessly into reproducible RNA-seq pipelines, supporting exploratory 
data analysis, quality control, and preparation for differential expression 
or downstream modeling.
"""
# ========================================
# DEPENDENCIES
# ========================================
# Standard libraries
import warnings

# Data libraries
import pandas as pd
import numpy as np

# PyDESeq2
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

# Type hints
from typing import Optional, Sequence, Tuple, Union

def calculate_fpkm(
    counts_df: pd.DataFrame,
    gene_lengths: Union[pd.Series, pd.DataFrame],
    count_columns: Sequence[str] | None = None,
    inplace: bool = False,
) -> pd.DataFrame:

    """
    Calculate FPKM (Fragments Per Kilobase per Million) from raw count data.

    This function normalizes raw RNA-seq count data to FPKM values,
    taking into account the length of each gene and the total counts per sample.
    Non-count metadata columns are preserved in the output.

    Parameters
    ----------
    counts_df : pd.DataFrame
        DataFrame containing raw count data. Rows correspond to genes and
        columns correspond to samples or conditions. Non-count metadata
        columns can be included; they will be preserved.
    gene_lengths : pd.Series or single-column pd.DataFrame
        Gene lengths in base pairs. The index must match the counts_df index.
        If a DataFrame is provided, it must contain exactly one column.
    count_columns : Sequence[str], optional, default=None
        List of column names in counts_df that contain count data. 
        If None, all columns are assumed to be counts.
    inplace : bool, default=False
        If True, modifies counts_df in place; otherwise, a copy of counts_df
        is created and returned. Note: even with inplace=True, the function
        returns the modified DataFrame for convenience.

    Returns
    -------
    pd.DataFrame
        DataFrame of the same shape as counts_df, with FPKM-normalized values
        replacing the specified count columns. Non-count columns are preserved.

    Raises
    ------
    TypeError
        If counts_df is not a DataFrame, or gene_lengths is not a Series or single-column DataFrame.
    ValueError
        If counts_df is empty, count_columns are missing from counts_df, 
        gene_lengths contains non-positive values, or total counts per sample are zero.

    Notes
    -----
    - FPKM is calculated as: FPKM = (counts / gene_length) * 1e9 / total_counts
      where gene_length is in base pairs and total_counts is the sum of counts per sample.
    - The function explicitly casts the result to float64 to avoid FutureWarnings
      from pandas when performing arithmetic operations.
    - The `inplace` parameter does not prevent the function from returning the DataFrame;
      it only determines whether the original counts_df is modified or a copy is used.

    Examples
    --------
    >>> import pandas as pd
    >>> counts = pd.DataFrame({'sample1':[100,200], 'sample2':[150,300]}, index=['geneA','geneB'])
    >>> lengths = pd.Series({'geneA':1000, 'geneB':2000})
    >>> calculate_fpkm(counts, lengths)
           sample1    sample2
    geneA  500000.0  500000.0
    geneB  500000.0  500000.0
    """

    # ---------------- Input validation ----------------
    if not isinstance(counts_df, pd.DataFrame):
        raise TypeError("counts_df must be a pandas DataFrame.")

    if counts_df.empty:
        raise ValueError("counts_df is empty.")

    df = counts_df if inplace else counts_df.copy()

    # ---------------- Select count columns ----------------
    if count_columns is None:
        count_columns = df.columns.tolist()

    if not all(isinstance(col, str) for col in count_columns):
        raise TypeError("count_columns must contain strings.")

    missing_cols = set(count_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"The following count_columns are missing: {missing_cols}"
        )

    counts_only = df.loc[:, count_columns]

    # ---------------- Gene lengths validation ----------------
    if not isinstance(gene_lengths, (pd.Series, pd.DataFrame)):
        raise TypeError("gene_lengths must be a pandas Series or DataFrame.")

    if isinstance(gene_lengths, pd.DataFrame):
        if gene_lengths.shape[1] != 1:
            raise ValueError(
                "gene_lengths DataFrame must contain exactly one column."
            )
        gene_lengths = gene_lengths.iloc[:, 0]

    if not counts_only.index.equals(gene_lengths.index):
        raise ValueError(
            "gene_lengths index must match counts_df index."
        )

    if (gene_lengths <= 0).any():
        raise ValueError("gene_lengths must be positive values.")

    total_counts = counts_only.sum(axis=0)

    if (total_counts == 0).any():
        raise ValueError(
            "At least one sample has total counts equal to zero."
        )

    # ---------------- FPKM calculation ----------------
    fpkm_values = (
        counts_only
        .div(gene_lengths, axis=0)
        .mul(1e9)
        .div(total_counts, axis=1)
    )

    # Ensure float dtype explicitly (prevents pandas FutureWarning)
    fpkm_values = fpkm_values.astype("float64")

    # ---------------- Replace count columns ----------------
    df[count_columns] = fpkm_values

    return df



def calculate_tpm(
    counts_df: pd.DataFrame,
    gene_lengths: Union[pd.Series, pd.DataFrame],
    count_columns: Sequence[str] | None = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Calculate TPM (Transcripts Per Million) and replace count columns
    in the original DataFrame while preserving metadata columns.

    TPM normalization accounts for gene length and total counts per sample,
    allowing comparison of relative transcript abundance across genes.

    Parameters
    ----------
    counts_df : pd.DataFrame
        DataFrame containing raw count data. Rows correspond to genes and
        columns correspond to samples. Non-count metadata columns are preserved.
    gene_lengths : pd.Series or single-column pd.DataFrame
        Gene lengths in base pairs. Index must match counts_df index. If a 
        DataFrame is provided, it must contain exactly one column.
    count_columns : Sequence[str], optional
        Names of columns to normalize. If None, all columns are assumed
        to contain count data.
    inplace : bool, default False
        If True, modifies counts_df in place; otherwise, returns a copy.

    Returns
    -------
    pd.DataFrame
        DataFrame with TPM-normalized values replacing the specified count
        columns. Metadata columns are preserved.

    Raises
    ------
    TypeError
        If counts_df is not a DataFrame or gene_lengths is not a Series or single-column DataFrame.
    ValueError
        If counts_df is empty, gene_lengths contains non-positive values,
        specified count_columns are missing, or indices do not match.

    Notes
    -----
    - TPM is calculated as:
        1. RPK = counts / gene_length
        2. TPM = RPK / sum(RPK) * 1e6 per sample
    - TPM values sum to 1 million per sample and are floats.
    - Explicitly casts to float64 to prevent precision or FutureWarnings.

    Examples
    --------
    >>> counts = pd.DataFrame({
    ...     'gene_name': ['geneA', 'geneB'],
    ...     'sample1':[100, 200],
    ...     'sample2':[150, 300]
    ... }).set_index('gene_name')
    >>> lengths = pd.Series({'geneA':1000, 'geneB':2000})
    >>> calculate_tpm(counts, lengths)
           sample1    sample2
    gene_name                    
    geneA  666666.67  666666.67
    geneB  333333.33  333333.33
    """

    # ---------------- Input validation ----------------
    if not isinstance(counts_df, pd.DataFrame):
        raise TypeError("counts_df must be a pandas DataFrame.")
    if counts_df.empty:
        raise ValueError("counts_df is empty.")

    df = counts_df if inplace else counts_df.copy()

    if count_columns is None:
        count_columns = df.columns.tolist()

    if not all(isinstance(col, str) for col in count_columns):
        raise TypeError("count_columns must be strings.")
    missing_cols = set(count_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"The following count_columns are missing: {missing_cols}")

    counts_only = df.loc[:, count_columns]

    if not isinstance(gene_lengths, (pd.Series, pd.DataFrame)):
        raise TypeError("gene_lengths must be a pandas Series or single-column DataFrame.")
    if isinstance(gene_lengths, pd.DataFrame):
        if gene_lengths.shape[1] != 1:
            raise ValueError("gene_lengths DataFrame must contain exactly one column.")
        gene_lengths = gene_lengths.iloc[:, 0]

    if not counts_only.index.equals(gene_lengths.index):
        raise ValueError("gene_lengths index must match counts_df index.")
    if (gene_lengths <= 0).any():
        raise ValueError("gene_lengths must contain only positive values.")

    # ---------------- TPM calculation ----------------
    rpk = counts_only.div(gene_lengths, axis=0)
    scale_factor = rpk.sum(axis=0) / 1e6
    tpm_values = rpk.div(scale_factor, axis=1).astype("float64")

    # ---------------- Replace count columns ----------------
    df[count_columns] = tpm_values

    return df




def log2_tpm_zscore(
    counts_df: pd.DataFrame,
    gene_lengths: Union[pd.Series, pd.DataFrame],
    count_columns: Sequence[str] | None = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Convert raw counts to TPM, apply log2(TPM + 1), compute row-wise Z-score,
    and return the full DataFrame including non-count metadata columns.

    This function performs a three-step normalization pipeline:
        1. TPM normalization
        2. Log2 transformation with pseudocount (+1)
        3. Z-score standardization per gene (row-wise)

    Parameters
    ----------
    counts_df : pd.DataFrame
        DataFrame containing raw count data (genes as rows, samples as columns)
        and optional metadata columns.
    gene_lengths : pd.Series or single-column pd.DataFrame
        Gene lengths in base pairs. Index must match counts_df index.
    count_columns : Sequence[str], optional
        Columns containing count data. If None, all numeric columns are used.
    inplace : bool, default False
        If True, modifies counts_df in place.

    Returns
    -------
    pd.DataFrame
        DataFrame with Z-scored log2(TPM + 1) values replacing the count columns.
        Non-count metadata columns are preserved.

    Raises
    ------
    TypeError
        If counts_df is not a DataFrame or gene_lengths is not a Series/DataFrame.
    ValueError
        If counts_df is empty, gene_lengths contains non-positive values, or
        at least one gene has zero variance across samples.

    Notes
    -----
    - TPM normalization is performed using `calculate_tpm`, which must be defined
      in the same module or imported.
    - Z-score is calculated per gene (row-wise).
    - Genes with zero variance will raise a ValueError.
    - Non-numeric columns (metadata) are preserved.
    """

    # ---------------- Input validation ----------------
    if not isinstance(counts_df, pd.DataFrame):
        raise TypeError("counts_df must be a pandas DataFrame.")
    if counts_df.empty:
        raise ValueError("counts_df is empty.")

    df = counts_df if inplace else counts_df.copy()

    # ---------------- Select count columns ----------------
    if count_columns is None:
        count_columns = df.select_dtypes(include=np.number).columns.tolist()

    missing_cols = set(count_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"The following count_columns are missing: {missing_cols}")

    counts_only = df.loc[:, count_columns].astype("float64")

    # ---------------- Gene lengths validation ----------------
    if not isinstance(gene_lengths, (pd.Series, pd.DataFrame)):
        raise TypeError("gene_lengths must be a pandas Series or single-column DataFrame.")

    if isinstance(gene_lengths, pd.DataFrame):
        if gene_lengths.shape[1] != 1:
            raise ValueError("gene_lengths DataFrame must contain exactly one column.")
        gene_lengths = gene_lengths.iloc[:, 0]

    if not counts_only.index.equals(gene_lengths.index):
        raise ValueError("gene_lengths index must match counts_df index.")

    if (gene_lengths <= 0).any():
        raise ValueError("gene_lengths must contain positive values.")

    # ---------------- TPM normalization ----------------
    tpm = calculate_tpm(counts_only, gene_lengths)

    # ---------------- Log2 transformation ----------------
    log2_tpm = np.log2(tpm + 1)

    # ---------------- Row-wise Z-score ----------------
    mean_log2_tpm = log2_tpm.mean(axis=1)
    std_log2_tpm = log2_tpm.std(axis=1)

    if (std_log2_tpm == 0).any():
        raise ValueError(
            "At least one gene has zero variance across samples; "
            "Z-score cannot be computed."
        )

    z_scores = (log2_tpm.T - mean_log2_tpm) / std_log2_tpm

    # ---------------- Safe dtype assignment ----------------
    df[count_columns] = df[count_columns].astype(float)
    df.loc[:, count_columns] = z_scores.T.values

    return df



def normalize_library_size(
    counts_df: pd.DataFrame,
    count_columns: Optional[Sequence[str]] = None,
    log_transform: bool = False,
    inplace: bool = False,
) -> pd.DataFrame:
    
    """
    Normalize counts by library size (counts per million, CPM) and optionally
    apply log transformation, returning the full DataFrame including metadata.

    Parameters
    ----------
    counts_df : pd.DataFrame
        DataFrame containing count data (genes as rows, samples as columns)
        and optional metadata columns.
    count_columns : Sequence[str], optional
        Columns containing count data. If None, all numeric columns are used.
    log_transform : bool, default False
        Whether to apply log1p transformation after normalization.
    inplace : bool, default False
        If True, modifies counts_df in place.

    Returns
    -------
    pd.DataFrame
        DataFrame with normalized counts replacing the count columns.
        Metadata columns are preserved.

    Raises
    ------
    TypeError
        If counts_df is not a pandas DataFrame.
    ValueError
        If counts_df is empty, specified columns are missing,
        or any library size equals zero.

    Notes
    -----
    - Normalization method: Counts Per Million (CPM)
    - CPM = counts / library_size * 1e6
    - Log transform uses natural log via numpy.log1p.
    """

    # ---------------- Input validation ----------------
    if not isinstance(counts_df, pd.DataFrame):
        raise TypeError("counts_df must be a pandas DataFrame.")
    if counts_df.empty:
        raise ValueError("counts_df is empty.")

    df = counts_df if inplace else counts_df.copy()

    # ---------------- Column selection ----------------
    if count_columns is None:
        count_columns = df.select_dtypes(include=np.number).columns.tolist()

    missing_cols = set(count_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"The following count_columns are missing: {missing_cols}")

    counts_only = df.loc[:, count_columns].astype(float)

    # ---------------- Library size normalization ----------------
    library_size = counts_only.sum(axis=0)

    if (library_size == 0).any():
        raise ValueError(
            "At least one sample has library size = 0. "
            "Normalization cannot be performed."
        )

    norm_counts = counts_only.div(library_size, axis=1) * 1e6

    # ---------------- Optional log transform ----------------
    if log_transform:
        norm_counts = np.log1p(norm_counts)

    # ---------------- Safe assignment ----------------
    df[count_columns] = norm_counts

    return df



def normalize_deseq2(
    counts_df: pd.DataFrame,
    metadata: pd.DataFrame,
    design: str = "~ condition",
    contrast: Optional[Tuple[str, str, str]] = None,
    gene_id_col: Optional[str] = None,
    run_deseq: bool = False,
    vst: bool = False,
    transpose_auto: bool = True,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    
    """
    Normalize RNA-seq count data using DESeq2 size factor normalization via PyDESeq2.
    Optionally performs differential expression analysis and/or VST transformation.

    This function takes a count matrix and normalizes it using DESeq2 size factors.
    It can also:
      - Run the full DESeq2 pipeline for differential expression analysis.
      - Apply variance-stabilizing transformation (VST) for downstream analyses.
      - Automatically adjust matrix orientation (genes x samples vs samples x genes).

    Parameters
    ----------
    counts_df : pd.DataFrame
        Raw count matrix. Can have genes as rows and samples as columns, or vice versa.
        Must contain only numeric values.
    metadata : pd.DataFrame
        Sample metadata indexed by sample names. Must align with rows of `counts_df`
        after automatic transposition if `transpose_auto=True`.
    design : str, default="~ condition"
        Experimental design formula for DESeq2. Examples: "~ condition", "~ condition + batch".
    contrast : tuple of str, optional
        Contrast for differential expression analysis. Required if `run_deseq=True`.
        Format: (factor, level_test, level_control), e.g., ('condition','treated','control').
    gene_id_col : str, optional
        Column name containing gene identifiers. If provided, this column is set as the index of `counts_df`.
    run_deseq : bool, default=False
        Whether to run the full DESeq2 pipeline to obtain differential expression results.
    vst : bool, default=False
        If True, applies variance-stabilizing transformation (VST) to the normalized counts.
    transpose_auto : bool, default=True
        If True, automatically transposes the matrix when the number of rows > number of columns
        (assuming genes are rows).

    Returns
    -------
    pd.DataFrame
        Normalized count matrix or VST-transformed matrix if `run_deseq=False`.

    tuple of pd.DataFrame
        `(normalized_df, results_df)` if `run_deseq=True`.
        - `normalized_df` : normalized or VST-transformed counts.
        - `results_df` : DataFrame with DESeq2 differential expression results.

    Raises
    ------
    TypeError
        If `counts_df` or `metadata` are not pandas DataFrames.
    ValueError
        If `counts_df` is empty, if metadata indices do not match count rows after transposition,
        if `contrast` is None when `run_deseq=True`, or if counts are non-numeric.
    RuntimeError
        If no normalized layer is found in the DESeqDataSet object.

    Notes
    -----
    - DESeq2 warnings are automatically suppressed inside the function.
    - The function internally copies `counts_df` to avoid modifying the original object.
    - Sample names in `metadata` must exactly match the sample names in `counts_df`
      (after transposition if applicable).
    - If `vst=True` and `run_deseq=True`, `normalized_df` will contain the VST matrix,
      and `results_df` will contain differential expression results.
    """

    # ---------- validation ----------
    if not isinstance(counts_df, pd.DataFrame):
        raise TypeError("counts_df must be a pandas DataFrame.")
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame.")
    if counts_df.empty:
        raise ValueError("counts_df is empty.")

    df = counts_df.copy()

    # ---------- gene id column ----------
    if gene_id_col is not None:
        if gene_id_col not in df.columns:
            raise ValueError(f"{gene_id_col} not found in counts_df.")
        df = df.set_index(gene_id_col)

    # ---------- ensure string indices ----------
    df.index = df.index.astype(str)
    metadata.index = metadata.index.astype(str)

    # ---------- orientation ----------
    if transpose_auto and df.shape[0] > df.shape[1]:
        df = df.T

    # ---------- alignment ----------
    if not df.index.equals(metadata.index):
        raise ValueError(
            "Metadata index must match sample names "
            "(counts rows after orientation)."
        )

    # ---------- numeric check ----------
    if not np.issubdtype(df.values.dtype, np.number):
        raise ValueError("Counts must be numeric.")

    # ---------- suppress warnings ----------
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    # ---------- create dataset ----------
    dds = DeseqDataSet(
        counts=df,
        metadata=metadata,
        design=design,
        refit_cooks=True,
    )

    # ---------- normalization ----------
    dds.fit_size_factors()

    # ---------- extract normalized counts ----------
    layer_keys = list(dds.layers.keys())
    if "normed_counts" in layer_keys:
        norm = dds.layers["normed_counts"]
    elif "normalized_counts" in layer_keys:
        norm = dds.layers["normalized_counts"]
    else:
        raise RuntimeError(
            f"No normalized layer found. Available layers: {layer_keys}"
        )

    normalized_df = pd.DataFrame(
        norm,
        index=dds.obs_names,
        columns=dds.var_names
    )

    # ---------- VST ----------
    if vst:
        dds.vst_fit()
        vst_mat = dds.vst_transform()
        normalized_df = pd.DataFrame(
            vst_mat,
            index=dds.obs_names,
            columns=dds.var_names
        )

    # ---------- return only normalized ----------
    if not run_deseq:
        return normalized_df

    # ---------- DESeq2 full pipeline ----------
    if contrast is None:
        raise ValueError(
            "contrast must be provided when run_deseq=True. "
            "Example: ('condition','treated','control')"
        )

    dds.deseq2()
    stats = DeseqStats(dds, contrast=contrast)
    stats.summary()

    return normalized_df, stats.results_df




def build_metadata(
    sample_names: Sequence[str],
    condition_labels: Sequence[str],
    condition_name: str = "condition"
) -> pd.DataFrame:
    
    """
    Build a DESeq2-compatible metadata DataFrame for RNA-seq analysis.

    This function constructs a metadata table with sample names as the index and
    a single column specifying experimental conditions. The resulting DataFrame
    is suitable for use in DESeq2 or PyDESeq2 analyses.

    Parameters
    ----------
    sample_names : Sequence[str]
        List or sequence of sample names. Must be unique and non-empty.
    condition_labels : Sequence[str]
        List or sequence of experimental condition labels corresponding to each sample.
        Must have the same length as `sample_names`.
    condition_name : str, default="condition"
        Name of the column representing the condition variable in the metadata table.

    Returns
    -------
    pd.DataFrame
        Metadata DataFrame indexed by sample names with one column for the condition.
        Example:
            condition
        sample1  treated
        sample2  control
        sample3  treated

    Raises
    ------
    ValueError
        - If `sample_names` is empty.
        - If lengths of `sample_names` and `condition_labels` do not match.
        - If `sample_names` contains duplicates.

    Notes
    -----
    - The returned DataFrame index (sample names) must exactly match the row names
      of the count matrix used in downstream DESeq2 analysis.
    - This function only supports a single experimental factor. For more complex
      designs (e.g., batch effects), users should manually construct the metadata
      table with additional columns.
    """

    # ---------- validation ----------
    if len(sample_names) == 0:
        raise ValueError("sample_names is empty.")
    if len(sample_names) != len(condition_labels):
        raise ValueError("sample_names and condition_labels must have same length.")
    if len(set(sample_names)) != len(sample_names):
        raise ValueError("sample_names contains duplicates.")

    metadata = pd.DataFrame(
        {condition_name: list(condition_labels)},
        index=list(sample_names)
    )

    return metadata

