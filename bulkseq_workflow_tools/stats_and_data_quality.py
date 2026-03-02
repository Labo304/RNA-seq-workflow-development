"""
This module provides a set of functions for exploring, diagnosing, and handling 
data quality in pandas DataFrames, particularly suited for RNA-Seq or replicate-based 
experimental datasets. It includes tools for:

- Structured exploration of the DataFrame, including numeric and categorical 
  summaries, column metadata, and duplicate detection.
- Identification and visualization of missing values via bar plots, pie charts, 
  heatmaps, and missing value matrices.
- Advanced exploration of missing data patterns to guide imputation, including 
  histograms, correlation analysis, and PCA on complete cases.
- Handling missing values based on experimental replicate groups, with filtering 
  according to minimum data presence and imputation options such as mean, median, 
  mode, zero, or KNN.

Designed to integrate into data preprocessing pipelines, this module facilitates 
cleaning, quality assessment, and preparation of datasets for downstream analysis 
in a reproducible and flexible manner.
"""
# ========================================
# DEPENDENCIES
# ========================================
# Standard libraries
from pathlib import Path
from collections.abc import Iterable
from typing import Any, Dict, List, Optional, Tuple

# Data libraries
import pandas as pd
import numpy as np
import missingno as msno

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning / Statistics
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer

def explore_dataframe(
    df: pd.DataFrame,
    drop_columns: Iterable | None = None,
    preview_rows: int = 5,
    mode: str = "dict"
) -> dict[str, Any] | pd.DataFrame:
    """
    Perform a structured exploratory analysis of a pandas DataFrame.
    
    This function inspects dataset structure, summarizes variable types,
    generates descriptive statistics, and optionally removes selected columns.
    It can return either a structured dictionary of results or a consolidated
    report table for auditing and diagnostics.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset to analyze.
    drop_columns : iterable of str or None, default=None
        Column names to remove from the DataFrame before returning results.
    preview_rows : int, default=5
        Number of rows to include in the preview table.
    mode : {"dict", "report"}, default="dict"
        Output format:
    
        - "dict": returns structured analysis outputs
        - "report": returns a column-level diagnostic summary DataFrame
    
    Returns
    -------
    dict or pandas.DataFrame
    
        If mode="dict", returns a dictionary containing:
            shape : tuple
                Dataset dimensions (rows, columns).
            info : pandas.DataFrame
                Column metadata summary.
            preview : pandas.DataFrame
                First rows of dataset.
            numeric_summary : pandas.DataFrame
                Summary statistics for numeric columns.
            categorical_summary : dict[str, pandas.DataFrame]
                Value counts for categorical variables.
            dropped_columns : list
                Columns removed.
            data : pandas.DataFrame
                Processed dataset.
    
        If mode="report", returns:
            pandas.DataFrame
                Table summarizing dataset diagnostics for each column.
    
    Raises
    ------
    TypeError
        If df is not a pandas DataFrame or drop_columns is not iterable.
    ValueError
        If mode is not "dict" or "report".
    
    Notes
    -----
    This function is intended for exploratory data analysis workflows and
    data quality inspection steps. It does not modify the original DataFrame
    in place.
    
    Examples
    --------
    >>> res = explore_dataframe(df)
    >>> res["info"]
    
    >>> report = explore_dataframe(df, mode="report")
    >>> report.head()
    """

    # =========================
    # Validation
    # =========================
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if drop_columns is not None and not isinstance(drop_columns, Iterable):
        raise TypeError("drop_columns must be iterable or None")

    if mode not in {"dict", "report"}:
        raise ValueError("mode must be 'dict' or 'report'")

    # =========================
    # Shape
    # =========================
    shape = df.shape

    # =========================
    # Info table
    # =========================
    info_df = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.values,
        "non_null": df.notnull().sum().values,
        "nulls": df.isnull().sum().values,
        "null_%": (df.isnull().mean() * 100).round(2).values,
        "unique": df.nunique().values
    })

    # =========================
    # Preview
    # =========================
    preview = df.head(preview_rows)

    # =========================
    # Numeric summary
    # =========================
    numeric_summary = df.describe()

    # =========================
    # Categorical distributions
    # =========================
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    categorical_summary = {
        col: df[col].value_counts().to_frame("count")
        for col in cat_cols
    }

    # =========================
    # Drop columns
    # =========================
    dropped = []
    if drop_columns:
        dropped = list(drop_columns)
        df = df.drop(columns=dropped, errors="ignore")

    # =========================
    # Return modes
    # =========================
    if mode == "dict":
        return {
            "shape": shape,
            "info": info_df,
            "preview": preview,
            "numeric_summary": numeric_summary,
            "categorical_summary": categorical_summary,
            "dropped_columns": dropped,
            "data": df
        }

    # =========================
    # REPORT MODE
    # =========================
    report = info_df.copy()
    report["dataset_rows"] = shape[0]
    report["dataset_cols"] = shape[1]
    report["dropped"] = report["column"].isin(dropped)

    return report


def check_duplicates(
    df: pd.DataFrame, 
    drop_duplicate_rows=True,
    drop_duplicate_columns=True) -> tuple[pd.DataFrame, dict]:
    
    """
    Detect and optionally remove duplicate rows and columns from a DataFrame.
    
    This function evaluates the DataFrame for duplicate rows and columns 
    (by values, including NaN) and optionally removes them. It returns a 
    cleaned DataFrame along with a dictionary of statistics for reporting 
    or logging purposes.

    Dependencies
    ------------
    - pandas (import as pd)

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame to check for duplicates.
    drop_duplicate_rows : bool, default=True
        If True, duplicate rows will be removed.
    drop_duplicate_columns : bool, default=True
        If True, duplicate columns (by values) will be removed.

    Returns
    -------
    tuple
        - pandas.DataFrame: DataFrame with duplicates optionally removed.
        - dict: Dictionary containing statistics:
            - 'duplicate_rows': number of duplicate rows detected
            - 'duplicate_rows_pct': percentage of duplicate rows
            - 'duplicate_columns': number of duplicate columns detected
            - 'duplicate_columns_pct': percentage of duplicate columns

    Raises
    ------
    TypeError
        If the input `df` is not a pandas DataFrame.

    Notes
    -----
    - Duplicate columns are detected by comparing the values of each column,
      including NaN values. Columns with identical values (and same NaN positions)
      are considered duplicates.
    - The function keeps the first occurrence of each duplicate row or column.
    - It prints informative messages about the number of duplicates detected 
      and the shape of the resulting DataFrame.
    - Can be used as a preprocessing step before downstream analysis, especially
      for datasets with repeated measurements or export artifacts.

    Examples
    --------
    >>> cleaned_df, stats = check_duplicates(raw_df)
    >>> cleaned_df, stats = check_duplicates(raw_df, drop_duplicate_rows=False)
    >>> print(stats['duplicate_columns_pct'])
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    n_rows_original = df.shape[0]
    n_cols_original = df.shape[1]
    stats = {}

    # -------------------------
    # Duplicate rows
    # -------------------------
    duplicate_rows = df.duplicated().sum()
    stats['duplicate_rows'] = duplicate_rows
    stats['duplicate_rows_pct'] = duplicate_rows / n_rows_original * 100
    if duplicate_rows > 0:
        print(f"Duplicate rows detected: {duplicate_rows} ({stats['duplicate_rows_pct']:.2f}%)")
        if drop_duplicate_rows:
            df = df.drop_duplicates()
            print("Duplicate rows removed.")
    else:
        print("No duplicate rows detected.")

    # -------------------------
    # Duplicate columns (por valores)
    # -------------------------
    cols_tuples = df.apply(lambda x: tuple(x), axis=0)
    duplicate_columns_mask = cols_tuples.duplicated()
    duplicate_columns = duplicate_columns_mask.sum()
    stats['duplicate_columns'] = duplicate_columns
    stats['duplicate_columns_pct'] = duplicate_columns / n_cols_original * 100
    if duplicate_columns > 0:
        print(f"Duplicate columns detected: {duplicate_columns} ({stats['duplicate_columns_pct']:.2f}%)")
        if drop_duplicate_columns:
            df = df.loc[:, ~duplicate_columns_mask]
            print("Duplicate columns removed.")
    else:
        print("No duplicate columns detected.")

    print(f"Shape after removing duplicates: {df.shape[0]} rows x {df.shape[1]} columns")
    return df, stats



def check_missing_values(df: pd.DataFrame) -> dict:
    """
    Evaluate missing values in a DataFrame and return detailed statistics.

    This function calculates the total number of missing cells, 
    the number of rows and columns containing at least one missing value,
    and the percentage of missing data. It also prints a summary 
    to the console.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame to assess for missing values.

    Returns
    -------
    dict
        Dictionary with the following keys:
        - 'missing_cells': total number of missing cells.
        - 'missing_rows': number of rows with at least one missing value.
        - 'missing_cols': number of columns with at least one missing value.
        - 'missing_pct': percentage of missing cells in the DataFrame.

    Raises
    ------
    TypeError
        If `df` is not a pandas DataFrame.
    ValueError
        If `df` is empty (no rows or columns).

    Notes
    -----
    - Prints a summary of missing values per column if any are found.
    - Can be used to monitor data quality in preprocessing pipelines.

    Examples
    --------
    >>> stats = check_missing_values(df_counts)
    >>> stats['missing_pct']
    12.5
    """
    # =========================
    # Input validation
    # =========================
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # =========================
    # Compute missing values
    # =========================
    stats = {}
    missing_per_col = df.isnull().sum()
    total_missing = missing_per_col.sum()
    missing_rows = df.isnull().any(axis=1).sum()
    missing_cols = (missing_per_col > 0).sum()

    stats['missing_cells'] = total_missing
    stats['missing_rows'] = missing_rows
    stats['missing_cols'] = missing_cols
    stats['missing_pct'] = total_missing / (df.shape[0] * df.shape[1]) * 100

    # =========================
    # Print summary
    # =========================
    if total_missing > 0:
        print(f"\nMissing values detected: {total_missing} cells ({stats['missing_pct']:.2f}%)")
        print(f"Rows with at least one missing value: {missing_rows}")
        print(f"Columns with at least one missing value: {missing_cols}")
        print("\nMissing values per column:")
        print(missing_per_col[missing_per_col > 0])
    else:
        print("No missing values detected.")

    return stats


def visualize_missing_values(
    df: pd.DataFrame,
    show_bar_absolute: bool = True,
    show_bar_percentage: bool = True,
    show_pie: bool = True,
    show_heatmap: bool = True,
    show_labels_bar: bool = True,
    save_figs: str | None = None
) -> dict:
    """
    Visualize missing values in a pandas DataFrame with flexible options:
    1. Bar plot showing the number of missing values per column (absolute count).
    2. Bar plot showing the percentage of missing values per column.
    3. Pie chart showing the proportion of missing vs non-missing values.
    4. Heatmap indicating the location of missing values.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame to analyze for missing values.
    show_bar_absolute : bool, default True
        Whether to display the absolute count bar plot.
    show_bar_percentage : bool, default True
        Whether to display the percentage bar plot.
    show_pie : bool, default True
        Whether to display the pie chart.
    show_heatmap : bool, default True
        Whether to display the heatmap of missing values.
    show_labels_bar : bool, default True
        Whether to show the value (count or percentage) on top of the bars.
    save_figs : str or None, default None
        Path or prefix to save the plots. If None, plots are not saved.

    Returns
    -------
    dict
        Dictionary containing summary statistics:
        - 'total_missing': total number of missing cells
        - 'total_rows': number of rows in the DataFrame
        - 'total_columns': number of columns in the DataFrame
        - 'missing_per_column': pandas Series with missing counts per column
        - 'missing_pct_per_column': pandas Series with percentage of missing values per column

    Raises
    ------
    TypeError
        If the input is not a pandas DataFrame.
    ValueError
        If the DataFrame is empty.

    Notes
    -----
    - Plots are displayed according to the flags and can optionally be saved.
    - Suppresses warnings related to xtick labels in bar plots.
    """
    # -------------------------
    # Input validation
    # -------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # -------------------------
    # Compute missing values
    # -------------------------
    missing_per_column = df.isnull().sum()
    missing_pct_per_column = missing_per_column / df.shape[0] * 100
    total_missing = missing_per_column.sum()
    total_values = df.size
    total_non_missing = total_values - total_missing

    # -------------------------
    # Helper function to save figures
    # -------------------------
    def maybe_save(fig, filename: str):
        if save_figs:
            save_path = Path(save_figs)
            if save_path.suffix:  # treat as full file
                fig.savefig(save_path)
            else:  # treat as folder or prefix
                Path(save_figs).mkdir(parents=True, exist_ok=True)
                fig.savefig(Path(save_figs) / f"{filename}.png")

    # -------------------------
    # 1. BAR PLOT (absolute)
    # -------------------------
    if show_bar_absolute:
        fig, ax = plt.subplots(figsize=(8, 5))
        bars_abs = ax.bar(missing_per_column.index, missing_per_column, color='salmon')
        ax.set_title('Number of Missing Values per Column')
        ax.set_ylabel('Missing Values (count)')
        ax.set_xlabel('Columns')
        ax.set_xticks(range(len(missing_per_column)))
        ax.set_xticklabels(missing_per_column.index, rotation=45, ha='right')
        if show_labels_bar:
            for bar, val in zip(bars_abs, missing_per_column):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f'{val}', ha='center', va='bottom')
        plt.tight_layout()
        plt.show()
        maybe_save(fig, 'missing_absolute')

    # -------------------------
    # 2. BAR PLOT (percentage)
    # -------------------------
    if show_bar_percentage:
        fig, ax = plt.subplots(figsize=(8, 5))
        bars_pct = ax.bar(missing_pct_per_column.index, missing_pct_per_column, color='skyblue')
        ax.set_title('Percentage of Missing Values per Column')
        ax.set_ylabel('Missing Values (%)')
        ax.set_xlabel('Columns')
        ax.set_ylim(0, 100)
        ax.set_xticks(range(len(missing_pct_per_column)))
        ax.set_xticklabels(missing_pct_per_column.index, rotation=45, ha='right')
        if show_labels_bar:
            for bar, pct in zip(bars_pct, missing_pct_per_column):
                ax.text(bar.get_x() + bar.get_width() / 2, pct + 1, f'{pct:.1f}%', ha='center', va='bottom')
        plt.tight_layout()
        plt.show()
        maybe_save(fig, 'missing_percentage')

    # -------------------------
    # 3. PIE CHART
    # -------------------------
    if show_pie:
        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, _, autotexts = ax.pie(
            [total_non_missing, total_missing],
            labels=['Non-missing', 'Missing'],
            colors=['#4CAF50', '#FF5733'],
            autopct='%.2f%%',
            startangle=90
        )
        ax.legend(wedges, ['Non-missing', 'Missing'], title="Status",
                  loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
        ax.set_title('Proportion of Missing vs Non-missing Values')
        plt.tight_layout()
        plt.show()
        maybe_save(fig, 'missing_pie')

    # -------------------------
    # 4. HEATMAP
    # -------------------------
    if show_heatmap:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df.isnull(), cbar=False, cmap="viridis", ax=ax)
        ax.set_title('Missing Values Heatmap')
        plt.tight_layout()
        plt.show()
        maybe_save(fig, 'missing_heatmap')

    # -------------------------
    # Final message
    # -------------------------
    if total_missing == 0:
        print("✅ All data is complete, no missing values detected.")

    # -------------------------
    # Return summary dictionary
    # -------------------------
    stats = {
        'total_missing': total_missing,
        'total_rows': df.shape[0],
        'total_columns': df.shape[1],
        'missing_per_column': missing_per_column,
        'missing_pct_per_column': missing_pct_per_column
    }

    return stats


def explore_missing_for_imputation(
    df: pd.DataFrame,
    columns_to_plot: Optional[List[str]] = None,
    show_missing_matrix: bool = True,
    show_missing_heatmap: bool = True,
    show_correlation_heatmap: bool = True,
    show_histograms: bool = True,
    show_pca: bool = True,
    pca_n_components: int = 2
) -> None:
    """
    Explore missing values and data patterns to guide imputation decisions in a bulk RNA-Seq DataFrame.

    This function provides multiple visualizations to help select an appropriate method for imputing missing values:
    - Missing value matrix and heatmap to identify clusters of missing data.
    - Correlation heatmap of numeric columns to identify highly correlated features.
    - Histograms of numeric columns to inspect distributions.
    - PCA of numeric columns to visualize global patterns and assess how missing values may affect data structure.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing RNA-Seq data.
    columns_to_plot : list of str, optional
        Subset of columns to plot histograms, correlation heatmap, and PCA. 
        If None, the first 10 columns are used.
    show_missing_matrix : bool, default True
        Whether to display the missing value matrix plot.
    show_missing_heatmap : bool, default True
        Whether to display the missing value heatmap (correlation between NAs).
    show_correlation_heatmap : bool, default True
        Whether to display the correlation heatmap of numeric columns.
    show_histograms : bool, default True
        Whether to display histograms of numeric columns.
    show_pca : bool, default True
        Whether to perform PCA on complete cases of numeric columns and visualize the first two components.
    pca_n_components : int, default 2
        Number of PCA components to compute and visualize.

    Raises
    ------
    TypeError
        If `df` is not a pandas DataFrame.
    ValueError
        If `columns_to_plot` contains columns not in `df`.

    Notes
    -----
    - The function does not modify the input DataFrame.
    - Missing value visualizations help decide whether to use mean, median, mode, zero, or KNN imputation.
    - PCA is computed only on complete cases of numeric columns.
    """
    # -------------------------
    # Input validation
    # -------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input `df` must be a pandas DataFrame.")
    if columns_to_plot is None:
        columns_to_plot = df.columns[:10].tolist()
    else:
        invalid_cols = [col for col in columns_to_plot if col not in df.columns]
        if invalid_cols:
            raise ValueError(f"The following columns are not in the DataFrame: {invalid_cols}")

    # -------------------------
    # 1. Missing value matrix
    # -------------------------
    if show_missing_matrix:
        plt.figure(figsize=(10, 6))
        msno.matrix(df)
        plt.title("Missing Value Matrix")
        plt.show()

    # -------------------------
    # 2. Missing value heatmap (NA correlation)
    # -------------------------
    if show_missing_heatmap:
        plt.figure(figsize=(10, 6))
        msno.heatmap(df)
        plt.title("Missing Value Heatmap (NA Correlation)")
        plt.show()

    # -------------------------
    # 3. Correlation heatmap (numeric columns only)
    # -------------------------
    if show_correlation_heatmap:
        numeric_cols = df[columns_to_plot].select_dtypes(include='number').columns.tolist()
        if len(numeric_cols) == 0:
            print("⚠️ No numeric columns available for correlation heatmap.")
        else:
            plt.figure(figsize=(10, 8))
            corr = df[numeric_cols].corr()
            sns.heatmap(corr, cmap="coolwarm", center=0)
            plt.title("Correlation Heatmap of Numeric Columns")
            plt.show()

    # -------------------------
    # 4. Histograms of numeric columns
    # -------------------------
    if show_histograms:
        numeric_cols = df[columns_to_plot].select_dtypes(include='number').columns.tolist()
        for col in numeric_cols:
            plt.figure(figsize=(6, 4))
            sns.histplot(df[col], kde=True)
            plt.title(f"Distribution of {col}")
            plt.show()

    # -------------------------
    # 5. PCA of numeric columns (complete cases only)
    # -------------------------
    if show_pca:
        numeric_cols = df[columns_to_plot].select_dtypes(include='number').columns.tolist()
        df_complete = df[numeric_cols].dropna()
        if df_complete.shape[0] < 2:
            print("⚠️ Not enough complete cases for PCA.")
        else:
            pca = PCA(n_components=pca_n_components)
            components = pca.fit_transform(df_complete.values)
            plt.figure(figsize=(7, 5))
            plt.scatter(components[:, 0], components[:, 1], alpha=0.7)
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            plt.title("PCA of Complete Cases (Numeric Columns)")
            plt.show()



def handle_missing_values(
    df: pd.DataFrame,
    replicated_groups: List[List[str]],
    imputation_method: Optional[str] = None,
    presence_threshold: float = 0.5,
    filter_mode: str = 'per_group'  # 'per_group' or 'global'
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    
    """
    Handle missing values in a bulk RNA-Seq DataFrame based on experimental replicate groups.

    This function can:
    1. Filter out rows that do not meet the minimum presence of non-missing values per replicate group.
    2. Optionally impute missing values within replicate groups using 'mean', 'median', 'mode', 'zero', or 'knn'.
    3. Apply filtering in two modes: 'per_group' or 'global'.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing RNA-Seq data.
    replicated_groups : list of list of str
        Each sublist contains the column names corresponding to a group of replicates.
    imputation_method : str, optional, default None
        Method to impute missing values within each replicate group. Choices are:
        - 'mean'   : fill NA with row-wise mean within the group
        - 'median' : fill NA with row-wise median within the group
        - 'mode'   : fill NA with row-wise mode within the group
        - 'zero'   : fill NA with 0
        - 'knn'    : KNN imputation using the group values
        If None, no imputation is performed.
    presence_threshold : float, default 0.5
        Minimum proportion of non-missing values required to keep a row.
        Example: 0.5 means at least 50% of replicates must be non-missing.
    filter_mode : str, default 'per_group'
        Filtering mode:
        - 'per_group' : a row is removed if any replicate group fails to meet the threshold
        - 'global'    : a row is removed only if all replicate groups fail the threshold

    Returns
    -------
    tuple
        - pandas.DataFrame : DataFrame with missing values handled according to the specified parameters.
        - dict : Summary statistics per replicate group with keys as joined column names:
            - 'rows_removed'   : int, number of rows removed due to failing the threshold (only for 'per_group')
            - 'values_imputed' : int, number of missing values imputed in this group

    Raises
    ------
    TypeError
        If `df` is not a pandas DataFrame or `replicated_groups` is not a list of lists.
    ValueError
        If `imputation_method` is provided but not one of 'mean', 'median', 'mode', 'zero', 'knn'.
        If `presence_threshold` is not between 0 and 1.
        If `filter_mode` is not 'per_group' or 'global'.

    Notes
    -----
    - The function copies the input DataFrame to avoid modifying the original.
    - Imputation is applied only if `imputation_method` is specified and the replicate group has more than one column.
    - In 'per_group' mode, rows failing the threshold in any group are removed immediately.
    - In 'global' mode, rows are removed only if no group meets the threshold.
    """
    
    # -------------------------
    # Input validation
    # -------------------------
    valid_methods = ['mean', 'median', 'mode', 'zero', 'knn']
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input `df` must be a pandas DataFrame.")
    if not isinstance(replicated_groups, list) or not all(isinstance(g, list) for g in replicated_groups):
        raise TypeError("`replicated_groups` must be a list of lists containing column names.")
    if imputation_method is not None and imputation_method not in valid_methods:
        raise ValueError(f"`imputation_method` must be one of {valid_methods} or None.")
    if not (0 <= presence_threshold <= 1):
        raise ValueError("`presence_threshold` must be a float between 0 and 1.")
    if filter_mode not in ['per_group', 'global']:
        raise ValueError("`filter_mode` must be 'per_group' or 'global'.")

    df = df.copy()
    summary_stats: Dict[str, Dict[str, int]] = {}

    # Global mask
    if filter_mode == 'global':
        mask_keep = pd.Series(False, index=df.index)

    # -------------------------
    # Process each replicate group
    # -------------------------
    for group in replicated_groups:
        num_replicates = len(group)
        min_non_missing = int(num_replicates * presence_threshold)
        rows_before = df.shape[0]

        group_mask = df[group].notnull().sum(axis=1) >= min_non_missing

        if filter_mode == 'per_group':
            df = df[group_mask]
        elif filter_mode == 'global':
            mask_keep = mask_keep | group_mask

        values_imputed = 0
        if imputation_method and num_replicates > 1:  # aplicar imputación solo si hay más de 1 replicado
            if imputation_method == 'mean':
                imputed_df = df[group].apply(lambda row: row.fillna(row.mean()), axis=1)
            elif imputation_method == 'median':
                imputed_df = df[group].apply(lambda row: row.fillna(row.median()), axis=1)
            elif imputation_method == 'mode':
                imputed_df = df[group].apply(lambda row: row.fillna(row.mode()[0] if not row.mode().empty else row), axis=1)
            elif imputation_method == 'zero':
                imputed_df = df[group].fillna(0)
            elif imputation_method == 'knn':
                # KNN imputer por grupo (row-wise) usando sklearn
                imputer = KNNImputer(n_neighbors=min(3, num_replicates))
                imputed_values = imputer.fit_transform(df[group])
                imputed_df = pd.DataFrame(imputed_values, columns=group, index=df.index)

            # Contar valores imputados
            values_imputed = df[group].isnull().sum().sum() - imputed_df.isnull().sum().sum()
            df.loc[:, group] = imputed_df

        summary_stats["_".join(group)] = {
            'rows_removed': rows_before - df.shape[0] if filter_mode == 'per_group' else None,
            'values_imputed': values_imputed
        }

    if filter_mode == 'global':
        df = df[mask_keep]

    return df, summary_stats

