"""
This module provides a comprehensive toolkit for exploratory analysis,
quality control, visualization, and filtering of bulk RNA-seq based data or similar high-throughput experiments. Key features include:

- Total counts calculation per sample, descriptive statistics, and detection 
  of low-count or outlier samples.
- Flexible and publication-ready visualizations, including bar plots, 
  histograms, boxplots, and Q–Q plots, with full control over layout, colors, 
  and figure styling.
- Assessment of data sparsity (zero inflation), normality, and homogeneity of 
  variance across treatment groups.
- Filtering strategies to remove lowly expressed features based on total 
  counts or minimum presence across a specified fraction of samples per treatment.

The modular design allows seamless integration into reproducible data 
processing pipelines, supporting both exploratory data analysis and figure-ready 
outputs for scientific reporting and downstream modeling.
"""

# ========================================
# DEPENDENCIES
# ========================================


# Standard libraries
import math
from pathlib import Path
import warnings

# Data and numerical libraries
import pandas as pd
import numpy as np
from scipy import stats

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# Type hints
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple, Union
from typing import Union, Optional


def calculate_total_counts(
    df: pd.DataFrame,
    count_columns: List[str],
    na_fill_value: Optional[float] = None,
    return_dataframe: bool = False,
    output_sample_column: Optional[str] = None,
    output_total_column: Optional[str] = None,
    keep_index: bool = False,
) -> Union[pd.Series, pd.DataFrame]:
    """
    Calculate total read counts per sample from specified count columns.

    This function sums read counts across selected columns, optionally handling
    missing values and returning the results as either a pandas Series or a
    customizable DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing count data.

    count_columns : list of str
        Columns corresponding to read counts per sample.

    na_fill_value : float, optional
        If provided, missing values in count columns will be replaced before summing.
        If None (default), missing values are ignored (`sum(skipna=True)`).

    return_dataframe : bool, default False
        If True, returns a pandas DataFrame.
        If False, returns a pandas Series indexed by sample names.

    output_sample_column : str or None, optional
        Name of the sample column in the returned DataFrame
        (used only if return_dataframe=True and keep_index=False).
        If None, defaults to "sample".

    output_total_column : str or None, optional
        Name of the total count column in the returned DataFrame.
        If None, defaults to "total_counts".

    keep_index : bool, default False
        If True and return_dataframe=True, keeps sample names as index.
        If False, converts the index into a column and uses a numeric index.

    Returns
    -------
    pd.Series or pd.DataFrame
        - Returns pd.Series if return_dataframe=False.
        - Returns pd.DataFrame if return_dataframe=True.

    Raises
    ------
    TypeError
        If input types are incorrect.

    ValueError
        If specified columns do not exist, are non-numeric,
        or if output column names are duplicated.

    Notes
    -----
    - The input DataFrame is not modified.
    - Designed for bulk RNA-seq workflows after missing-value handling.
    - A warning is issued if missing values are detected.
    - Output format is fully customizable for pipeline integration.
    """

    # ----------------------------------
    # Input validation
    # ----------------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input `df` must be a pandas DataFrame.")

    if not isinstance(count_columns, list) or not all(isinstance(c, str) for c in count_columns):
        raise TypeError("`count_columns` must be a list of strings.")

    invalid_cols = [c for c in count_columns if c not in df.columns]
    if invalid_cols:
        raise ValueError(f"The following columns are not in the DataFrame: {invalid_cols}")

    non_numeric_cols = [c for c in count_columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric_cols:
        raise ValueError(f"The following columns are not numeric: {non_numeric_cols}")

    # ----------------------------------
    # Assign default output names
    # ----------------------------------
    output_sample_column = output_sample_column or "sample"
    output_total_column = output_total_column or "total_counts"

    if not isinstance(output_sample_column, str) or not isinstance(output_total_column, str):
        raise TypeError("Output column names must be strings.")

    if output_sample_column == output_total_column:
        raise ValueError("Output column names must be different.")

    # ----------------------------------
    # Warn if missing values are present
    # ----------------------------------
    n_missing = df[count_columns].isna().sum().sum()
    if n_missing > 0:
        warnings.warn(
            f"Detected {n_missing} missing values in the count columns."
        )

    # ----------------------------------
    # Sum counts per sample
    # ----------------------------------
    if na_fill_value is not None:
        total_counts = df[count_columns].fillna(na_fill_value).sum(axis=0)
    else:
        total_counts = df[count_columns].sum(axis=0, skipna=True)

    # ----------------------------------
    # Return Series (default)
    # ----------------------------------
    if not return_dataframe:
        return total_counts

    # ----------------------------------
    # Construct DataFrame output
    # ----------------------------------
    if keep_index:
        total_counts_df = total_counts.to_frame(name=output_total_column)
        total_counts_df.index.name = output_sample_column
    else:
        total_counts_df = pd.DataFrame({
            output_sample_column: total_counts.index,
            output_total_column: total_counts.values,
        })

    return total_counts_df


def plot_total_counts(
    total_counts: Union[pd.Series, pd.DataFrame],
    sample_column: Optional[str] = None,
    value_column: Optional[str] = None,
    title: Optional[str] = "Total Counts per Sample",
    xlabel: Optional[str] = "Sample",
    ylabel: Optional[str] = "Total Counts",
    figsize: tuple = (10, 6),
    color: str = "skyblue",
    rotate_xticks: int = 45,
    show_values: bool = True,
    value_format: str = "{:.0f}",
    style: str = "whitegrid"
):
    """
    Barplot of total counts per sample.

    Generates a barplot showing total counts for each sample. Accepts either
    a pandas Series or DataFrame output from `calculate_total_counts`. Automatically
    handles label rotation, bar values, and figure styling.

    Parameters
    ----------
    total_counts : pd.Series or pd.DataFrame
        Total counts per sample, as returned by `calculate_total_counts`.
        - If Series: index is interpreted as sample names, values as counts.
        - If DataFrame: must provide `sample_column` and `value_column`.

    sample_column : str, optional
        Name of the sample column if `total_counts` is a DataFrame.

    value_column : str, optional
        Name of the total counts column if `total_counts` is a DataFrame.

    title : str, default "Total Counts per Sample"
        Plot title.

    xlabel : str, default "Sample"
        Label for the x-axis.

    ylabel : str, default "Total Counts"
        Label for the y-axis.

    figsize : tuple, default (10, 6)
        Figure size in inches (width, height).

    color : str, default "skyblue"
        Color of the bars.

    rotate_xticks : int, default 45
        Rotation angle for sample labels on the x-axis.

    show_values : bool, default True
        Whether to display total counts on top of bars.

    value_format : str, default "{:.0f}"
        Format string for the bar values.

    style : str, default "whitegrid"
        Seaborn style to apply to the figure.

    Raises
    ------
    ValueError
        If `total_counts` is a DataFrame and `sample_column` or `value_column` is not provided.

    TypeError
        If `total_counts` is not a pandas Series or DataFrame.

    Returns
    -------
    None
        Displays the barplot using matplotlib.

    Notes
    -----
    - Works seamlessly with output from `calculate_total_counts`.
    - Handles both Series and DataFrame inputs.
    - Fixes matplotlib ticklabel warnings by explicitly setting x-ticks.
    """

    sns.set_style(style)

    # ----------------------------------
    # Convert Series to DataFrame if needed
    # ----------------------------------
    if isinstance(total_counts, pd.Series):
        plot_df = total_counts.reset_index()
        plot_df.columns = ["sample", "total_counts"]
    elif isinstance(total_counts, pd.DataFrame):
        if sample_column is None or value_column is None:
            raise ValueError("For DataFrame input, you must provide sample_column and value_column")
        plot_df = total_counts[[sample_column, value_column]].copy()
        plot_df.columns = ["sample", "total_counts"]
    else:
        raise TypeError("total_counts must be a pandas Series or DataFrame")

    # ----------------------------------
    # Plot
    # ----------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(plot_df["sample"], plot_df["total_counts"], color=color)

    # -------------------------
    # Fix for UserWarning
    # -------------------------
    ax.set_xticks(range(len(plot_df)))  # fijar ticks
    ax.set_xticklabels(plot_df["sample"], rotation=rotate_xticks, ha="right")

    # Labels
    ax.set_title(title, fontsize=14, weight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    # Show values on top of bars
    if show_values:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2,
                height,
                value_format.format(height),
                ha="center",
                va="bottom",
                fontsize=10
            )

    plt.tight_layout()
    plt.show()




def descriptive_statistics(
    total_counts: Union[pd.Series, pd.DataFrame],
    return_dataframe: bool = False,
    print_stats: bool = True,
    value_column: Optional[str] = None,
) -> Union[pd.Series, pd.DataFrame]:
    """
    Compute descriptive statistics for total read counts per sample.

    This function calculates standard descriptive statistics using
    `pandas.Series.describe()` and optionally returns the results
    as a single-row DataFrame.

    Parameters
    ----------
    total_counts : pd.Series or pd.DataFrame
        Total read counts per sample.

        - If a Series is provided, it must be numeric.
        - If a DataFrame is provided:
            * If `value_column` is specified, that column will be used.
            * If `value_column` is None, the function will attempt to
              automatically detect a single numeric column.

    return_dataframe : bool, default False
        If True, returns the statistics as a single-row DataFrame.
        If False, returns a pandas Series.

    print_stats : bool, default True
        If True, prints the statistics using Jupyter's rich display format.

    value_column : str or None, optional
        Name of the numeric column containing total counts if
        `total_counts` is a DataFrame.
        If None, the function automatically detects a single numeric column.

    Returns
    -------
    pd.Series or pd.DataFrame
        Descriptive statistics including:
        count, mean, std, min, 25%, 50%, 75%, max.

        - Returns pd.Series if return_dataframe=False.
        - Returns single-row pd.DataFrame if return_dataframe=True.

    Raises
    ------
    TypeError
        If the input is not a pandas Series or DataFrame.

    ValueError
        If no numeric column is found, multiple numeric columns exist
        without specifying `value_column`, or if the selected column
        is non-numeric or empty.

    Notes
    -----
    Designed for flexible integration with `calculate_total_counts`
    and other bulk RNA-seq pipeline outputs with customizable
    column names.
    """

    # ----------------------------------
    # Input validation
    # ----------------------------------

    if isinstance(total_counts, pd.Series):
        if not pd.api.types.is_numeric_dtype(total_counts):
            raise ValueError("Input Series must be numeric.")
        data_series = total_counts

    elif isinstance(total_counts, pd.DataFrame):

        if value_column is not None:
            if not isinstance(value_column, str):
                raise TypeError("`value_column` must be a string or None.")
            if value_column not in total_counts.columns:
                raise ValueError(
                    f"Column '{value_column}' not found in DataFrame."
                )
            if not pd.api.types.is_numeric_dtype(total_counts[value_column]):
                raise ValueError(
                    f"Column '{value_column}' must be numeric."
                )
            data_series = total_counts[value_column]

        else:
            numeric_cols = total_counts.select_dtypes(include="number").columns

            if len(numeric_cols) == 0:
                raise ValueError("No numeric columns found in DataFrame.")

            if len(numeric_cols) > 1:
                raise ValueError(
                    "Multiple numeric columns detected. "
                    "Specify `value_column` explicitly."
                )

            data_series = total_counts[numeric_cols[0]]

    else:
        raise TypeError(
            "Input `total_counts` must be a pandas Series or DataFrame."
        )

    if data_series.empty:
        raise ValueError("Input data is empty.")

    # ----------------------------------
    # Compute statistics
    # ----------------------------------
    stats_series = data_series.describe()
    stats_df = stats_series.to_frame().T

    # ----------------------------------
    # Display statistics
    # ----------------------------------
    if print_stats:
        print("\n📊 Descriptive statistics for total read counts per sample:\n")

        if return_dataframe:
            display(stats_df)
        else:
            display(stats_series)

    # ----------------------------------
    # Return output
    # ----------------------------------
    return stats_df if return_dataframe else stats_series


def visualize_counts_bplot(
    # ======================================
    # Data
    # ======================================
    total_counts: Union[pd.Series, pd.DataFrame, list, np.ndarray],
    value_column: Optional[str] = None,

    # ======================================
    # Figure
    # ======================================
    figsize: tuple = (8, 5),
    dpi: int = 100,
    show_plot: bool = True,
    save_path: Optional[str] = None,
    constrained_layout: bool = True,

    # ======================================
    # Boxplot — Box
    # ======================================
    box_color: str = "#4C72B0",
    box_alpha: float = 1.0,
    box_linewidth: float = 1.5,
    box_width: float = 0.4,
    show_box_median: bool = False,
    box_median_color: str = "orange",
    box_median_linewidth: float = 1.2,

    # ======================================
    # Boxplot — Whiskers
    # ======================================
    whisker_length: Union[float, tuple] = 1.5,
    whisker_linewidth: float = 1.5,

    # ======================================
    # Outliers
    # ======================================
    show_fliers: bool = True,
    flier_color: str = "black",
    flier_size: float = 5,

    # ======================================
    # Statistical Reference Lines
    # ======================================
    show_mean: bool = False,
    show_median: bool = False,
    show_mode: bool = False,
    mean_color: str = "red",
    median_color: str = "black",
    mode_color: str = "green",
    stat_linewidth: float = 1.5,

    # ======================================
    # Legend
    # ======================================
    show_legend: bool = True,
    legend_title: Optional[str] = None,
    legend_title_fontsize: int = 11,
    legend_title_fontweight: str = "bold",
    legend_title_fontstyle: str = "normal",
    legend_fontsize: int = 10,
    legend_fontweight: str = "normal",
    legend_fontstyle: str = "normal",
    legend_frame: bool = True,
    legend_edgecolor: str = "black",
    legend_linewidth: float = 1,
    legend_facecolor: str = "white",
    legend_alpha: float = 1,
    legend_location: str = "best",

    # ======================================
    # Title
    # ======================================
    show_title: bool = True,
    title: Optional[str] = None,
    title_fontsize: int = 14,
    title_fontweight: str = "bold",
    title_fontstyle: str = "normal",
    title_pad: float = 6,
    title_y: Optional[float] = None,

    # ======================================
    # X Label
    # ======================================
    show_xlabel: bool = True,
    xlabel: Optional[str] = None,
    xlabel_fontsize: int = 12,
    xlabel_fontweight: str = "normal",
    xlabel_fontstyle: str = "normal",

    # ======================================
    # Ticks
    # ======================================
    show_xticks: bool = True,
    show_yticks: bool = False,
    xtick_labelsize: int = 10,
    ytick_labelsize: int = 10,
    tick_length: float = 5,
    tick_width: float = 1,
    xtick_pad: float = 3,
    ytick_pad: float = 3,

    # ======================================
    # Axis Scaling
    # ======================================
    y_margin: float = 0.15,
    custom_ylim: Optional[tuple] = None,

    # ======================================
    # Grid
    # ======================================
    show_grid: bool = False,
    grid_axis: str = "x",
    grid_linestyle: str = "--",
    grid_alpha: float = 0.6,

    # ======================================
    # Spines
    # ======================================
    show_top_spine: bool = False,
    show_right_spine: bool = False,
    show_left_spine: bool = False,
    show_bottom_spine: bool = True,
    xaxis_position: float = 0
):
    """
    Create a fully customizable, publication-grade horizontal boxplot for total read count distributions.
    
    This function is designed for scientific visualization workflows requiring strict control
    over layout, styling, statistical annotations, and reproducibility. It supports multiple
    input data formats and exposes granular graphical parameters suitable for RNA-seq QC,
    exploratory analysis, or figure-ready outputs.
    
    ────────────────────────────────────────
    Parameters
    ────────────────────────────────────────
    
    DATA
    ----
    total_counts : pandas.Series, pandas.DataFrame, list, or numpy.ndarray
        Numeric values representing total counts per sample.
    
    value_column : str, optional
        Column name to visualize if `total_counts` is a DataFrame.
        If None, the function expects exactly one numeric column.
    
    FIGURE
    ------
    figsize : tuple of float, default=(8,5)
        Figure size in inches.
    
    dpi : int, default=100
        Figure resolution.
    
    show_plot : bool, default=True
        Whether to display the figure.
    
    save_path : str or None, default=None
        File path where the figure will be saved. If None, figure is not saved.
    
    constrained_layout : bool, default=True
        Use Matplotlib constrained layout engine for automatic spacing.
    
    BOXPLOT — BOX
    -------------
    box_color : str, default="#4C72B0"
        Fill color of the box.
    
    box_alpha : float, default=1.0
        Transparency of box fill (0 = fully transparent, 1 = opaque).
    
    box_linewidth : float, default=1.5
        Outline thickness of box.
    
    box_width : float, default=0.4
        Relative vertical thickness of the box (0 < box_width ≤ 1).
    
    show_box_median : bool, default=False
        Whether to draw the median line inside the box.
    
    box_median_color : str, default="orange"
        Color of box median line.
    
    box_median_linewidth : float, default=1.2
        Thickness of box median line.
    
    BOXPLOT — WHISKERS
    ------------------
    whisker_length : float or tuple, default=1.5
        If float → IQR multiplier.
        If tuple → percentile limits (e.g., (5, 95)).
    
    whisker_linewidth : float, default=1.5
        Thickness of whiskers and caps.
    
    OUTLIERS
    --------
    show_fliers : bool, default=True
        Whether to show outliers.
    
    flier_color : str, default="black"
        Color of outlier markers.
    
    flier_size : float, default=5
        Marker size of outliers.
    
    STATISTICAL REFERENCE LINES
    ----------------------------
    show_mean : bool, default=False
        Draw vertical line indicating mean.
    
    show_median : bool, default=False
        Draw vertical line indicating median.
    
    show_mode : bool, default=False
        Draw vertical line indicating mode.
    
    mean_color : str, default="red"
    median_color : str, default="black"
    mode_color : str, default="green"
        Colors for statistical lines.
    
    stat_linewidth : float, default=1.5
        Line width of statistical lines.
    
    LEGEND
    ------
    show_legend : bool, default=True
        Whether to display legend for statistical lines.
    
    legend_title : str or None
        Legend title. Defaults to "Statistics".
    
    legend_title_fontsize : int, default=11
    legend_title_fontweight : str, default="bold"
    legend_title_fontstyle : str, default="normal"
    
    legend_fontsize : int, default=10
    legend_fontweight : str, default="normal"
    legend_fontstyle : str, default="normal"
    
    legend_frame : bool, default=True
        Whether legend has frame.
    
    legend_edgecolor : str, default="black"
    legend_linewidth : float, default=1
    legend_facecolor : str, default="white"
    legend_alpha : float, default=1
        Frame styling.
    
    legend_location : str, default="best"
        Legend placement.
    
    TITLE
    -----
    show_title : bool, default=True
    title : str or None
    title_fontsize : int, default=14
    title_fontweight : str, default="bold"
    title_fontstyle : str, default="normal"
    title_pad : float, default=6
    title_y : float or None
        Absolute vertical position of title. Overrides title_pad.
    
    X LABEL
    -------
    show_xlabel : bool, default=True
    xlabel : str or None
    xlabel_fontsize : int, default=12
    xlabel_fontweight : str, default="normal"
    xlabel_fontstyle : str, default="normal"
    
    TICKS
    -----
    show_xticks : bool, default=True
    show_yticks : bool, default=False
    
    xtick_labelsize : int, default=10
    ytick_labelsize : int, default=10
    
    tick_length : float, default=5
    tick_width : float, default=1
    
    xtick_pad : float, default=3
    ytick_pad : float, default=3
    
    AXIS SCALING
    ------------
    y_margin : float, default=0.15
        Relative vertical padding added to axis range.
    
    custom_ylim : tuple or None
        Manual y-axis limits (min, max). Overrides y_margin.
    
    GRID
    ----
    show_grid : bool, default=False
    grid_axis : str, default="x"
    grid_linestyle : str, default="--"
    grid_alpha : float, default=0.6
    
    SPINES
    ------
    show_top_spine : bool, default=False
    show_right_spine : bool, default=False
    show_left_spine : bool, default=False
    show_bottom_spine : bool, default=True
    
    xaxis_position : float, default=0
        Offset (points) for bottom spine outward displacement.
    
    ────────────────────────────────────────
    Returns
    ────────────────────────────────────────
    None
    
    The function renders and/or saves a matplotlib figure.
    
    ────────────────────────────────────────
    Raises
    ────────────────────────────────────────
    TypeError
        If input data type is unsupported.
    
    ValueError
        If:
            - input data is empty
            - selected column is non-numeric
            - multiple numeric columns exist without specifying value_column
            - box_width is outside (0,1]
            - box_alpha is outside [0,1]
            - custom_ylim is not length 2
            - title_y is non-numeric
    
    ────────────────────────────────────────
    Notes
    ────────────────────────────────────────
    • Layout stability is ensured using constrained_layout=True by default.
    • Axis geometry is never altered by tick visibility toggles.
    • Statistical lines span exactly the vertical bounds of the box body.
    • Designed for reproducible scientific figures and manuscript-ready plots.
    
    ────────────────────────────────────────
    Examples
    ────────────────────────────────────────
    Basic usage:
    
    >>> visualize_counts(df["counts"])
    
    Transparent box:
    
    >>> visualize_counts(df["counts"], box_alpha=0.4)
    
    Add statistical lines:
    
    >>> visualize_counts(df["counts"], show_mean=True, show_median=True)
    
    Save figure:
    
    >>> visualize_counts(df["counts"], save_path="plot.png")
    """

    # ---------------- Data Validation ----------------
    if isinstance(total_counts, pd.DataFrame):
        if value_column is None:
            numeric_cols = total_counts.select_dtypes(include="number").columns
            if len(numeric_cols) != 1:
                raise ValueError(
                    "DataFrame must contain exactly one numeric column or specify value_column."
                )
            data = total_counts[numeric_cols[0]]
        else:
            if value_column not in total_counts.columns:
                raise ValueError(f"Column '{value_column}' not found.")
            if not pd.api.types.is_numeric_dtype(total_counts[value_column]):
                raise ValueError("Selected column must be numeric.")
            data = total_counts[value_column]

    elif isinstance(total_counts, pd.Series):
        if not pd.api.types.is_numeric_dtype(total_counts):
            raise ValueError("Series must be numeric.")
        data = total_counts

    elif isinstance(total_counts, (list, np.ndarray)):
        data = np.asarray(total_counts)

    else:
        raise TypeError("Unsupported input type.")

    if len(data) == 0:
        raise ValueError("Input data is empty.")

    if not (0 < box_width <= 1):
        raise ValueError("box_width must be between 0 and 1.")

    if not (0 <= box_alpha <= 1):
        raise ValueError("box_alpha must be between 0 and 1.")

    if y_margin < 0:
        raise ValueError("y_margin must be ≥ 0.")

    if custom_ylim is not None:
        if not isinstance(custom_ylim, (list, tuple)) or len(custom_ylim) != 2:
            raise ValueError("custom_ylim must be a tuple (min, max).")

    # ---------------- Figure ----------------
    fig, ax = plt.subplots(
        figsize=figsize,
        dpi=dpi,
        constrained_layout=constrained_layout
    )

    # ---------------- Boxplot ----------------
    bp = ax.boxplot(
        data,
        vert=False,
        widths=box_width,
        patch_artist=True,
        whis=whisker_length,
        showfliers=show_fliers,
        boxprops=dict(
            facecolor=box_color,
            linewidth=box_linewidth,
            alpha=box_alpha
        ),
        whiskerprops=dict(linewidth=whisker_linewidth),
        capprops=dict(linewidth=whisker_linewidth),
        flierprops=dict(
            markerfacecolor=flier_color,
            markeredgecolor=flier_color,
            markersize=flier_size,
        ),
        medianprops=dict(
            linewidth=box_median_linewidth if show_box_median else 0,
            color=box_median_color if show_box_median else "none",
        )
    )

    # ---------------- Statistical Lines ----------------
    legend_handles = []
    legend_labels = []

    box = bp["boxes"][0]
    y_vals = box.get_path().vertices[:, 1]
    ymin, ymax = min(y_vals), max(y_vals)

    if show_mean:
        mean_val = np.mean(data)
        line = ax.vlines(mean_val, ymin, ymax, color=mean_color, linewidth=stat_linewidth)
        legend_handles.append(line)
        legend_labels.append(f"Mean = {mean_val:.2f}")

    if show_median:
        median_val = np.median(data)
        line = ax.vlines(median_val, ymin, ymax, color=median_color, linewidth=stat_linewidth)
        legend_handles.append(line)
        legend_labels.append(f"Median = {median_val:.2f}")

    if show_mode:
        mode_val = pd.Series(data).mode().iloc[0]
        line = ax.vlines(mode_val, ymin, ymax, color=mode_color, linewidth=stat_linewidth)
        legend_handles.append(line)
        legend_labels.append(f"Mode = {mode_val:.2f}")

    # ---------------- Axis Scaling ----------------
    if custom_ylim is not None:
        ax.set_ylim(custom_ylim)
    else:
        ax.margins(y=y_margin)

    # ---------------- Title ----------------
    if show_title:
        title_kwargs = dict(
            label=title if title else "Total read counts per sample",
            fontsize=title_fontsize,
            fontweight=title_fontweight,
            fontstyle=title_fontstyle,
        )
        if title_y is not None:
            if not isinstance(title_y, (int, float)):
                raise ValueError("title_y must be numeric if provided.")
            title_kwargs["y"] = title_y
        else:
            title_kwargs["pad"] = title_pad

        ax.set_title(**title_kwargs)

    # ---------------- X Label ----------------
    if show_xlabel:
        ax.set_xlabel(
            xlabel if xlabel else "Total counts",
            fontsize=xlabel_fontsize,
            fontweight=xlabel_fontweight,
            fontstyle=xlabel_fontstyle,
        )

    # ---------------- Ticks ----------------
    ax.tick_params(axis="x", labelsize=xtick_labelsize, length=tick_length, width=tick_width, pad=xtick_pad)
    ax.tick_params(axis="y", labelsize=ytick_labelsize, length=tick_length, width=tick_width, pad=ytick_pad)

    if not show_xticks:
        ax.tick_params(axis="x", bottom=False, labelbottom=False)

    if not show_yticks:
        ax.tick_params(axis="y", left=False, labelleft=False)

    # ---------------- Grid ----------------
    if show_grid:
        ax.grid(True, axis=grid_axis, linestyle=grid_linestyle, alpha=grid_alpha)

    # ---------------- Spines ----------------
    ax.spines["top"].set_visible(show_top_spine)
    ax.spines["right"].set_visible(show_right_spine)
    ax.spines["left"].set_visible(show_left_spine)
    ax.spines["bottom"].set_visible(show_bottom_spine)

    # ---------------- Legend ----------------
    if show_legend and len(legend_handles) > 0:
        leg = ax.legend(
            handles=legend_handles,
            labels=legend_labels,
            title=legend_title if legend_title else "Statistics",
            loc=legend_location,
            frameon=legend_frame,
            fontsize=legend_fontsize
        )

        leg.get_title().set_fontsize(legend_title_fontsize)
        leg.get_title().set_fontweight(legend_title_fontweight)
        leg.get_title().set_fontstyle(legend_title_fontstyle)

        for text in leg.get_texts():
            text.set_fontweight(legend_fontweight)
            text.set_fontstyle(legend_fontstyle)

        frame = leg.get_frame()
        frame.set_edgecolor(legend_edgecolor)
        frame.set_linewidth(legend_linewidth)
        frame.set_facecolor(legend_facecolor)
        frame.set_alpha(legend_alpha)

    # ---------------- X Axis Position ----------------
    if xaxis_position != 0:
        if not isinstance(xaxis_position, (int, float)):
            raise ValueError("xaxis_position must be numeric.")
        ax.spines["bottom"].set_position(("outward", xaxis_position))

    # ---------------- Layout Adjustment ----------------
    if not constrained_layout:
        plt.tight_layout()

    # ---------------- Save / Show ----------------
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def detect_outliers(
    total_counts: Union[pd.Series, pd.DataFrame, list, np.ndarray],
    value_column: Optional[str] = None,
    sample_column: Optional[str] = None,
    iqr_multiplier: float = 1.5,
    dropna: bool = True,
    return_limits: bool = False,
    return_table=False,
    return_summary=False,
    verbose: bool = True
) -> Union[pd.Series, Tuple[pd.Series, float, float]]:
    
    """
    Detect outliers using the IQR (interquartile range) rule.
    
    This function identifies extreme values based on the standard
    boxplot whisker definition:
    
        lower = Q1 − k·IQR
        upper = Q3 + k·IQR
    
    where k = iqr_multiplier.
    
    The function supports flexible input types and configurable
    return formats, allowing users to choose between raw outlier
    values, structured tables, limits, and summary statistics.
    
    ────────────────────────────────────────
    Parameters
    ────────────────────────────────────────
    
    total_counts : Series, DataFrame, list, or ndarray
        Numeric values representing measurements per sample.
    
    value_column : str or None, default=None
        Column to analyze if input is a DataFrame.
        If None, DataFrame must contain exactly one numeric column.
    
    sample_column : str or None, default=None
        Column containing sample identifiers.
        Required if return_table=True and input is DataFrame.
    
    iqr_multiplier : float, default=1.5
        Multiplier applied to IQR to define whisker limits.
    
        Typical values:
            1.5 → standard outlier detection
            3.0 → extreme outliers only
    
    dropna : bool, default=True
        Whether to remove NaN values before computing statistics.
    
    return_limits : bool, default=False
        If True, lower and upper limits are included in output.
    
    return_table : bool, default=False
        If True, returns a DataFrame containing detected outliers
        along with sample identifiers (if available).
    
    return_summary : bool, default=False
        If True, returns a one-row summary DataFrame with:
            lower_limit
            upper_limit
            n_outliers
    
    verbose : bool, default=True
        Whether to print a formatted summary report.
    
    ────────────────────────────────────────
    Returns
    ────────────────────────────────────────
    
    The function returns different outputs depending on selected flags.
    
    Base return (default):
        pandas.Series
            Series containing detected outlier values.
    
    Optional additional outputs may be appended in this order:
    
        1. Outlier table (if return_table=True)
        2. Lower limit (if return_limits=True)
        3. Upper limit (if return_limits=True)
        4. Summary DataFrame (if return_summary=True)
    
    If multiple outputs are requested, the function returns a tuple.
    
    ────────────────────────────────────────
    Return Structure Logic
    ────────────────────────────────────────
    
    Flags combination determines output structure:
    
    return_table | return_limits | return_summary | Output
    -------------|---------------|----------------|------------------------
    False        | False         | False          | outliers
    False        | True          | False          | outliers, low, high
    True         | False         | False          | table
    True         | True          | False          | table, low, high
    True         | True          | True           | table, low, high, summary
    False        | True          | True           | outliers, low, high, summary
    
    Users must unpack variables accordingly.
    
    ────────────────────────────────────────
    Examples
    ────────────────────────────────────────
    
    Basic usage
    
    >>> detect_outliers(counts)
    
    With DataFrame
    
    >>> detect_outliers(df, value_column="total_counts")
    
    With limits
    
    >>> outs, low, high = detect_outliers(df, return_limits=True)
    
    Return formatted table
    
    >>> table = detect_outliers(df, return_table=True,
    ...                         sample_column="sample")
    
    Return everything
    
    >>> table, low, high, summary = detect_outliers(
    ...     df,
    ...     return_table=True,
    ...     return_limits=True,
    ...     return_summary=True,
    ...     sample_column="sample"
    ... )
    
    Safe capture when unsure of outputs
    
    >>> result = detect_outliers(df, return_limits=True)
    
    ────────────────────────────────────────
    Raises
    ────────────────────────────────────────
    
    TypeError
        If input type is unsupported.
    
    ValueError
        If:
            • input data is empty
            • selected column is not numeric
            • DataFrame has multiple numeric columns and value_column not specified
            • specified column does not exist
            • sample_column missing when return_table=True
            • iqr_multiplier < 0
    
    ────────────────────────────────────────
    Notes
    ────────────────────────────────────────
    
    • The IQR method is robust to skewed distributions.
    • This implementation matches standard boxplot whisker rules.
    • Indices of returned Series correspond to original data indices.
    • Dynamic return design allows flexible integration into pipelines.
"""

    # =========================================================
    # Input handling
    # =========================================================
    if isinstance(total_counts, pd.DataFrame):

        # ----- value column selection -----
        if value_column is None:
            numeric_cols = total_counts.select_dtypes(include="number").columns

            if len(numeric_cols) != 1:
                raise ValueError(
                    "DataFrame must contain exactly one numeric column or specify value_column."
                )
            value_column = numeric_cols[0]

        if value_column not in total_counts.columns:
            raise ValueError(f"Column '{value_column}' not found.")

        if not pd.api.types.is_numeric_dtype(total_counts[value_column]):
            raise ValueError("Selected column must be numeric.")

        data = total_counts[value_column]

    elif isinstance(total_counts, pd.Series):

        if not pd.api.types.is_numeric_dtype(total_counts):
            raise ValueError("Series must be numeric.")

        data = total_counts

    elif isinstance(total_counts, (list, np.ndarray)):
        data = pd.Series(np.asarray(total_counts))

    else:
        raise TypeError("Unsupported input type.")

    # =========================================================
    # Clean data
    # =========================================================
    if dropna:
        data = data.dropna()

    if len(data) == 0:
        raise ValueError("Input data is empty.")

    if iqr_multiplier < 0:
        raise ValueError("iqr_multiplier must be ≥ 0.")

    # =========================================================
    # IQR computation
    # =========================================================
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1

    lower_whisker = Q1 - iqr_multiplier * IQR
    upper_whisker = Q3 + iqr_multiplier * IQR

    # =========================================================
    # Outlier detection
    # =========================================================
    outliers = data[(data < lower_whisker) | (data > upper_whisker)]

    # =========================================================
    # Verbose output
    # =========================================================
    if verbose:
        print("\nOutlier detection summary")
        print("-" * 30)

        if return_limits:
            print(f"Lower limit: {lower_whisker:.4f}")
            print(f"Upper limit: {upper_whisker:.4f}")

        if len(outliers) == 0:
            print("No outliers detected.")

        else:
            print(f"Outliers detected: {len(outliers)}")

            if isinstance(total_counts, pd.DataFrame) and sample_column:

                if sample_column not in total_counts.columns:
                    raise ValueError(f"Sample column '{sample_column}' not found.")

                sample_names = total_counts.loc[outliers.index, sample_column]

                result_table = pd.DataFrame({
                    "sample": sample_names,
                    "value": outliers
                })

                print(result_table)

            else:
                print(outliers)

    # =========================================================
    # Build optional outputs
    # =========================================================
    outputs = []

    # always include base result
    base_result = outliers

    if return_table:
        if isinstance(total_counts, pd.DataFrame):
            if sample_column is None:
                raise ValueError("sample_column must be specified when return_table=True")

            table = total_counts.loc[outliers.index, [sample_column, value_column]]
        else:
            table = pd.DataFrame({"value": outliers})

        outputs.append(table)
    else:
        outputs.append(base_result)

    if return_limits:
        outputs.extend([lower_whisker, upper_whisker])

    if return_summary:
        summary = pd.DataFrame({
            "lower_limit": [lower_whisker],
            "upper_limit": [upper_whisker],
            "n_outliers": [len(outliers)]
        })
        outputs.append(summary)

    # =========================================================
    # Return logic
    # =========================================================
    if len(outputs) == 1:
        return outputs[0]
    else:
        return tuple(outputs)



def detect_low_counts(
    total_counts: Union[pd.Series, pd.DataFrame, list, np.ndarray],
    value_column: Optional[str] = None,
    sample_column: Optional[str] = None,
    threshold_ratio: float = 0.2,
    dropna: bool = True,
    return_threshold: bool = False,
    return_table: bool = False,
    return_summary: bool = False,
    verbose: bool = True
) -> Union[pd.Series, Tuple]:
    """
    Detect samples with unusually low total counts based on a relative threshold.

    A sample is classified as "low-count" if:

        value < mean(total_counts) × threshold_ratio

    Supports flexible input formats and dynamic return outputs.
    """

    # =========================================================
    # Input handling
    # =========================================================
    if isinstance(total_counts, pd.DataFrame):

        if value_column is None:
            numeric_cols = total_counts.select_dtypes(include="number").columns

            if len(numeric_cols) != 1:
                raise ValueError(
                    "DataFrame must contain exactly one numeric column or specify value_column."
                )
            value_column = numeric_cols[0]

        if value_column not in total_counts.columns:
            raise ValueError(f"Column '{value_column}' not found.")

        if not pd.api.types.is_numeric_dtype(total_counts[value_column]):
            raise ValueError("Selected column must be numeric.")

        data = total_counts[value_column]

    elif isinstance(total_counts, pd.Series):

        if not pd.api.types.is_numeric_dtype(total_counts):
            raise ValueError("Series must be numeric.")

        data = total_counts

    elif isinstance(total_counts, (list, np.ndarray)):
        data = pd.Series(np.asarray(total_counts))

    else:
        raise TypeError("Unsupported input type.")

    # =========================================================
    # Clean data
    # =========================================================
    if dropna:
        data = data.dropna()

    if len(data) == 0:
        raise ValueError("Input data is empty.")

    if threshold_ratio < 0:
        raise ValueError("threshold_ratio must be ≥ 0.")

    # =========================================================
    # Threshold calculation
    # =========================================================
    threshold = data.mean() * threshold_ratio

    # =========================================================
    # Detection
    # =========================================================
    low_samples = data[data < threshold]

    # =========================================================
    # Verbose report
    # =========================================================
    if verbose:
        print("\nLow-count detection summary")
        print("-" * 30)
        print(f"Threshold: {threshold:.4f}")

        if len(low_samples) == 0:
            print("No low-count samples detected.")
        else:
            print(f"Samples flagged: {len(low_samples)}")

            if isinstance(total_counts, pd.DataFrame) and sample_column:

                if sample_column not in total_counts.columns:
                    raise ValueError(f"Sample column '{sample_column}' not found.")

                table_preview = pd.DataFrame({
                    "sample": total_counts.loc[low_samples.index, sample_column],
                    "value": low_samples
                })

                print(table_preview)

            else:
                print(low_samples)

    # =========================================================
    # Build outputs
    # =========================================================
    outputs = []

    base_result = low_samples

    if return_table:
        if isinstance(total_counts, pd.DataFrame):
            if sample_column is None:
                raise ValueError("sample_column must be specified when return_table=True")

            table = total_counts.loc[low_samples.index, [sample_column, value_column]]
        else:
            table = pd.DataFrame({"value": low_samples})

        outputs.append(table)
    else:
        outputs.append(base_result)

    if return_threshold:
        outputs.append(threshold)

    if return_summary:
        summary = pd.DataFrame({
            "threshold": [threshold],
            "n_low_samples": [len(low_samples)]
        })
        outputs.append(summary)

    # =========================================================
    # Return logic
    # =========================================================
    if len(outputs) == 1:
        return outputs[0]
    else:
        return tuple(outputs)



def analyze_library_sizes(
    df: pd.DataFrame,
    count_columns: List[str],

    # ===============================
    # TOTAL COUNTS
    # ===============================
    na_fill_value: Optional[float] = None,
    totals_return_dataframe: bool = True,
    totals_sample_column: str = "sample",
    totals_value_column: str = "total_counts",

    # ===============================
    # DESCRIPTIVE STATS
    # ===============================
    stats_return_dataframe: bool = True,
    stats_print: bool = True,

    # ===============================
    # VISUALIZATION
    # ===============================
    plot: bool = True,
    plot_kwargs: Optional[Dict[str, Any]] = None,
    plot_total_counts_flag: bool = False,
    plot_total_counts_kwargs: Optional[Dict[str, Any]] = None,

    # ===============================
    # OUTLIERS
    # ===============================
    detect_outliers_flag: bool = True,
    outliers_kwargs: Optional[Dict[str, Any]] = None,

    # ===============================
    # LOW COUNTS
    # ===============================
    detect_low_counts_flag: bool = True,
    lowcount_kwargs: Optional[Dict[str, Any]] = None,

    # ===============================
    # GLOBAL
    # ===============================
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Complete RNA-seq library size quality-control pipeline.

    This function orchestrates:
    - total count calculation,
    - descriptive statistics,
    - visualization (boxplot and optional barplot),
    - outlier detection,
    - low-count detection

    into a single reproducible workflow. Designed for modular pipelines.

    ────────────────────────────────────────
    Parameters
    ────────────────────────────────────────

    df : pd.DataFrame
        Input count matrix.

    count_columns : list of str
        Columns representing sample counts.

    ── TOTAL COUNTS ────────────────────────
    na_fill_value : float or None
        Value used to replace NaNs before summing.

    totals_return_dataframe : bool
        Whether totals should be returned as DataFrame.

    totals_sample_column : str
        Sample column name for totals output.

    totals_value_column : str
        Total counts column name.

    ── DESCRIPTIVE STATS ──────────────────
    stats_return_dataframe : bool
    stats_print : bool

    ── VISUALIZATION ─────────────────────
    plot : bool
        Whether to generate the default boxplot.

    plot_kwargs : dict
        Extra arguments passed to visualize_counts_bplot().

    plot_total_counts_flag : bool
        Whether to generate a barplot of total counts.

    plot_total_counts_kwargs : dict
        Extra arguments passed to plot_total_counts().

    ── OUTLIERS ──────────────────────────
    detect_outliers_flag : bool
    outliers_kwargs : dict

    ── LOW COUNTS ─────────────────────────
    detect_low_counts_flag : bool
    lowcount_kwargs : dict

    ── GLOBAL ────────────────────────────
    verbose : bool
        Print pipeline progress.

    ────────────────────────────────────────
    Returns
    ────────────────────────────────────────
    dict
        Dictionary containing results:

        {
            "total_counts": ...,
            "stats": ...,
            "outliers": ...,
            "low_counts": ...
        }

        Keys appear only if corresponding step is executed.
    """

    results = {}

    # =========================================================
    # TOTAL COUNTS
    # =========================================================
    if verbose:
        print("\n[1/5] Calculating total counts per sample...")

    totals = calculate_total_counts(
        df=df,
        count_columns=count_columns,
        na_fill_value=na_fill_value,
        return_dataframe=totals_return_dataframe,
        output_sample_column=totals_sample_column,
        output_total_column=totals_value_column
    )

    results["total_counts"] = totals

    # =========================================================
    # DESCRIPTIVE STATS
    # =========================================================
    if verbose:
        print("\n[2/5] Computing descriptive statistics...")

    stats = descriptive_statistics(
        totals,
        return_dataframe=stats_return_dataframe,
        print_stats=stats_print,
        value_column=totals_value_column if totals_return_dataframe else None
    )

    results["stats"] = stats

    # =========================================================
    # BOXPLOT VISUALIZATION
    # =========================================================
    if plot:
        if verbose:
            print("\n[3/5] Generating boxplot...")
        plot_kwargs = plot_kwargs or {}
        visualize_counts_bplot(
            totals,
            value_column=totals_value_column if totals_return_dataframe else None,
            **plot_kwargs
        )

    # =========================================================
    # OPTIONAL TOTAL COUNTS BARPLOT
    # =========================================================
    if plot_total_counts_flag:
        if verbose:
            print("\n[3b/5] Generating barplot of total counts...")
        plot_total_counts_kwargs = plot_total_counts_kwargs or {}
        plot_total_counts(
            totals,
            sample_column=totals_sample_column if totals_return_dataframe else None,
            value_column=totals_value_column if totals_return_dataframe else None,
            **plot_total_counts_kwargs
        )

    # =========================================================
    # OUTLIERS
    # =========================================================
    if detect_outliers_flag:
        if verbose:
            print("\n[4/5] Detecting outliers...")
        outliers_kwargs = outliers_kwargs or {}
        outliers = detect_outliers(
            totals,
            value_column=totals_value_column if totals_return_dataframe else None,
            sample_column=totals_sample_column if totals_return_dataframe else None,
            **outliers_kwargs
        )
        results["outliers"] = outliers

    # =========================================================
    # LOW COUNTS
    # =========================================================
    if detect_low_counts_flag:
        if verbose:
            print("\n[5/5] Detecting low-count samples...")
        lowcount_kwargs = lowcount_kwargs or {}
        low = detect_low_counts(
            totals,
            value_column=totals_value_column if totals_return_dataframe else None,
            sample_column=totals_sample_column if totals_return_dataframe else None,
            **lowcount_kwargs
        )
        results["low_counts"] = low

    return results



def calculate_statistics(
    df_counts: pd.DataFrame,
    verbose: bool = True,
    return_format: Literal["dict", "dataframe", "separate"] = "dict",
    include_mode: bool = True,
    additional_metrics: Iterable[
        Literal["variance", "std", "cv", "iqr"]
    ] | None = None
) -> dict | pd.DataFrame | tuple:
    
    """
    Compute descriptive statistics for numeric count data.

    This function calculates standard descriptive statistics for a
    count matrix (e.g., gene expression counts), where rows typically
    represent features (e.g., genes) and columns represent samples.
    It supports flexible output formats and optional computation of
    additional dispersion metrics.

    Parameters
    ----------
    df_counts : pandas.DataFrame
        Input DataFrame containing numeric count data.
        Rows usually correspond to features (e.g., genes),
        and columns correspond to samples.
        All columns must be numeric.
    verbose : bool, default=True
        If True, prints computed statistics to the console.
        If False, computations are performed silently.
    return_format : {"dict", "dataframe", "separate"}, default="dict"
        Format of the returned results:

        - "dict":
            Returns a dictionary containing summary statistics
            and additional metrics as pandas Series.
        - "dataframe":
            Returns a single concatenated pandas DataFrame
            including all computed statistics.
        - "separate":
            Returns a tuple containing:
                (summary, mean_df, median_df, mode_df, extra_combined)
    include_mode : bool, default=True
        Whether to compute and include the statistical mode.
        If True, the first mode value per column is returned.
    additional_metrics : list of {"variance", "std", "cv", "iqr"}, optional
        Additional statistics to compute:

        - "variance": Sample variance
        - "std": Standard deviation
        - "cv": Coefficient of variation (std / mean)
        - "iqr": Interquartile range (Q3 - Q1)

        If None, no additional metrics are computed.

    Returns
    -------
    dict or pandas.DataFrame or tuple
        Depends on `return_format`:

        If return_format == "dict":
            dict with keys:
                - "summary" : pandas.DataFrame
                - "mean" : pandas.Series
                - "median" : pandas.Series
                - "mode" : pandas.Series or None
                - additional metrics (if requested)

        If return_format == "dataframe":
            pandas.DataFrame containing all statistics
            concatenated by rows.

        If return_format == "separate":
            tuple:
                summary : pandas.DataFrame
                mean_df : pandas.DataFrame
                median_df : pandas.DataFrame
                mode_df : pandas.DataFrame or None
                extra_combined : pandas.DataFrame or None
                    Concatenated DataFrame of additional metrics.

    Raises
    ------
    TypeError
        If `df_counts` is not a pandas DataFrame.
        If any column in `df_counts` is non-numeric.
    ValueError
        If `df_counts` is empty.
        If `return_format` is invalid.
        If unsupported metrics are provided in `additional_metrics`.

    Notes
    -----
    - Mode computation uses `DataFrame.mode()` and selects the first
      mode if multiple modes exist.
    - The coefficient of variation (CV) may produce NaN or inf values
      if the mean of a column is zero.
    - All statistics are computed column-wise (per sample).
    - Variance and standard deviation use pandas defaults
      (ddof=1, sample statistics).

    Examples
    --------
    >>> stats = calculate_statistics(df_counts)
    >>> stats["mean"]

    >>> calculate_statistics(
    ...     df_counts,
    ...     return_format="dataframe",
    ...     additional_metrics=["variance", "cv"]
    ... )

    >>> summary, mean_df, median_df, mode_df, extra = \
    ...     calculate_statistics(df_counts, return_format="separate")
    """

    # ---------------- Input validation ----------------
    if not isinstance(df_counts, pd.DataFrame):
        raise TypeError("df_counts must be a pandas DataFrame.")

    if df_counts.empty:
        raise ValueError("df_counts is empty.")

    if not all(np.issubdtype(dtype, np.number) for dtype in df_counts.dtypes):
        raise TypeError("All columns must be numeric.")

    if return_format not in ["dict", "dataframe", "separate"]:
        raise ValueError("return_format must be 'dict', 'dataframe', or 'separate'.")

    supported_metrics = {"variance", "std", "cv", "iqr"}

    if additional_metrics is not None:
        invalid = set(additional_metrics) - supported_metrics
        if invalid:
            raise ValueError(
                f"Unsupported metrics: {invalid}. "
                f"Supported metrics are: {supported_metrics}."
            )

    # ---------------- Core statistics ----------------
    summary = df_counts.describe()
    mean_values = df_counts.mean()
    median_values = df_counts.median()

    mean_df = mean_values.to_frame().T
    mean_df.index = ["mean"]

    median_df = median_values.to_frame().T
    median_df.index = ["median"]

    # ---------------- Mode ----------------
    mode_df = None
    mode_values = None

    if include_mode:
        mode_values = df_counts.mode().iloc[0]
        mode_df = mode_values.to_frame().T
        mode_df.index = ["mode"]

    # ---------------- Additional metrics ----------------
    extra_results = {}
    extra_dfs = []

    if additional_metrics:

        if "variance" in additional_metrics:
            var = df_counts.var()
            extra_results["variance"] = var
            df_var = var.to_frame().T
            df_var.index = ["variance"]
            extra_dfs.append(df_var)

        if "std" in additional_metrics:
            std = df_counts.std()
            extra_results["std"] = std
            df_std = std.to_frame().T
            df_std.index = ["std"]
            extra_dfs.append(df_std)

        if "cv" in additional_metrics:
            cv = df_counts.std() / df_counts.mean()
            extra_results["cv"] = cv
            df_cv = cv.to_frame().T
            df_cv.index = ["cv"]
            extra_dfs.append(df_cv)

        if "iqr" in additional_metrics:
            iqr = df_counts.quantile(0.75) - df_counts.quantile(0.25)
            extra_results["iqr"] = iqr
            df_iqr = iqr.to_frame().T
            df_iqr.index = ["iqr"]
            extra_dfs.append(df_iqr)

    # ---------------- Verbose ----------------
    if verbose:
        print("Descriptive statistics per sample:")
        print(summary)
        print("\nMean:")
        print(mean_values)
        print("\nMedian:")
        print(median_values)

        if include_mode:
            print("\nMode:")
            print(mode_values)

        for metric, values in extra_results.items():
            print(f"\n{metric.capitalize()}:")
            print(values)

    # ---------------- Return handling ----------------
    if return_format == "dict":

        results = {
            "summary": summary,
            "mean": mean_values,
            "median": median_values,
            "mode": mode_values,
        }

        results.update(extra_results)

        return results

    elif return_format == "dataframe":

        frames = [summary, mean_df, median_df]

        if include_mode:
            frames.append(mode_df)

        frames.extend(extra_dfs)

        return pd.concat(frames)

    elif return_format == "separate":

        extra_combined = pd.concat(extra_dfs) if extra_dfs else None
    
        return (
            summary,
            mean_df,
            median_df,
            mode_df,
            extra_combined
        )




def visualize_counts(
    df_counts: pd.DataFrame,

    # ======================
    # General parameters
    # ======================
    bins: int = 20,
    max_cols_per_row: int = 4,
    log_transform: bool = False,
    save_path: Optional[str | Path] = None,
    dpi: int = 300,
    transparent: bool = False,

    # ======================
    # Title parameters
    # ======================
    show_title: bool = True,
    title: Optional[str] = None,
    title_fontsize: int = 14,
    title_weight: str = "bold",

    # ======================
    # Boxplot parameters
    # ======================
    boxplot_figsize: tuple = (10, 6),
    box_show_outliers: bool = False,
    box_show_mean: bool = True,
    
    # ---- Mean ----
    box_mean_linestyle: str = "--",
    box_mean_color: str = "red",
    box_mean_linewidth: float = 1.5,
    
    # ---- Median ----
    box_median_linestyle: str = "-",
    box_median_color: str = "orange",
    box_median_linewidth: float = 2.0,
    
    # ---- Box style ----
    box_edgecolor: str = "black",
    box_facecolor: str = "lightgray",
    box_alpha: float = 0.7,
    box_linewidth: float = 1.2,

    # ======================
    # Histogram parameters
    # ======================
    hist_figscale: float = 3.5,
    hist_color: str = "steelblue",
    hist_alpha: float = 0.8,
    hist_edgecolor: str = "black",
    hist_linewidth: float = 1.0,

    # ======================
    # Axes & ticks styling
    # ======================
    xtick_rotation: int = 90,
    xtick_labelsize: int = 10,
    xtick_labelweight: str = "normal",
    ytick_labelsize: int = 10,
    ytick_labelweight: str = "normal",
    tick_length: float = 5,
    tick_width: float = 1.0,

    # ======================
    # Grid & spines
    # ======================
    show_grid: bool = False,
    grid_color: str = "gray",
    grid_linewidth: float = 0.5,
    spine_linewidth: float = 1.0,
) -> Tuple[plt.Figure, plt.Figure]:

    """
    Generate boxplot and per-sample histogram visualizations for count data.

    This function creates two Matplotlib figures from a numeric DataFrame:
    (1) a boxplot summarizing the distribution of counts per sample (column),
    and (2) a grid of histograms showing the distribution of each individual
    sample. The function supports extensive styling customization including
    mean/median formatting, grid display, axis styling, figure export, and
    optional log-transformation of the data.

    Parameters
    ----------
    df_counts : pandas.DataFrame
        Input DataFrame containing numeric count data. Each column is treated
        as an independent sample. All columns must be numeric and the DataFrame
        must not be empty.

    bins : int, default=20
        Number of bins to use for each histogram.

    max_cols_per_row : int, default=4
        Maximum number of histogram subplots per row.

    log_transform : bool, default=False
        If True, applies log1p transformation (log(1 + x)) to all values
        before visualization.

    save_path : str or pathlib.Path, optional
        Base file path used for saving figures. If provided, two files are
        generated:
            "<name>_boxplot.png"
            "<name>_histograms.png"

    dpi : int, default=300
        Resolution (dots per inch) used when saving figures.

    transparent : bool, default=False
        If True, exported images will have transparent backgrounds.

    show_title : bool, default=True
        Whether to display a title on the boxplot.

    title : str, optional
        Custom title for the boxplot. If None and show_title=True,
        a default title is used.

    title_fontsize : int, default=14
        Font size of the boxplot title.

    title_weight : str, default="bold"
        Font weight of the boxplot title.

    boxplot_figsize : tuple, default=(10, 6)
        Figure size (width, height) in inches for the boxplot.

    box_show_outliers : bool, default=False
        Whether to display outliers (fliers) in the boxplot.

    box_show_mean : bool, default=True
        Whether to display the mean line in the boxplot.

    box_mean_linestyle : str, default="--"
        Line style of the mean line.

    box_mean_color : str, default="red"
        Color of the mean line.

    box_mean_linewidth : float, default=1.5
        Line width of the mean line.

    box_median_linestyle : str, default="-"
        Line style of the median line.

    box_median_color : str, default="orange"
        Color of the median line.

    box_median_linewidth : float, default=2.0
        Line width of the median line.

    box_edgecolor : str, default="black"
        Edge color of the box rectangles.

    box_facecolor : str, default="lightgray"
        Fill color of the box rectangles.

    box_alpha : float, default=0.7
        Transparency level of the box fill (0 = fully transparent,
        1 = fully opaque).

    box_linewidth : float, default=1.2
        Line width of the box edges.

    hist_figscale : float, default=3.5
        Scaling factor controlling histogram grid figure size.

    hist_color : str, default="steelblue"
        Color of histogram bars.

    hist_alpha : float, default=0.8
        Transparency level of histogram bars.

    hist_edgecolor : str, default="black"
        Edge color of histogram bars.

    hist_linewidth : float, default=1.0
        Edge line width of histogram bars.

    xtick_rotation : int, default=90
        Rotation angle of x-axis tick labels (boxplot).

    xtick_labelsize : int, default=10
        Font size for x-axis tick labels.

    xtick_labelweight : str, default="normal"
        Font weight for x-axis tick labels.

    ytick_labelsize : int, default=10
        Font size for y-axis tick labels.

    ytick_labelweight : str, default="normal"
        Font weight for y-axis tick labels.

    tick_length : float, default=5
        Length of axis ticks.

    tick_width : float, default=1.0
        Width of axis ticks.

    show_grid : bool, default=False
        Whether to display grid lines on the plots.

    grid_color : str, default="gray"
        Color of grid lines.

    grid_linewidth : float, default=0.5
        Line width of grid lines.

    spine_linewidth : float, default=1.0
        Line width of axis spines.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        A tuple containing:
            (fig_box, fig_hist)
        where fig_box is the boxplot figure and fig_hist is the
        histogram grid figure.

    Raises
    ------
    TypeError
        If df_counts is not a pandas DataFrame or contains non-numeric columns.

    ValueError
        If df_counts is empty.

    Notes
    -----
    - The median is always shown in the boxplot (as per Matplotlib default),
      but its appearance can be customized via median parameters.
    - If log_transform=True, log1p (log(1 + x)) is applied instead of log(x)
      to preserve zero values.
    - Histograms are generated independently per column.
    - Unused subplot axes are automatically removed.
    - Mean lines are displayed only if box_show_mean=True.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "sample_1": [10, 20, 30],
    ...     "sample_2": [5, 15, 25]
    ... })
    >>> fig_box, fig_hist = visualize_counts(df)
    >>> fig_box.show()
    >>> fig_hist.show()
    """

    # ---------------- Input validation ----------------
    if not isinstance(df_counts, pd.DataFrame):
        raise TypeError("df_counts must be a pandas DataFrame.")
    if df_counts.empty:
        raise ValueError("df_counts is empty.")
    if not all(np.issubdtype(dtype, np.number) for dtype in df_counts.dtypes):
        raise TypeError("All columns must be numeric.")

    data = np.log1p(df_counts) if log_transform else df_counts.copy()

    # ======================
    # BOX PLOT
    # ======================
    fig_box, ax_box = plt.subplots(figsize=boxplot_figsize)
    
    bp = ax_box.boxplot(
        data.values,
        patch_artist=True,
        tick_labels=data.columns,
        showfliers=box_show_outliers,
        showmeans=box_show_mean,
        meanline=True,
        meanprops={
            "linestyle": box_mean_linestyle,
            "linewidth": box_mean_linewidth,
            "color": box_mean_color,
        },
        medianprops={
            "color": box_median_color,
            "linewidth": box_median_linewidth,
            "linestyle": box_median_linestyle,
        }
    )
    
    # Modify box properties
    for box in bp["boxes"]:
        box.set_edgecolor(box_edgecolor)
        box.set_facecolor(box_facecolor)
        box.set_alpha(box_alpha)
        box.set_linewidth(box_linewidth)
    
    # Title
    if show_title:
        ax_box.set_title(
            title if title else "Count Distributions per Sample",
            fontsize=title_fontsize,
            fontweight=title_weight
        )
    
    ax_box.set_xticklabels(data.columns, rotation=xtick_rotation)
    
    # Grid
    if show_grid:
        ax_box.grid(True, color=grid_color, linewidth=grid_linewidth)
    else:
        ax_box.grid(False)
    
    # Ticks
    ax_box.tick_params(length=tick_length, width=tick_width)
    
    for label in ax_box.get_xticklabels():
        label.set_fontsize(xtick_labelsize)
        label.set_fontweight(xtick_labelweight)
    
    for label in ax_box.get_yticklabels():
        label.set_fontsize(ytick_labelsize)
        label.set_fontweight(ytick_labelweight)
    
    # Spines
    for spine in ax_box.spines.values():
        spine.set_linewidth(spine_linewidth)
    
    fig_box.tight_layout()

    # ======================
    # HISTOGRAMS
    # ======================
    n_samples = data.shape[1]
    n_cols = min(max_cols_per_row, n_samples)
    n_rows = math.ceil(n_samples / n_cols)
    
    fig_hist, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(hist_figscale * n_cols, hist_figscale * n_rows)
    )
    
    axes = np.atleast_1d(axes).flatten()
    
    for i, col in enumerate(data.columns):
    
        ax = axes[i]
    
        ax.hist(
            data[col],
            bins=bins,
            color=hist_color,
            alpha=hist_alpha,
            edgecolor=hist_edgecolor,
            linewidth=hist_linewidth
        )
    
        ax.set_title(f"{col}")
    
        ax.tick_params(
            length=tick_length,
            width=tick_width,
        )
    
        # ----- Grid control -----
        if show_grid:
            ax.grid(True, color=grid_color, linewidth=grid_linewidth)
        else:
            ax.grid(False)
    
        # ----- Spine styling (independent of grid) -----
        for spine in ax.spines.values():
            spine.set_linewidth(spine_linewidth)
    
    # Remove unused axes (if any)
    for j in range(n_samples, len(axes)):
        fig_hist.delaxes(axes[j])
    
    fig_hist.tight_layout()

    # ======================
    # Save
    # ======================
    if save_path:
        save_path = Path(save_path)
        fig_box.savefig(save_path.with_name(save_path.name + "_boxplot.png"),
                        dpi=dpi, transparent=transparent)
        fig_hist.savefig(save_path.with_name(save_path.name + "_histograms.png"),
                         dpi=dpi, transparent=transparent)

    return fig_box, fig_hist




def visualizar_qq_plots(
    df_counts: pd.DataFrame,
    dist: Union[str, stats.rv_continuous] = "norm",
    ncols: int = 3,
    figsize: Optional[Tuple[int, int]] = None,
    constrained_layout: bool = False,
    title_prefix: str = "Q-Q plot for",
    save_path: Optional[str] = None,
    show_plot: bool = True,
    dpi: int = 100,
    palette: Optional[Dict[str, str]] = None,
    marker: str = "o",
    line_style: str = "-",
    font_size: int = 12
) -> plt.Figure:

    """
    Generate Q–Q (quantile–quantile) plots for each numeric column in a DataFrame.
    
    This function creates a grid of Q–Q plots comparing the empirical quantiles
    of each column against a specified theoretical distribution (default: normal).
    Each column is treated as an independent distribution and NaN values are
    removed per column before computation.
    
    The function manually plots the theoretical quantiles, ordered sample values,
    and the fitted reference line obtained from scipy.stats.probplot. This avoids
    duplicate plotting behavior sometimes observed in interactive environments
    (e.g., Jupyter notebooks).
    
    Parameters
    ----------
    df_counts : pd.DataFrame
        Input DataFrame containing numeric data. Each column is interpreted as an
        independent sample distribution. All columns must be numeric. NaN values
        are automatically removed on a per-column basis.
    
    dist : str or scipy.stats.rv_continuous, default="norm"
        The theoretical distribution used for comparison in the Q–Q plot.
        It can be either:
            - A string name of a distribution recognized by scipy.stats
              (e.g., "norm", "expon", "gamma").
            - A scipy.stats continuous distribution object.
    
    ncols : int, default=3
        Number of columns in the subplot grid layout. The number of rows is
        automatically calculated based on the total number of DataFrame columns.
    
    figsize : tuple[int, int] or None, default=None
        Figure size in inches as (width, height). If None, the size is
        automatically determined as (5 * ncols, 5 * nrows).
    
    constrained_layout : bool, default=False
        Whether to use Matplotlib's constrained layout engine for improved
        spacing between subplots.
    
    title_prefix : str, default="Q-Q plot for"
        Prefix string added to each subplot title. The column name is appended
        after this prefix.
    
    save_path : str or None, default=None
        If provided, the figure is saved to this file path using the specified dpi.
    
    show_plot : bool, default=True
        If True, displays the figure using plt.show(). If False, the figure is
        closed after creation (useful for batch processing or scripted workflows).
    
    dpi : int, default=100
        Resolution (dots per inch) of the figure.
    
    palette : dict[str, str] or None, default=None
        Dictionary specifying colors for plot elements:
            - "points": color for sample quantile points
            - "line": color for reference line
        If None, defaults to {"points": "blue", "line": "red"}.
    
    marker : str, default="o"
        Marker style for sample quantile points.
    
    line_style : str, default="-"
        Line style for the fitted reference line.
    
    font_size : int, default=12
        Font size used for subplot titles.
    
    Returns
    -------
    matplotlib.figure.Figure
        The generated Matplotlib Figure object containing all Q–Q subplots.
    
    Raises
    ------
    TypeError
        If df_counts is not a pandas DataFrame.
    
    ValueError
        If df_counts is empty.
        If any column in df_counts is non-numeric.
        If ncols is not a positive integer.
    
    Notes
    -----
    - Columns containing fewer than two non-NaN observations are skipped.
    - The regression line parameters (slope and intercept) are obtained directly
      from scipy.stats.probplot to ensure consistency with the theoretical
      quantile computation.
    - The function does not modify the input DataFrame.
    - Returning the Figure object allows further customization or integration
      into larger visualization pipelines.
    
    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> df = pd.DataFrame({
    ...     "A": np.random.normal(size=100),
    ...     "B": np.random.normal(loc=2, scale=1.5, size=100)
    ... })
    >>> fig = visualizar_qq_plots(df, dist="norm", ncols=2)
    """

    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(df_counts, pd.DataFrame):
        raise TypeError("df_counts must be a pandas DataFrame.")

    if df_counts.empty:
        raise ValueError("df_counts is empty.")

    if not all(np.issubdtype(dtype, np.number) for dtype in df_counts.dtypes):
        raise ValueError("All columns in df_counts must be numeric.")

    if ncols <= 0:
        raise ValueError("ncols must be a positive integer.")

    # -----------------------------
    # Layout calculation
    # -----------------------------
    num_cols = len(df_counts.columns)
    nrows = (num_cols + ncols - 1) // ncols

    if figsize is None:
        figsize = (5 * ncols, 5 * nrows)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        constrained_layout=constrained_layout,
        dpi=dpi
    )

    axes = np.atleast_1d(axes).flatten()

    # -----------------------------
    # Default palette
    # -----------------------------
    if palette is None:
        palette = {"points": "blue", "line": "red"}

    # -----------------------------
    # Generate Q-Q plots
    # -----------------------------
    for i, col in enumerate(df_counts.columns):

        ax = axes[i]
        data = df_counts[col].dropna()

        if len(data) < 2:
            ax.axis("off")
            continue

        # Proper unpacking of probplot
        (osm, osr), (slope, intercept, r) = stats.probplot(data, dist=dist)

        osm = np.asarray(osm)
        osr = np.asarray(osr)

        # Scatter points
        ax.plot(
            osm,
            osr,
            linestyle="None",
            marker=marker,
            color=palette.get("points", "blue")
        )

        # Reference line
        ax.plot(
            osm,
            slope * osm + intercept,
            linestyle=line_style,
            color=palette.get("line", "red")
        )

        ax.set_title(f"{title_prefix} {col}", fontsize=font_size)
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    # -----------------------------
    # Save / show
    # -----------------------------
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return fig


def test_normality(
    df_counts: pd.DataFrame,
    dist: str = "norm",
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Perform the Anderson–Darling goodness-of-fit test for each column
    of a numeric DataFrame and automatically evaluate normality at a
    specified significance level.

    Each column is treated as an independent sample. NaN values
    are removed prior to testing.

    Parameters
    ----------
    df_counts : pd.DataFrame
        Input DataFrame containing numeric data. Each column is tested
        independently. All columns must be numeric.

    dist : str, default="norm"
        The theoretical distribution to test against.
        Default is "norm" (normal distribution).

    alpha : float, default=0.05
        Significance level used to determine whether the null hypothesis
        is rejected. Must match one of the significance levels provided
        by scipy.stats.anderson (typically 15%, 10%, 5%, 2.5%, 1%).

    Returns
    -------
    pd.DataFrame
        A DataFrame indexed by column name containing:
        - statistic: Anderson-Darling test statistic
        - critical_value: critical value corresponding to alpha
        - significance_level: matched significance level
        - n: number of valid observations
        - is_normal: boolean indicating whether normality is NOT rejected
          at the specified alpha

    Raises
    ------
    TypeError
        If df_counts is not a pandas DataFrame.

    ValueError
        If df_counts is empty.
        If any column is non-numeric.
        If alpha is not supported by scipy.stats.anderson.
        If a column has fewer than 2 valid observations.

    Notes
    -----
    - The null hypothesis of the Anderson–Darling test is that the data
      follow the specified distribution.
    - Normality is considered plausible when:
          statistic < critical_value
    - scipy.stats.anderson does not compute p-values; therefore,
      comparison against tabulated critical values is required.
    - The function does not modify the input DataFrame.
    """

    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(df_counts, pd.DataFrame):
        raise TypeError("df_counts must be a pandas DataFrame.")

    if df_counts.empty:
        raise ValueError("df_counts is empty.")

    if not all(np.issubdtype(dtype, np.number) for dtype in df_counts.dtypes):
        raise ValueError("All columns in df_counts must be numeric.")

    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1.")

    results = []

    for col in df_counts.columns:

        data = df_counts[col].dropna()

        if len(data) < 2:
            raise ValueError(
                f"Column '{col}' contains fewer than 2 valid observations."
            )

        ad_result = stats.anderson(data, dist=dist)

        # Convert significance levels from % to proportion
        significance_levels = ad_result.significance_level / 100

        # Find closest matching alpha
        if alpha not in significance_levels:
            raise ValueError(
                f"alpha={alpha} is not available. "
                f"Available levels: {significance_levels.tolist()}"
            )

        idx = list(significance_levels).index(alpha)

        critical_value = ad_result.critical_values[idx]
        statistic = ad_result.statistic

        is_normal = statistic < critical_value

        results.append({
            "column": col,
            "statistic": statistic,
            "critical_value": critical_value,
            "significance_level": alpha,
            "n": len(data),
            "is_normal": is_normal
        })

    return pd.DataFrame(results).set_index("column")



def test_homogeneity(
    df_counts: pd.DataFrame,
    treatments: Dict[str, List[str]],
    test: str = "fligner",
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Perform homogeneity of variance tests across treatment groups.

    This function applies either Levene's test or the Fligner–Killeen test
    to assess equality of variances across specified treatment groups.

    Each treatment is defined as a dictionary entry where:
        - key: treatment name
        - value: list of column names belonging to that treatment

    Parameters
    ----------
    df_counts : pd.DataFrame
        Numeric DataFrame containing the data. Columns must correspond
        to sample replicates.

    treatments : dict[str, list[str]]
        Dictionary mapping treatment names to lists of column names
        belonging to each treatment group.

    test : str, default="fligner"
        Statistical test to use. Options:
            - "levene"
            - "fligner"

    alpha : float, default=0.05
        Significance level for determining homogeneity of variances.

    Returns
    -------
    pd.DataFrame
        A DataFrame indexed by treatment name containing:
        - test: name of the statistical test used
        - statistic: test statistic
        - p_value: p-value of the test
        - n_groups: number of groups compared
        - is_homoscedastic: True if variances are considered equal
          at the specified alpha level

    Raises
    ------
    TypeError
        If df_counts is not a pandas DataFrame.
        If treatments is not a dictionary.

    ValueError
        If df_counts is empty.
        If any column is non-numeric.
        If a specified column does not exist in df_counts.
        If a treatment contains fewer than 2 groups.
        If test is not "levene" or "fligner".
        If alpha is not between 0 and 1.

    Notes
    -----
    - The null hypothesis of both tests is that variances are equal
      across groups.
    - Homoscedasticity is considered plausible when:
          p_value >= alpha
    - Fligner–Killeen is more robust to non-normality.
    - Levene's test assumes approximate normality but is widely used.
    - The function does not modify the input DataFrame.
    """

    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(df_counts, pd.DataFrame):
        raise TypeError("df_counts must be a pandas DataFrame.")

    if not isinstance(treatments, dict):
        raise TypeError("treatments must be a dictionary.")

    if df_counts.empty:
        raise ValueError("df_counts is empty.")

    if not all(np.issubdtype(dtype, np.number) for dtype in df_counts.dtypes):
        raise ValueError("All columns in df_counts must be numeric.")

    if test not in {"levene", "fligner"}:
        raise ValueError("test must be either 'levene' or 'fligner'.")

    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1.")

    results = []

    for treatment, columns in treatments.items():

        if not isinstance(columns, list) or len(columns) < 2:
            raise ValueError(
                f"Treatment '{treatment}' must contain at least two groups."
            )

        for col in columns:
            if col not in df_counts.columns:
                raise ValueError(
                    f"Column '{col}' in treatment '{treatment}' "
                    "does not exist in df_counts."
                )

        data_groups = [df_counts[col].dropna() for col in columns]

        if any(len(group) < 2 for group in data_groups):
            raise ValueError(
                f"All groups in treatment '{treatment}' "
                "must contain at least two observations."
            )

        # -----------------------------
        # Statistical test
        # -----------------------------
        if test == "levene":
            stat, p_value = stats.levene(*data_groups)
            test_name = "Levene"

        else:
            stat, p_value = stats.fligner(*data_groups)
            test_name = "Fligner-Killeen"

        is_homoscedastic = p_value >= alpha

        results.append({
            "treatment": treatment,
            "test": test_name,
            "statistic": stat,
            "p_value": p_value,
            "n_groups": len(data_groups),
            "is_homoscedastic": is_homoscedastic
        })

    return pd.DataFrame(results).set_index("treatment")



def count_zeros(
    df_counts: pd.DataFrame,
    return_percentage: bool = True,
    threshold: Optional[float] = None
) -> pd.DataFrame:
    """
    Count the number of zero values per column in a numeric DataFrame
    and compute their percentage relative to the total number of rows.

    Optionally flag columns exceeding a given zero-percentage threshold.

    Parameters
    ----------
    df_counts : pd.DataFrame
        Input DataFrame containing numeric data. Each column is treated
        independently.

    return_percentage : bool, default=True
        Whether to compute and return the percentage of zeros per column.

    threshold : float | None, default=None
        If provided, must be between 0 and 100.
        Columns with zero_percentage > threshold will be flagged
        in an additional boolean column named "above_threshold".

    Returns
    -------
    pd.DataFrame
        A DataFrame indexed by column name containing:
        - zero_count: number of zero values
        - n: total number of observations
        - zero_percentage: percentage of zero values (if requested)
        - above_threshold: boolean flag (if threshold provided)

    Raises
    ------
    TypeError
        If df_counts is not a pandas DataFrame.

    ValueError
        If df_counts is empty.
        If any column is non-numeric.
        If threshold is not between 0 and 100.

    Notes
    -----
    - NaN values are not counted as zeros.
    - Percentage is computed as:
          (number of zeros / total rows) * 100
    - The function does not modify the input DataFrame.
    - Useful for evaluating sparsity or zero inflation
      in RNA-seq or count-based datasets.
    """

    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(df_counts, pd.DataFrame):
        raise TypeError("df_counts must be a pandas DataFrame.")

    if df_counts.empty:
        raise ValueError("df_counts is empty.")

    if not all(np.issubdtype(dtype, np.number) for dtype in df_counts.dtypes):
        raise ValueError("All columns in df_counts must be numeric.")

    if threshold is not None:
        if not isinstance(threshold, (int, float)):
            raise TypeError("threshold must be a numeric value between 0 and 100.")
        if not (0 <= threshold <= 100):
            raise ValueError("threshold must be between 0 and 100.")

    total_rows = len(df_counts)
    zero_counts = (df_counts == 0).sum()

    results = pd.DataFrame({
        "zero_count": zero_counts,
        "n": total_rows
    })

    if return_percentage:
        results["zero_percentage"] = (
            results["zero_count"] / total_rows
        ) * 100

    if threshold is not None:
        if "zero_percentage" not in results:
            results["zero_percentage"] = (
                results["zero_count"] / total_rows
            ) * 100

        results["above_threshold"] = (
            results["zero_percentage"] > threshold
        )

    return results



def run_count_data_qc(
    df: pd.DataFrame,
    treatments: Dict[str, List[str]],
    *,
    analyze_zeros: bool = True,
    zero_kwargs: Optional[Dict[str, Any]] = None,

    compute_statistics: bool = True,
    statistics_kwargs: Optional[Dict[str, Any]] = None,

    visualize: bool = True,
    visualization_kwargs: Optional[Dict[str, Any]] = None,

    run_normality_test: bool = True,
    normality_kwargs: Optional[Dict[str, Any]] = None,

    run_homogeneity_test: bool = True,
    homogeneity_kwargs: Optional[Dict[str, Any]] = None,

) -> Dict[str, object]:

    """
    Execute a complete exploratory quality control (QC) pipeline for count data.

    This function orchestrates multiple exploratory statistical analyses
    typically performed prior to modeling count-based datasets
    (e.g., RNA-seq expression matrices). The pipeline integrates:

        - Zero count analysis
        - Descriptive statistics computation
        - Visualization (boxplots, histograms, Q–Q plots)
        - Normality testing
        - Homogeneity of variance testing

    Each step can be individually enabled/disabled and receives its own
    configuration via dedicated ``*_kwargs`` parameters. This design
    allows flexible control over output formats (e.g., dict vs DataFrame)
    and statistical settings without modifying internal functions.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing numeric count data.
        Rows typically represent features (e.g., genes),
        and columns represent samples.
        All selected columns must be numeric.

    treatments : dict[str, list[str]]
        Dictionary mapping treatment names to lists of column names.
        Example:
            {
                "Control": ["C1", "C2"],
                "TreatmentA": ["T1", "T2", "T3"]
            }

        All specified columns must exist in ``df``.

    analyze_zeros : bool, default=True
        Whether to compute zero-count statistics using ``count_zeros``.

    zero_kwargs : dict[str, Any] or None, default=None
        Optional keyword arguments passed to ``count_zeros``.
        Example:
            {
                "return_percentage": True,
                "threshold": 50
            }

    compute_statistics : bool, default=True
        Whether to compute descriptive statistics using
        ``calculate_statistics``.

    statistics_kwargs : dict[str, Any] or None, default=None
        Optional keyword arguments passed to ``calculate_statistics``.
        Example:
            {
                "return_format": "dataframe",
                "include_mode": False,
                "additional_metrics": ["variance", "cv"]
            }

        This parameter controls the format of the returned statistics
        (e.g., dict, DataFrame, or tuple).

    visualize : bool, default=True
        Whether to generate visualizations using
        ``visualize_counts`` and ``visualizar_qq_plots``.

    visualization_kwargs : dict[str, Any] or None, default=None
        Optional keyword arguments passed to ``visualize_counts``.
        Q–Q plots currently do not receive additional kwargs.

    run_normality_test : bool, default=True
        Whether to perform normality testing using ``test_normality``.

    normality_kwargs : dict[str, Any] or None, default=None
        Optional keyword arguments passed to ``test_normality``.
        Example:
            {
                "alpha": 0.05
            }

    run_homogeneity_test : bool, default=True
        Whether to perform homogeneity of variance testing using
        ``test_homogeneity``.

    homogeneity_kwargs : dict[str, Any] or None, default=None
        Optional keyword arguments passed to ``test_homogeneity``.
        Example:
            {
                "test": "fligner",
                "alpha": 0.05
            }

    Returns
    -------
    dict[str, object]
        Dictionary containing results from each executed step.
        Possible keys include:

        - "zero_summary" : pandas.DataFrame or dict
        - "statistics" : dict, pandas.DataFrame, or tuple
        - "normality" : pandas.DataFrame
        - "homogeneity" : pandas.DataFrame

        The exact structure of each value depends on the corresponding
        ``*_kwargs`` provided to each sub-function.

    Raises
    ------
    TypeError
        If ``df`` is not a pandas DataFrame.
        If ``treatments`` is not a dictionary.

    ValueError
        If ``df`` is empty.
        If any treatment column is missing in ``df``.

    Notes
    -----
    - This function acts strictly as an orchestration layer.
      It does not modify or post-process the outputs of the
      underlying statistical functions.
    - Output formats are controlled entirely through the
      respective ``*_kwargs`` parameters.
    - All statistical computations are performed column-wise
      (per sample).
    - The pipeline does not apply normalization or transformation.
      It is intended for exploratory pre-model diagnostics.

    Examples
    --------
    >>> qc = run_count_data_qc(
    ...     df_counts,
    ...     treatments,
    ...     statistics_kwargs={
    ...         "return_format": "dataframe",
    ...         "additional_metrics": ["variance", "cv"]
    ...     },
    ...     homogeneity_kwargs={
    ...         "test": "fligner",
    ...         "alpha": 0.01
    ...     }
    ... )
    >>> qc["statistics"].head()
    """

    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if not isinstance(treatments, dict):
        raise TypeError("treatments must be a dictionary.")

    if df.empty:
        raise ValueError("df is empty.")

    # Flatten treatment columns
    all_columns = [col for cols in treatments.values() for col in cols]

    missing_cols = set(all_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"The following treatment columns are missing in df: {missing_cols}"
        )

    df_counts = df[all_columns].copy()

    results: Dict[str, object] = {}

    # Ensure kwargs are dictionaries
    zero_kwargs = zero_kwargs or {}
    statistics_kwargs = statistics_kwargs or {}
    visualization_kwargs = visualization_kwargs or {}
    normality_kwargs = normality_kwargs or {}
    homogeneity_kwargs = homogeneity_kwargs or {}

    # -----------------------------
    # Zero analysis
    # -----------------------------
    if analyze_zeros:
        zero_summary = count_zeros(
            df_counts,
            **zero_kwargs
        )
        results["zero_summary"] = zero_summary

    # -----------------------------
    # Descriptive statistics
    # -----------------------------
    if compute_statistics:
        stats_results = calculate_statistics(
            df_counts,
            **statistics_kwargs
        )
        results["statistics"] = stats_results

    # -----------------------------
    # Visualization
    # -----------------------------
    if visualize:
        visualize_counts(df_counts, **visualization_kwargs)
        visualizar_qq_plots(df_counts)

    # -----------------------------
    # Normality test
    # -----------------------------
    if run_normality_test:
        normality_results = test_normality(
            df_counts,
            **normality_kwargs
        )
        results["normality"] = normality_results

    # -----------------------------
    # Homogeneity test
    # -----------------------------
    if run_homogeneity_test:
        homogeneity_results = test_homogeneity(
            df_counts,
            treatments=treatments,
            **homogeneity_kwargs
        )
        results["homogeneity"] = homogeneity_results

    return results


def filter_all_zero_rows(
    df: pd.DataFrame,
    count_columns: List[str]
) -> pd.DataFrame:
    """
    Remove rows that contain only zeros across specified columns.

    This function removes rows (e.g., genes) whose counts
    are zero in all selected columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing count data.

    count_columns : list of str
        List of column names to evaluate.
        All specified columns must exist in `df`.

    Returns
    -------
    pandas.DataFrame
        DataFrame with all-zero rows removed.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
        If count_columns is not a list of strings.

    ValueError
        If df is empty.
        If any specified column is missing in df.

    Notes
    -----
    - Filtering is performed row-wise.
    - Rows with total count equal to zero are removed.
    - The original DataFrame is not modified.
    """

    # ---------------- Input validation ----------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("df is empty.")

    if not isinstance(count_columns, list) or not all(
        isinstance(col, str) for col in count_columns
    ):
        raise TypeError("count_columns must be a list of strings.")

    missing_cols = set(count_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"The following columns are missing in df: {missing_cols}"
        )

    # ---------------- Filtering logic ----------------
    row_sums = df[count_columns].sum(axis=1)
    return df[row_sums > 0]



def filter_by_total_count(
    df: pd.DataFrame,
    count_columns: List[str],
    min_count: float
) -> pd.DataFrame:
    """
    Filter rows based on minimum total count across specified columns.

    This function retains only rows whose summed counts across the
    specified columns are greater than or equal to a given threshold.
    It is typically used to remove low-expression features
    (e.g., genes) prior to downstream analysis.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing count data.
        Rows typically represent features (e.g., genes),
        and columns represent samples.

    count_columns : list of str
        List of column names containing count values to be summed.
        All specified columns must exist in `df`.

    min_count : float
        Minimum total count threshold.
        Rows with total count >= min_count are retained.

    Returns
    -------
    pandas.DataFrame
        Filtered DataFrame containing only rows
        that meet the total count threshold.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
        If count_columns is not a list of strings.
        If min_count is not numeric.

    ValueError
        If df is empty.
        If any specified column is missing in df.
        If min_count is negative.

    Notes
    -----
    - Filtering is performed row-wise.
    - This method does not modify the original DataFrame.
    - The returned DataFrame preserves the original index.
    - Commonly used in RNA-seq preprocessing to remove
      lowly expressed genes before normalization.

    Examples
    --------
    >>> filtered = filter_by_total_count(
    ...     df_counts,
    ...     count_columns=["Sample1", "Sample2", "Sample3"],
    ...     min_count=10
    ... )
    >>> filtered.shape
    """
    # ---------------- Input validation ----------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("df is empty.")

    if not isinstance(count_columns, list) or not all(
        isinstance(col, str) for col in count_columns
    ):
        raise TypeError("count_columns must be a list of strings.")

    missing_cols = set(count_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"The following columns are missing in df: {missing_cols}"
        )

    if not isinstance(min_count, (int, float)):
        raise TypeError("min_count must be numeric.")

    if min_count < 0:
        raise ValueError("min_count must be non-negative.")

    # ---------------- Filtering logic ----------------
    total_counts = df[count_columns].sum(axis=1)
    return df[total_counts >= min_count]



def filter_by_sample_percentage(
    df: pd.DataFrame,
    treatments: Dict[str, List[str]],
    min_count: float,
    min_percentage: float
) -> pd.DataFrame:
    """
    Filter rows based on minimum count present in a minimum
    percentage of samples within each treatment group.

    A row (e.g., gene) is retained if it has counts >= min_count
    in at least `min_percentage` of samples within at least one
    treatment group.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing count data.
        Rows typically represent genes,
        and columns represent samples.

    treatments : dict of {str: list of str}
        Dictionary mapping treatment names to lists of
        column names (samples) belonging to that treatment.

    min_count : float
        Minimum count threshold per sample.

    min_percentage : float
        Minimum fraction of samples (between 0 and 1)
        within a treatment that must satisfy min_count.

    Returns
    -------
    pandas.DataFrame
        Filtered DataFrame containing rows that meet
        the filtering criteria.

    Raises
    ------
    TypeError
        If input types are incorrect.

    ValueError
        If df is empty.
        If treatment columns are missing.
        If min_percentage is not between 0 and 1.
        If min_count is negative.

    Notes
    -----
    - Filtering is performed per treatment.
    - A gene is retained if it passes the threshold
      in at least one treatment group.
    - The original DataFrame is not modified.
    """

    # ---------------- Input validation ----------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("df is empty.")

    if not isinstance(treatments, dict):
        raise TypeError("treatments must be a dictionary.")

    if not all(isinstance(k, str) for k in treatments.keys()):
        raise TypeError("All treatment names must be strings.")

    if not all(
        isinstance(v, list) and all(isinstance(col, str) for col in v)
        for v in treatments.values()
    ):
        raise TypeError(
            "Each treatment must map to a list of column names (strings)."
        )

    all_columns = set(col for cols in treatments.values() for col in cols)
    missing_cols = all_columns - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"The following treatment columns are missing in df: {missing_cols}"
        )

    if not isinstance(min_count, (int, float)):
        raise TypeError("min_count must be numeric.")

    if min_count < 0:
        raise ValueError("min_count must be non-negative.")

    if not isinstance(min_percentage, (int, float)):
        raise TypeError("min_percentage must be numeric.")

    if not (0 <= min_percentage <= 1):
        raise ValueError("min_percentage must be between 0 and 1.")

    # ---------------- Filtering logic ----------------
    keep_mask = pd.Series(False, index=df.index)

    for treatment, columns in treatments.items():
        min_samples = int(np.ceil(min_percentage * len(columns)))

        treatment_mask = (
            df[columns]
            .ge(min_count)
            .sum(axis=1)
            >= min_samples
        )

        keep_mask = keep_mask | treatment_mask

    return df[keep_mask]



def run_expression_filtering(
    df: pd.DataFrame,
    count_columns: List[str],
    treatments: Dict[str, List[str]],
    *,
    method: Literal["total_count", "sample_percentage"] = "total_count",
    min_count: float = 10,
    min_percentage: float = 0.5,
    remove_all_zero: bool = True,
) -> pd.DataFrame:
    """
    Run expression-based gene filtering prior to downstream analysis.

    This pipeline applies configurable filtering strategies to remove
    lowly expressed genes from count data.

    Parameters
    ----------
    df : pandas.DataFrame
        Input count matrix (rows = genes, columns = samples).

    count_columns : list of str
        Columns containing count data.

    treatments : dict of {str: list of str}
        Mapping of treatment names to sample columns.

    method : {"total_count", "sample_percentage"}, default="total_count"
        Filtering strategy:
        - "total_count": filter by global summed counts.
        - "sample_percentage": filter by consistency within treatments.

    min_count : float, default=10
        Minimum count threshold.

    min_percentage : float, default=0.5
        Minimum fraction of samples per treatment required
        (used only if method="sample_percentage").

    remove_all_zero : bool, default=True
        Whether to remove genes with zero counts across all samples
        before applying the selected filtering method.

    Returns
    -------
    pandas.DataFrame
        Filtered count matrix ready for downstream analysis.
    """

    filtered_df = df.copy()

    # Step 1: Remove completely silent genes
    if remove_all_zero:
        filtered_df = filter_all_zero_rows(
            filtered_df,
            count_columns=count_columns
        )

    # Step 2: Apply selected method
    if method == "total_count":
        filtered_df = filter_by_total_count(
            filtered_df,
            count_columns=count_columns,
            min_count=min_count
        )

    elif method == "sample_percentage":
        filtered_df = filter_by_sample_percentage(
            filtered_df,
            treatments=treatments,
            min_count=min_count,
            min_percentage=min_percentage
        )

    else:
        raise ValueError(
            "Invalid method. Use 'total_count' or 'sample_percentage'."
        )

    return filtered_df

