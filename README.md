# BulkSeq Workflow Tools



**See the latest release in the Releases section.**



---



## Table of Contents

1. [Authors / Contributors](#authors--contributors)
2. [Overview](#overview)
3. [DOI / Citation](#doi--citation)
4. [Key Features](#key-features)
   - [Modular Design](#modular-design)
   - [Built-in Pipelines](#built-in-pipelines)
   - [Reproducibility & Structured Preprocessing](#reproducibility--structured-preprocessing)
   - [Multi-Normalization Strategies](#multi-normalization-strategies)
   - [Safe Data Handling](#safe-data-handling)
5. [Modules](#modules)
   - [preprocessing_and_io](#preprocessing_and_io)
   - [stats_and_data_quality](#stats_and_data_quality)
   - [filters_and_zeros_control](#filters_and_zeros_control)
   - [normalization_tools](#normalization_tools)
6. [Novelty & Advantages](#novelty--advantages)
7. [Installation](#installation)
8. [Example Notebook](#example-notebook)
9. [Example Figures](#example-figures)
10. [How to Run the Example Notebook](#how-to-run-the-example-notebook)
11. [Example Datasets](#example-datasets)
12. [Requirements](#requirements)


---



## Authors / Contributors



- **Clarisa Manzone Rodriguez, PhD** – Lead Developer  

&nbsp; Facultad de Ciencias Químicas, UNC-CIBICI, CONICET  



- **Sofía Carla Angiolini, PhD** – Collaborator  

&nbsp; Facultad de Ciencias Químicas, UNC-CIBICI, CONICET  



- **Claudia Elena Sotomayor, PI** – Collaborator  

&nbsp; Facultad de Ciencias Químicas, UNC-CIBICI, CONICET  



- **Pablo Iribarren, PI** – Project Director  

&nbsp; Facultad de Ciencias Químicas, UNC-CIBICI, CONICET  



---



## Overview



**BulkSeq Workflow Tools** is a modular Python library designed to streamline preprocessing, quality control, normalization, and exploratory analysis of bulk RNA-seq datasets.



Data curation is often the most time-consuming and error-prone stage of analysis pipelines. This library provides a structured and reproducible framework to address that challenge by offering flexible utilities and integrated pipelines for dataset preparation prior to downstream statistical or biological interpretation.



Although validated using bulk RNA-seq datasets, the modular architecture allows adaptation to other biological or non-biological tabular datasets with minimal modifications.



The library combines:



- Robust preprocessing tools  

- Data quality diagnostics  

- Statistical exploration  

- Flexible normalization strategies  

- Automated pipelines  



This makes it suitable for both exploratory analysis and reproducible research workflows.



---



## DOI / Citation



## DOI / Citation

If you use this software, please cite it as:

> Manzone Rodriguez C., Angiolini S.C., Sotomayor C.E., Iribarren P. (2026).  
> **BulkSeq Workflow Tools.** Zenodo.  
> https://doi.org/10.5281/zenodo.18829690

This DOI represents all versions of the software. For version-specific citation, please refer to the corresponding GitHub Release.

---



## Key Features



- Modular design for flexible workflow construction

- Built-in pipelines for automated analysis

- Designed for reproducibility and structured preprocessing

- Compatible with local and cloud environments (including Colab)

- Supports multiple normalization strategies for method comparison

- Safe data handling and structured reporting

- Adaptable to different dataset types beyond RNA-seq



---



## Modules



### preprocessing_and_io

Utilities for loading, inspecting, preprocessing, and saving datasets.



Includes:

- Automatic file type and delimiter detection

- Structured dataset summaries

- Column renaming and normalization

- Column reordering tools

- Safe incremental saving (CSV, TSV, Excel, Parquet)

- Google Colab environment detection and Drive mounting



---



### stats_and_data_quality

Tools for dataset exploration, diagnostics, and missing data handling.



Includes:

- Numeric and categorical summaries

- Duplicate detection

- Missing value visualization (barplots, pie charts, heatmaps, matrices)

- Pattern exploration for missing data

- Replicate-aware filtering

- Imputation strategies (mean, median, mode, zero, KNN)



---



### filters_and_zeros_control

Quality control and filtering toolkit for high-throughput datasets.



Includes:

- Total counts per sample statistics

- Detection of low-count or outlier samples

- Publication-ready visualizations

- Sparsity and zero-inflation analysis

- Normality and variance checks

- Feature filtering based on expression thresholds



---



### normalization_tools

Normalization and transformation methods for count-based datasets.



Includes:

- CPM normalization

- FPKM and TPM calculation

- Log transformation

- Row-wise Z-score scaling

- DESeq2-based normalization (PyDESeq2)

- Metadata construction for DESeq2 workflows

- Preservation of non-count metadata columns



---



## Novelty & Advantages



- **Focus on data curation** — Designed to solve the most time-consuming stage of analysis pipelines.

- **Normalization comparison framework** — Easily test different normalization methods to determine which best fits your dataset.

- **Pipeline-ready architecture** — Functions can be used individually or as automated workflows.

- **Reproducibility-first design** — Structured outputs, deterministic processing, and clear reporting.

- **Highly modular** — Users can integrate only the components they need.

- **Cross-dataset compatibility** — Works with RNA-seq and any structured tabular data with minimal adaptation.



---



## Installation



**Note: ** Python 3.11 or higher is recommended.



```bash

python --version

```



Clone the repository and install dependencies:



```bash

git clone <URL-of-your-repository>

cd "Library development"

pip install -r requirements.txt

```



Example:



```bash

git clone https://github.com/clarisamanzone/bulkseq_workflow_tools.git

```



---



## Example Notebook



A complete example notebook is included:



- `notebooks/example_notebook.ipynb`



This notebook demonstrates:



- Dataset loading and preprocessing

- Data quality diagnostics

- Filtering strategies

- Multiple normalization approaches

- Comparison of normalization outputs

- Preparation for downstream analyses



> The notebook is self-contained — run all cells sequentially to reproduce results.



---



## Example Figures



---



### Filtering & Quality Control 



#### Total Counts Boxplot

![Total Counts Boxplot](./notebooks/figures/total_counts_bplot.png)



#### Total Counts Report

![Total Counts Report](./notebooks/figures/total_count_report.png)



#### Counts Distribution Boxplot

![Counts Distribution Boxplot](./notebooks/figures/figures_boxplot.png)



#### Counts Distribution Histogram

![Counts Distribution Histogram](./notebooks/figures/figures_histograms.png)



#### Zero Inflation Control

![Zeros Table](./notebooks/figures/zeros_table.png)



---



### Statistics & Data Quality 



#### General Statistics Summary

![General Statistics](./notebooks/figures/stats_general.png)



#### Additional Statistical Metrics

![Extra Metrics](./notebooks/figures/stats_extra_metrics.png)



#### Missing Values Heatmap

![Missing Heatmap](./notebooks/figures/missing_heatmap.png)



#### Missing Values Pie Chart

![Missing Pie](./notebooks/figures/missing_pie.png)



#### Statistical Test Results

![Stat Test Results](./notebooks/figures/stat_test_res.png)



#### Variance Homogeneity Test

![Variance Test](./notebooks/figures/var_test.png)



#### Q–Q Plots

![QQ Plot](./notebooks/figures/qq_plot.png)



---



### Notes



All figures shown above were generated directly using functions from the library.  

They demonstrate diagnostic capabilities, quality control tools, statistical testing utilities, and exploratory visualization features available within the workflow.



---



## How to Run the Example Notebook



1. Clone repository



```

git clone <URL-of-your-repository>

cd "Library development"

```



2. Install dependencies



```

pip install -r requirements.txt

```



3. Open notebook



- Jupyter Notebook

- JupyterLab

- Google Colab



4. Run all cells sequentially.



No path modification is required.



---



## Example Datasets



The example datasets included in this repository are derived from the publicly available GEO dataset  

**GSE109297**



For demonstration purposes:



- Only 200 genes were selected

- Values were modified internally by adding noise

- Data does not reflect original biological results



These datasets are provided **only to demonstrate library functionality**.



**Original study citation:**  

Qian J et al.  

*TLR2 Promotes Glioma Immune Evasion by Downregulating MHC Class II Molecules in Microglia.*



Available at:  

https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109297



---



## Requirements

This package requires:

- Python >= 3.10
- pip

All dependencies are listed in `requirements.txt`.

Install them automatically with:

```bash
pip install -r requirements.txt
```

