# ACDC Customer Segmentation

Data Mining, Group 07.

This project explores ACDC's coworking membership data, integrates external business-demography statistics, provides an interactive EDA dashboard and segments the members from value, behavioural and demographic perspectives.

## Project structure

| Path | Contents |
|---|---|
| `notebook/` | Project notebooks, numbered in execution order |
| `data/raw/` | Original ACDC dataset and external Eurostat CSV |
| `data/processed/` | Dashboard data (notebook 02_1), model inputs (notebook 03) and cluster assignments (notebook 04) |
| `dashboard/` | Standalone dashboard application and its assets |
| `docs/` | Supporting documentation and dashboard screenshots |
| `tools/` | Supporting scripts, including `build_dash_notebook.py` |
| `requirements.txt` | Python dependencies required to run the notebooks and dashboard |

## Data

Place both input files in `data/raw/`, keeping these filenames:

- `acdc_dataset.csv`
- `eurostat_business_demography_pt_2021_2023.csv`

## Notebook order

Read or execute the notebooks in the following order, running code cells from top to bottom:

1. `01_business_understanding.ipynb`: business context and project objectives.
2. `02_0_data_understanding.ipynb`: EDA, data-quality assessment and external data integration.
3. `02_1_dash_features.ipynb`: data cleaning and feature preparation for the dashboard.
4. `02_2_dash_app.ipynb`: interactive EDA dashboard.
5. `03_data_preparation.ipynb`: cleaning, imputation, feature engineering and scaling for the models.
6. `04_modeling.ipynb`: value, behavioural and demographic clustering, and the combined segments. This one takes several minutes to run.
7. `05_financial_impact.ipynb`: financial impact model (future CLV, cost-benefit, ROI per segment, return timeline, stress tests and Monte Carlo). It reads the outputs of notebooks 03 and 04.

Keep the notebooks inside `notebook/` and use that directory as the notebook working directory so relative paths resolve correctly.

Notebook 02_1 generates `data/processed/acdc_dash.parquet`, which is required by notebook 02_2 and the standalone application in `dashboard/app.py`. Notebook 03 generates the model inputs in `data/processed/`, which are required by notebook 04. Notebook 04 saves the cluster assignments in `data/processed/clustering/`, which are required by notebook 05.

The charts use Plotly. Each notebook contains its own copy of the chart style, so it can be read and run on its own. An internet connection is needed to see the charts in exported HTML files.

Include the supplied `dashboard/`, `docs/` and `tools/` folders with the project. Running the notebooks does not recreate the standalone dashboard code, assets, screenshots or helper scripts. Notebook 02_1 creates `data/processed/` and `docs/` if needed and writes the processed data and dashboard data dictionary.

## Requirements

Install the dependencies listed in `requirements.txt` before running the notebooks. Keep the pinned versions: pandas 3 reads some of the dates differently. Select the Python environment containing those dependencies as the notebook kernel.
