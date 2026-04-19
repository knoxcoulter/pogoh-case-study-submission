# CONTEXT+DATASET - POGOH Bike Share

This repository contains a CONTEXT+DATASET of the POGOH bike share data.

- `README.md` - This file contains a desction of the files and structure of the repository
- `data/` - The data folder - Not commited for space purposes, but here are the sub-directories expected by the `create_dataset.ipynb` script, and where to download each source from.
    - `raw/` - Instructor-provided POGOH data files. These will need to be read in to run `create_dataset.ipynb`, and updated monthly with new data in monthly retraining.
    - `tl_2025_42_tract/` - Geographic shapefile downloaded from US Census - https://www2.census.gov/geo/tiger/TIGER2025/TRACT/tl_2025_42_tract.zip
    - `ACSDT5Y2024/` - Median income data for all Census tracts in Allegheny County, downloaded from US Census - https://data.census.gov/table/ACSDT1Y2024.B19013?q=B19013&g=040XX00US42_050XX00US42003,42003$1400000
        - Filters applied in Census UI:
            - Data point: B19013 (median household income)
            - Geographies: State: Pennsylvania
            - Geographies: County: Allegheny County, Pennsylvania
            - All Census tracts within Allegheny County, Pennsylvania
    - `noaa_braddock_raw.csv` - Historical Pittsburgh weather data from the NOAA, Braddock LOCK 2 station (USC00360861) https://www.ncei.noaa.gov/access/past-weather/pittsburgh

    - `2022 Pricing.pdf` and `data/2025 Pricing Update.pdf` - Information about pricing changes. 
    - `raw/` - This directory contains the provided data files from POGOH.
    - `cleansed/` - Destination for the training and testing sets created in `data_preparation/create_dataset.ipynb`
        - This sub-directory will be automatically created when you unzip the `cleansed_data.zip` file
    - `CONTEXT.md` - This file contains the context of the data.

- `EDA/` - Contains EDA notebook

- `modeling/` - Contains modeling notebook

# Reproducing This Project

### Data Setup

The processed modeling datasets are included in `cleansed_data.zip` in the repo root.
Unzip it before running any notebooks:

```bash
# from the repo root
unzip cleansed_data.zip
```

This creates `data/cleansed_data/` containing `pogoh_train.csv` and `pogoh_test.csv`
exactly where `modeling/build_models.ipynb` and `deployment/deploy_model.ipynb` expect them.
No additional steps needed — unzip handles directory creation automatically.

Raw data sources (POGOH ride data, NOAA weather, Census shapefiles) are not included.
Download instructions are in the `data/` section above if you need to rerun
`data_preparation/create_dataset.ipynb` from scratch, which technical teams will need 
to do for monthly retraining.

### Streamlit Apps

Model artifacts are included in `deployment/artifacts/` — the Streamlit apps
can be launched immediately after cloning without rerunning any notebooks:

```bash
streamlit run deployment/full_prediction_ui.py      # analyst tool
streamlit run deployment/limited_prediction_ui.py   # leadership tool
```

To regenerate artifacts after retraining, run `deployment/deploy_model.ipynb`
top to bottom before relaunching the apps.

# Environment Setup

### Python Install

First, install Python. This project was built with 3.12. https://www.python.org/downloads/

### Create virtual Environment

Create a project folder on your machine, and set your project folder as the working directory:
- Example project folder path: `/Users/knoxcoulter/Documents/GitHub/knox_mds/cmpinf2910_case/project/POGOH_bike_share`
- `cd /Users/knoxcoulter/Documents/GitHub/knox_mds/cmpinf2910_case/project/POGOH_bike_share`

Create a virtual environment: `python3 -m venv .venv`

Activate it: `source .venv/bin/activate`

### Dependencies

Download and install all required dependencies into your activated venv: 
`pip install -r requirements.txt`

### Running EDA Notebook

EDA code is all contained in `EDA/eda_1.ipynb` and can be executed from there. Just be sure to set the kernel to use the venv you created in the root directory.

### Running Modeling Notebook

Modeling code is all contained in `modeling/build_models.ipynb` and can be executed from there. Just ensure the kernel is set to the venv created in the root directory.

### Running Deployed Model Notebook

Final linear regression model is trained and artifacts are written to `articacts/` for Streamlit app ingestion
in the `deployment/deploy_model.ipynb` notebook.
- See full deployment and retraining instructions in `deployment/README.md`
