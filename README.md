# Extended-LESO

Extended-LESO is a two-stage machine learning framework for satellite-based surface air pollutant estimation. It integrates LightGBM for satellite column gap filling with Deep Forest for surface concentration estimation.


## Usage

Use Python 3.8 and set the input paths. Dates come from the NetCDF files. The extent of `inputs/mask.tif` defines the study area. For existing models, set `study_bounds` in `data_utils.py` to the original training extent. Data and trained models are not included.

**1. Fill satellite columns** using satellite and ERA5 NetCDF files.

```bash
python -m pip install -r requirements.txt
python train_fill_model.py
python apply_gapfill.py
```

**2. Estimate surface concentrations.** Prepare `data/stations.pkl` by matching daily station observations (`site`) with the completed columns and ERA5 fields. See `data_utils.py` for the feature names.

```bash
python train_model.py
python predict_surface.py
```

For optional sample-based ten-fold cross-validation, run `python train_model.py --cv`.

