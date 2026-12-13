# Red Wine Quality ML Project

## Student information
- Full name: [Fill in your full name]
- Group number: [Fill in your group number]

## Files
- `ML_Project.ipynb`: reproducible workflow entry point.
- `wine_workflow.py`: data preparation, plots, pipelines, tuning, evaluation, and interpretation.
- `data/winequality-red.csv`: UCI red wine data subset included for offline reproducibility.
- `ML_Project_Report.pdf`: report generated from the run below.
- `figures/`: EDA, learning curve, regularization, and coefficient path figures.
- `results.json`, `permutation_importance.csv`, `largest_validation_errors.csv`: machine-readable run outputs.

## Run
Use Python 3.12. From this folder, install dependencies:

```bash
python -m pip install -r requirements.txt
```

Then open `ML_Project.ipynb` in Jupyter (or another notebook editor) and run all cells. If Jupyter is not installed, install it separately. Or run the workflow directly:

```bash
python wine_workflow.py
```

To personalize the report, replace the name/group placeholders in `make_report.py` and the notebook title cell, then run `python make_report.py`. The workflow uses a fixed random seed (42). Model search is performed on training data with five-fold CV. The validation set selects the model. The test set is evaluated once after selection. All learned preprocessing is inside pipelines.

## Data and references
The CSV is the red subset of the UCI Wine Quality dataset. It contains physicochemical measurements and an expert-assigned quality score for Vinho Verde samples. Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/186/wine%2Bquality. Original paper: P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis (2009), “Modeling wine preferences by data mining from physicochemical properties,” *Decision Support Systems*, 47(4), 547–553. https://doi.org/10.1016/j.dss.2009.05.016.

