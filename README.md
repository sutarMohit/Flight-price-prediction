# Flight Price Prediction — End-to-End ML Project

This project follows the supplied PRCP-1025 brief: EDA, a customer-facing fare prediction model, model comparison, and a challenges report. The primary deliverable is a single Jupyter notebook.

## Project structure

- `notebooks/Flight_Price_Prediction_End_to_End.ipynb` — complete project workflow.
- `src/flight_features.py` — reusable feature engineering transformer.
- `app.py` — optional Streamlit prediction interface.
- `data/` — place `Data_Train.xlsx` here (and optionally `Test_set.xlsx`).
- `models/` — trained model is saved here after running the notebook.
- `outputs/` — generated charts and model comparison report.
- `requirements.txt` — Python dependencies.

## Dataset

The assignment's dataset link is:
https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/flight-fare.zip

The download endpoint was not accessible from the build environment. Therefore, the dataset is not bundled and no model metrics or EDA findings are fabricated. Download the ZIP manually, extract `Data_Train.xlsx` into `data/`, then run the notebook. The notebook also accepts a file path entered in its first data-loading cell.

A public copy of the commonly used dataset structure is documented in the `krishnaik06/Flight-Price-Prediction` GitHub repository. Confirm that your downloaded file is the assignment dataset before interpreting results.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/Flight_Price_Prediction_End_to_End.ipynb` and run all cells from top to bottom.

## Run the web app

After the notebook trains and saves the model:

```bash
streamlit run app.py
```

## Important methodology notes

- This is a historical supervised regression dataset. It estimates fares represented in the dataset; it is not a real-time fare tracker.
- Train/validation/test splits are separated before model selection. The held-out test set is reserved for final evaluation.
- Preprocessing is fitted inside a scikit-learn Pipeline to reduce data leakage.
- The notebook compares MAE, RMSE and R². MAE/RMSE are in the dataset's fare units (typically INR).
- Model selection is based on validation MAE/RMSE, not on a made-up accuracy percentage.
