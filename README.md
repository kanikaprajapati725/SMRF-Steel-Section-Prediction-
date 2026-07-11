# SMRF Steel Section Prediction

This project evaluates machine-learning models that recommend steel **beam** and **column** section labels for Special Moment Resisting Frame (SMRF) configurations. The modelling workflow is contained in [`Untitled.ipynb`](Untitled.ipynb) and uses the labelled data in `DataSMRF.csv`.

> **Engineering notice:** These predictions are experimental decision-support outputs, not a substitute for code-compliant structural analysis, connection design, load combinations, detailing, or review by a qualified structural engineer.

## What is included

| File | Purpose |
| --- | --- |
| `Untitled.ipynb` | Main training, evaluation, plotting, and result-export notebook. |
| `DataSMRF.csv` | Source labelled dataset: 3,443 rows, 10 input features, and beam/column section targets. |
| `final_results.csv` | Latest notebook evaluation results for MLP, Decision Tree, Classifier Chain, and Random Forest. |
| `model_results.csv` | Earlier/broader model comparison that also includes F1 scores. |
| `le_beam.pkl` | Pickled NumPy array of the 17 beam-section class labels. |
| `le_col.pkl` | Pickled NumPy array of the 16 column-section class labels. |
| `best_beam.pkl`, `best_beam_model.pkl` | Pickled arrays listing the 10 beam-model input feature names. |
| `best_column.pkl`, `best_column_model.pkl` | Pickled arrays listing the 10 column-model input feature names. |
| `chain_beam_rf.pkl` | Pickled array listing the classifier-chain beam-model inputs. |
| `chain_column_rf.pkl` | Pickled array listing the classifier-chain column-model inputs, including `Pred_Beam`. |

The `.ipynb_checkpoints/` directory is Jupyter's automatic checkpoint folder and is not part of the project workflow.

## Dataset

`DataSMRF.csv` has no missing values. The inputs and prediction targets are:

| Type | Columns |
| --- | --- |
| Numerical inputs | `No_of_Storeys`, `Storey_Height_m`, `No_of_Bays_X`, `Bay_Length_X_m`, `No_of_Bays_Y`, `Bay_Length_Y_m`, `Live_Load_kPa`, `Floor_Finish_kPa`, `Seismic_Zone_Factor` |
| Categorical input | `Soil_Type` |
| Targets | `Target_Beam_Section`, `Target_Column_Section` |

There are 17 distinct beam labels and 16 distinct column labels. The notebook encodes each target with `LabelEncoder` before training.

## Method

The notebook performs an 80/20 train-test split (`random_state=42`) and applies the following preprocessing:

- standardizes the nine numerical inputs with `StandardScaler`;
- one-hot encodes `Soil_Type` with unknown-category handling enabled.

It then evaluates separate classifiers for beam and column targets:

- Random Forest (`n_estimators=300`)
- Decision Tree
- MLP classifier (`hidden_layer_sizes=(128, 64)`, `max_iter=1500`)
- XGBoost, only when the optional package is installed

It also evaluates a classifier chain: a Random Forest predicts the beam label first, then the predicted beam label is added as `Pred_Beam` when predicting the column label. Confusion matrices are shown for the model with the highest beam accuracy, and an accuracy chart compares all evaluated approaches.

## Results

`final_results.csv` records the latest run:

| Model | Beam accuracy | Column accuracy | Average accuracy |
| --- | ---: | ---: | ---: |
| MLP | 89.40% | 89.55% | **89.48%** |
| Decision Tree | 87.08% | 87.23% | 87.16% |
| Classifier Chain | 73.58% | 75.18% | 74.38% |
| Random Forest | 72.86% | 74.89% | 73.88% |

`model_results.csv` is a separate earlier comparison with a different set of models and both accuracy and F1 metrics; it should not be treated as the output of the current notebook run.

## Run the notebook

Use Python 3 and install the packages below:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
# Optional: enables the XGBoost model in the notebook
pip install xgboost
```

Start Jupyter from this folder and run all cells in `Untitled.ipynb`:

```bash
jupyter notebook
```

The notebook reads `DataSMRF.csv` from the current directory and overwrites `final_results.csv` with the current results.

## Pickle artifact note

The `.pkl` files are Python pickles, so only load them if they come from a trusted source. Although several filenames suggest serialized models, their current contents are NumPy arrays of input-feature names; they are **not fitted scikit-learn pipelines** and cannot make predictions by themselves. To deploy the project, update the training workflow to persist the fitted preprocessing pipeline and classifier (for example with `joblib.dump`) together with the label encoders and dependency versions.

