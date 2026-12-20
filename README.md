# Heart disease prediction

A machine-learning project that estimates the likelihood of heart disease from 13 routine clinical measurements, using the UCI Cleveland heart disease dataset. It compares three models, evaluates them with cross-validation, and presents everything in an interactive Streamlit app that explains each estimate.

> **Educational project.** It does not diagnose anyone and is no substitute for a doctor.

![Estimate risk tab](docs/screenshots/predict.png)

## What's inside

- **Three models compared:** Logistic Regression, a pruned Decision Tree and a Random Forest
- **Honest evaluation:** stratified train/test split plus 5-fold cross-validation, reporting accuracy, precision, **recall**, F1 and ROC-AUC with their spread
- **Interactive app** with three tabs:
  - **Estimate risk:** enter patient values (each with a plain-language explanation), or load a real example patient. See the probability on a gauge, all three models side by side, and **which inputs pushed the estimate up or down**.
  - **How good are the models?** Metrics table, ROC curves, confusion matrices and feature importance.
  - **About the data:** dataset source, what every input means, limitations and credits.
- Warnings when inputs fall outside the range the models were trained on
- Light and dark mode, works on phones
- **Reproducible:** one command (`python train.py`) retrains every model and regenerates every number the app shows

## Results

5-fold cross-validation on 237 training patients (mean ± spread), then one check on 60 held-out test patients:

| Model | Accuracy (CV) | Recall (CV) | ROC-AUC (CV) | Accuracy (test) | Recall (test) |
|---|---|---|---|---|---|
| Logistic Regression | 81% ± 8% | 75% ± 11% | 0.89 ± 0.07 | 85% | 82% |
| Decision Tree (pruned) | 76% ± 9% | 65% ± 9% | 0.81 ± 0.08 | 80% | 71% |
| **Random Forest** | **81% ± 8%** | **76% ± 15%** | **0.89 ± 0.06** | **85%** | **79%** |

**Key findings**
- Random Forest and Logistic Regression perform about equally. The simpler, explainable Logistic Regression is just as good on this data.
- The strongest signals are chest pain type, the thallium scan result, ST depression during exercise, the number of narrowed vessels and maximum heart rate.
- Patients with **no** chest pain had the **highest** disease rate (73%). In this hospital study, "silent" disease was common among people referred for testing.
- Recall (catching sick patients) is the metric that matters most for screening. The models still miss about 1 in 5 cases, one reason this is not a diagnostic tool.

![Model performance tab](docs/screenshots/model_performance.png)

| Why the estimate changed | Dark mode |
|---|---|
| ![Explanation](docs/screenshots/explanation.png) | ![Dark mode](docs/screenshots/dark_mode.png) |

## Run it on your computer

**Requirements:** Python 3.10 or newer.

```bash
git clone https://github.com/kavyaarunkumar006-aru/heart-disease-prediction.git
cd heart-disease-prediction

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python train.py                  # trains the models (about 10 seconds)
streamlit run app.py
```

The app opens at http://localhost:8501.

To explore the analysis step by step, open `notebooks/heart_disease_analysis.ipynb` in Jupyter or VS Code (`pip install jupyter matplotlib` first).

## Put it online (free, Streamlit Community Cloud)

1. Push this project to your GitHub repository.
2. Go to https://share.streamlit.io and **sign in with GitHub**.
3. Click **Create app**, then **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `kavyaarunkumar006-aru/heart-disease-prediction`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** choose a name, e.g. `heart-risk-explorer`
5. Open **Advanced settings** and choose Python **3.12**, then click **Deploy**. The first build takes a few minutes.
6. Copy the app link into the top of this README and into the repository's **About** section, so visitors can try it.

The trained models in `models/` are committed, so the online app needs no training step. If you retrain locally, commit the new `models/` files and Streamlit Cloud redeploys automatically.

## Project structure

```text
heart-disease-prediction/
├── app.py                         # Streamlit app
├── train.py                       # cleans data, trains, cross-validates, saves models + metrics
├── data/heart.csv                 # UCI Cleveland dataset (303 patients)
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── metrics.json               # every number the app shows
├── notebooks/heart_disease_analysis.ipynb
├── docs/screenshots/
├── .streamlit/config.toml         # theme (light and dark)
└── requirements.txt
```

## The data

Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0).

The Cleveland subset has 303 patients and 13 inputs. Six patients with missing values were removed, leaving 297. The original label runs from 0 (no disease) to 4; this project predicts presence (1 to 4) versus absence (0).

| Input | Meaning |
|---|---|
| `age`, `sex` | Age in years; sex |
| `cp` | Chest pain type: typical angina, atypical angina, non-anginal pain, none |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dL) |
| `fbs` | Fasting blood sugar above 120 mg/dL |
| `restecg` | Resting ECG: normal, ST-T abnormality, left ventricular hypertrophy |
| `thalach` | Maximum heart rate reached during exercise |
| `exang` | Chest pain brought on by exercise |
| `oldpeak` | ST depression during exercise compared with rest |
| `slope` | Slope of the ST segment at peak exercise |
| `ca` | Major vessels (0 to 3) seen on fluoroscopy |
| `thal` | Thallium scan: normal, fixed defect, reversible defect |

## Limitations

- About 300 patients from one US hospital in the 1980s; results may not hold for other populations today.
- Everyone in the study had already been referred for heart tests, so the estimates do not apply to the general public.
- With only 60 test patients, a single patient changes accuracy by almost 2 percentage points; that's why cross-validation spreads are reported.
- Probabilities are not calibrated, and the 50% decision threshold was not tuned for recall.

**Possible next steps:** validate on the other UCI heart datasets (Hungary, Switzerland, Long Beach VA), tune the threshold to favour recall, and calibrate the probabilities.

## Credits

**Original project** (notebook and first Streamlit app): built together by a team of three:
- Kavya Arunkumar ([kavyaarunkumar006-aru](https://github.com/kavyaarunkumar006-aru))
- Kusuma ([kusumalingaraju](https://github.com/kusumalingaraju))
- Moksha

Original repository: [kusumalingaraju/heart-disease-prediction](https://github.com/kusumalingaraju/heart-disease-prediction)

**Rework and extension in this fork** by Kavya Arunkumar: reproducible training script, cross-validation, Logistic Regression baseline, pruned decision tree, redesigned explainable app, notebook rewrite and documentation.
