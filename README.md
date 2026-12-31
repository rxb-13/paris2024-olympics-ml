# 🏅 Paris 2024 Olympics Explorer

An interactive analytics dashboard and a medal-prediction model for the Paris 2024 Summer Games, built with **Gradio** and tracked end to end with **Weights & Biases**.

- **Live app:**  https://paris2024-olympics-ml-afon.onrender.com/
- **W&B project:** https://forge.coreweave.com/wandb/r-taleb-esi/paris2024-olympics
- **Demo video:** https://drive.google.com/file/d/16EPay5MunJjg9TB1cho7M9DSjbVj30Eo/view?usp=sharing
- **Dataset:** [Paris 2024 Olympic Summer Games (Kaggle)](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games)

![Overview](assets/overview.png)

## What it does

1. **Analytics dashboard:** global filters (Country, Sport, Medal type) update every analytics tab.
2. **AI predictor:** estimates whether a team ("Dream Team") wins a medal, with a score and a SHAP explanation.
3. **MLOps:** experiment tracking, dataset and model artifacts, a model registry, and live monitoring of the app in W&B.

## Features

| Tab | Content |
|---|---|
| Overview | KPIs (athletes, countries, sports, medals, events), medal donut, Top 10 standings |
| Global & continental | Medal choropleth map, medal hierarchy treemap, grouped gold/silver/bronze bars |
| Athletes | Athlete search and profile card, age violin and box plots, gender distribution |
| Arena & schedule | Sessions per day, Gantt chart of sports, venue map of Paris, venue table |
| AI predictor | Team inputs, medal score, decision, SHAP explanation, 👍/👎 feedback |

![Global](assets/global.png)
![Athletes](assets/athletes.png)
![Arena](assets/arena.png)

## Machine learning

- **Task:** binary classification, will a team win a medal?
- **Data:** 1,342 Paris 2024 teams (1,073 train, 269 test, 21.2% positives).
- **Features:** team gender, discipline, country (NOC), number of athletes, number of coaches.
- **Imbalance:** handled with balanced sample weights. Read the score as a ranking, not a literal probability.
- **Tuning:** two W&B sweeps of 20 runs each (Random Forest and Gradient Boosting).
- **Selection rule:** models were compared on validation PR-AUC (suited to imbalanced data). The test set was only used for the final report.

| Model | Val F1 | Val PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Threshold |
|---|---|---|---|---|---|---|
| Gradient Boosting baseline | 0.432 | 0.424 | 0.674 | 0.405 | 0.406 | n/a |
| Random Forest (tuned) | 0.432 | 0.419 | 0.727 | 0.428 | 0.525 | 0.495 |
| **Gradient Boosting (tuned, registered)** | 0.431 | **0.442** | 0.682 | 0.436 | 0.362 | 0.65 |

A random guesser has a PR-AUC of about 0.21. The tuned Random Forest scores higher on test F1 and ROC-AUC, but with only 269 test teams (about 57 medal teams) these differences are within noise, so we kept the model with the best validation PR-AUC.

**Best Gradient Boosting hyperparameters:** n_estimators=300, learning_rate=0.0304, max_depth=4, min_samples_leaf=1, subsample=0.94, min_category_count=5, balanced sample weights.

![Predictor](assets/predictor.png)

## MLOps with Weights & Biases

- **Experiment tracking:** all runs and both sweeps are logged in the project.
- **Artifacts:** the dataset is versioned as a W&B artifact (`paris2024-data`).
- **Model registry:** the final model is registered as `dream-team-classifier` (alias `production`). The app loads an exported copy, `models/final_model.joblib`.
- **Live monitoring:** each prediction logs score, inputs, decision and latency. Drift metrics (PSI and KS on the score distribution, live vs reference medal rate) and user feedback are logged too.
- **PSI guide:** below 0.1 is stable, above 0.25 is a clear shift.

![W&B monitoring](assets/wandb_monitoring.png)

## Project structure

```
├── app.py                  # Gradio app (tabs, filters, wiring)
├── requirements.txt
├── data/                   # Kaggle Paris 2024 CSV files
├── models/                 # final_model.joblib + final_model_meta.json
├── notebooks/              # eda_teams.ipynb, compare_models.ipynb
└── src/
    ├── dashboard/          # one module per tab
    ├── filters.py
    ├── data_utils.py
    ├── features.py
    ├── charts.py
    ├── explain.py
    ├── export_final_model.py
    ├── log_dataset.py
    ├── log_loss_curves.py
    ├── model_loader.py
    ├── register_model.py
    ├── shap_final_model.py
    ├── train_gb.py
    ├── train_random_forest.py
    ├── sweep_gb.py
    └── sweep_random_forest.py
```

## Run it locally

```bash
git clone https://github.com/rxb-13/paris2024-olympics-ml
cd paris2024-olympics-ml
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860.

Optional environment variables:
- `MODEL_SOURCE=local` loads the committed model file instead of the W&B registry.
- `WANDB_API_KEY` and `WANDB_BASE_URL=https://api.forge.coreweave.com` enable live monitoring.

## Data handling and limitations


- The dataset has no profile photos, so the athlete card shows an avatar. Height and weight are missing for some athletes.
- The model is trained on Paris 2024 teams only (1,342 teams, 21% medal winners), so it estimates relative strength, not true probabilities.

## Team

- TALEB Rabia (@rxb-13)
- DALLAA Nour El Ichrak (@ichrak)

Course project: SEDS, ESI sba.