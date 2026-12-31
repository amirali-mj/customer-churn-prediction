# Customer churn prediction

**If I can call only one customer in ten, who should go on the list?**

I used nine months of activity from an Iranian telecom provider to rank customers by their risk of leaving by the end of month twelve. The hardest part of this project was deciding what a fair test should look like. My first random split left 100 of 630 test rows with an identical feature profile in training. I rebuilt the split around those profiles before comparing models.

![Validation scores and cumulative churners captured by the ranked list](reports/performance.png)

## What I would send to the retention team

The holdout contains **629 customers, including 98 who churned**. I evaluated two ways to turn the same LightGBM scores into a call list.

| Policy | Calls | Churners reached | False alerts | Missed churners | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 10% by score | 62 | 62 | 0 | 36 | 100.0% | 63.3% |
| F2 cutoff | 112 | 94 | 18 | 4 | 83.9% | 95.9% |

With a hard cap, I would sort the scores and take the first 62 rows. A random list of that size would include about 9.7 churners on average. The ranked list reached 6.42 times that number on this split. **The perfect precision in those 62 rows surprised me.** I would want a later cohort before making a staffing decision from it.

If capacity were flexible, I would consider the longer list. The extra 50 calls reached another 32 churners. Whether those calls would actually keep anyone is a separate question that needs a controlled outreach experiment.

[Explore the notebook](notebooks/churn.ipynb) · [Read the metrics](reports/metrics.json) · [Inspect every trial](reports/validation.csv) · [See model explanations](reports/shap.png)

## Reproduce the experiment

I ran this project with Python 3.12 on Linux. Start from the repository root. On macOS, install the OpenMP runtime if your boosting libraries require it.

~~~bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell activation: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m src.report
python -m pytest -q
python -m streamlit run app.py
~~~

The first training run downloads the UCI archive, verifies the CSV checksum, and caches it in `data/churn.csv`. For offline training, extract the original CSV there without changing its bytes. I keep generated model binaries out of version control. Only load a joblib bundle you trained or trust.

The dashboard has an overview, a single-profile form, a CSV ranking view and a model review page. The overview and review pages work from the committed reports. Train once before scoring. To run the notebook interactively, install `jupyterlab` in the same environment and run `python -m jupyterlab`.

### Score a file

~~~bash
python -m src.predict examples/profiles.csv --output artifacts/review.csv
~~~

Use [these three illustrative rows](examples/profiles.csv) as a template. The CLI preserves row order, ignores extra columns and refuses to overwrite an existing output. It returns a one-based row number, raw risk score, threshold flag and rank. Ties follow input order. A rank of 1 is the highest priority. The dashboard rounds a percentage budget down, with a minimum of one contact in a nonempty batch.

I use the original UCI codes for status (1 active, 2 inactive), tariff (1 pay as you go, 2 contract), complaint (0 or 1) and age group (1–5). The charge band runs from 0 to 10 in the file, even though the data dictionary ends at 9. Customer value is a supplied field. Its calculation would need to be verified before using another provider's data.

## Why I changed the split

The file contains 3,150 rows, 495 positive labels and 300 exact repeats beyond the first copy. I found 14 distinct profiles with both outcomes. Without customer IDs I cannot tell which matches are repeat observations, so I preserved the rows and kept each profile together.

- I removed age after checking that its five values map one-to-one to the five age bands.
- I formed groups from all 12 remaining inputs, excluding the label. I reserved the first fold of a shuffled five-way stratified group split with seed 42. That left 2,521 development rows and zero matching profiles across the boundary.
- Inside development, I reused five grouped folds with seed 43 for every candidate. Each pipeline creates per-call ratios, total interactions and a no-call indicator. Logistic regression also scales the features inside each fold.
- I selected by mean fold average precision (AP). With 15.7% churn, a model that always predicts no churn gets about 84% accuracy and misses every cancellation.

| Initial candidate | Mean AP | Fold SD |
| --- | ---: | ---: |
| Prior only | 0.1575 | 0.0015 |
| Logistic regression | 0.7488 | 0.0285 |
| CatBoost | 0.9117 | 0.0209 |
| XGBoost | 0.9294 | 0.0122 |
| Random forest | 0.9362 | 0.0211 |
| LightGBM | 0.9472 | 0.0146 |

I gave each of the two strongest candidates ten Optuna trials. The original LightGBM configuration still led, with 160 trees and a learning rate of 0.08. I then maximized F2 on its out-of-fold scores because I wanted recall to carry more weight. I froze the cutoff at **0.060424** before evaluating the holdout. The score is useful for ranking. I would check calibration again before interpreting it as an individual probability.

Holdout AP was **0.9806**, ROC AUC **0.9958**, F2 **0.9325**, and the Brier score **0.0152**. The [diagnostic plots](reports/diagnostics.png) show the trade-off between recall and the number of flagged accounts.

## What I would check before deployment

**Feature availability.** I reran grouped validation without status and customer value. Mean AP fell from 0.9472 to 0.9288. I would verify that both fields were available at the scoring date. Profiles in this sensitivity check still use the original grouping, so it measures the effect of omitting two fields under the same folds.

**Time and identity.** Every row covers the same observation window. Grouping tests generalization to unseen profiles, but I cannot verify customer identity or test a later period with this file. A different mix of tariffs or complaint handling could change performance substantially.

**Interpretation.** In the development set, 83.8% of customers who complained churned, compared with 10.5% of the others. The [SHAP overview](reports/shap.png) and [individual example](reports/example.png) show how features move the model's raw margin. They cannot establish why a customer left.

**Economics.** The notebook includes a what-if calculation with explicit assumptions for contact cost, retained value and intervention success. No savings were observed or claimed.

## Where to start reading

| File | What to look for |
| --- | --- |
| [Data and features](src/data.py) | Input validation, group keys and zero-call handling |
| [Training](src/train.py) | Out-of-fold scoring, Optuna search and model selection |
| [Evaluation](src/evaluate.py) | F2 threshold and fixed-capacity ranking |
| [Prediction](src/predict.py) | Shared scoring logic for Python, CSV and Streamlit |
| [Reporting](src/report.py) | Holdout diagnostics, gains and SHAP plots |
| [Dashboard](app.py) | Single-profile and batch review |
| [Tests](tests/test_project.py) | Split isolation, input checks, serialization and interface behavior |

## Data credit

[UCI Machine Learning Repository, Iranian Churn (2020)](https://doi.org/10.24432/C5JW3Z), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I normalized headers, removed the redundant age field and derived usage features for this analysis. The sample input file contains illustrative values.
