# Review Queue

**[Take the one-minute tour](https://mayur18-ai.github.io/review-queue/tour.html)** · [Open the dashboard](https://mayur18-ai.github.io/review-queue/) · [Final test](https://mayur18-ai.github.io/review-queue/#models) · [Age-group audit](https://mayur18-ai.github.io/review-queue/#audit)

How much bank application fraud can a team catch if it can review only 1% of applications? This project compares logistic regression with LightGBM on synthetic BAF data. Adjust the review budget, inspect false alarms and check which groups had higher error rates.

Start with [case #843402](https://mayur18-ai.github.io/review-queue/tour.html#case). LightGBM ranked it first and logistic regression ranked it 24th. Both sent a legitimate application for review. Switch models to compare their explanations or [inspect all 24 features](https://mayur18-ai.github.io/review-queue/#cases/843402).

## Final test on month 7

I fixed the [model hashes, budget, ranking rule and age bands](results/policy.json) before scoring the final 96,843 applications. The test result is a single aggregate snapshot. The interactive slider only changes month 6 validation results.

| Model | Reviewed | Caught | Missed | False alarms | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 968 | 271 | 1,157 | 697 | 28.00% | 18.98% |
| Logistic regression | 968 | 248 | 1,180 | 720 | 25.62% | 17.37% |

LightGBM caught **23 additional cases** with the same workload. Most fraud still fell outside the queue. The comparison describes one synthetic test month and cannot establish performance on real applications.

### Error rates by age

The [audit](results/holdout.json) applies a single global queue per model. Age is used only after ranking. Among legitimate applications, LightGBM flagged 58 of 23,784 under 30 (0.24%) and 200 of 11,839 aged 50–69 (1.69%). The 70+ estimate is 8 of 410 (1.95%, 95% Wilson interval 0.99%–3.80%). The dashboard suppresses recall below 50 positives and false positive rates below 100 negatives. Intervals are descriptive, without correction for multiple comparisons. Differences can reflect many factors, including synthetic data generation. They do not establish cause or discrimination.

## Run the dashboard

The static build includes a [local walkthrough](http://127.0.0.1:8766/tour.html) with one example extracted from the verified snapshot. It uses the same saved metrics as the dashboard.

Use Python 3.13 from a fresh checkout. Run `python build.py --static` and then `python preview.py`. Open [localhost](http://127.0.0.1:8766/). This path needs only the standard library. Alternatively open the generated index.html offline. The hosted overview loads a small summary first. The case explorer fetches five chunks totaling about 25 MB only when opened. The [snapshot](snapshot) contains derived synthetic inputs and model explanations, with no month 7 case data.

```mermaid
flowchart LR
    A[BAF Base] --> B[DuckDB time split]
    B --> C[Train through month 4]
    C --> D[Calibrate on month 5]
    D --> E[Validate on month 6]
    E --> F[Lock 1% policy]
    F --> G[Month 7 audit]
    E --> H[Case explanations]
    G --> I[Static dashboard]
    H --> I
```

## Three cases to try

1. **A false alarm.** LightGBM assigns case #843402 an estimated probability of 88.62% and ranks it first. The known outcome is legitimate. Select the logistic regression score to compare the same case at rank 24. A high score can be wrong.
2. **A borderline decision.** Choose **Reset view** and **Jump to cutoff**. Lower capacity from 1% to 0.5%. The selected application leaves the queue even though its prediction stays fixed.
3. **Disagreement.** At 1%, filter by **Models disagree**. Only one model puts each of these 870 cases in its top 1,081. Switch models to inspect which features mattered to each.

## Reading the explanations

LightGBM uses its native [TreeSHAP contributions](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Booster.html#lightgbm.Booster.predict). Its starting value is the model's expected raw score before calibration. Logistic regression uses coefficients multiplied by deviations from the mean transformed inputs of the 675,666 training rows. Its starting value is the raw model score at that mean. The two baselines can differ. Neither is the observed fraud prevalence.

For both models the sigmoid calibrator transforms the raw margin into calibrated log-odds. We multiply each contribution by its fitted slope and apply the intercept once to the starting value. We sum one-hot columns and missing indicators into their source fields. These are grouped contributions from the transformed inputs. For each model and application, taking the sigmoid of the adjusted baseline plus the 24 effects reproduces the saved probability. The [export verification](results/explanations.json) records maximum absolute error after float32 compression. Scores retain float64 precision and queues use the saved ordering.

The short view prioritizes four increases and two decreases, filling open slots from the other direction. The full view sorts by absolute contribution. Bar lengths are normalized within each chart. “All cases” shows mean absolute grouped contributions across the validation month. A large contribution describes the trained model's behavior. It does not imply causality or establish that a person committed fraud.

## Results at a 1% review budget

Month 6 contains 108,168 applications, including 1,450 labeled fraud cases. Rounding the review budget down gives each model 1,081 slots. Uniform random review would find about 14.5 fraud cases in expectation.

| Model | Caught | Missed | False alarms | Precision | Recall | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 235 | 1,215 | 846 | 21.74% | 16.21% | 0.12893 |
| LightGBM | 260 | 1,190 | 821 | 24.05% | 17.93% | 0.14081 |

LightGBM found 25 additional fraud cases at the same review count and led on all ten budgets tested. Most fraud still went unreviewed. This is a **validation comparison** on one synthetic month. Month 7 was evaluated only after model selection.

Sigmoid calibration improved logistic regression's validation Brier score from 0.012479 to 0.012351. It slightly worsened LightGBM's score from 0.012291 to 0.012351. Lower is better. Both fitted sigmoid slopes were positive, preserving the risk order. The queue evaluates the ranking, independently of whether the probabilities are well calibrated.

## Training protocol

| Months | Purpose | Applications |
| --- | --- | ---: |
| 0–3 | Fit initial candidate models | 547,975 |
| 4 | Choose settings by average precision | 127,691 |
| 0–4 | Refit selected models and all preprocessing | 675,666 |
| 5 | Fit separate sigmoid calibrators to the two model margins | 119,323 |
| 6 | Compare queues, with 1% as the primary budget | 108,168 |
| 7 | Final frozen-policy evaluation | 96,843 |

The logistic regression search compared C values 0.001 and 0.1, selecting 0.1. LightGBM compared 100 and 220 trees at learning rate 0.055, selecting 220. Both used the original class frequencies. See [all settings and counts](results/validation.json).

The model inputs are an explicit list of 24 fields. Labels, row IDs, month, age, income and employment status are excluded. We also omit the constant device fraud count, the upstream credit score and the proposed limit. We assume the remaining application fields and historical aggregates are available at ranking time. This assumption has not been verified with an operational data source. Excluding sensitive attributes cannot eliminate all proxies or establish fairness.

Negative values for the two address tenures, bank tenure, session duration, device email count and intended balance amount are treated as missing. Numeric preprocessing uses medians, missingness indicators and standardization. Categorical features use one-hot encoding with unseen categories ignored. Both models use the same fold-specific transformations. Queue ties are broken by the original numeric CSV row number.

## Reproduce model development

Run the training commands below in a separate working copy. Training rewrites the development report and artifacts. The published holdout report is tied to the exact serialized models from the original run. The original policy and validation file digests are verified by `python -m unittest test_audit` in the release checkout. The one-time `audit.py` rejects changed artifacts or an existing report. It is excluded from builds and CI. The dashboard requires no joblib deserialization.



Tested on Windows with Python 3.13. From this folder in PowerShell, use the following commands in a fresh copy. The source repository excludes the raw CSV, local environment and serialized models. Use a separate copy for retraining to preserve the frozen run.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe explain.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe build.py
```

The preparation script downloads only Base.csv from Kaggle version 2, checks its SHA-256 and writes months 0–6 to local Parquet with DuckDB. If a download is unavailable, place the matching Base.csv at `data/Base.csv`. The model code reads only the development Parquet. The raw data, fitted models and per-case outputs are ignored by Git.

The training script writes two joblib files to `artifacts/`, each containing fitted preprocessing, classifier and calibration objects. It also writes `validation.npz` with synthetic row IDs, outcomes and both sets of scores. Only load locally trained or trusted joblib files. The replay test reloads both models, checks model and prediction digests, compares every validation probability and independently recounts each budget in SQL. Run it after training. The explanation export rebuilds the browser data from those artifacts. The HTML uses the browser's built-in gzip decoder. Keep the HTML files together for navigation. Inter is distributed under its [SIL Open Font License](Inter-LICENSE.txt).

## Dataset and use

Sérgio Jesus, José Pombal, Duarte Alves, André Cruz, Pedro Saleiro, Rita P. Ribeiro, João Gama and Pedro Bizarro. [Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation](https://arxiv.org/abs/2211.13358), NeurIPS 2022. [Kaggle BAF Base v2](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) · [Feedzai documentation](https://github.com/feedzai/bank-account-fraud).

The source dataset is synthetic. This project filters the data by time, transforms features, fits classifiers and derives validation scores and aggregate tables. The data and derived artifacts are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Use only for noncommercial research and teaching. The models have not been validated for decisions about real applicants.

## Teaching example

In Month 1, move the slider from 1% to 2%. The ten extra reviews find two more fraud cases and generate eight more false alarms.

| Capacity | Reviewed | Caught | False alarms | Missed | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 10 | 6 | 4 | 4 | 60% | 60% |
| 2% | 20 | 8 | 12 | 2 | 80% | 40% |

To check the calculation, the 10 fictional positives occur at ranks 1, 2, 4, 6, 9, 10, 13, 19, 34 and 88. At 2%, eight of those ten fall within the first twenty slots. That gives 8/10 recall and 8/20 precision.

The teaching example alone uses handpicked rankings and SQLite. The builder creates separate score and outcome tables in memory. The SQL ranks by descending score and breaks ties by case ID. It evaluates each month separately at integer budgets in basis points. A budget of 100 means 1%. A missing outcome invalidates the replay. Undefined precision or recall returns None.
