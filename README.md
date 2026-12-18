# Predicting the Success of Bank Telemarketing

**DS301 Machine Learning, Final Project** · Bruno Rocha Teixeira · December 2026

Can a bank predict which clients will subscribe to a term deposit *before* calling them? This project reproduces a published study that answers this question with a neural network, then tries to improve on it.

| | |
|---|---|
| **Paper** | Moro, Cortez & Rita (2014), [*A Data-Driven Approach to Predict the Success of Bank Telemarketing*](https://doi.org/10.1016/j.dss.2014.03.001) ([PDF](PAPER/dss_v3.pdf)) |
| **Dataset** | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing): 41,188 phone contacts, 20 features ([CSV](data/bank-additional-full.csv)) |
| **Task** | Binary classification: did the client subscribe (`yes` / `no`)? |
| **Main algorithm** | Artificial neural network: multilayer perceptron (MLP) |
| **Metrics** | ROC-AUC and ALIFT (area under the cumulative lift curve) |
| **Status** | Data pipeline (load, clean, analyze, visualize) and tests done. Baseline models are next. |

## Why this paper

- **It meets the neural network requirement.** Its best model is an MLP, compared against logistic regression, a decision tree and a support vector machine (SVM).
- **It can be reproduced.** The methodology is clearly described, and a closely related dataset is public.
- **It leaves room to contribute.** Network architecture, feature selection and hyperparameters can all be explored further.
- **It connects to my work in digital marketing.** The same approach applies to lead scoring, customer targeting and campaign optimization.

## The paper

The authors studied 52,944 calls made by a Portuguese bank between 2008 and 2013. They reduced 150 candidate features to 22, then evaluated four models in two ways: on random validation splits, and on the most recent year of calls using a rolling window that retrains the model as time passes.

| Model | AUC, validation | ALIFT, validation | AUC, rolling window | ALIFT, rolling window |
|---|---|---|---|---|
| Logistic regression | 0.900 | 0.849 | 0.715 | 0.626 |
| Decision tree | 0.833 | 0.756 | 0.757 | 0.651 |
| SVM | 0.891 | 0.844 | 0.767 | 0.656 |
| **Neural network (MLP)** | **0.929** | **0.878** | **0.794** | **0.672** |

*Results reported by the paper (Tables 3 and 5), not by this project.*

In practice, calling only the half of clients ranked highest by the MLP would reach 79% of subscribers.

## The dataset

Each row is one phone contact, ordered by date from May 2008 to November 2010.

| Feature group | Columns |
|---|---|
| Client | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| Current campaign | `contact`, `month`, `day_of_week`, `duration`, `campaign` |
| Previous campaigns | `pdays`, `previous`, `poutcome` |
| Economic context | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |
| **Target** | `y` |

## Exploratory data analysis

Each question below has one function in [pipeline/analyze.py](pipeline/analyze.py) and one chart in [pipeline/visualize.py](pipeline/visualize.py). `python main.py` saves the charts to [outputs/](outputs/); [notebooks/eda.ipynb](notebooks/eda.ipynb) walks through them with commentary.

### Key findings

- **The subscription rate rises sharply over time.** It climbs from 3% in the oldest tenth of contacts to 46% in the newest, while the 3-month Euribor rate falls from about 5% to under 1% (the 2008 financial crisis). The first 80% of rows convert at 6.4% and the last 20% at 30.8%. This is why the paper's rolling-window scores are much lower than its validation scores.
- **The target is imbalanced.** Only 4,640 contacts (11.3%) ended in a subscription, so a model that always predicts `no` would score 88.7% accuracy.
- **`duration` leaks the outcome.** It is the feature most correlated with the target (r = 0.41), but call length is known only after the call ends.
- **`pdays = 999` is a code, not a number.** It means "never contacted before" (96% of rows). Clients contacted before subscribe at 64%, against 9% for the rest.
- **Missing values are hidden as `unknown`.** 10,700 rows have at least one. For `default` (21% `unknown`, only 3 `yes`), the `unknown` group converts at 5% against 13% for `no`, so it carries information.
- **The economic indicators are redundant.** `euribor3m`, `nr.employed` and `emp.var.rate` correlate at 0.91 to 0.97 with each other. They are also the numeric features most correlated with the target (around -0.3).

![Subscription rate and Euribor rate over time](outputs/08_drift_over_time.png)

### Strongest signals

| Feature | Subscription rate |
|---|---|
| Previous campaign outcome (`poutcome`) | 65% after a success, 9% for clients never contacted |
| Contact type (`contact`) | 15% on mobile, 5% on landline |
| Age | U-shaped: 21% for ages 17–25, 8% for 41–50, 45% for 61+ |
| Job | 31% for students and 25% for retirees, 7% for blue-collar workers |
| Calls in this campaign (`campaign`) | 13% on the first call, 5% after seven or more |
| Month | 6% in May (the busiest month), 44% to 51% in March, September, October and December |

`housing`, `loan` and `day_of_week` barely change the rate (10% to 12% in every category), so they are candidates for removal.

### Preprocessing decisions

| Finding | Decision |
|---|---|
| Imbalanced target | Stratified splits; evaluate with ROC-AUC and ALIFT; consider class weights |
| `duration` leaks the outcome | Drop it |
| `pdays = 999` | Replace with a yes/no flag `was_contacted_before` |
| `unknown` values | Keep `unknown` as its own category |
| 12 duplicate rows | Drop them |
| `campaign` is heavily right-skewed (median 2, max 56) | Log-transform or cap at the 99th percentile (14) |
| Redundant economic indicators | Keep one or two, or combine them with PCA |
| Change over time | Report both a random stratified split and a time-ordered split |
| Mixed feature types | One-hot encode categorical features; scale numeric features for the MLP and SVM |

### How it differs from the paper's data

| | Paper | Public dataset |
|---|---|---|
| Contacts | 52,944 | 41,188 |
| Period | May 2008 – June 2013 | May 2008 – November 2010 |
| Subscription rate | 12.4% | 11.3% |
| Features used | 22, selected from 150 | 20 available |

Only about 8 of the paper's 22 features have a close match here. The bank profiling features, whose addition raised the paper's AUC from 0.810 to 0.927, were not released for privacy reasons. The paper's test period is also missing. **Its exact scores are therefore a reference point rather than a target this project can expect to match.**

## Data cleaning

The cleaning code is `clean()` in [pipeline/clean.py](pipeline/clean.py). [tests/test_clean.py](tests/test_clean.py) tests each rule, and [notebooks/data_cleaning.ipynb](notebooks/data_cleaning.ipynb) shows it on the real data.
It turns the raw 41,188 rows × 20 features into **41,176 rows × 19 features**, with no missing values and the rows still in date order.

| Step | Change | Reason |
|---|---|---|
| 1 | Drop the 12 exact duplicate rows | Copies add no information. Done before step 2: without `duration`, 1,772 more rows look identical, but those are separate calls and stay |
| 2 | Drop `duration` | Known only after the call ends, so it leaks the outcome |
| 3 | Replace `pdays` with `was_contacted_before` (0/1) | `pdays = 999` is a code for "not contacted before", not a number of days |
| 4 | Replace `default` with `default_unknown` (0/1) | Only 3 clients answered `yes`; the information is whether the client declined to answer |
| 5 | Replace `campaign` with `campaign_log` = log(1 + campaign) | Heavily right-skewed (median 2, max 56); skewness falls from 4.76 to 1.35 |
| 6 | Convert `y` to 1 (`yes`) / 0 (`no`) | Models need a numeric target |

`unknown` in the other categorical columns stays as its own category. These steps work row by row and learn nothing from the data, so they are safe to run before splitting.

**Encoding and scaling** happen after the split. `make_preprocessor()` one-hot encodes the 9 categorical features and standardizes the 8 numeric ones, giving 60 model inputs. It learns category lists, means and standard deviations, so it is fitted on the training set only, inside a scikit-learn `Pipeline`.

**Left for modeling**, because they depend on the model or need testing: which economic indicators to keep (or PCA), removing weak features, age bins for logistic regression, class weights, and the random stratified and time-ordered splits.

```python
from pipeline.clean import FEATURES, TARGET, clean, make_preprocessor
from pipeline.load import load_raw

df = clean(load_raw())                   # cleaned data, in date order
X, y = df[FEATURES], df[TARGET]
```

## Objectives

1. **Reproduce** the paper's four-model comparison in Python, using separate training, validation and test sets.
2. **Extend** it through MLP architecture optimization, alternative feature selection and hyperparameter tuning.
3. **Compare** the extended MLP with the reproduced baseline under the same conditions, reporting what did and did not help.

## Project structure

```
├── data/                  # Raw input data (UCI Bank Marketing CSV and its description)
├── pipeline/
│   ├── load.py            # load_raw()
│   ├── clean.py           # clean(), make_preprocessor(), contact_year()
│   ├── analyze.py         # one function per analytical question
│   ├── model.py           # the paper's four models (LR, DT, SVM, NN) and NN+, with their tuning
│   ├── evaluate.py        # AUC, ALIFT, holdout runs, rolling window, model comparisons
│   └── visualize.py       # one chart function per analytical question and per experiment
├── tests/
│   ├── test_load.py
│   ├── test_clean.py
│   ├── test_model.py
│   └── test_evaluate.py
├── outputs/               # Generated charts (PNG)
├── notebooks/             # final_project.ipynb runs everything end to end; EDA and cleaning walkthroughs
├── PAPER/                 # The original paper
└── main.py                # Wires load -> clean -> analyze -> model -> visualize
```

| Analytical question | `analyze.py` | `visualize.py` | Chart |
|---|---|---|---|
| How clean is the data? | `data_quality` | (printed) | |
| How imbalanced is the target? | `target_balance` | `plot_target_balance` | [01](outputs/01_target_balance.png) |
| How are the numeric features distributed? | `numeric_distributions` | `plot_numeric_distributions` | [02](outputs/02_numeric_distributions.png) |
| How does the rate vary by category? | `rate_by_category` | `plot_rate_by_category` | [03](outputs/03_rate_by_client_profile.png), [04](outputs/04_rate_by_campaign.png) |
| How does the rate vary with age, calls and previous contact? | `rate_by_numeric` | `plot_rate_by_numeric` | [05](outputs/05_rate_by_numeric.png) |
| Which features predict the target or repeat each other? | `correlations` | `plot_correlations` | [06](outputs/06_correlations.png) |
| Does call duration give away the outcome? | `duration_leakage` | `plot_duration_leakage` | [07](outputs/07_duration_leakage.png) |
| Does the rate change over time? | `drift_over_time` | `plot_drift_over_time` | [08](outputs/08_drift_over_time.png) |
| What did cleaning change? | `cleaning_summary` | (printed) | |

The exploratory questions run on the raw data, because their job is to find the problems that `clean()` fixes.

## Run it

The dataset is included, so no separate download is needed.

```bash
pip install -r requirements.txt
python main.py                  # full run: EDA + paper reproduction + NN+ (about 30 minutes on 12 cores)
python main.py --skip-models    # EDA only, a few seconds
python -m pytest                # 41 tests for loading, cleaning, models and evaluation
```

[notebooks/final_project.ipynb](notebooks/final_project.ipynb) runs the same steps with commentary, from data cleaning to the model comparison.
By default it loads the results `main.py` saved in `outputs/`; set `RUN_EXPERIMENTS = True` at the top to recompute them.

```bash
jupyter notebook notebooks/final_project.ipynb
```

## Schedule

- [x] **Dec 7–9:** Select paper, dataset and algorithm; create repository
- [ ] **Dec 10–12:** Data exploration ✓, data cleaning ✓, baseline
- [ ] **Dec 13–15:** Independent contribution and tuning
- [ ] **Dec 16–17:** Evaluation and comparison
- [ ] **Dec 18:** Final report and slides
- [ ] **Dec 19:** Presentation

## References and acknowledgments

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The paper ([ISCTE-IUL repository](https://repositorio.iscte-iul.pt) post-print) and the dataset are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Claude Code (Anthropic) assisted with setting up this repository and its documentation.
