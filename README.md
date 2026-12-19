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
| **Status** | Complete: pipeline, paper reproduction, NN+ contribution, tests, end-to-end notebook and [presentation](#presentation). [Results below](#results). |
| **Presentation** | [presentation/index.html](presentation/index.html): 23 animated HTML slides, opened in any browser ([how](#presentation)) |

## Presentation

The slides are a single HTML page: [presentation/index.html](presentation/index.html), 23 slides in five parts (EDA, machine learning, results, challenges, conclusion). They need no install and no server.

**To open them:** download or clone this repository, then open `presentation/index.html` in Chrome, Edge or Firefox (double-click it). Keep the `presentation/` folder together: the page reads `deck-data.js` and `assets/` next to it. With an internet connection it uses the Inter font; offline it falls back to a system font.

| Key | Action |
|---|---|
| → ↓ Space PageDown Enter | Next step, then next slide (works with presentation clickers) |
| ← ↑ PageUp Backspace | Previous |
| F | Fullscreen |
| S | Speaker notes |
| B or . | Black screen |
| Home / End | First / last slide |

Each slide reveals its point in steps. A slide can be opened directly with its number, for example `index.html#/14`.

**Every number on the slides comes from the code.** [presentation/export_slide_data.py](presentation/export_slide_data.py) writes one CSV per chart to [presentation/data/](presentation/data/), using the raw data and the saved results in `outputs/` (it never retrains a model). [presentation/build_deck.py](presentation/build_deck.py) bundles those CSVs into `deck-data.js`, which the slides read. To rebuild after rerunning the experiments:

```bash
python presentation/export_slide_data.py
python presentation/build_deck.py
```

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

## Results

All numbers come from `python main.py`, saved in [outputs/](outputs/) and walked through in [notebooks/final_project.ipynb](notebooks/final_project.ipynb).

![This project vs the paper](outputs/12_vs_paper.png)

### How the paper's method was reproduced

| | Paper (R, rminer) | This project (scikit-learn) |
|---|---|---|
| **LR** | Logistic regression | `LogisticRegression` |
| **DT** | CART, rpart defaults | `DecisionTreeClassifier`, min split 20, min leaf 7; pruning strength (`ccp_alpha`) tuned |
| **SVM** | Gaussian kernel, C = 3, γ ∈ 2^{−15, −11.4, −7.8, −4.2, −0.6, 3} | `SVC`, RBF kernel, C = 3, same γ grid |
| **NN** | 1 hidden layer of H logistic nodes, BFGS, 100 epochs, average of 7 networks, H ∈ {0, 2, 6, 8, 10, 12} | `NNEnsemble`: 7 `MLPClassifier`s, logistic, lbfgs, 100 iterations, averaged; same H grid |
| **Tuning** | Internal 2/3–1/3 holdout, best AUC | Same |
| **Modeling phase** | 20 random 2/3 train / 1/3 validation runs | Same, on the 39,118 contacts from 2008–2009 |
| **Rolling window** | Last year, window W = 20,000, retrain every K = 10 contacts | Same, on the 2,058 contacts from 2010 (206 retrainings per model) |
| **Metrics** | AUC, ALIFT, Mann-Whitney test | Same, plus a paired Wilcoxon signed-rank test, since all models share the same 20 splits |

**Deviations:**

- **Features:** the public data has 19 cleaned features instead of the paper's 22, which were selected from 150.
- **DT pruning:** rpart's `cp` has no scikit-learn equivalent, so `ccp_alpha` is tuned instead.
- **SVM scores:** the SVM's raw decision values are used instead of Platt-scaled probabilities. The order is the same, so AUC and ALIFT are identical.
- **Splits:** all splits are stratified.
- **Contact year:** it is rebuilt from month order (`contact_year()`).

### Modeling phase: 20 runs on 2008–2009 ([chart](outputs/09_holdout_results.png))

| Model | AUC | ALIFT | Paper AUC | Paper ALIFT | Chosen hyperparameter |
|---|---|---|---|---|---|
| LR | 0.751 ± 0.005 | 0.728 | 0.900 | 0.849 | |
| DT | 0.739 ± 0.009 | 0.717 | 0.833 | 0.756 | `ccp_alpha` = 0.0001 |
| SVM | 0.651 ± 0.028 | 0.637 | 0.891 | 0.844 | γ = 2^−0.6 (14 of 20 runs) |
| **NN** | **0.754 ± 0.006** | **0.731** | **0.929** | **0.878** | H = 2 (15 of 20 runs) |
| NN+ | 0.751 ± 0.005 | 0.728 | | | all features, one layer of 6 nodes, α = 10 |

![Modeling phase](outputs/09_holdout_results.png)

### Rolling window: test year 2010 ([chart](outputs/10_rolling_curves.png))

| Model | AUC | ALIFT | Paper AUC | Paper ALIFT | Subscribers reached by calling the top 50% |
|---|---|---|---|---|---|
| LR | 0.704 | 0.598 | 0.715 | 0.626 | 64% |
| DT | 0.666 | 0.579 | 0.757 | 0.651 | 61% |
| SVM | 0.602 | 0.549 | 0.767 | 0.656 | 57% |
| **NN** | **0.723** | **0.607** | **0.794** | **0.672** | **66%** (paper: 79%) |
| NN+ | 0.717 | 0.604 | | | 66% |

![Rolling window](outputs/10_rolling_curves.png)

### What was reproduced

- **NN is the best model in both phases,** as in the paper. LR is close behind: NN's lead is small (+0.003 AUC) but consistent, ahead in 18 of the 20 shared splits (paired Wilcoxon signed-rank p = 0.0004). The paper's unpaired Mann-Whitney test ignores that pairing and gives p = 0.064.
- **Scores fall on the most recent year:** NN goes from 0.754 to 0.723. The subscription rate rose from 11% to 52% in 2010, so the models are tested on a very different period.
- **The models still beat random calling.** With NN, calling half the 2010 contacts reaches two thirds of the subscribers.

### What was not reproduced

- **Absolute scores** are about 0.15 AUC lower in validation, and 0.07 lower on the test year. The bank-internal client features behind the paper's best model are not public.
- **SVM** was second best in the paper but is the weakest model here. Its γ tuning is unstable: 6 of 20 runs chose a very small γ and scored only 0.58–0.63.

### Contribution: NN+ ([chart](outputs/11_nn_plus_choices.png))

NN+ keeps the paper's 7-network ensemble and extends its tuning in three directions: 18 candidates in total, chosen by the same internal holdout.

| Extension | Options searched |
|---|---|
| Feature selection | all features; without the redundant `emp.var.rate` and `nr.employed`; also without the weak `housing`, `loan`, `day_of_week` |
| Architecture | one layer of 6 or 24 nodes; two layers of 12 and 6 |
| Regularization | L2 weight decay α = 0.0001 or 10 |

| NN+ minus NN | AUC | ALIFT | Test |
|---|---|---|---|
| Modeling phase (same 20 splits) | −0.0036; better in 2 of 20 runs | −0.0033 | Wilcoxon signed-rank p = 0.0002 |
| 2010 rolling window | −0.0058, 95% CI [−0.018, +0.007] | −0.0028, 95% CI [−0.009, +0.003] | paired bootstrap, 2,000 resamples |

**This is a negative result.**

- NN+ is slightly but consistently worse in validation, and not detectably different on 2010.
- Tuning mostly kept all features and the small single layer.
- NN itself preferred just 2 hidden nodes.
- So model capacity is not the bottleneck: the missing information is.

### Limitations

- **Data:**
  - The public dataset lacks the paper's bank-internal features.
  - The test year is small (2,058 contacts) and unlike the training data.
  - The contact year is inferred from month order.
- **Libraries:** scikit-learn's lbfgs, `ccp_alpha` and `SVC` are close to, but not identical with, rminer's BFGS, rpart and kernlab.
- **Compute:**
  - The full run takes about 100 minutes on 10 CPU cores, mostly for the 206 SVM retrainings.
  - The first attempt at full load crashed the computer. `main.py` therefore saves the modeling phase as soon as it ends, resumes with `--resume`, and limits cores with `--jobs`.
  - scikit-learn is CPU-only. A GPU SVM (RAPIDS cuML or ThunderSVM) is future work, along with tuning C, gradient boosting and drift-aware retraining.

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
├── outputs/               # Generated charts (PNG) and result tables (CSV)
├── notebooks/             # final_project.ipynb runs everything end to end; EDA and cleaning walkthroughs
├── presentation/
│   ├── index.html         # The slides (open in a browser)
│   ├── deck-data.js       # Every number on the slides, generated by build_deck.py
│   ├── data/              # One CSV per chart, generated by export_slide_data.py
│   ├── assets/            # Images, the crash video and its captions
│   ├── export_slide_data.py
│   └── build_deck.py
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
| How do the models compare over 20 runs? | `evaluate.holdout_runs` | `plot_holdout_results` | [09](outputs/09_holdout_results.png) |
| How do they do on 2010? | `evaluate.rolling_window` | `plot_rolling_curves` | [10](outputs/10_rolling_curves.png) |
| What did NN+ tuning choose? | `evaluate.choice_counts` | `plot_nn_plus_choices` | [11](outputs/11_nn_plus_choices.png) |
| How do the results compare with the paper? | `summarize_holdout`, `summarize_rolling` | `plot_vs_paper` | [12](outputs/12_vs_paper.png) |

The exploratory questions run on the raw data, because their job is to find the problems that `clean()` fixes.

## Run it

The dataset is included, so no separate download is needed. Tested with Python 3.12 on Windows; the code uses only relative paths, so it runs from any folder on any system. [requirements.txt](requirements.txt) pins the exact package versions that produced `outputs/`.

```bash
python -m venv .venv                       # optional: a clean environment
.venv\Scripts\activate                     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python main.py                  # full run: EDA + paper reproduction + NN+ (about 100 minutes on 10 cores)
python main.py --jobs 6         # use fewer cores (heavy CPU and memory load)
python main.py --resume         # after an interruption: reuse outputs/holdout_runs.csv, run only the rolling window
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
- [x] **Dec 10–12:** Data exploration, data cleaning, baseline
- [x] **Dec 13–15:** Independent contribution and tuning
- [x] **Dec 16–17:** Evaluation and comparison
- [x] **Dec 18:** Final report and slides
- [ ] **Dec 19:** Presentation

## References and acknowledgments

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The paper ([ISCTE-IUL repository](https://repositorio.iscte-iul.pt) post-print) and the dataset are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 

**AI assistance.** Claude Code (Anthropic) assisted throughout this project:

- setting up the repository and the pipeline structure;
- writing the analysis, modeling and evaluation code and its tests;
- drafting the notebooks, this README and the report;
- building the HTML presentation and the scripts that feed it real numbers.

All results come from running the code in this repository. The design choices, deviations and interpretations were reviewed by the author.
