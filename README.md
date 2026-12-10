# Predicting the Success of Bank Telemarketing

**DS301 Machine Learning, Final Project** · Bruno Rocha Teixeira · December 2026

Can a bank predict which clients will subscribe to a term deposit *before* calling them? This project reproduces a published study that answers this question with a neural network, then tries to improve on it.

| | |
|---|---|
| **Paper** | Moro, Cortez & Rita (2014), [*A Data-Driven Approach to Predict the Success of Bank Telemarketing*](https://doi.org/10.1016/j.dss.2014.03.001) ([PDF](PAPER/dss_v3.pdf)) |
| **Dataset** | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing): 41,188 phone contacts, 20 features ([CSV](DATABASE/bank-additional-full.csv)) |
| **Task** | Binary classification: did the client subscribe (`yes` / `no`)? |
| **Main algorithm** | Artificial neural network: multilayer perceptron (MLP) |
| **Metrics** | ROC-AUC and ALIFT (area under the cumulative lift curve) |
| **Status** | Paper, dataset and objectives selected. Modeling has not started. |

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

What to watch for:

- **Imbalanced target.** Only 4,640 contacts (11.3%) ended in a subscription, so accuracy would be misleading.
- **Data leakage.** `duration` is known only after the call ends, so it will be excluded.
- **Hidden missing values.** They are coded as `unknown`, and 10,700 rows have at least one.
- **Change over time.** The subscription rate is 6.4% in the first 80% of rows and 30.8% in the last 20%, so how the data is split will strongly affect results.

### How it differs from the paper's data

| | Paper | Public dataset |
|---|---|---|
| Contacts | 52,944 | 41,188 |
| Period | May 2008 – June 2013 | May 2008 – November 2010 |
| Subscription rate | 12.4% | 11.3% |
| Features used | 22, selected from 150 | 20 available |

Only about 8 of the paper's 22 features have a close match here. The bank profiling features, whose addition raised the paper's AUC from 0.810 to 0.927, were not released for privacy reasons. The paper's test period is also missing. **Its exact scores are therefore a reference point rather than a target this project can expect to match.**

## Objectives

1. **Reproduce** the paper's four-model comparison in Python, using separate training, validation and test sets.
2. **Extend** it through MLP architecture optimization, alternative feature selection and hyperparameter tuning.
3. **Compare** the extended MLP with the reproduced baseline under the same conditions, reporting what did and did not help.

## Load the data

The dataset is included, so no separate download is needed.

```bash
pip install -r requirements.txt
python load_data.py
```

## Schedule

- [x] **Dec 7–9:** Select paper, dataset and algorithm; create repository
- [ ] **Dec 10–12:** Data exploration, preprocessing and baseline
- [ ] **Dec 13–15:** Independent contribution and tuning
- [ ] **Dec 16–17:** Evaluation and comparison
- [ ] **Dec 18:** Final report and slides
- [ ] **Dec 19:** Presentation

## References and acknowledgments

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The paper ([ISCTE-IUL repository](https://repositorio.iscte-iul.pt) post-print) and the dataset are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Claude Code (Anthropic) assisted with setting up this repository and its documentation.
