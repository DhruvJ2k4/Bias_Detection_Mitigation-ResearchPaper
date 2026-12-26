# When can equal approval rates mislead?

I generated 50,000 synthetic applications and tested four classifiers on a held-out set of 10,000. I wanted to know whether a model trained on unequal decisions would carry those patterns forward.

**[Compare matched applicants](https://dhruvj2k4.github.io/lab/#loans)** in a small illustration. Five trees vote on the same 20 pairs of scores. Switch between a shared rule and different cutoffs to see how a gap starts. The illustration uses its own rules. The table below reports the original study.

The [data generator](src/synthesize_dataset.py) deliberately subtracts 50 percentage points from women’s approval probability before clipping. It also reduces recorded income by 10% and credit scores by 15 points for women. These choices simulate historical bias.

[![Four classifiers trained and evaluated on 50,000 synthetic applicants, including 10,000 held out](.github/readme/loans.svg)](https://dhruvj2k4.github.io/lab/#loans)

**[Change the vote threshold](https://dhruvj2k4.github.io/lab/#loans)** · [Data generator](src/synthesize_dataset.py) · [Fairness metrics](src/fairness_metrics.py)

## Findings on the holdout

| Model | Accuracy | Positive-class recall | Gap between women and men |
|---|---|---|---|
| Always say no | 85.1% | 0% | none |
| Logistic regression | 85.7% | 24.8% | 104 fewer per 1,000 |
| Decision tree | 85.1% | 19.4% | 87 fewer per 1,000 |
| Random forest | 85.1% | 0% | none |
| Gradient boosting | 85.3% | 7.2% | 29 fewer per 1,000 |

Read accuracy alongside recall, total approvals and group disparities. A zero gap alone says nothing about whether the rule identifies eligible borrowers.

Every model that does approve someone kept the unfairness it was shown, and made it sharper: in the data 5 women in 1,000 got a loan, and with these models it's 1 or none.

Measured on 10,000 applicants the models hadn't seen.

## Experimental design

1. **Make the people.** Age, income, credit score and so on, with rough shares for gender, caste and region in India. Then the chance of approval is cut for women, for SC and ST applicants, and for people in villages.
2. **Train the models.** They're shown everything, including gender, caste and region. The tree, the forest and the boosting model are written by hand in NumPy, so every step can be read. Logistic regression comes from scikit-learn.
3. **Measure each group.** How often is each group approved? Of the people who should be approved, how many are?

| Read first | What's in it |
|---|---|
| [`src/synthesize_dataset.py`](src/synthesize_dataset.py) | Where the unfairness is put in, in plain numbers |
| [`src/fairness_metrics.py`](src/fairness_metrics.py) | The three fairness measures |
| [`models/xg_boost.py`](models/xg_boost.py) | Gradient boosting by hand, about 100 lines |

As a check on the hand-written boosting, scikit-learn's version with the same settings scores an AUC of 0.886 on the same people. Mine scores 0.886 too.

## Reproduce the comparison

You need Python 3.12. The forest is slow because it's plain Python, so expect about five minutes.

```bash
git clone https://github.com/DhruvJ2k4/Bias_Detection_Mitigation-ResearchPaper.git
cd Bias_Detection_Mitigation-ResearchPaper
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/synthesize_dataset.py     # makes data/indian_loan_dataset.csv
python main.py                       # writes results/metrics.csv and results/fairness.csv
```

The seed is fixed, so you should get the same numbers.

## Interpretation

The generator introduces differences intentionally. These results describe one synthetic split with a fixed seed. They cannot establish how any lender behaves. The experiment measures disparities. Testing mitigation across multiple seeds is a separate research question.

The [MLP implementation](models/MLP_classifier.py) sits outside this four-model comparison. Please ask before reusing this code.
