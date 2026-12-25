<p><img src=".github/readme/banner.svg" width="100%" alt="Bias in loan models, with a decision tree drawn out of the project's own code"></p>

What happens when you train a model on loan decisions that were unfair to begin with? I built 50,000 pretend applicants with the unfairness put in on purpose, trained four models on them, and measured who still got a loan.

[What I found](#what-i-found) &nbsp; [How it works](#how-it-works) &nbsp; [Run it](#run-it) &nbsp; [What's missing](#what-it-cant-do-yet)

**July 2025: early research code.** In December 2026 I got it running from start to finish, fixed the boosting model, and reran everything below.

## What I found

**The model that looks perfectly fair is the one that rejects everybody.**

<p><img src=".github/readme/how.svg" width="100%" alt="Loans approved per 1,000 men and per 1,000 women. In the data 228 and 5. Logistic regression 104 and 0. Decision tree 88 and 1. Random forest 0 and 0. Gradient boosting 29 and 0"></p>

The random forest approves no men and no women, so the gap between them is zero, and a fairness check gives it full marks. Its accuracy looks fine as well: 85.1%, because about 85% of people in the data were turned down anyway.

| Model | Accuracy | Loans it correctly spots | Gap between women and men |
|---|---|---|---|
| Always say no | 85.1% | 0% | none |
| Logistic regression | 85.7% | 24.8% | 104 fewer per 1,000 |
| Decision tree | 85.1% | 19.4% | 87 fewer per 1,000 |
| Random forest | 85.1% | 0% | none |
| Gradient boosting | 85.3% | 7.2% | 29 fewer per 1,000 |

So one number is never enough. Accuracy hides a model that does nothing, and a fairness score hides it too. You have to look at both, next to how many people were approved at all.

Every model that does approve someone kept the unfairness it was shown, and made it sharper: in the data 5 women in 1,000 got a loan, and with these models it's 1 or none.

Measured on 10,000 applicants the models hadn't seen.

## How it works

1. **Make the people.** Age, income, credit score and so on, with rough shares for gender, caste and region in India. Then the chance of approval is cut for women, for SC and ST applicants, and for people in villages.
2. **Train the models.** They're shown everything, including gender, caste and region. The tree, the forest and the boosting model are written by hand in NumPy, so every step can be read. Logistic regression comes from scikit-learn.
3. **Measure each group.** How often is each group approved? Of the people who should be approved, how many are?

| Read first | What's in it |
|---|---|
| [`src/synthesize_dataset.py`](src/synthesize_dataset.py) | Where the unfairness is put in, in plain numbers |
| [`src/fairness_metrics.py`](src/fairness_metrics.py) | The three fairness measures |
| [`models/xg_boost.py`](models/xg_boost.py) | Gradient boosting by hand, about 100 lines |

As a check on the hand-written boosting, scikit-learn's version with the same settings scores an AUC of 0.886 on the same people. Mine scores 0.886 too.

## Run it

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

## What it can't do yet

- **Nothing here fixes the unfairness.** The repo's name says mitigation, and that part isn't written.
- The people are made up, and so is the size of the unfairness. This shows how models behave, not how any bank behaves.
- The neural network in [`models/MLP_classifier.py`](models/MLP_classifier.py) isn't part of the comparison yet.
- One random split, one seed. I haven't checked how much the numbers move with others.

There's no licence file yet, so please ask before you reuse any of it.

---

More by dhruv: [Query anomaly detector](https://github.com/DhruvJ2k4/Query_Anomaly_detector) sorts search queries without labels, and [KnowledgeGraph-RAG](https://github.com/DhruvJ2k4/KnowledgeGraph-RAG) answers questions about your PDFs.
