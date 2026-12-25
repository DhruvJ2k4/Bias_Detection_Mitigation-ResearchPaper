"""Train every model on the loan data, then measure how it treats each group."""
from pathlib import Path

import pandas as pd

from models import get_models
from src.evaluation import evaluate_model
from src.fairness_metrics import (
    disparate_impact_ratio,
    equal_opportunity_difference,
    statistical_parity_difference,
)
from src.preprocessing import build_preprocessor
from utils import get_logger, load_config, set_seed

DATA = Path("data/indian_loan_dataset.csv")
RESULTS = Path("results")

# The group the made-up data treats worse, in each column.
PROTECTED = {
    "gender": ["Female"],
    "caste_category": ["SC", "ST"],
    "region": ["Rural"],
}


def main() -> None:
    logger = get_logger("BiasPipeline")
    config = load_config()
    set_seed(config["seed"])

    logger.info("Loading dataset...")
    df = pd.read_csv(DATA)

    logger.info("Preprocessing...")
    _, X_train, X_test, y_train, y_test = build_preprocessor(df)
    people = df.loc[y_test.index]  # who each test row is, for the fairness numbers
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()

    scores, fairness = {}, []
    for name, model in get_models(config).items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        if y_prob is not None and y_prob.ndim == 2:  # sklearn gives one column per class
            y_prob = y_prob[:, 1]
        scores[name] = evaluate_model(y_test, y_pred, y_prob)

        for column, groups in PROTECTED.items():
            protected = people[column].isin(groups).to_numpy().astype(int)
            fairness.append({
                "model": name,
                "column": column,
                "protected": "/".join(groups),
                "spd": statistical_parity_difference(y_pred, protected),
                "eod": equal_opportunity_difference(y_test, y_pred, protected),
                "disparate_impact": disparate_impact_ratio(y_pred, protected),
            })

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(scores).T.to_csv(RESULTS / "metrics.csv")
    pd.DataFrame(fairness).to_csv(RESULTS / "fairness.csv", index=False)
    logger.info("Saved results/metrics.csv and results/fairness.csv")


if __name__ == "__main__":
    main()
