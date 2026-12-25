"""The models this project compares, built from config.yaml."""
from typing import Any, Dict

from sklearn.linear_model import LogisticRegression

from models.decision_tree import DecisionTreeClassifier
from models.random_forest import RandomForestClassifier
from models.xg_boost import GradientBoostingClassifier


def get_models(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return one untrained model per name. The last three are written by hand."""
    settings = config["models"]
    seed = config["seed"]
    return {
        "logistic_regression": LogisticRegression(random_state=seed, **settings["logistic_regression"]),
        "decision_tree": DecisionTreeClassifier(**settings["decision_tree"]),
        "random_forest": RandomForestClassifier(random_state=seed, **settings["random_forest"]),
        "gradient_boosting": GradientBoostingClassifier(**settings["gradient_boosting"]),
    }
