import pytest
import yaml

from shipwright.data import split
from shipwright.train import build_model, evaluate, export


@pytest.fixture(scope="session")
def params():
    with open("params.yaml") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="session")
def dataset(params):
    return split(params["seed"], params["test_size"])


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, params, dataset):
    """A freshly trained model exported exactly like production, without touching MLflow."""
    out = tmp_path_factory.mktemp("models")
    model = build_model(params).fit(dataset.X_train, dataset.y_train)
    export(model, "1", "test-run", evaluate(model, dataset.X_test, dataset.y_test), dataset,
           params, out)
    return out
