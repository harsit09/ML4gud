from shipwright.train import build_model, evaluate, gate_decision

GATE = {"min_roc_auc": 0.97, "min_accuracy": 0.93, "metric": "roc_auc"}


def test_model_clears_quality_floor(params, dataset):
    model = build_model(params).fit(dataset.X_train, dataset.y_train)
    m = evaluate(model, dataset.X_test, dataset.y_test)
    assert m["roc_auc"] >= params["gate"]["min_roc_auc"]
    assert m["accuracy"] >= params["gate"]["min_accuracy"]


def test_training_is_reproducible(params, dataset):
    m1 = evaluate(build_model(params).fit(dataset.X_train, dataset.y_train),
                  dataset.X_test, dataset.y_test)
    m2 = evaluate(build_model(params).fit(dataset.X_train, dataset.y_train),
                  dataset.X_test, dataset.y_test)
    assert m1 == m2


def test_gate_first_model_is_promoted():
    assert gate_decision({"roc_auc": 0.99, "accuracy": 0.97}, None, GATE)[:2] == (True, True)


def test_gate_blocks_below_floor():
    assert gate_decision({"roc_auc": 0.90, "accuracy": 0.97}, None, GATE)[:2] == (False, False)


def test_gate_keeps_better_production():
    new, prod = {"roc_auc": 0.980, "accuracy": 0.95}, {"roc_auc": 0.995, "accuracy": 0.96}
    assert gate_decision(new, prod, GATE)[:2] == (True, False)
