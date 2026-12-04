"""Regression coverage for data audit outputs and registry reruns."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib

import pandas as pd
import pytest
import yaml

from src.atm_demand.data import detect_data_issues
from src.atm_demand.verify_data import verify_dataset
from src.atm_demand import monitor


def audit_frames():
    train = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=30).strftime("%Y-%m-%d"),
        "nearby_shops": [40] * 25 + [41, 42, 43, 44, 45],
        "atm_type": ["mall"] * 30,
        "area": ["Market"] * 30,
        "withdrawal_thousand_rs": [500.0] * 30,
    })
    return train, train.copy(), train.drop(columns="withdrawal_thousand_rs")


def test_stuck_sensor_includes_interval():
    train, later, holdout = audit_frames()
    stuck = detect_data_issues(train, later, holdout)["stuck_sensor"]
    assert stuck == {
        "present": True, "column": "nearby_shops",
        "start_date": "2026-01-01", "end_date": "2026-01-25",
    }


def test_leakage_column_reported():
    train, later, holdout = audit_frames()
    train["post_event_total"] = train["withdrawal_thousand_rs"]
    assert detect_data_issues(train, later, holdout)["leaking_column"] == {
        "present": True, "column": "post_event_total",
    }


def test_spelling_variants_report_clean_level_count():
    train, later, holdout = audit_frames()
    train.loc[0, "atm_type"] = "MALL "
    assert detect_data_issues(train, later, holdout)["spelling_variants"] == {
        "present": True, "column": "atm_type", "true_levels": 1,
    }


def test_short_constant_run_is_not_stuck():
    train, later, holdout = audit_frames()
    train["nearby_shops"] = range(30)
    assert detect_data_issues(train, later, holdout)["stuck_sensor"] == {
        "present": False, "column": None, "start_date": None, "end_date": None,
    }


def test_original_data_verifier(tmp_path):
    payload = b"feature,target\n1,2\n"
    dataset = tmp_path / "train.csv"
    dataset.write_bytes(payload)
    pointer = tmp_path / "train.csv.dvc"
    pointer.write_text(yaml.safe_dump({"outs": [{
        "path": "train.csv", "size": len(payload),
        "md5": hashlib.md5(payload).hexdigest(),
    }]}), encoding="utf-8")
    assert verify_dataset(pointer) == dataset
    dataset.write_bytes(payload.replace(b"1,2", b"1,3"))
    with pytest.raises(ValueError, match="fingerprint"):
        verify_dataset(pointer)
    dataset.unlink()
    with pytest.raises(FileNotFoundError, match="Restore"):
        verify_dataset(pointer)


@pytest.mark.parametrize("old,new,expected", [
    (100.0, 80.0, 0.2), (100.0, 100.0, 0.0), (0.0, 0.0, 0.0),
    (0.0, 5.0, 0.0),
])
def test_promotion_improvement(old, new, expected):
    assert monitor.promotion_improvement(old, new) == pytest.approx(expected)


@pytest.mark.parametrize("candidate_mae,decision,version", [
    (95.0, "keep", 7), (80.0, "promote", 8),
])
def test_monitoring_preserves_actual_baseline(tmp_path, monkeypatch,
                                             candidate_mae, decision, version):
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=30).strftime("%Y-%m-%d"),
        "nearby_shops": range(30),
        "area": ["Market", "Residential", "Highway"] * 10,
        "withdrawal_thousand_rs": [500.0 + i for i in range(30)],
    })
    for name in ("train", "later", "holdout"):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    params = {
        "data": {
            "raw_train_path": "train.csv", "raw_later_path": "later.csv",
            "raw_holdout_path": "holdout.csv", "features": ["nearby_shops", "area"],
            "numeric_features": ["nearby_shops"], "categorical_features": ["area"],
            "target_column": "withdrawal_thousand_rs",
        },
        "model": {"model_save_path": "model.joblib",
                  "registered_model_name": "test_model"},
        "monitoring": {},
    }
    baseline = Mock()
    baseline.predict.side_effect = lambda X: [500.0] * len(X)
    client = Mock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(
        version="7", run_id="baseline-run-7")
    monkeypatch.setattr(monitor, "MlflowClient", lambda: client)
    loader = Mock(return_value=baseline)
    monkeypatch.setattr(monitor.mlflow.sklearn, "load_model", loader)
    monkeypatch.setattr(monitor.mlflow.sklearn, "log_model", Mock())
    for name in ("set_tracking_uri", "set_experiment", "log_param", "log_metric"):
        monkeypatch.setattr(monitor.mlflow, name, Mock())
    monkeypatch.setattr(monitor.mlflow, "start_run", lambda **kwargs:
                        nullcontext(SimpleNamespace(info=SimpleNamespace(run_id="candidate"))))
    monkeypatch.setattr(monitor.mlflow, "register_model",
                        Mock(return_value=SimpleNamespace(version="8")))
    dump = Mock()
    monkeypatch.setattr(monitor.joblib, "dump", dump)
    metrics = iter([100.0, candidate_mae])
    monkeypatch.setattr(monitor, "mean_absolute_error", lambda *args: next(metrics))

    findings = monitor.run_monitoring_and_retraining(params)
    loader.assert_called_once_with("models:/test_model/7")
    assert findings["tracking"]["best_run_id"] == "baseline-run-7"
    assert findings["tracking"]["champion_version"] == version
    assert findings["monitoring"]["decision"] == decision
    if decision == "keep":
        client.set_registered_model_alias.assert_not_called()
        assert dump.call_args.args[0] is baseline
    else:
        client.set_registered_model_alias.assert_called_once_with(
            "test_model", "champion", "8")

