import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data import FEATURES, MODEL, ROOT, engineer, load, split, validate
from src.evaluate import choose_threshold, evaluate
from src.predict import score


@pytest.fixture
def sample():
    return pd.read_csv(ROOT / "examples" / "profiles.csv")


def test_profile_isolation():
    frame = load()
    a, b, y, t, g = split(frame)
    assert len(a) + len(b) == 3150
    assert len(a) == len(g) == len(y)
    assert not set(map(tuple, a.values)) & set(map(tuple, b.values))
    assert abs(y.mean() - t.mean()) < 0.03
    assert "age" not in a and "churn" not in a
    assert frame.groupby(FEATURES).churn.nunique().gt(1).sum() == 14


def test_no_calls(sample):
    sample.loc[0, "frequency_of_use"] = 0
    row = engineer(validate(sample)).iloc[0]
    assert row.seconds_per_call == 0 and row.no_calls == 1 and np.isfinite(row).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", 4),
        ("age_group", 0),
        ("frequency_of_sms", -2),
        ("complains", np.nan),
        ("customer_value", np.inf),
        ("call_failure", 1.5),
    ],
)
def test_bad_input(sample, field, value):
    sample = sample.astype(float)
    sample.loc[0, field] = value
    with pytest.raises(ValueError):
        validate(sample)


def test_required(sample):
    with pytest.raises(ValueError, match="Missing"):
        validate(sample.drop(columns="status"))


def test_normalization(sample):
    sample = sample.rename(columns={"call_failure": " Call  Failure "})
    sample["Churn"] = 1
    assert list(validate(sample)) == FEATURES


def test_cutoff_and_budget():
    y = np.array([1, 1] + [0] * 18)
    p = np.array([0.8, 0.7] + [0.1] * 18)
    t = choose_threshold(y, p)
    r = evaluate(y, p, t)
    assert (
        t == 0.7
        and r["tp"] == 2
        and r["contacts"] == 2
        and r["hits"] == 2
        and r["fp"] == 0
    )


def test_roundtrip(sample, tmp_path):
    pipe = make_pipeline(
        FunctionTransformer(engineer), StandardScaler(), LogisticRegression()
    )
    pipe.fit(validate(sample), [0, 1, 0])
    path = tmp_path / "test.joblib"
    joblib.dump({"pipeline": pipe, "threshold": 0.5}, path)
    bundle = joblib.load(path)
    batch = score(sample, bundle)
    assert batch.risk_score.between(0, 1).all()
    assert batch.risk_score.iloc[0] == pytest.approx(
        score(sample.iloc[[0]], bundle).risk_score.iloc[0]
    )
    assert list(batch["rank"].sort_values()) == [1, 2, 3]


@pytest.mark.skipif(
    not MODEL.exists(), reason="Run training for the trained-model check."
)
def test_trained_bundle(sample):
    bundle = joblib.load(MODEL)
    result = score(sample, bundle)
    assert result.risk_score.between(0, 1).all()
    assert (result.flag == (result.risk_score >= bundle["threshold"])).all()


def test_streamlit():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    for page in ["Model review", "Batch ranking", "Single profile"]:
        app.radio[0].set_value(page).run()
        assert not app.exception
    if MODEL.exists():
        app.button[0].click().run()
        assert not app.exception and app.metric[0].label == "Risk score"
