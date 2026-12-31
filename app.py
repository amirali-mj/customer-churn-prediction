"""Streamlit review desk for a local, trusted model bundle."""

import json

import joblib
import pandas as pd
import streamlit as st

from src.data import CODES, FEATURES, MODEL, REPORTS, ROOT
from src.predict import score

st.set_page_config(page_title="Churn | Review desk", layout="wide")
st.caption("TELECOM   /   RETENTION ANALYTICS")
st.title("Churn review desk")
metrics = json.loads((REPORTS / "metrics.json").read_text())
test = metrics["test"]
sample_path = ROOT / "examples" / "profiles.csv"
sample = pd.read_csv(sample_path)
pages = ["Overview", "Single profile", "Batch ranking", "Model review"]
page = st.sidebar.radio("Workspace", pages)
st.sidebar.caption(
    "UCI Iranian Churn · 9 months of observations · 3-month planning gap"
)
st.sidebar.markdown("**Model**  " + metrics["winner"]["model"])
st.sidebar.caption(f"Validation cutoff {metrics['threshold']:.4f} · F2 objective")
if page == "Overview":
    st.write("Which customers should the retention team review first?")
    cols = st.columns(4)
    for col, label, val in zip(
        cols,
        ["Holdout rows", "Churners found", "False alerts", "Recall"],
        [
            metrics["test_rows"],
            f"{test['tp']} / {metrics['test_positives']}",
            test["fp"],
            f"{test['recall']:.1%}",
        ],
    ):
        col.metric(label, val)
    st.image(str(REPORTS / "performance.png"), width="stretch")
    st.subheader("Two ways to plan outreach")
    st.write(
        f"The recall-oriented cutoff flags {test['tp'] + test['fp']} profiles. "
        f"A hard 10% budget allows {test['contacts']} contacts, capturing "
        f"{test['recall_at_10']:.1%} of observed churners in this holdout."
    )
    st.info(
        "This retrospective benchmark estimates risk. It cannot measure how many cancellations a call would prevent."
    )
elif page == "Model review":
    st.subheader("Frozen holdout decisions")
    st.table(
        pd.DataFrame(
            [[test["tn"], test["fp"]], [test["fn"], test["tp"]]],
            index=["Stayed", "Churned"],
            columns=["Below cutoff", "Flagged"],
        )
    )
    st.image(str(REPORTS / "diagnostics.png"), width="stretch")
    st.subheader("What moved the score?")
    st.caption(
        "SHAP values describe model behavior. Correlated inputs can share credit."
    )
    st.image(str(REPORTS / "shap.png"), width="stretch")
    with st.expander("Highest-scoring holdout profile"):
        st.image(str(REPORTS / "example.png"), width="stretch")
    st.dataframe(pd.read_csv(REPORTS / "validation.csv"), hide_index=True)
else:
    if not MODEL.exists():
        st.info("Train the model from the project root, then refresh this page.")
        st.code("python -m src.train")
        st.stop()
    bundle = joblib.load(MODEL)
    st.caption(
        "Scores rank risk and may be miscalibrated. Only use anonymous numeric features."
    )
    if page == "Single profile":
        st.subheader("Score one profile")
        st.caption(
            "Complaint 1 = yes · Tariff 1 = pay as you go, 2 = contract · Status 1 = active, 2 = inactive"
        )
        labels = {
            "frequency_of_use": "Call count",
            "frequency_of_sms": "SMS count",
            "charge_amount": "Charge band",
            "subscription_length": "Months subscribed",
            "complains": "Complaint indicator",
            "age_group": "Age band (1–5)",
        }
        with st.form("profile"):
            cols = st.columns(3)
            row = {}
            for i, name in enumerate(FEATURES):
                col = cols[i % 3]
                label = labels.get(name, name.replace("_", " ").capitalize())
                val = sample.iloc[0][name]
                if name in CODES:
                    codes = CODES[name]
                    row[name] = col.selectbox(label, codes, index=codes.index(int(val)))
                elif name == "customer_value":
                    row[name] = col.number_input(
                        label, 0.0, value=float(val), format="%.3f"
                    )
                else:
                    row[name] = col.number_input(label, 0, value=int(val))
            submitted = st.form_submit_button("Score profile", type="primary")
        if submitted:
            result = score(pd.DataFrame([row]), bundle).iloc[0]
            st.metric("Risk score", f"{result.risk_score:.5f}")
            st.write("Flag for review" if result.flag else "Below the review cutoff")
    else:
        st.subheader("Build a call list")
        st.download_button(
            "Download sample CSV", sample_path.read_bytes(), "profiles.csv"
        )
        upload = st.file_uploader("Numeric profiles · CSV", type="csv")
        pct = st.slider("Contact budget (%)", 1, 100, 10)
        if upload is None:
            st.caption(
                "Showing three illustrative profiles. At least one slot is shown for a small batch."
            )
        try:
            data = pd.read_csv(upload) if upload is not None else sample
            results = score(data, bundle).sort_values("rank")
            count = max(1, len(results) * pct // 100)
            results["in_budget"] = results["rank"] <= count
            st.metric("Contact slots", count)
            st.dataframe(results, hide_index=True, width="stretch")
            st.download_button(
                "Download ranking",
                results.to_csv(index=False),
                "ranking.csv",
                "text/csv",
            )
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(f"Check the CSV. {exc}")
