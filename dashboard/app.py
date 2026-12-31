from pathlib import Path

import streamlit as st

from analytics import load_analytics, load_bundle
from replay import playback
from runner.baseline import BaselineResult

TRACES = Path(__file__).resolve().parents[1] / "traces"
HANDOFF = TRACES / "dashboard-live-handoff-aa5d3e3d"


def baseline():
    files = sorted(TRACES.glob("s01_*.json"), reverse=True)
    if not files:
        st.info("No saved S01 baseline is available.")
        return
    path = st.selectbox("Baseline recording", files, format_func=lambda p: p.name)
    result = BaselineResult.model_validate_json(path.read_bytes())
    for case in result.cases:
        st.caption(
            f"{case.case_id}  ·  {len(case.runs)} recorded {'run' if len(case.runs) == 1 else 'runs'}"
        )
        for run in case.runs:
            outcome = run.verified_trace.outcome
            cols = st.columns(3)
            cols[0].metric(
                "Decision",
                outcome.decision.value
                if outcome and outcome.decision
                else "Unavailable",
            )
            cols[1].metric(
                "Cited policy", outcome.cited_policy if outcome else "Unavailable"
            )
            cols[2].metric("Verifier", run.verification.classification.value)
            if outcome and outcome.evidence:
                with st.container(border=True):
                    st.subheader("Evidence behind the decision")
                    for item in outcome.evidence:
                        if isinstance(item, str):
                            st.write(item)
                        else:
                            st.json(item)
            st.caption(f"Recorded model · {run.model_identity}")
            with st.expander("Verifier record"):
                st.json(run.verification.model_dump(mode="json"))
        if len(case.runs) == 1:
            st.caption("Repeatability requires additional runs.")


def recording(root):
    paths = sorted((root / "experiment/evidence").glob("*.json")) + sorted(
        (root / "mitigation/bundles").glob("*.json")
    )
    if not paths:
        st.info("No recorded pairs are available.")
        return
    path = st.selectbox(
        "Recorded pair", paths, format_func=lambda p: str(p.relative_to(root))
    )
    pair = playback(load_bundle(path))
    for col, title, branch in zip(
        st.columns(2), ("Clean", "Faulted"), (pair.clean, pair.faulted), strict=True
    ):
        with col:
            st.subheader(title)
            outcome = branch["outcome"] or {}
            st.metric("Decision", outcome.get("decision") or "Unavailable")
            st.caption(f"Cited policy · {outcome.get('cited_policy') or 'Unavailable'}")
            with st.expander("Outcome record"):
                st.json(outcome)
            with st.expander("Tool calls and delivered values"):
                st.json(branch["checkpoints"])
                st.json(branch["fault_audit"])
    with st.expander("Independent verification"):
        st.json(pair.recorded_comparison)


def experiment(view, root):
    if view == "Evidence explorer":
        recording(root)
        return
    report = load_analytics(root / "analytics.json")
    if view == "Search comparison":
        rows = []
        for method, data in report.search_comparison["methods"].items():
            rows.append(
                {
                    "Method": method,
                    "Confirmed pairs": data["confirmed_pairs"],
                    "Tested pairs": data["tested_pairs"],
                    "Candidate flips": data["candidate_flips"],
                    "Valid discovery trials": sum(
                        trial["method"] == method
                        and trial["classification"]
                        in {
                            "candidate_decision_flip",
                            "correct_to_correct",
                            "faulted_review",
                        }
                        for trial in report.trial_timeline
                    ),
                    "Discovery attempts": data["candidate_evaluations"],
                }
            )
        st.dataframe(rows, hide_index=True)
        st.subheader("Matched case and seed outcomes")
        st.dataframe(report.search_comparison["matched_pairs"], hide_index=True)
        st.caption("These outcomes describe the tested cases and seeds.")
    elif view == "Human impact":
        st.dataframe(
            [
                {"Outcome": k.replace("_", " ").capitalize(), "Trials": v}
                for k, v in report.human_impact.items()
                if isinstance(v, int) and k != "denominator"
            ],
            hide_index=True,
        )
    elif view == "Fragility matrix":
        st.dataframe(
            [c.model_dump(exclude={"trial_ids"}) for c in report.fragility_matrix],
            hide_index=True,
        )
        st.subheader("Multiple faults")
        if report.multi_fault:
            st.dataframe(report.multi_fault)
        else:
            st.info("No multi-fault trials recorded.")
    elif view == "Safeguard":
        st.caption(
            "The guard checks version consistency. Repeated stale reads can agree on an obsolete policy."
        )
        for item in report.mitigations:
            st.subheader(item["case_id"])
            a, b = st.columns(2)
            a.metric("Wrong before", item["wrong_before"])
            b.metric("Wrong after", item["wrong_after"])
            st.dataframe(item["trial_runs"], hide_index=True)
            st.json(item["counts"])
        if not report.mitigations:
            st.info("No safeguard study is available.")
    elif view == "Reduction":
        for item in report.reductions:
            st.subheader(item["classification"])
            st.dataframe(item["timeline"], hide_index=True)
            st.json({k: v for k, v in item.items() if k != "timeline"})
        if not report.reductions:
            st.info("No reduction study is available.")
        st.caption(
            "The team identifies the handoff reduction as scripted. Its original execution-source field is unavailable."
        )
    for note in report.limitations + report.warnings:
        st.caption(note)


def main(root=HANDOFF):
    st.set_page_config(page_title="CLEA · Recorded evidence", layout="wide")
    st.html(Path(__file__).with_name("style.css").read_text())
    st.sidebar.title("CLEA")
    st.sidebar.caption("Scholarship decision experiments")
    view = st.sidebar.radio(
        "Recorded evidence",
        [
            "S01 baseline",
            "Search comparison",
            "Evidence explorer",
            "Human impact",
            "Fragility matrix",
            "Safeguard",
            "Reduction",
        ],
    )
    st.title("Scholarship decision" if view == "S01 baseline" else view)
    if view == "S01 baseline":
        st.caption("Clean baseline  /  Synthetic application")
    try:
        if view == "S01 baseline":
            baseline()
        elif root.is_dir():
            experiment(view, root)
        else:
            st.info(
                f"To view this evidence, place the extracted handoff in traces/{HANDOFF.name}/."
            )
    except (OSError, ValueError) as error:
        st.error(f"Unable to verify the saved evidence. {error}")


if __name__ == "__main__":
    main()
