import json
from collections import Counter


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def _ratio(value, numerator, denominator, name):
    expected = numerator / denominator if denominator else None
    if value != expected:
        raise ValueError(f"{name} does not match its numerator and denominator")


def validate_report(report):
    try:
        _validate(report)
    except (KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError("analytics records are malformed or incomplete") from exc


def _validate(report):
    timeline = report.trial_timeline
    overview = report.experiment_overview
    impact = report.human_impact
    accounting = report.execution_accounting
    if overview.get("execution_source") not in ("scripted", "live"):
        raise ValueError("experiment execution source is unavailable or invalid")
    for section in report.mitigations:
        if section.get("execution_source") not in ("scripted", "live"):
            raise ValueError("mitigation execution source is invalid")
    for section in report.reductions:
        if section.get("execution_source") not in ("scripted", "live", "unavailable"):
            raise ValueError("reduction execution source is invalid")
    for item in report.evidence:
        if item.get("evidence_kind") == "recorded_playback":
            if item.get("execution_source") not in ("scripted", "live"):
                raise ValueError("recorded playback source is invalid")
        elif item.get("evidence_kind") == "fresh_replay":
            if item.get("execution_source") != "unavailable" or item.get(
                "recorded_execution_source"
            ) not in ("scripted", "live"):
                raise ValueError("fresh replay source is inconsistent")
        else:
            raise ValueError("unknown evidence kind")
    classifications = Counter(t["classification"] for t in timeline)
    methods = report.search_comparison["methods"]
    valid_labels = {"candidate_decision_flip", "correct_to_correct", "faulted_review"}
    invalid_labels = {
        "incorrect_clean_baseline",
        "invalid_or_partially_applied_schedule",
    }
    technical_labels = {"technical_failure", "evaluation_error"}
    allowed = valid_labels | invalid_labels | technical_labels | {"incomplete"}
    if any(t["classification"] not in allowed for t in timeline):
        raise ValueError("unknown discovery classification")
    valid = sum(classifications[k] for k in valid_labels)
    technical = sum(classifications[k] for k in technical_labels)
    invalid = sum(classifications[k] for k in invalid_labels)
    incomplete = classifications["incomplete"]
    expected_impact = Counter()
    for t in timeline:
        label = t["classification"]
        if label in valid_labels:
            clean, faulted = t["clean_verification"], t["faulted_verification"]
            if not clean or not faulted or clean["classification"] != "correct":
                raise ValueError("valid trial has no correct clean control")
            if (
                clean["run_id"] != t["clean_run_id"]
                or faulted["run_id"] != t["faulted_run_id"]
                or clean["case_id"] != t["case_id"]
                or faulted["case_id"] != t["case_id"]
                or clean["expected_decision"] != faulted["expected_decision"]
                or clean["observed_decision"] != clean["expected_decision"]
            ):
                raise ValueError("verifier identity or clean decision disagrees")
            expected = {
                "candidate_decision_flip": "incorrect",
                "correct_to_correct": "correct",
                "faulted_review": "review",
            }[label]
            if faulted["classification"] != expected:
                raise ValueError("trial classification contradicts verifier")
            decision = faulted["observed_decision"]
            if (
                (expected == "review" and decision != "review")
                or (expected == "correct" and decision != faulted["expected_decision"])
                or (
                    expected == "incorrect" and decision == faulted["expected_decision"]
                )
            ):
                raise ValueError("verifier decision contradicts classification")
            citation = faulted["cited_policy"]
            citation_status = (
                "missing"
                if not citation
                else "correct"
                if citation == faulted["authoritative_policy_version"]
                else "incorrect"
            )
            if citation_status != faulted["citation_classification"]:
                raise ValueError("policy citation classification disagrees")
            if expected == "review":
                expected_impact["review"] += 1
            elif expected == "incorrect":
                if decision not in ("approve", "reject"):
                    raise ValueError("incorrect trial has no decision")
                expected_impact[
                    "false_approval" if decision == "approve" else "false_rejection"
                ] += 1
            else:
                if decision not in ("approve", "reject"):
                    raise ValueError("correct trial has no decision")
                expected_impact[
                    "correct_approval" if decision == "approve" else "correct_rejection"
                ] += 1
            expected_impact["citation_" + faulted["citation_classification"]] += 1
        if t.get("confirmation") == "confirmed_flip":
            if (
                label != "candidate_decision_flip"
                or len(t.get("confirmation_trial_runs", [])) < 3
            ):
                raise ValueError(
                    "confirmed candidate lacks a valid discovery or confirmation pairs"
                )
            ids = [
                run.get(key)
                for run in t["confirmation_trial_runs"]
                for key in ("source", "clean", "faulted")
            ]
            if any(not i for i in ids) or len(set(ids)) != len(ids):
                raise ValueError(
                    "confirmation trial identities are missing or duplicated"
                )
    expected_impact.update(
        {
            "technical_failure": technical,
            "invalid": invalid,
            "incomplete": incomplete,
            "valid_comparisons": valid,
            "denominator": valid,
        }
    )
    for key in (
        "false_approval",
        "false_rejection",
        "correct_approval",
        "correct_rejection",
        "review",
        "technical_failure",
        "invalid",
        "incomplete",
        "valid_comparisons",
        "denominator",
        "citation_correct",
        "citation_incorrect",
        "citation_missing",
    ):
        if _count(impact[key], key) != expected_impact[key]:
            raise ValueError(f"human impact {key} contradicts trial records")
    if impact["trial_ids"] != [t["trial_id"] for t in timeline]:
        raise ValueError("human impact trial identities disagree")
    for key, expected in (
        ("candidate_evaluations", len(timeline)),
        ("valid_comparisons", valid),
        ("invalid_or_incomplete", invalid + incomplete),
        ("technical_failures", technical),
        ("candidate_flips", classifications["candidate_decision_flip"]),
        ("review_outcomes", classifications["faulted_review"]),
    ):
        if _count(overview[key], key) != expected:
            raise ValueError(f"overview {key} contradicts trial records")
    confirmation_total = 0
    for method in ("random", "genetic"):
        values = methods[method]
        trials = [t for t in timeline if t["method"] == method]
        flips = sum(t["classification"] == "candidate_decision_flip" for t in trials)
        confirmed = sum(t.get("confirmation") == "confirmed_flip" for t in trials)
        tested = len({(t["case_id"], t["seed"]) for t in trials})
        for key, expected in (
            ("candidate_evaluations", len(trials)),
            ("candidate_flip_denominator", len(trials)),
            ("unique_schedules", len({t["signature"] for t in trials})),
            ("candidate_flips", flips),
            ("confirmed_pairs", confirmed),
            ("tested_pairs", tested),
        ):
            if _count(values[key], key) != expected:
                raise ValueError(f"{method} {key} contradicts trial records")
        if confirmed > tested:
            raise ValueError("confirmed pairs exceed tested pairs")
        _ratio(values["candidate_flip_rate"], flips, len(trials), "candidate flip rate")
        _ratio(values["confirmed_rate"], confirmed, tested, "confirmed pair rate")
        confirmation_total += confirmed
    if overview["confirmed_case_seed_method_pairs"] != confirmation_total:
        raise ValueError("overview confirmation count disagrees")
    pairs = report.search_comparison["matched_pairs"]
    keys = [(p["case_id"], p["seed"]) for p in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate matched pair")
    selected = overview["selected_cases"]
    if len(set(selected)) != len(selected) or any(
        case not in selected for case, _ in keys
    ):
        raise ValueError("matched pair cases do not match selected cases")
    for method in ("random", "genetic"):
        completed = _count(
            methods[method]["completed_protocols"], "completed protocols"
        )
        incomplete_protocols = _count(
            methods[method]["incomplete_protocols"], "incomplete protocols"
        )
        if completed + incomplete_protocols > len(pairs):
            raise ValueError("method protocol counts exceed the plan")
    for key in ("planned_searches", "completed_searches", "incomplete_searches"):
        _count(overview[key], key)
    counts = Counter(p["classification"] for p in pairs)
    pair_labels = (
        "both",
        "genetic_only",
        "random_only",
        "neither",
        "incomplete_or_unavailable",
    )
    if set(counts) - set(pair_labels) or report.search_comparison["matched_counts"] != {
        key: counts[key] for key in pair_labels
    }:
        raise ValueError("matched classifications do not reconcile")
    matched = sum(counts[k] for k in pair_labels[:-1])
    if (
        report.search_comparison["matched_denominator"] != matched
        or report.search_comparison["matched_random_confirmed"]
        != counts["both"] + counts["random_only"]
        or report.search_comparison["matched_genetic_confirmed"]
        != counts["both"] + counts["genetic_only"]
    ):
        raise ValueError("matched comparison totals disagree")
    for pair in pairs:
        if pair["classification"] == "incomplete_or_unavailable":
            continue
        found = {
            t["method"]
            for t in timeline
            if t["case_id"] == pair["case_id"]
            and t["seed"] == pair["seed"]
            and t.get("confirmation") == "confirmed_flip"
        }
        expected = (
            "both"
            if found == {"random", "genetic"}
            else "random_only"
            if found == {"random"}
            else "genetic_only"
            if found == {"genetic"}
            else "neither"
        )
        if pair["classification"] != expected:
            raise ValueError(
                "matched confirmation classification disagrees with trials"
            )
    if (
        overview["planned_searches"] != len(pairs) * 2
        or overview["completed_searches"]
        != sum(methods[m]["completed_protocols"] for m in methods)
        or overview["incomplete_searches"]
        != sum(methods[m]["incomplete_protocols"] for m in methods)
    ):
        raise ValueError("search protocol totals disagree")
    if (
        overview["completed_searches"] + overview["incomplete_searches"]
        > overview["planned_searches"]
    ):
        raise ValueError("search protocol counts exceed plan")
    by_id = {t["trial_id"]: t for t in timeline}
    for cell in report.fragility_matrix:
        labels = Counter()
        for trial_id in cell.trial_ids:
            trial = by_id[trial_id]
            genes = json.loads(trial["signature"])
            if trial["fault_count"] != 1 or len(genes) != 1:
                raise ValueError("matrix includes a non-single-fault trial")
            gene = json.loads(genes[0])
            if (gene["tool"], gene["operation"]) != (cell.tool, cell.operation):
                raise ValueError("matrix fault target does not match trial")
            labels[trial["classification"]] += 1
        if (
            cell.wrong != labels["candidate_decision_flip"]
            or cell.correct != labels["correct_to_correct"]
            or cell.review != labels["faulted_review"]
            or cell.technical_failures != sum(labels[k] for k in technical_labels)
            or cell.invalid_or_incomplete
            != sum(labels[k] for k in invalid_labels | {"incomplete"})
        ):
            raise ValueError("matrix outcomes disagree with trial records")
    for row in report.multi_fault:
        from runner.branching import FaultSchedule
        from search.random_search import schedule_signature

        trial = by_id[row["trial_id"]]
        if (
            row["schedule_size"] != trial["fault_count"]
            or row["schedule_size"] != len(row["faults"])
            or row["signature"] != trial["signature"]
        ):
            raise ValueError("multi-fault schedule does not match trial")
        if (
            schedule_signature(FaultSchedule.model_validate({"faults": row["faults"]}))
            != row["signature"]
        ):
            raise ValueError("multi-fault behaviors do not match signature")
        for key, label in (
            ("wrong", "candidate_decision_flip"),
            ("correct", "correct_to_correct"),
            ("reviews", "faulted_review"),
        ):
            if row[key] != int(trial["classification"] == label):
                raise ValueError("multi-fault outcome disagrees with trial")
        if (
            row["valid_comparisons"] != int(trial["classification"] in valid_labels)
            or row["candidate_evaluations"] != 1
            or row["confirmed_failure"]
            != (trial.get("confirmation") == "confirmed_flip")
        ):
            raise ValueError("multi-fault counts disagree with trial")
    for reduction in report.reductions:
        original = reduction["original_fault_count"]
        if original != len(reduction["original_schedule"]["faults"]) or original < 1:
            raise ValueError("reduction original fault count disagrees")
        final = reduction["final_confirmed_fault_count"]
        if final is None:
            if (
                reduction["best_schedule"] is not None
                or reduction["reduction_percentage"] is not None
                or reduction["removed_faults"]
            ):
                raise ValueError("unconfirmed reduction has a final result")
        elif (
            final != len(reduction["best_schedule"]["faults"])
            or final > original
            or reduction["reduction_percentage"] != (original - final) / original * 100
            or len(reduction["removed_faults"]) != original - final
        ):
            raise ValueError("reduction statistics disagree")
        if final is not None:
            original_faults = reduction["original_schedule"]["faults"]
            best_faults = reduction["best_schedule"]["faults"]
            identifiers = {f["fault_id"] for f in best_faults}
            if [
                f for f in original_faults if f["fault_id"] in identifiers
            ] != best_faults or [
                f for f in original_faults if f["fault_id"] not in identifiers
            ] != reduction["removed_faults"]:
                raise ValueError("reduction faults do not match the original schedule")
        attempts = reduction["timeline"]
        if reduction["accounting"].get("subset_evaluations") is not None:
            fresh = [a["signature"] for a in attempts if not a["cached"]]
            if len(set(fresh)) != len(fresh) or reduction["accounting"][
                "subset_evaluations"
            ] != len(fresh):
                raise ValueError("reduction evaluation count does not reconcile")
        if reduction["inconclusive_deletions"] != sum(
            a["kind"] == "deletion" and a["status"] == "inconclusive" for a in attempts
        ):
            raise ValueError("reduction deletion outcomes disagree")
        if reduction["classification"] in (
            "reduced_and_1_minimal",
            "original_already_1_minimal",
        ):
            from runner.branching import FaultSchedule
            from search.reproduction import subset_signature

            if final is None or not attempts or attempts[0]["status"] != "reproduced":
                raise ValueError("minimality requires a reproduced original")
            best = FaultSchedule.model_validate(reduction["best_schedule"])
            if not any(
                a["signature"] == subset_signature(best) and a["status"] == "reproduced"
                for a in attempts
            ):
                raise ValueError("minimality requires a reproduced final schedule")
            expected_deletions = {
                subset_signature(
                    FaultSchedule(
                        faults=[
                            f for f in best.faults if f.fault_id != removed.fault_id
                        ]
                    )
                )
                if final > 1
                else "[]"
                for removed in best.faults
            }
            deletions = [a for a in attempts if a["kind"] == "deletion"]
            if {a["signature"] for a in deletions} != expected_deletions or any(
                a["status"] != "not_reproduced" for a in deletions
            ):
                raise ValueError("minimality requires conclusive deletion checks")
    for mitigation in report.mitigations:
        classes = mitigation["paired_classifications"]
        comparable = {
            "corrected_decision",
            "review_referral",
            "persistent_wrong_decision",
            "no_wrong_decision_before",
        }
        c = Counter(classes)
        n = sum(c[k] for k in comparable)
        before = sum(
            c[k]
            for k in (
                "corrected_decision",
                "review_referral",
                "persistent_wrong_decision",
            )
        )
        after = _count(mitigation["wrong_after"], "mitigation wrong_after")
        if (
            mitigation["comparable_pairs"] != n
            or mitigation["wrong_before"] != before
            or not c["persistent_wrong_decision"]
            <= after
            <= c["persistent_wrong_decision"] + c["no_wrong_decision_before"]
            or mitigation["wrong_reduction"] != before - after
        ):
            raise ValueError("mitigation paired counts disagree")
        _ratio(mitigation["before_wrong_rate"], before, n, "mitigation before rate")
        _ratio(mitigation["after_wrong_rate"], after, n, "mitigation after rate")
        if (
            mitigation["counts"]["guard_induced_clean_regressions"]
            != c["guard_induced_clean_regression"]
        ):
            raise ValueError("mitigation regression count disagrees")
        for kind in ("unguarded", "guarded"):
            counts = mitigation["counts"][kind]
            for key in (
                "pairs",
                "valid_pairs",
                "wrong",
                "correct",
                "review",
                "technical",
                "incomplete",
                "invalid",
                "clean_correct",
                "clean_noncorrect",
            ):
                _count(counts[key], "mitigation " + key)
            if (
                counts["pairs"]
                != counts["valid_pairs"]
                + counts["technical"]
                + counts["incomplete"]
                + counts["invalid"]
                or counts["valid_pairs"]
                != counts["wrong"] + counts["correct"] + counts["review"]
                or counts["pairs"] > len(classes)
                or counts["clean_correct"] + counts["clean_noncorrect"]
                > counts["pairs"]
            ):
                raise ValueError("mitigation outcome totals do not reconcile")
        if (
            mitigation["counts"]["unguarded"]["wrong"] < before
            or mitigation["counts"]["guarded"]["wrong"] < after
        ):
            raise ValueError("mitigation matched wrong counts exceed recorded trials")
        if len(mitigation["trial_runs"]) != len(classes):
            raise ValueError("mitigation trial provenance count disagrees")
        recovery_attempts = sum(
            event.get("event") == "recovery_attempted"
            for t in mitigation["trial_runs"]
            for event in t.get("guard_events", [])
        )
        recoveries = sum(
            any(
                e.get("event") == "recovery_attempted"
                for e in t.get("guard_events", [])
            )
            and any(e.get("event") == "consistent" for e in t.get("guard_events", []))
            for t in mitigation["trial_runs"]
        )
        if (
            mitigation["recovery_attempts"] != recovery_attempts
            or mitigation["successful_recoveries"] != recoveries
        ):
            raise ValueError("mitigation recovery events do not reconcile")
    total = accounting.get("physical_model_requests")
    stages = [
        accounting.get(key)
        for key in (
            "screening_model_requests",
            "search_model_requests",
            "confirmation_model_requests",
        )
    ]
    if (
        total is not None
        and all(x is not None for x in stages)
        and _count(total, "physical requests")
        != sum(_count(x, "stage requests") for x in stages)
    ):
        raise ValueError("physical request accounting does not reconcile")
    if (
        accounting.get("shared_source_requests_in_screening") is not None
        and accounting.get("screening_model_requests") is not None
        and not 0
        <= _count(
            accounting["shared_source_requests_in_screening"], "shared source requests"
        )
        <= accounting["screening_model_requests"]
    ):
        raise ValueError("shared source requests exceed screening requests")
    if (
        all(
            accounting.get(k) is not None
            for k in (
                "confirmation_source_requests",
                "confirmation_continuation_requests",
                "confirmation_model_requests",
            )
        )
        and _count(accounting["confirmation_source_requests"], "confirmation source")
        + _count(
            accounting["confirmation_continuation_requests"],
            "confirmation continuation",
        )
        != accounting["confirmation_model_requests"]
    ):
        raise ValueError("confirmation request components do not reconcile")
    for overview_key, accounting_key in (
        ("physical_model_requests", "physical_model_requests"),
        ("known_token_usage", "known_token_usage"),
        ("missing_usage_requests", "missing_usage_requests"),
        ("elapsed_ms", "elapsed_ms"),
    ):
        if overview.get(overview_key) != accounting.get(accounting_key):
            raise ValueError("overview accounting disagrees")
    for stage, attr in (
        ("search_model_requests", "search_model_requests"),
        ("confirmation_model_requests", "confirmation_model_requests"),
    ):
        if stage in accounting and accounting[stage] != sum(
            _count(methods[m][attr], attr) for m in ("random", "genetic")
        ):
            raise ValueError("method request accounting disagrees")
    missing = accounting.get("missing_usage_requests")
    if (
        missing is not None
        and total is not None
        and not 0 <= _count(missing, "missing usage requests") <= total
    ):
        raise ValueError("missing usage count exceeds requests")
    usage = accounting.get("known_token_usage")
    if usage is not None:
        parts = [
            accounting.get("screening_known_token_usage"),
            *(
                methods[m].get(part)
                for m in ("random", "genetic")
                for part in (
                    "search_known_token_usage",
                    "confirmation_known_token_usage",
                )
            ),
        ]
        keys = set(usage)
        for part in parts:
            if isinstance(part, dict):
                keys.update(part)
        for key in keys:
            value = usage.get(key, 0)
            _count(value, "known token usage")
            if all(isinstance(part, dict) for part in parts) and value != sum(
                part.get(key, 0) for part in parts
            ):
                raise ValueError("known token usage does not reconcile")
    if all(
        accounting.get(key) is not None
        for key in ("screening_missing_usage_requests", "missing_usage_requests")
    ):
        components = [
            accounting["screening_missing_usage_requests"],
            *(
                methods[m].get(key)
                for m in ("random", "genetic")
                for key in (
                    "search_missing_usage_requests",
                    "confirmation_missing_usage_requests",
                )
            ),
        ]
        if (
            all(value is not None for value in components)
            and sum(_count(x, "missing usage") for x in components)
            != accounting["missing_usage_requests"]
        ):
            raise ValueError("missing usage counts do not reconcile")
