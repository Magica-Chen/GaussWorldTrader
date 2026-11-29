"""CloseGauss session review and prospective research, without execution authority."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from .research import ResearchJobRunner, requires_ai
from .session_review import build_session_review
from .store import digest


def review_closed_session(service, session, now):
    """Persist one bounded learning cycle per session and data policy, including no-trade days."""
    if not service.config.close_learning_enabled or now < session.close:
        return []
    from .strategy_learning import (
        evaluate_parameter_experiments,
        learning_parameter_constraints,
        register_parameter_experiments,
    )

    key = "close-learning:" + digest(
        [service.scope, session.id, service.config.data_policy_version, "v1"]
    )
    existing = service.store.get("close_learning_cycles", key)
    if existing:
        return [key]
    if not service.store.claim_job(
        key, key, uuid4().hex, now, service.config.policy.research_seconds
    ):
        return []
    cycle = {
        "id": key,
        "session_id": session.id,
        "created_at": now.isoformat(),
        "data_profile": str(service.config.data_profile),
        "data_policy_version": service.config.data_policy_version,
        "journal_id": None,
        "snapshot_id": None,
        "ai_review": None,
        "experiment_ids": [],
        "evaluation_ids": [],
        "state": "COMPLETED",
        "execution_eligible": False,
    }
    try:
        journal = build_session_review(service.store, service.scope, session, now)
        service.store.put("session_reviews", journal, service.scope)
        cycle["journal_id"] = journal["id"]
        approvals = service.approvals(now)
        evaluations = evaluate_parameter_experiments(
            service.store, service.scope, session, now, service.config
        )
        cycle["evaluation_ids"] = [item["id"] for item in evaluations]
        experiments = service.store.list("strategy_parameter_experiments", service.scope, 12)
        recent_evaluations = service.store.list("strategy_parameter_evaluations", service.scope, 12)
        # Supply previous hypotheses and their measured progress so discussion learns across days.
        learning_records = [
            {"id": row["id"], "kind": kind, **{key: row[key] for key in fields if key in row}}
            for kind, rows, fields in (
                (
                    "strategy_parameter_experiments",
                    experiments,
                    (
                        "strategy_id",
                        "hypothesis",
                        "baseline_parameters",
                        "candidate_parameters",
                        "criteria",
                        "feed_contract",
                        "created_at",
                    ),
                ),
                (
                    "strategy_parameter_evaluations",
                    recent_evaluations,
                    (
                        "experiment_id",
                        "session_id",
                        "status",
                        "recommendation",
                        "created_at",
                        "scored_sessions",
                        "attempted_sessions",
                        "paired_observations",
                        "total_observations",
                        "baseline_trades",
                        "candidate_trades",
                        "disagreements",
                        "mean_daily_paired_improvement_bps",
                        "daily_standard_error_bps",
                        "evidence_coverage_fraction",
                        "missing_data_reasons",
                        "stable_across_time_halves",
                        "forecast_issue",
                        "limitations",
                    ),
                ),
            )
            for row in rows
            if datetime.fromisoformat(row["created_at"]) <= now
        ]
        # Keep the record immutable; proposal limits are context, not observed facts.
        context = {
            **journal,
            "records": journal["records"] + learning_records,
            "parameter_constraints": learning_parameter_constraints(approvals),
            "max_new_experiments": service.config.learning_max_new_experiments,
        }
        proposals = []
        if requires_ai(service.config):
            account = service.account_profile
            service.store.put("account_profiles", account, service.scope)
            snapshot = service.evidence.freeze(
                session.id, account, now, approvals, market_cutoff=session.close
            )
            cycle["snapshot_id"] = snapshot.id
            pricing_id = service.config.research_pricing_id
            outcome = ResearchJobRunner(
                service.store, service.config, service.scope, clock=lambda: now
            ).run(
                snapshot,
                account,
                "CloseGauss",
                session.id,
                model=service.config.research_model,
                pricing=service.store.get("model_pricing", pricing_id) if pricing_id else None,
                budget_account=account,
                max_output_tokens=service.config.learning_max_output_tokens,
                max_retries=service.config.research_max_retries,
                decision_context={"mode": "close_session_review", "session_review": context},
            )
            cycle["ai_review"] = outcome.model_dump(mode="json")
            if outcome.state == "COMPLETED" and outcome.annotation:
                panel = outcome.annotation.close_review
                if panel and panel.outcome == "EXPERIMENT":
                    proposals = [
                        item.model_dump(mode="json") for item in panel.parameter_experiments
                    ]
            else:
                cycle["state"] = "REVIEW_UNAVAILABLE"
        else:
            cycle["state"] = "JOURNAL_ONLY"
        cycle["experiment_ids"] = register_parameter_experiments(
            service.store, service.scope, session, now, approvals, proposals, service.config
        )
        evaluations = evaluate_parameter_experiments(
            service.store, service.scope, session, now, service.config
        )
        cycle["evaluation_ids"] = [item["id"] for item in evaluations]
    except Exception as exc:
        # Learning failures cannot interrupt the independent planning or broker supervision paths.
        cycle["state"] = "FAILED"
        cycle["failure"] = type(exc).__name__
    service.store.put("close_learning_cycles", cycle, service.scope)
    service.store.finish_job(key, "COMPLETED", {"cycle_id": key, "outcome": cycle["state"]})
    return [key]
