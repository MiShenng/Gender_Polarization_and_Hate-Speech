"""Export model-matched, comment-weighted data for the four ICA figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from hostility.ica2027_rq123_analysis import (
    EMOTIONS, design_matrix, load_merged_dataset, logit_cluster_or_fractional, wald_joint,
)
from hostility.ica2027_rq123_final import bh_adjust


OUTCOMES = {
    "Any gender hostility": "n_gender_any",
    "Anti-women hostility": "n_women_any",
    "Anti-men hostility": "n_men_any",
}


def conditional_or(beta: np.ndarray, cov: np.ndarray, names: list[str],
                   emotion: str, interaction: str | None) -> dict:
    """Combine a reference slope with its moderator interaction and robust covariance."""
    contrast = np.zeros(len(names), dtype=float)
    contrast[names.index(emotion)] = 1.0
    if interaction is not None:
        contrast[names.index(interaction)] = 1.0
    estimate = float(contrast @ beta)
    se = float(np.sqrt(contrast @ cov @ contrast))
    return {
        "log_or": estimate,
        "se_robust": se,
        "OR": float(np.exp(estimate)),
        "OR_ci95_low": float(np.exp(estimate - 1.96 * se)),
        "OR_ci95_high": float(np.exp(estimate + 1.96 * se)),
        "p": float(2 * stats.norm.sf(abs(estimate / se))),
    }


def export(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    video, _, _ = load_merged_dataset()

    # Reproduce the package's four-emotion, full-control RQ2 specification.
    context_sample = video.dropna(subset=EMOTIONS + [
        "video_hostility", "gender_generalization", "content_context", "video_format"
    ]).copy()
    rq2_rows, rq2_tests = [], []
    for emotion in EMOTIONS:
        base, names = design_matrix(context_sample, EMOTIONS, controls=True, context_fe=True)
        interaction_names = [f"{emotion}_x_ctx{code}" for code in (2, 3, 4)]
        interaction = np.column_stack([
            context_sample[emotion].to_numpy(dtype=float)
            * (context_sample.content_context == code).to_numpy(dtype=float)
            for code in (2, 3, 4)
        ])
        names += interaction_names
        table, cov, beta, details = logit_cluster_or_fractional(
            context_sample.n_incivil.to_numpy(), context_sample.n_det.to_numpy(),
            np.column_stack([base, interaction]), names,
        )
        if not details["converged"]:
            raise ValueError(f"RQ2 model did not converge: {emotion}")
        test = wald_joint(beta, cov, [names.index(name) for name in interaction_names])
        rq2_tests.append({"emotion": emotion, **test,
                          "n_videos": len(context_sample),
                          "n_comments": int(context_sample.n_det.sum())})
        for code in (1, 2, 3, 4):
            subset = context_sample[context_sample.content_context == code]
            effect = conditional_or(beta, cov, names, emotion,
                                    f"{emotion}_x_ctx{code}" if code != 1 else None)
            rq2_rows.append({"emotion": emotion, "content_context": code,
                             "n_videos": len(subset), "n_comments": int(subset.n_det.sum()),
                             "n_incivil": int(subset.n_incivil.sum()),
                             "pooled_incivil_pct": 100 * subset.n_incivil.sum() / subset.n_det.sum(),
                             **effect})

    rq2 = pd.DataFrame(rq2_rows)
    rq2_test = pd.DataFrame(rq2_tests)
    rq2_test["q_BH_4"] = bh_adjust(rq2_test.p.tolist())
    rq2.to_csv(output_dir / "fig2_rq2_weighted_adjusted_context_or.csv",
               index=False, encoding="utf-8-sig")
    rq2_test.to_csv(output_dir / "fig2_rq2_weighted_interaction_tests.csv",
                    index=False, encoding="utf-8-sig")

    # Reproduce the package's narrative interaction test and derive its own slopes.
    narrative_sample = video.dropna(subset=EMOTIONS + [
        "narrative_object", "gender_generalization", "video_format"
    ]).copy()
    narrative_dummies = pd.get_dummies(
        narrative_sample.narrative_object.astype(int), prefix="narrative", drop_first=True
    ).astype(float)
    rq3_rows, rq3_tests = [], []
    for outcome, count_field in OUTCOMES.items():
        for emotion in EMOTIONS:
            interactions = narrative_dummies.mul(
                narrative_sample[emotion], axis=0
            ).add_suffix(f"_x_{emotion}")
            design = pd.concat([
                pd.Series(1.0, index=narrative_sample.index, name="Intercept"),
                narrative_sample[[emotion, "log_duration", "log_likes", "log_comments"]].astype(float),
                narrative_dummies, interactions,
            ], axis=1)
            names = list(design.columns)
            _, cov, beta, details = logit_cluster_or_fractional(
                narrative_sample[count_field].to_numpy(), narrative_sample.n_det.to_numpy(),
                design.to_numpy(dtype=float), names,
            )
            if not details["converged"]:
                raise ValueError(f"RQ3b model did not converge: {outcome}, {emotion}")
            test = wald_joint(beta, cov, [names.index(name) for name in interactions.columns])
            rq3_tests.append({"outcome": outcome, "emotion": emotion, **test,
                              "n_videos": len(narrative_sample),
                              "n_comments": int(narrative_sample.n_det.sum())})
            for code in (1, 2, 3, 4):
                subset = narrative_sample[narrative_sample.narrative_object == code]
                interaction_name = f"narrative_{code}_x_{emotion}" if code != 1 else None
                effect = conditional_or(beta, cov, names, emotion, interaction_name)
                rq3_rows.append({"outcome": outcome, "emotion": emotion,
                                 "narrative_object": code, "n_videos": len(subset),
                                 "n_comments": int(subset.n_det.sum()), **effect})

    rq3 = pd.DataFrame(rq3_rows)
    rq3_test = pd.DataFrame(rq3_tests)
    target_tests = rq3_test.outcome.isin(["Anti-women hostility", "Anti-men hostility"])
    rq3_test["q_BH_target8"] = np.nan
    rq3_test.loc[target_tests, "q_BH_target8"] = bh_adjust(
        rq3_test.loc[target_tests, "p"].tolist()
    )
    rq3.to_csv(output_dir / "fig4_rq3b_weighted_matched_narrative_or.csv",
               index=False, encoding="utf-8-sig")
    rq3_test.to_csv(output_dir / "fig4_rq3b_weighted_matched_interaction_tests.csv",
                    index=False, encoding="utf-8-sig")

    # Guard against drifting away from the previously published numerical package.
    sadness = rq2_test.set_index("emotion").loc["sadness"]
    if not np.isclose(sadness.chi2, 15.6115, atol=1e-4):
        raise ValueError("RQ2 weighted specification no longer matches the selected data package")
    expected = {
        ("Any gender hostility", "anger"): 11.7816,
        ("Any gender hostility", "sadness"): 13.3702,
        ("Anti-women hostility", "anger"): 18.4749,
        ("Anti-men hostility", "anger"): 6.3430,
    }
    for (outcome, emotion), value in expected.items():
        got = rq3_test.set_index(["outcome", "emotion"]).loc[(outcome, emotion), "chi2"]
        if not np.isclose(got, value, atol=1e-4):
            raise ValueError(f"RQ3b weighted specification changed: {outcome}, {emotion}")
    return {"rq2_rows": len(rq2), "rq3b_rows": len(rq3),
            "context_videos": len(context_sample), "narrative_videos": len(narrative_sample)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("output/paper_tables_and_figure_data"))
    args = parser.parse_args()
    print(export(args.output))
