"""Video-level RQ1–RQ3 analysis and data-derived publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hostility.ica2027_rq123_analysis import (
    EMOTIONS, load_merged_dataset, logit_cluster_or_fractional, ols_hc3, wald_joint,
)


CONTEXT = {1: "婚恋与家庭", 2: "暴力与安全", 3: "职业与社会角色", 4: "性别观念与制度"}
NARRATIVE = {1: "女性", 2: "男性", 3: "男女关系", 4: "制度与社会"}
EMOTION = {"anger": "愤怒", "disgust": "厌恶", "fear": "恐惧", "sadness": "悲伤"}
TARGETS = ["非性别", "女性", "男性", "男女双方", "待定"]
COLORS = {"anger": "#CC5A35", "disgust": "#A64570", "fear": "#5485A0", "sadness": "#6A78B5"}


def bh_adjust(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p values, preserving input order."""
    values = np.asarray(pvalues, dtype=float)
    if len(values) == 0:
        return []
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    sorted_q = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted[order] = np.minimum(1.0, np.minimum.accumulate(sorted_q[::-1])[::-1])
    return adjusted.tolist()


def design(v: pd.DataFrame, *, narrative: bool = False) -> tuple[np.ndarray, list[str]]:
    names = ["Intercept", *EMOTIONS, "log_duration"]
    cols = [np.ones(len(v)), *[v[e].to_numpy(dtype=float) for e in EMOTIONS],
            np.log1p(v["duration_seconds"].to_numpy(dtype=float))]
    for field, prefix in [("content_context", "context"), ("video_format", "format")]:
        for code in (2, 3, 4):
            names.append(f"{prefix}_{code}")
            cols.append((v[field] == code).to_numpy(dtype=float))
    if narrative:
        for code in (2, 3, 4):
            names.append(f"narrative_{code}")
            cols.append((v["narrative_object"] == code).to_numpy(dtype=float))
    return np.column_stack(cols), names


def categorical_emotion_design(v: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """All emotion intensities as categories, with zero as the reference level."""
    base, names = design(v)
    keep = [i for i, name in enumerate(names) if name not in EMOTIONS]
    cols = [base[:, i] for i in keep]
    kept_names = [names[i] for i in keep]
    for emo in EMOTIONS:
        for level in (1, 2, 3):
            kept_names.append(f"{emo}_{level}")
            cols.append((v[emo] == level).to_numpy(dtype=float))
    return np.column_stack(cols), kept_names


def fit_ols(v: pd.DataFrame, y: str, x: np.ndarray, names: list[str]):
    if not np.isfinite(x).all() or not np.isfinite(v[y]).all():
        raise ValueError("Nonfinite model input")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Rank-deficient model design")
    table, cov, beta, fit = ols_hc3(v[y].to_numpy(dtype=float), x, names)
    return table, cov, beta, fit


def contrast(beta: np.ndarray, cov: np.ndarray, names: list[str], terms: list[str], df: int) -> dict:
    vector = np.zeros(len(names))
    for term in terms:
        vector[names.index(term)] += 1.0
    estimate = float(vector @ beta)
    se = float(np.sqrt(vector @ cov @ vector))
    critical = float(stats.t.ppf(0.975, df))
    p = float(2 * stats.t.sf(abs(estimate / se), df))
    return {"beta_pp": estimate, "se": se, "ci_low": estimate - critical * se,
            "ci_high": estimate + critical * se, "p": p}


def safe_video_sample(v: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    return v.dropna(subset=fields + ["content_context", "video_format", "duration_seconds"]).copy()


def get_figure_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial Unicode MS", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    fig.savefig(out / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_figures(out: Path, v: pd.DataFrame, gradients: pd.DataFrame,
                  main: pd.DataFrame, rq2: pd.DataFrame, rq3: pd.DataFrame,
                  context_mix: pd.DataFrame, narrative_mix: pd.DataFrame,
                  categorical: pd.DataFrame, severity: pd.DataFrame) -> None:
    get_figure_style()
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)

    # Figure 1: observed ordinal emotion gradients, with sample sizes.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.3), sharey=True)
    for ax, emo in zip(axes.flat, EMOTIONS):
        rows = gradients[gradients.emotion == emo].sort_values("score")
        x = rows.score.to_numpy()
        y = rows.mean_video_rate.to_numpy()
        ax.plot(x, y, marker="o", lw=2, color=COLORS[emo])
        ax.fill_between(x, np.maximum(0, rows.ci_low.to_numpy()), rows.ci_high.to_numpy(),
                        alpha=.16, color=COLORS[emo])
        for row in rows.itertuples():
            ax.annotate(f"n={row.n_videos}", (row.score, row.mean_video_rate),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
        ax.set_title(EMOTION[emo])
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("视频情绪强度（0–3）")
        ax.set_ylabel("视频平均不文明率（%）")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("图 1｜四种负面情绪强度与评论区不文明率", fontsize=15)
    fig.text(.5, .01, "每条视频等权；阴影为视频间均值的 95% 置信区间。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    save(fig, figdir, "figure1_emotion_gradients")

    # Figure 2: adjusted joint-model coefficients for total and target-specific rates.
    fig, ax = plt.subplots(figsize=(8.7, 5.4))
    outcome_labels = {"incivil_pct": "全部不文明", "women_pct": "针对女性", "men_pct": "针对男性"}
    offsets = {"incivil_pct": -.22, "women_pct": 0, "men_pct": .22}
    shades = {"incivil_pct": "#303846", "women_pct": "#A64570", "men_pct": "#45789C"}
    for outcome in outcome_labels:
        rows = main[(main.outcome == outcome) & main.term.isin(EMOTIONS)]
        for i, emo in enumerate(EMOTIONS):
            row = rows[rows.term == emo].iloc[0]
            yy = 3 - i + offsets[outcome]
            ax.plot([row.ci_low, row.ci_high], [yy, yy], color=shades[outcome], lw=2)
            ax.scatter(row.beta_pp, yy, color=shades[outcome], s=35, label=outcome_labels[outcome] if i == 0 else None)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set_yticks(range(4), [EMOTION[e] for e in EMOTIONS[::-1]])
    ax.set_xlabel("情绪强度每增加 1 级，评论率变化（百分点，95% CI）")
    fig.suptitle("图 2｜四种情绪同时入模后的调整关联", y=.98, fontsize=15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .90))
    ax.grid(axis="x", alpha=.18)
    fig.tight_layout(rect=(0, 0, 1, .82))
    save(fig, figdir, "figure2_adjusted_emotions")

    # Figure 3: baseline rates and context-specific adjusted slopes.
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1, 1.6]})
    base = v.groupby("content_context").agg(n=("video_id", "size"), rate=("incivil_pct", "mean")).reset_index()
    axes[0].barh(range(4), base.rate, color="#64748B")
    axes[0].set_yticks(range(4), [CONTEXT[int(c)] for c in base.content_context])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("视频平均不文明率（%）")
    axes[0].set_title("A. 不同内容情境")
    for i, row in enumerate(base.itertuples()):
        axes[0].text(row.rate + .1, i, f"{row.rate:.1f}%  n={row.n}", va="center", fontsize=8)
    axes[0].set_xlim(0, max(base.rate) * 1.38)
    for i, context in enumerate(CONTEXT):
        for j, emo in enumerate(EMOTIONS):
            row = rq2[(rq2.context == context) & (rq2.emotion == emo)].iloc[0]
            yy = i + (j - 1.5) * .16
            axes[1].plot([row.ci_low, row.ci_high], [yy, yy], color=COLORS[emo], lw=1.6)
            axes[1].scatter(row.beta_pp, yy, color=COLORS[emo], s=22,
                            label=EMOTION[emo] if i == 0 else None)
    axes[1].axvline(0, color="gray", ls="--", lw=1)
    axes[1].set_yticks(range(4), [CONTEXT[c] for c in CONTEXT])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("情绪每增加 1 级的调整斜率（百分点，95% CI）")
    axes[1].set_title("B. 情境中的情绪斜率")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, .89))
    axes[1].grid(axis="x", alpha=.18)
    fig.suptitle("图 3｜内容情境与情绪关联（RQ2）", fontsize=15, y=.99)
    fig.tight_layout(rect=(0, 0, 1, .82))
    save(fig, figdir, "figure3_context_moderation")

    # Figure 4: mutually exclusive targets, conditional on incivility.
    fig, ax = plt.subplots(figsize=(9.7, 5.0))
    target_colors = ["#7A8790", "#A64570", "#45789C", "#806E9B", "#C3C8CA"]
    target_labels = {"非性别": "非性别", "女性": "针对女性", "男性": "针对男性",
                     "男女双方": "针对男女双方", "待定": "对象待定"}
    left = np.zeros(4)
    for target, color in zip(TARGETS, target_colors):
        vals = context_mix[target].to_numpy(dtype=float)
        ax.barh(range(4), vals, left=left, label=target_labels[target], color=color)
        left += vals
    ax.set_yticks(range(4), [f"{CONTEXT[int(c)]}（n={int(n):,}）" for c, n in zip(context_mix.index, context_mix.n_incivil)])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("在不文明评论中的比例（%）")
    fig.suptitle("图 4｜不同情境下不文明评论的攻击对象", y=.99, fontsize=15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(.5, .88))
    fig.tight_layout(rect=(0, 0, 1, .80))
    save(fig, figdir, "figure4_target_composition_context")

    # Figure 5: target rates per all determinate comments, by narrative object.
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.8))
    for ax, data, labels, title in [
        (axes[0], context_mix, CONTEXT, "A. 内容情境"),
        (axes[1], narrative_mix, NARRATIVE, "B. 叙事对象"),
    ]:
        x = np.arange(4)
        ax.bar(x - .18, data.women_rate, width=.35, color="#A64570", label="针对女性")
        ax.bar(x + .18, data.men_rate, width=.35, color="#45789C", label="针对男性")
        ax.set_xticks(x, [labels[int(code)] for code in data.index], rotation=12, ha="right")
        ax.set_ylabel("占全部可判定评论（%）")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.18)
    axes[1].legend(frameon=False)
    fig.suptitle("图 5｜针对女性与男性的评论率", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .94))
    save(fig, figdir, "figure5_gender_targets")

    # Figure 6: adjusted narrative-specific emotion slopes, both targets.
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.4), sharex=True)
    for ax, outcome, title in zip(axes, ["women_pct", "men_pct"], ["针对女性", "针对男性"]):
        block = rq3[rq3.outcome == outcome]
        for i, narrative in enumerate(NARRATIVE):
            for j, emo in enumerate(EMOTIONS):
                row = block[(block.narrative == narrative) & (block.emotion == emo)].iloc[0]
                yy = 4 * i + j
                ax.plot([row.ci_low, row.ci_high], [yy, yy], color=COLORS[emo], lw=1.5)
                ax.scatter(row.beta_pp, yy, color=COLORS[emo], s=19)
        ax.axvline(0, color="gray", ls="--", lw=1)
        ax.set_yticks(np.arange(16), [f"{NARRATIVE[n]} · {EMOTION[e]}" for n in NARRATIVE for e in EMOTIONS])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("强度每增加 1 级的关联（百分点，95% CI）")
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("图 6｜叙事对象是否改变情绪与性别攻击的关联（RQ3）", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, figdir, "figure6_narrative_emotion_targets")

    # Figure 7: adjusted non-linear intensity contrasts against zero.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharey=True)
    for ax, emo in zip(axes.flat, EMOTIONS):
        rows = categorical[categorical.emotion == emo].sort_values("score")
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.plot(rows.score, rows.beta_pp, marker="o", color=COLORS[emo], lw=1.5)
        ax.errorbar(rows.score, rows.beta_pp,
                    yerr=[rows.beta_pp - rows.ci_low, rows.ci_high - rows.beta_pp],
                    fmt="none", capsize=4, color=COLORS[emo])
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("视频情绪强度（参考组：0）")
        ax.set_ylabel("不文明率差异（百分点，95% CI）")
        ax.set_title(EMOTION[emo])
        ax.grid(axis="y", alpha=.18)
    fig.suptitle("图 7｜情绪强度各档位的调整后比较", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, figdir, "figure7_adjusted_intensity_levels")

    # Figure 8: direction-specific severity within targeted comments.
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    x = np.arange(4)
    for offset, target, color in [(-.19, "女性", "#A64570"), (.19, "男性", "#45789C")]:
        rows = severity[severity.target == target].sort_values("context")
        xpos = x + offset
        ax.bar(xpos, rows.level1_share, width=.34, color="#CDD1D4",
               label="1 级" if target == "女性" else None)
        ax.bar(xpos, rows.level2_share, bottom=rows.level1_share, width=.34, color=color,
               label=f"2 级：针对{target}")
        for xx, row in zip(xpos, rows.itertuples()):
            ax.text(xx, 102, f"n={row.total:,}", ha="center", fontsize=8)
    ax.set_xticks(x, [CONTEXT[c] for c in CONTEXT], rotation=10, ha="right")
    ax.set_ylim(0, 111)
    ax.set_ylabel("该方向攻击中的强度构成（%）")
    ax.set_title("图 8｜性别攻击的强度在内容情境间的分布")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.12))
    ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    save(fig, figdir, "figure8_target_severity_context")


def run(out: Path, *, overwrite: bool = False) -> dict:
    if out.exists() and any(out.glob("*.csv")) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing analysis: {out}")
    out.mkdir(parents=True, exist_ok=True)
    v, comments, audit = load_merged_dataset()
    if len(v) != 400 or len(comments) != 396198 or v.video_id.nunique() != 400:
        raise ValueError("Video/comment universe mismatch")
    if not (v.n_eligible.sum() == len(comments) and
            v.n_det.sum() + (comments.incivil == "U").sum() + (comments.incivil == "").sum() == len(comments)):
        raise ValueError("Comment accounting mismatch")
    if set(comments.incivil) != {"0", "1", "U", ""}:
        raise ValueError("Unexpected incivility label")
    if not np.array_equal(v.n_incivil.to_numpy(),
                          (v.n_nongender + v.n_gender_any + v.n_target_u).to_numpy()):
        raise ValueError("Incivility target categories do not reconcile")
    v.to_csv(out / "video_level_analysis.csv", index=False, encoding="utf-8-sig")

    gradients = []
    for emo in EMOTIONS:
        for level, group in v.dropna(subset=[emo]).groupby(emo):
            n = len(group)
            mean = float(group.incivil_pct.mean())
            half = float(stats.t.ppf(.975, n - 1) * group.incivil_pct.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            gradients.append({"emotion": emo, "score": int(level), "n_videos": n,
                              "mean_video_rate": mean, "ci_low": mean - half, "ci_high": mean + half,
                              "pooled_comment_rate": 100 * group.n_incivil.sum() / group.n_det.sum()})
    gradients = pd.DataFrame(gradients)
    gradients.to_csv(out / "rq1_emotion_gradients.csv", index=False, encoding="utf-8-sig")

    main_rows = []
    model_counts = {}
    joint_tests = {}
    for outcome in ["incivil_pct", "women_pct", "men_pct", "nongender_pct"]:
        sample = safe_video_sample(v, EMOTIONS)
        x, names = design(sample)
        table, cov, beta, fit = fit_ols(sample, outcome, x, names)
        model_counts[outcome] = {"videos": len(sample), "comments": int(sample.n_det.sum()), "r2": fit["r2"]}
        joint_tests[outcome] = wald_joint(beta, cov, [names.index(e) for e in EMOTIONS],
                                          df_resid=fit["n"] - fit["k"])
        for row in table.itertuples():
            main_rows.append({"outcome": outcome, "term": row.term, "beta_pp": row.beta,
                              "se": row.se_hc3, "ci_low": row.ci95_low, "ci_high": row.ci95_high, "p": row.p})
    main = pd.DataFrame(main_rows)
    main["q_BH_four_emotions"] = np.nan
    for outcome in main.outcome.unique():
        mask = (main.outcome == outcome) & main.term.isin(EMOTIONS)
        main.loc[mask, "q_BH_four_emotions"] = bh_adjust(main.loc[mask, "p"].tolist())
    main.to_csv(out / "rq1_adjusted_video_ols.csv", index=False, encoding="utf-8-sig")
    (out / "rq1_joint_tests.json").write_text(json.dumps(joint_tests, ensure_ascii=False, indent=2), encoding="utf-8")
    categorical_sample = safe_video_sample(v, EMOTIONS)
    categorical_x, categorical_names = categorical_emotion_design(categorical_sample)
    categorical_table, categorical_cov, categorical_beta, categorical_fit = fit_ols(
        categorical_sample, "incivil_pct", categorical_x, categorical_names,
    )
    categorical_rows = []
    categorical_tests = []
    for emo in EMOTIONS:
        terms = [f"{emo}_{level}" for level in (1, 2, 3)]
        test = wald_joint(categorical_beta, categorical_cov,
                          [categorical_names.index(term) for term in terms],
                          df_resid=categorical_fit["n"] - categorical_fit["k"])
        categorical_tests.append({"emotion": emo, "F": test["F"], "p": test["p"]})
        for level, term in zip((1, 2, 3), terms):
            row = categorical_table[categorical_table.term == term].iloc[0]
            categorical_rows.append({"emotion": emo, "score": level, "n_videos": int((categorical_sample[emo] == level).sum()),
                                     "beta_pp": row.beta, "ci_low": row.ci95_low,
                                     "ci_high": row.ci95_high, "p": row.p})
    categorical = pd.DataFrame(categorical_rows)
    categorical_tests = pd.DataFrame(categorical_tests)
    categorical_tests["q_BH"] = bh_adjust(categorical_tests.p.tolist())
    categorical.to_csv(out / "rq1_adjusted_intensity_levels.csv", index=False, encoding="utf-8-sig")
    categorical_tests.to_csv(out / "rq1_intensity_omnibus_tests.csv", index=False, encoding="utf-8-sig")
    weighted_sample = safe_video_sample(v, EMOTIONS)
    weighted_x, weighted_names = design(weighted_sample)
    weighted_table, _, _, weighted_fit = logit_cluster_or_fractional(
        weighted_sample.n_incivil.to_numpy(), weighted_sample.n_det.to_numpy(),
        weighted_x, weighted_names, fractional=False,
    )
    weighted_table.to_csv(out / "rq1_weighted_cluster_logit.csv", index=False, encoding="utf-8-sig")
    min100 = weighted_sample[weighted_sample.n_det >= 100]
    min100_x, min100_names = design(min100)
    min100_table, _, _, _ = fit_ols(min100, "incivil_pct", min100_x, min100_names)
    min100_table.to_csv(out / "rq1_sensitivity_min100_comments.csv", index=False, encoding="utf-8-sig")

    # Robustness: mutually related video features may be mechanisms; add only as sensitivity.
    sample = safe_video_sample(v, EMOTIONS + ["video_hostility", "gender_generalization"])
    x, names = design(sample)
    x = np.column_stack([x, sample.video_hostility.to_numpy(), sample.gender_generalization.to_numpy()])
    names += ["video_hostility", "gender_generalization"]
    sensitivity, _, _, _ = fit_ols(sample, "incivil_pct", x, names)
    sensitivity.to_csv(out / "rq1_sensitivity_video_features.csv", index=False, encoding="utf-8-sig")

    rq2_rows = []
    rq2_tests = []
    for emo in EMOTIONS:
        sample = safe_video_sample(v, EMOTIONS)
        x, names = design(sample)
        for code in (2, 3, 4):
            x = np.column_stack([x, sample[emo].to_numpy(dtype=float) * (sample.content_context == code).to_numpy(dtype=float)])
            names.append(f"{emo}_x_context_{code}")
        _, cov, beta, fit = fit_ols(sample, "incivil_pct", x, names)
        test = wald_joint(beta, cov, [names.index(f"{emo}_x_context_{code}") for code in (2, 3, 4)],
                          df_resid=fit["n"] - fit["k"])
        rq2_tests.append({"emotion": emo, "F": test["F"], "p": test["p"], "n_videos": len(sample)})
        for code in CONTEXT:
            terms = [emo] + ([f"{emo}_x_context_{code}"] if code > 1 else [])
            rq2_rows.append({"emotion": emo, "context": code, "n_context_videos": int((sample.content_context == code).sum()),
                             **contrast(beta, cov, names, terms, fit["n"] - fit["k"])})
    rq2 = pd.DataFrame(rq2_rows)
    rq2_tests = pd.DataFrame(rq2_tests)
    rq2_tests["q_BH"] = bh_adjust(rq2_tests.p.tolist())
    rq2.to_csv(out / "rq2_context_slopes.csv", index=False, encoding="utf-8-sig")
    rq2_tests.to_csv(out / "rq2_interaction_tests.csv", index=False, encoding="utf-8-sig")

    rq3_rows = []
    rq3_tests = []
    for outcome in ("women_pct", "men_pct"):
        for emo in EMOTIONS:
            sample = safe_video_sample(v, EMOTIONS + ["narrative_object"])
            x, names = design(sample, narrative=True)
            for code in (2, 3, 4):
                x = np.column_stack([x, sample[emo].to_numpy(dtype=float) * (sample.narrative_object == code).to_numpy(dtype=float)])
                names.append(f"{emo}_x_narrative_{code}")
            _, cov, beta, fit = fit_ols(sample, outcome, x, names)
            test = wald_joint(beta, cov, [names.index(f"{emo}_x_narrative_{code}") for code in (2, 3, 4)],
                              df_resid=fit["n"] - fit["k"])
            rq3_tests.append({"outcome": outcome, "emotion": emo, "F": test["F"],
                              "p": test["p"], "n_videos": len(sample)})
            for code in NARRATIVE:
                terms = [emo] + ([f"{emo}_x_narrative_{code}"] if code > 1 else [])
                rq3_rows.append({"outcome": outcome, "emotion": emo, "narrative": code,
                                 "n_narrative_videos": int((sample.narrative_object == code).sum()),
                                 **contrast(beta, cov, names, terms, fit["n"] - fit["k"])})
    rq3 = pd.DataFrame(rq3_rows)
    rq3_tests = pd.DataFrame(rq3_tests)
    rq3_tests["q_BH"] = bh_adjust(rq3_tests.p.tolist())
    rq3.to_csv(out / "rq3_narrative_emotion_slopes.csv", index=False, encoding="utf-8-sig")
    rq3_tests.to_csv(out / "rq3_interaction_tests.csv", index=False, encoding="utf-8-sig")

    # A mutually exclusive target composition avoids counting dual-target comments twice.
    inc = comments[comments.incivil == "1"]
    mix_tables = {}
    for field, codes, filename in [("content_context", CONTEXT, "rq3_target_mix_context.csv"),
                                   ("narrative_object", NARRATIVE, "rq3_target_mix_narrative.csv")]:
        rows = []
        for code in codes:
            all_part = comments[(comments[field] == code) & (comments.is_det == 1)]
            inc_part = inc[inc[field] == code]
            counts = inc_part.gender_target.value_counts()
            n_incivil = len(inc_part)
            row = {field: code, "n_videos": int((v[field] == code).sum()), "n_determinate": len(all_part),
                   "n_incivil": n_incivil, "incivil_rate": 100 * n_incivil / len(all_part),
                   "women_rate": 100 * inc_part.is_women_any.sum() / len(all_part),
                   "men_rate": 100 * inc_part.is_men_any.sum() / len(all_part)}
            row.update({target: 100 * int(counts.get(target, 0)) / n_incivil for target in TARGETS})
            if sum(int(counts.get(target, 0)) for target in TARGETS) != n_incivil:
                raise ValueError("Target categories do not sum to incivility")
            rows.append(row)
        mix = pd.DataFrame(rows).set_index(field)
        mix.to_csv(out / filename, encoding="utf-8-sig")
        mix_tables[field] = mix

    severity_rows = []
    for code in CONTEXT:
        part = inc[inc.content_context == code]
        for target, stem in [("女性", "women"), ("男性", "men")]:
            level1 = int(part[f"is_{stem}_1"].sum())
            level2 = int(part[f"is_{stem}_2"].sum())
            total = int(part[f"is_{stem}_any"].sum())
            if level1 + level2 != total:
                raise ValueError("Target severity does not reconcile")
            severity_rows.append({"context": code, "target": target, "level1": level1,
                                  "level2": level2, "total": total,
                                  "level1_share": 100 * level1 / total,
                                  "level2_share": 100 * level2 / total})
    severity = pd.DataFrame(severity_rows)
    severity.to_csv(out / "rq3_target_severity_context.csv", index=False, encoding="utf-8-sig")

    write_figures(out, v, gradients, main, rq2, rq3, mix_tables["content_context"],
                  mix_tables["narrative_object"], categorical, severity)
    qwen_summary = json.loads(Path("data/derived/douyin_full_ai_v05/summary.json").read_text(encoding="utf-8"))
    if qwen_summary["parsed"] != qwen_summary["unique_units"] or qwen_summary["errors"]:
        raise ValueError("Qwen full-run summary is incomplete")
    summary = {"audit": audit, "qwen_unique_units": qwen_summary["unique_units"], "n_videos": len(v),
               "n_emotion_complete": int(v[EMOTIONS].notna().all(axis=1).sum()),
               "n_narrative_complete": int(v.narrative_object.notna().sum()),
               "n_determinate_comments": int(v.n_det.sum()), "n_incivil": int(v.n_incivil.sum()),
               "n_women_target": int(v.n_women_any.sum()), "n_men_target": int(v.n_men_any.sum()),
               "n_both_target": int(v.n_both_gender.sum()), "n_target_unknown": int(v.n_target_u.sum()),
               "model_counts": model_counts, "weighted_model": weighted_fit,
               "min100_videos": len(min100), "rq1_joint_tests": joint_tests}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/ica2027_qwen_full_2026-11-02"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, overwrite=args.overwrite), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
