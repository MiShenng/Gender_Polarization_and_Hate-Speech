"""Reproducible statistical analysis for ICA 2027 RQ1, RQ2, and RQ3 on Douyin gender-topic videos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from scipy import optimize, stats


DEFAULT_VIDEO_DIR = Path("collection_400_20261030/video_coding_v1_2_results")
DEFAULT_META_CSV = Path("collection_400_20261030/analysis_ready_v1/videos.csv")
DEFAULT_CLEAN_DB = Path("data/derived/social_science_clean_v2_2/douyin_clean.sqlite")
DEFAULT_CODED_CSV = Path("data/derived/douyin_full_ai_v05/coded_source_rows.csv")

EMOTIONS = ["anger", "disgust", "fear", "sadness"]
CONTEXT_LABELS = {
    1: "婚恋与家庭",
    2: "暴力与安全",
    3: "职业与社会角色",
    4: "性别观念与公共制度",
}
FORMAT_LABELS = {
    1: "新闻与事件报道",
    2: "观点与评论",
    3: "知识与解释",
    4: "剧情与个人叙事",
}
NARRATIVE_LABELS = {
    1: "女性",
    2: "男性",
    3: "男女关系",
    4: "制度与社会",
}


def load_merged_dataset(
    video_dir: Path = DEFAULT_VIDEO_DIR,
    meta_csv: Path = DEFAULT_META_CSV,
    clean_db: Path = DEFAULT_CLEAN_DB,
    coded_csv: Path = DEFAULT_CODED_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load and merge video multimodal coding, video metadata, and Qwen v0.5 full comment coding."""
    vrows = []
    indeterminate_counts: dict[str, int] = {}
    for fn in sorted(os.listdir(video_dir)):
        if fn.startswith("._") or not fn.endswith(".json"):
            continue
        payload = json.loads((video_dir / fn).read_text(encoding="utf-8"))
        row = {
            "video_id": str(payload["video_id"]),
            "anger": payload["anger"]["score"],
            "disgust": payload["disgust"]["score"],
            "fear": payload["fear"]["score"],
            "sadness": payload["sadness"]["score"],
            "video_hostility": payload["video_hostility"]["score"],
            "gender_generalization": payload["gender_generalization"]["score"],
            "content_context": payload["content_context"]["code"],
            "content_context_label": payload["content_context"]["label"],
            "narrative_object": payload["narrative_object"]["code"],
            "narrative_object_label": payload["narrative_object"]["label"],
            "video_format": payload["video_format"]["code"],
            "video_format_label": payload["video_format"]["label"],
            "video_attack_target": json.dumps(payload["video_attack_target"]["code"], ensure_ascii=False),
        }
        for field in EMOTIONS + [
            "video_hostility",
            "gender_generalization",
            "content_context",
            "narrative_object",
            "video_format",
        ]:
            if row[field] == -1:
                indeterminate_counts[field] = indeterminate_counts.get(field, 0) + 1
                row[field] = np.nan
        vrows.append(row)
    vdf = pd.DataFrame(vrows)
    meta = pd.read_csv(meta_csv, dtype={"video_id": str})
    vdf = vdf.merge(meta, on="video_id", how="left")

    conn = sqlite3.connect(f"file:{clean_db.resolve()}?mode=ro", uri=True)
    try:
        total_raw_comments = int(conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0])
        elig = pd.read_sql_query(
            "SELECT comment_id, video_id FROM comments WHERE eligible_text = 1",
            conn,
        )
    finally:
        conn.close()
    elig["comment_id"] = elig["comment_id"].astype(str)
    elig["video_id"] = elig["video_id"].astype(str)

    coded = pd.read_csv(coded_csv, dtype=str, keep_default_na=False)
    all_comments = elig.merge(coded, left_on="comment_id", right_on="ID", how="left")
    if int(all_comments["ID"].isna().sum()) != 0:
        raise ValueError("Unmatched eligible comments in coded_source_rows.csv")

    cdf = all_comments.merge(vdf, on="video_id", how="inner")
    cdf["is_det"] = cdf["incivil"].isin(["0", "1"]).astype(int)
    cdf["is_incivil"] = (cdf["incivil"] == "1").astype(int)
    cdf["is_nongender"] = (
        (cdf["incivil"] == "1")
        & (cdf["hostility_women"] == "0")
        & (cdf["hostility_men"] == "0")
    ).astype(int)
    cdf["is_women_any"] = (
        (cdf["incivil"] == "1") & (cdf["hostility_women"].isin(["1", "2"]))
    ).astype(int)
    cdf["is_women_1"] = ((cdf["incivil"] == "1") & (cdf["hostility_women"] == "1")).astype(int)
    cdf["is_women_2"] = ((cdf["incivil"] == "1") & (cdf["hostility_women"] == "2")).astype(int)
    cdf["is_men_any"] = (
        (cdf["incivil"] == "1") & (cdf["hostility_men"].isin(["1", "2"]))
    ).astype(int)
    cdf["is_men_1"] = ((cdf["incivil"] == "1") & (cdf["hostility_men"] == "1")).astype(int)
    cdf["is_men_2"] = ((cdf["incivil"] == "1") & (cdf["hostility_men"] == "2")).astype(int)
    cdf["is_women_only"] = (
        (cdf["incivil"] == "1")
        & (cdf["hostility_women"].isin(["1", "2"]))
        & (cdf["hostility_men"] == "0")
    ).astype(int)
    cdf["is_men_only"] = (
        (cdf["incivil"] == "1")
        & (cdf["hostility_men"].isin(["1", "2"]))
        & (cdf["hostility_women"] == "0")
    ).astype(int)
    cdf["is_both_gender"] = (
        (cdf["incivil"] == "1")
        & (cdf["hostility_women"].isin(["1", "2"]))
        & (cdf["hostility_men"].isin(["1", "2"]))
    ).astype(int)
    cdf["is_gender_any"] = (
        cdf["is_women_only"] + cdf["is_men_only"] + cdf["is_both_gender"]
    )
    cdf["is_target_u"] = (
        (cdf["incivil"] == "1")
        & ((cdf["hostility_women"] == "U") | (cdf["hostility_men"] == "U"))
    ).astype(int)

    agg = (
        cdf.groupby("video_id")
        .agg(
            n_eligible=("comment_id", "count"),
            n_det=("is_det", "sum"),
            n_incivil=("is_incivil", "sum"),
            n_nongender=("is_nongender", "sum"),
            n_women_any=("is_women_any", "sum"),
            n_women_1=("is_women_1", "sum"),
            n_women_2=("is_women_2", "sum"),
            n_men_any=("is_men_any", "sum"),
            n_men_1=("is_men_1", "sum"),
            n_men_2=("is_men_2", "sum"),
            n_women_only=("is_women_only", "sum"),
            n_men_only=("is_men_only", "sum"),
            n_both_gender=("is_both_gender", "sum"),
            n_gender_any=("is_gender_any", "sum"),
            n_target_u=("is_target_u", "sum"),
        )
        .reset_index()
    )
    v = vdf.merge(agg, on="video_id", how="inner")
    v["incivil_pct"] = 100.0 * v["n_incivil"] / v["n_det"]
    v["nongender_pct"] = 100.0 * v["n_nongender"] / v["n_det"]
    v["gender_any_pct"] = 100.0 * v["n_gender_any"] / v["n_det"]
    v["women_pct"] = 100.0 * v["n_women_any"] / v["n_det"]
    v["men_pct"] = 100.0 * v["n_men_any"] / v["n_det"]
    v["moral_outrage"] = 0.5 * (v["anger"] + v["disgust"])
    v["log_comments"] = np.log1p(v["n_det"])
    v["log_likes"] = np.log1p(v["like_count_snapshot"])
    v["log_shares"] = np.log1p(v["share_count_snapshot"])
    v["log_duration"] = np.log1p(v["duration_seconds"])

    audit = {
        "total_corpus_videos": int(len(meta)),
        "coded_videos": int(len(v)),
        "indeterminate_video_fields": indeterminate_counts,
        "total_raw_comments_corpus": total_raw_comments,
        "total_eligible_comments_corpus": int(len(all_comments)),
        "corpus_incivil_counts": {k: int(val) for k, val in all_comments["incivil"].value_counts().items()},
        "matched_eligible_comments": int(len(cdf)),
        "matched_determinate_comments": int(cdf["is_det"].sum()),
        "matched_incivil_comments": int(cdf["is_incivil"].sum()),
        "matched_incivil_rate_pct": round(100.0 * float(cdf["is_incivil"].sum()) / float(cdf["is_det"].sum()), 4),
        "video_mean_incivil_rate_pct": round(float(v["incivil_pct"].mean()), 4),
        "video_median_incivil_rate_pct": round(float(v["incivil_pct"].median()), 4),
    }
    return v, cdf, audit


def ols_hc3(y: np.ndarray, X: np.ndarray, names: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    n, k = X_arr.shape
    xtx_inv = np.linalg.inv(X_arr.T @ X_arr)
    beta = xtx_inv @ (X_arr.T @ y_arr)
    resid = y_arr - X_arr @ beta
    h = np.clip(np.sum((X_arr @ xtx_inv) * X_arr, axis=1), 0.0, 0.9999)
    scaled_x = X_arr * (resid / (1.0 - h))[:, None]
    cov = xtx_inv @ (scaled_x.T @ scaled_x) @ xtx_inv
    se = np.sqrt(np.diag(cov))
    t_stat = beta / se
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=n - k)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    table = pd.DataFrame({
        "term": names,
        "beta": beta,
        "se_hc3": se,
        "ci95_low": beta - stats.t.ppf(0.975, df=n - k) * se,
        "ci95_high": beta + stats.t.ppf(0.975, df=n - k) * se,
        "t": t_stat,
        "p": p_val,
    })
    fit = {"n": int(n), "k": int(k), "r2": round(r2, 4), "adj_r2": round(adj_r2, 4)}
    return table, cov, beta, fit


def logit_cluster_or_fractional(
    y_counts: np.ndarray,
    n_counts: np.ndarray,
    X: np.ndarray,
    names: list[str],
    *,
    fractional: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    y_c = np.asarray(y_counts, dtype=float)
    n_c = np.asarray(n_counts, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    G, k = X_arr.shape
    w = np.ones(G, dtype=float) if fractional else n_c
    target = (y_c / n_c) if fractional else y_c

    b = np.zeros(k, dtype=float)
    p0 = float(np.clip(np.sum(target) / np.sum(w), 1e-5, 1.0 - 1e-5))
    b[0] = np.log(p0 / (1.0 - p0))
    converged = False
    for _ in range(60):
        eta = np.clip(X_arr @ b, -30.0, 30.0)
        p_cur = 1.0 / (1.0 + np.exp(-eta))
        grad_vec = X_arr.T @ (target - w * p_cur)
        H_cur = (X_arr * (w * p_cur * (1.0 - p_cur))[:, None]).T @ X_arr
        step = np.linalg.solve(H_cur + 1e-10 * np.eye(k), grad_vec)
        b = b + step
        if float(np.max(np.abs(step))) < 1e-10:
            converged = True
            break
    beta = b
    eta = np.clip(X_arr @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    H = (X_arr * (w * p * (1.0 - p))[:, None]).T @ X_arr
    H_inv = np.linalg.inv(H)
    scores = X_arr * (target - w * p)[:, None]
    meat = scores.T @ scores
    n_tot = int(np.sum(n_c))
    scale = (G / (G - k)) if fractional else ((G / (G - 1.0)) * ((n_tot - 1.0) / (n_tot - k)))
    cov = scale * (H_inv @ meat @ H_inv)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pval = 2.0 * stats.norm.sf(np.abs(z))
    table = pd.DataFrame({
        "term": names,
        "coef": beta,
        "se_robust": se,
        "OR": np.exp(beta),
        "OR_ci95_low": np.exp(beta - 1.96 * se),
        "OR_ci95_high": np.exp(beta + 1.96 * se),
        "z": z,
        "p": pval,
    })
    fit = {"clusters_G": int(G), "observations_N": n_tot, "k": int(k), "converged": converged}
    return table, cov, beta, fit


def wald_joint(beta: np.ndarray, cov: np.ndarray, indices: list[int], df_resid: int | None = None) -> dict:
    b_sub = beta[indices]
    c_sub = cov[np.ix_(indices, indices)]
    stat = float(b_sub.T @ np.linalg.inv(c_sub) @ b_sub)
    q = len(indices)
    if df_resid is not None:
        f_val = stat / q
        return {"F": round(f_val, 4), "df1": q, "df2": int(df_resid), "p": float(stats.f.sf(f_val, q, df_resid))}
    return {"chi2": round(stat, 4), "df": q, "p": float(stats.chi2.sf(stat, q))}


def design_matrix(
    df: pd.DataFrame,
    emotion_cols: list[str],
    *,
    controls: bool = True,
    context_fe: bool = True,
) -> tuple[np.ndarray, list[str]]:
    names = ["Intercept"] + list(emotion_cols)
    cols = [np.ones(len(df))] + [df[c].values.astype(float) for c in emotion_cols]
    if controls:
        for c in ["video_hostility", "gender_generalization", "log_duration", "log_likes", "log_comments"]:
            names.append(c)
            cols.append(df[c].values.astype(float))
        for vf in [2, 3, 4]:
            names.append(f"format_{vf}")
            cols.append((df["video_format"] == vf).astype(float).values)
    if context_fe:
        for cc in [2, 3, 4]:
            names.append(f"context_{cc}")
            cols.append((df["content_context"] == cc).astype(float).values)
    return np.column_stack(cols), names


def run_all(output_dir: Path, *, overwrite: bool = False) -> dict:
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"{output_dir} exists; pass --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)

    v, cdf, audit = load_merged_dataset()
    v.to_csv(output_dir / "video_level_merged.csv", index=False, encoding="utf-8-sig")

    # ---------------- RQ1 ----------------
    rq1_biv_rows = []
    for emo in EMOTIONS:
        sub = v.dropna(subset=[emo])
        rp, pp = stats.pearsonr(sub[emo], sub["incivil_pct"])
        rs, ps = stats.spearmanr(sub[emo], sub["incivil_pct"])
        groups = [g["incivil_pct"].values for _, g in sub.groupby(emo)]
        kw_h, kw_p = stats.kruskal(*groups)
        for sc, grp in sub.groupby(emo):
            rq1_biv_rows.append({
                "emotion": emo,
                "score": int(sc),
                "n_videos": int(len(grp)),
                "n_det_comments": int(grp["n_det"].sum()),
                "video_mean_incivil_pct": round(float(grp["incivil_pct"].mean()), 3),
                "video_sd_incivil_pct": round(float(grp["incivil_pct"].std()), 3),
                "video_median_incivil_pct": round(float(grp["incivil_pct"].median()), 3),
                "pooled_incivil_pct": round(100.0 * float(grp["n_incivil"].sum()) / float(grp["n_det"].sum()), 3),
                "pooled_nongender_pct": round(100.0 * float(grp["n_nongender"].sum()) / float(grp["n_det"].sum()), 3),
                "pooled_gender_any_pct": round(100.0 * float(grp["n_gender_any"].sum()) / float(grp["n_det"].sum()), 3),
                "pearson_r_video": round(float(rp), 4),
                "pearson_p_video": float(pp),
                "spearman_rho_video": round(float(rs), 4),
                "spearman_p_video": float(ps),
                "kruskal_H_video": round(float(kw_h), 4),
                "kruskal_p_video": float(kw_p),
            })
    rq1_biv_df = pd.DataFrame(rq1_biv_rows)
    rq1_biv_df.to_csv(output_dir / "rq1_bivariate_by_emotion.csv", index=False, encoding="utf-8-sig")

    # Single-emotion controlled models (avoids anger-disgust r=0.824 collinearity)
    single_rows = []
    for emo in EMOTIONS + ["moral_outrage"]:
        sub = v.dropna(subset=[emo, "video_hostility", "gender_generalization", "content_context", "video_format"])
        X_nc, names_nc = design_matrix(sub, [emo], controls=True, context_fe=False)
        X_fe, names_fe = design_matrix(sub, [emo], controls=True, context_fe=True)
        ols_nc, _, _, _ = ols_hc3(sub["incivil_pct"].values, X_nc, names_nc)
        ols_fe, _, _, _ = ols_hc3(sub["incivil_pct"].values, X_fe, names_fe)
        cl_nc, _, _, _ = logit_cluster_or_fractional(sub["n_incivil"].values, sub["n_det"].values, X_nc, names_nc, fractional=False)
        cl_fe, _, _, _ = logit_cluster_or_fractional(sub["n_incivil"].values, sub["n_det"].values, X_fe, names_fe, fractional=False)
        r_onc = ols_nc[ols_nc["term"] == emo].iloc[0]
        r_ofe = ols_fe[ols_fe["term"] == emo].iloc[0]
        r_cnc = cl_nc[cl_nc["term"] == emo].iloc[0]
        r_cfe = cl_fe[cl_fe["term"] == emo].iloc[0]
        single_rows.append({
            "emotion": emo,
            "n_videos": int(len(sub)),
            "n_comments": int(sub["n_det"].sum()),
            "ols_no_ctx_beta": round(float(r_onc["beta"]), 4),
            "ols_no_ctx_se": round(float(r_onc["se_hc3"]), 4),
            "ols_no_ctx_p": float(r_onc["p"]),
            "ols_ctx_fe_beta": round(float(r_ofe["beta"]), 4),
            "ols_ctx_fe_se": round(float(r_ofe["se_hc3"]), 4),
            "ols_ctx_fe_p": float(r_ofe["p"]),
            "cluster_logit_no_ctx_OR": round(float(r_cnc["OR"]), 4),
            "cluster_logit_no_ctx_p": float(r_cnc["p"]),
            "cluster_logit_ctx_fe_OR": round(float(r_cfe["OR"]), 4),
            "cluster_logit_ctx_fe_p": float(r_cfe["p"]),
        })
    pd.DataFrame(single_rows).to_csv(output_dir / "rq1_single_emotion_controlled.csv", index=False, encoding="utf-8-sig")

    # Joint 4-emotion models
    vc = v.dropna(subset=EMOTIONS + ["video_hostility", "gender_generalization", "content_context", "video_format"]).copy()
    X_m1, n_m1 = design_matrix(vc, EMOTIONS, controls=False, context_fe=False)
    X_m2, n_m2 = design_matrix(vc, EMOTIONS, controls=True, context_fe=False)
    X_m3, n_m3 = design_matrix(vc, EMOTIONS, controls=True, context_fe=True)

    t_ols1, _, _, fit_ols1 = ols_hc3(vc["incivil_pct"].values, X_m1, n_m1)
    t_ols2, _, _, fit_ols2 = ols_hc3(vc["incivil_pct"].values, X_m2, n_m2)
    t_ols3, _, _, fit_ols3 = ols_hc3(vc["incivil_pct"].values, X_m3, n_m3)
    t_frac3, _, _, fit_frac3 = logit_cluster_or_fractional(vc["n_incivil"].values, vc["n_det"].values, X_m3, n_m3, fractional=True)
    t_cl2, _, _, fit_cl2 = logit_cluster_or_fractional(vc["n_incivil"].values, vc["n_det"].values, X_m2, n_m2, fractional=False)
    t_cl3, _, _, fit_cl3 = logit_cluster_or_fractional(vc["n_incivil"].values, vc["n_det"].values, X_m3, n_m3, fractional=False)

    t_ols_ng, _, _, fit_ols_ng = ols_hc3(vc["nongender_pct"].values, X_m2, n_m2)
    t_ols_gd, _, _, fit_ols_gd = ols_hc3(vc["gender_any_pct"].values, X_m2, n_m2)
    t_cl_ng, _, _, fit_cl_ng = logit_cluster_or_fractional(vc["n_nongender"].values, vc["n_det"].values, X_m2, n_m2, fractional=False)
    t_cl_gd, _, _, fit_cl_gd = logit_cluster_or_fractional(vc["n_gender_any"].values, vc["n_det"].values, X_m2, n_m2, fractional=False)
    t_cl_ng_out = t_cl_ng.copy()
    t_cl_ng_out["pathway"] = "Non-gendered incivility"
    t_cl_gd_out = t_cl_gd.copy()
    t_cl_gd_out["pathway"] = "Gender-targeted hostility"
    pd.concat([t_cl_ng_out, t_cl_gd_out], ignore_index=True).to_csv(
        output_dir / "rq1_decomp_cluster_logit.csv", index=False, encoding="utf-8-sig"
    )

    t_ols1.to_csv(output_dir / "rq1_joint_ols_m1_emotions_only.csv", index=False, encoding="utf-8-sig")
    t_ols2.to_csv(output_dir / "rq1_joint_ols_m2_controls.csv", index=False, encoding="utf-8-sig")
    t_ols3.to_csv(output_dir / "rq1_joint_ols_m3_context_fe.csv", index=False, encoding="utf-8-sig")
    t_frac3.to_csv(output_dir / "rq1_joint_fractional_logit_m3.csv", index=False, encoding="utf-8-sig")
    t_cl2.to_csv(output_dir / "rq1_joint_cluster_logit_m2.csv", index=False, encoding="utf-8-sig")
    t_cl3.to_csv(output_dir / "rq1_joint_cluster_logit_m3.csv", index=False, encoding="utf-8-sig")
    t_ols_ng.to_csv(output_dir / "rq1_decomp_nongender_ols.csv", index=False, encoding="utf-8-sig")
    t_ols_gd.to_csv(output_dir / "rq1_decomp_gender_hostile_ols.csv", index=False, encoding="utf-8-sig")

    # ---------------- RQ2 ----------------
    rq2_strat_rows = []
    for cc in [1, 2, 3, 4]:
        sub_all = v[v["content_context"] == cc]
        for emo in EMOTIONS:
            sub = sub_all.dropna(subset=[emo])
            r_tot, p_tot = stats.pearsonr(sub[emo], sub["incivil_pct"])
            rho_tot, prho_tot = stats.spearmanr(sub[emo], sub["incivil_pct"])
            r_ng, p_ng = stats.pearsonr(sub[emo], sub["nongender_pct"])
            r_gd, p_gd = stats.pearsonr(sub[emo], sub["gender_any_pct"])
            # Simple univariate OLS-HC3 slope within context
            Xs = np.column_stack([np.ones(len(sub)), sub[emo].values.astype(float)])
            ts, _, _, _ = ols_hc3(sub["incivil_pct"].values, Xs, ["Intercept", emo])
            rq2_strat_rows.append({
                "content_context": cc,
                "context_label": CONTEXT_LABELS[cc],
                "emotion": emo,
                "n_videos": int(len(sub)),
                "n_det_comments": int(sub["n_det"].sum()),
                "emotion_mean": round(float(sub[emo].mean()), 3),
                "context_video_mean_incivil_pct": round(float(sub["incivil_pct"].mean()), 3),
                "simple_ols_slope_beta": round(float(ts.iloc[1]["beta"]), 4),
                "simple_ols_slope_se_hc3": round(float(ts.iloc[1]["se_hc3"]), 4),
                "simple_ols_slope_p": float(ts.iloc[1]["p"]),
                "pearson_r_total": round(float(r_tot), 4),
                "pearson_p_total": float(p_tot),
                "spearman_rho_total": round(float(rho_tot), 4),
                "spearman_p_total": float(prho_tot),
                "pearson_r_nongender": round(float(r_ng), 4),
                "pearson_p_nongender": float(p_ng),
                "pearson_r_gender_hostile": round(float(r_gd), 4),
                "pearson_p_gender_hostile": float(p_gd),
            })
    pd.DataFrame(rq2_strat_rows).to_csv(output_dir / "rq2_stratified_by_context.csv", index=False, encoding="utf-8-sig")

    # Interaction tests (both single-emotion + controls and 4-emotion joint + controls, on Total, NonGender, Gender)
    rq2_inter_summary = {}
    for mode in ["single_emotion", "joint_4emotions"]:
        rq2_inter_summary[mode] = {}
        for emo in EMOTIONS:
            use_emos = [emo] if mode == "single_emotion" else EMOTIONS
            sub = v.dropna(subset=use_emos + ["video_hostility", "gender_generalization", "content_context", "video_format"]).copy()
            X_base, names_base = design_matrix(sub, use_emos, controls=True, context_fe=True)
            inter_cols, inter_names = [], []
            for cc in [2, 3, 4]:
                inter_names.append(f"{emo}_x_ctx{cc}")
                inter_cols.append(sub[emo].values.astype(float) * (sub["content_context"] == cc).astype(float).values)
            X_int = np.column_stack([X_base] + inter_cols)
            names_int = names_base + inter_names
            idx_int = [names_int.index(nm) for nm in inter_names]

            t_tot, cov_tot, b_tot, f_tot = ols_hc3(sub["incivil_pct"].values, X_int, names_int)
            w_tot = wald_joint(b_tot, cov_tot, idx_int, df_resid=f_tot["n"] - f_tot["k"])

            t_ng, cov_ng, b_ng, f_ng = ols_hc3(sub["nongender_pct"].values, X_int, names_int)
            w_ng = wald_joint(b_ng, cov_ng, idx_int, df_resid=f_ng["n"] - f_ng["k"])

            t_gd, cov_gd, b_gd, f_gd = ols_hc3(sub["gender_any_pct"].values, X_int, names_int)
            w_gd = wald_joint(b_gd, cov_gd, idx_int, df_resid=f_gd["n"] - f_gd["k"])

            t_cl, cov_cl, b_cl, _ = logit_cluster_or_fractional(sub["n_incivil"].values, sub["n_det"].values, X_int, names_int, fractional=False)
            w_cl = wald_joint(b_cl, cov_cl, idx_int, df_resid=None)

            t_cl_gd, cov_cl_gd, b_cl_gd, _ = logit_cluster_or_fractional(sub["n_gender_any"].values, sub["n_det"].values, X_int, names_int, fractional=False)
            w_cl_gd = wald_joint(b_cl_gd, cov_cl_gd, idx_int, df_resid=None)

            rq2_inter_summary[mode][emo] = {
                "ols_total_omnibus": w_tot,
                "ols_nongender_omnibus": w_ng,
                "ols_gender_hostile_omnibus": w_gd,
                "cluster_logit_total_omnibus": w_cl,
                "cluster_logit_gender_hostile_omnibus": w_cl_gd,
                "ols_total_terms": t_tot[t_tot["term"].isin([emo] + inter_names)][["term", "beta", "se_hc3", "p"]].to_dict(orient="records"),
                "cluster_logit_total_terms": t_cl[t_cl["term"].isin([emo] + inter_names)][["term", "coef", "OR", "se_robust", "p"]].to_dict(orient="records"),
            }

    # ---------------- RQ3 ----------------
    det = cdf[cdf["is_det"] == 1].copy()
    inc = cdf[cdf["incivil"] == "1"].copy()
    rq3_rows = []
    for cc in [1, 2, 3, 4]:
        sub_v = v[v["content_context"] == cc]
        sub_det = det[det["content_context"] == cc]
        sub_inc = inc[inc["content_context"] == cc]
        n_d = len(sub_det)
        n_i = len(sub_inc)
        ng = int((sub_inc["gender_target"] == "非性别").sum())
        w_only = int((sub_inc["gender_target"] == "女性").sum())
        m_only = int((sub_inc["gender_target"] == "男性").sum())
        both = int((sub_inc["gender_target"] == "男女双方").sum())
        u_tgt = int((sub_inc["gender_target"] == "待定").sum())
        w1 = int((sub_inc["hostility_women"] == "1").sum())
        w2 = int((sub_inc["hostility_women"] == "2").sum())
        m1 = int((sub_inc["hostility_men"] == "1").sum())
        m2 = int((sub_inc["hostility_men"] == "2").sum())
        w_any = w1 + w2
        m_any = m1 + m2
        rq3_rows.append({
            "content_context": cc,
            "context_label": CONTEXT_LABELS[cc],
            "n_videos": int(len(sub_v)),
            "video_mean_gender_generalization": round(float(sub_v["gender_generalization"].mean()), 3),
            "n_det_comments": n_d,
            "n_incivil_comments": n_i,
            "pooled_incivil_pct_of_all": round(100.0 * n_i / n_d, 3),
            "video_mean_incivil_pct": round(float(sub_v["incivil_pct"].mean()), 3),
            "count_nongender": ng,
            "count_women_only": w_only,
            "count_men_only": m_only,
            "count_both_gender": both,
            "count_target_u": u_tgt,
            "share_nongender_within_incivil_pct": round(100.0 * ng / n_i, 2),
            "share_women_only_within_incivil_pct": round(100.0 * w_only / n_i, 2),
            "share_men_only_within_incivil_pct": round(100.0 * m_only / n_i, 2),
            "share_both_within_incivil_pct": round(100.0 * both / n_i, 2),
            "share_u_within_incivil_pct": round(100.0 * u_tgt / n_i, 2),
            "share_any_gender_within_incivil_pct": round(100.0 * (w_only + m_only + both) / n_i, 2),
            "women_any_count": w_any,
            "women_lvl1_count": w1,
            "women_lvl2_count": w2,
            "women_lvl2_share_of_women_attacks_pct": round(100.0 * w2 / w_any, 2) if w_any else 0.0,
            "men_any_count": m_any,
            "men_lvl1_count": m1,
            "men_lvl2_count": m2,
            "men_lvl2_share_of_men_attacks_pct": round(100.0 * m2 / m_any, 2) if m_any else 0.0,
            "women_to_men_attack_ratio": round(w_any / m_any, 2) if m_any else np.nan,
            "video_mean_nongender_pct_of_all": round(float(sub_v["nongender_pct"].mean()), 3),
            "video_mean_women_pct_of_all": round(float(sub_v["women_pct"].mean()), 3),
            "video_mean_men_pct_of_all": round(float(sub_v["men_pct"].mean()), 3),
        })
    rq3_df = pd.DataFrame(rq3_rows)
    rq3_df.to_csv(output_dir / "rq3_attack_targets_by_context.csv", index=False, encoding="utf-8-sig")

    ct5 = pd.crosstab(inc["content_context"], inc["gender_target"])[["非性别", "女性", "男性", "男女双方", "待定"]]
    chi2_5, p_5, dof_5, _ = stats.chi2_contingency(ct5.values)
    chi2_5, p_5, dof_5, expected_5 = stats.chi2_contingency(ct5.values)
    cv_5 = float(np.sqrt(chi2_5 / (ct5.values.sum() * (min(ct5.shape) - 1))))

    # Adjusted Pearson standardized residuals for Context x Attack Target tile matrix
    obs_mat = ct5.values.astype(float)
    n_grand = obs_mat.sum()
    row_sums = obs_mat.sum(axis=1, keepdims=True)
    col_sums = obs_mat.sum(axis=0, keepdims=True)
    adj_std_resid = (obs_mat - expected_5) / np.sqrt(
        expected_5 * (1.0 - row_sums / n_grand) * (1.0 - col_sums / n_grand)
    )
    ctx_en_map = {
        1: "Marriage & Family",
        2: "Violence & Safety",
        3: "Work & Social Roles",
        4: "Gender Norms & Policy",
    }
    tgt_en_map = {
        "非性别": "Non-gendered",
        "女性": "Anti-women",
        "男性": "Anti-men",
        "男女双方": "Both genders",
        "待定": "Undetermined",
    }
    cell_rows = []
    for r_idx, cc in enumerate(ct5.index):
        r_tot = float(row_sums[r_idx, 0])
        for c_idx, tgt_cn in enumerate(ct5.columns):
            cnt = int(obs_mat[r_idx, c_idx])
            cell_rows.append({
                "content_context": int(cc),
                "context_label_en": ctx_en_map[int(cc)],
                "target_cn": tgt_cn,
                "target_label_en": tgt_en_map[tgt_cn],
                "n": cnt,
                "row_percent": round(cnt / r_tot, 6),
                "expected": round(float(expected_5[r_idx, c_idx]), 3),
                "standardized_residual": round(float(adj_std_resid[r_idx, c_idx]), 4),
            })
    pd.DataFrame(cell_rows).to_csv(output_dir / "rq3_context_target_cells.csv", index=False, encoding="utf-8-sig")

    # Severity contingency tests across 4 contexts
    w_sev_mat = rq3_df[["women_lvl1_count", "women_lvl2_count"]].values
    chi2_wsev, p_wsev, dof_wsev, _ = stats.chi2_contingency(w_sev_mat)
    m_sev_mat = rq3_df[["men_lvl1_count", "men_lvl2_count"]].values
    chi2_msev, p_msev, dof_msev, _ = stats.chi2_contingency(m_sev_mat)

    # ---------------- RQ3 (Stance & Narrative Shaping + Moderation of Gender Hostility) ----------------
    def classify_vat_stance(s: object) -> str:
        obj = json.loads(s) if isinstance(s, str) else s
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:
                pass
        if obj == "NA" or obj is None:
            return "No hostile stance"
        if obj == -1:
            return "Indeterminate"
        if isinstance(obj, list):
            has_m = (1 in obj) or (3 in obj)
            has_f = (2 in obj) or (4 in obj)
            if has_m and not has_f:
                return "Targets men"
            if has_f and not has_m:
                return "Targets women"
            if has_m and has_f:
                return "Targets both genders"
            return "Targets institutions/other"
        return "Other"

    v["vat_stance_en"] = v["video_attack_target"].apply(classify_vat_stance)
    inc["vat_stance_en"] = inc["video_attack_target"].apply(classify_vat_stance)

    # 1) Stance x Attack Target contingency matrix among all incivil comments (4 consolidated stance rows x 4 target cols)
    inc["stance_4cat"] = inc["vat_stance_en"].replace({
        "Targets both genders": "Targets both / institutions",
        "Targets institutions/other": "Targets both / institutions",
    })
    inc["target_4cat"] = inc["gender_target"].map({
        "非性别": "Non-gendered",
        "女性": "Anti-women",
        "男性": "Anti-men",
        "男女双方": "Both / Undetermined",
        "待定": "Both / Undetermined",
    })
    stance_order_4 = [
        "Targets women",
        "Targets men",
        "Targets both / institutions",
        "No hostile stance",
    ]
    target_order_4 = ["Anti-women", "Anti-men", "Non-gendered", "Both / Undetermined"]
    ct_st = pd.crosstab(inc["stance_4cat"], inc["target_4cat"]).reindex(
        index=stance_order_4, columns=target_order_4, fill_value=0
    )
    chi2_st, p_st, dof_st, exp_st = stats.chi2_contingency(ct_st.values)
    obs_st = ct_st.values.astype(float)
    n_st_all = obs_st.sum()
    rs_st = obs_st.sum(axis=1, keepdims=True)
    cs_st = obs_st.sum(axis=0, keepdims=True)
    resid_st = (obs_st - exp_st) / np.sqrt(exp_st * (1.0 - rs_st / n_st_all) * (1.0 - cs_st / n_st_all))
    cv_st = float(np.sqrt(chi2_st / (n_st_all * (min(ct_st.shape) - 1))))

    stance_cell_rows = []
    for r_i, st_name in enumerate(ct_st.index):
        rtot = float(rs_st[r_i, 0])
        for c_i, tg_name in enumerate(ct_st.columns):
            cnt = int(obs_st[r_i, c_i])
            stance_cell_rows.append({
                "stance_label_en": st_name,
                "target_label_en": tg_name,
                "n": cnt,
                "row_percent": round(cnt / rtot, 6) if rtot else 0.0,
                "expected": round(float(exp_st[r_i, c_i]), 3),
                "standardized_residual": round(float(resid_st[r_i, c_i]), 4),
            })
    pd.DataFrame(stance_cell_rows).to_csv(output_dir / "rq3_stance_target_cells.csv", index=False, encoding="utf-8-sig")

    # 2) Video-level group means across Stance and Narrative Object
    nar_en_map = {
        1: "Women's experience",
        2: "Men's experience",
        3: "Gender relations",
        4: "Institutions & society",
    }
    group_rows = []
    for st_name in ["No hostile stance", "Targets men", "Targets women", "Targets both genders", "Targets institutions/other"]:
        g = v[v["vat_stance_en"] == st_name]
        group_rows.append({
            "dimension": "Video hostile stance",
            "group_en": st_name,
            "n_videos": int(len(g)),
            "n_det_comments": int(g["n_det"].sum()),
            "n_women_any": int(g["n_women_any"].sum()),
            "n_men_any": int(g["n_men_any"].sum()),
            "video_mean_women_pct": round(float(g["women_pct"].mean()), 4),
            "video_se_women_pct": round(float(g["women_pct"].std(ddof=1) / np.sqrt(len(g))), 4),
            "video_mean_men_pct": round(float(g["men_pct"].mean()), 4),
            "video_se_men_pct": round(float(g["men_pct"].std(ddof=1) / np.sqrt(len(g))), 4),
            "video_mean_gender_any_pct": round(float(g["gender_any_pct"].mean()), 4),
            "video_mean_nongender_pct": round(float(g["nongender_pct"].mean()), 4),
        })
    for nar_code, nar_en in nar_en_map.items():
        g = v[v["narrative_object"] == nar_code]
        group_rows.append({
            "dimension": "Narrative object",
            "group_en": nar_en,
            "n_videos": int(len(g)),
            "n_det_comments": int(g["n_det"].sum()),
            "n_women_any": int(g["n_women_any"].sum()),
            "n_men_any": int(g["n_men_any"].sum()),
            "video_mean_women_pct": round(float(g["women_pct"].mean()), 4),
            "video_se_women_pct": round(float(g["women_pct"].std(ddof=1) / np.sqrt(len(g))), 4),
            "video_mean_men_pct": round(float(g["men_pct"].mean()), 4),
            "video_se_men_pct": round(float(g["men_pct"].std(ddof=1) / np.sqrt(len(g))), 4),
            "video_mean_gender_any_pct": round(float(g["gender_any_pct"].mean()), 4),
            "video_mean_nongender_pct": round(float(g["nongender_pct"].mean()), 4),
        })
    pd.DataFrame(group_rows).to_csv(output_dir / "rq3_stance_narrative_means.csv", index=False, encoding="utf-8-sig")

    # 3) Joint Cluster-Robust Logit main effects & moderation interactions for RQ3
    sub_rq3 = v.dropna(subset=EMOTIONS + ["narrative_object", "gender_generalization", "video_format"]).copy()
    d_nar3 = pd.get_dummies(sub_rq3["narrative_object"].astype(int), prefix="narrative", drop_first=True).astype(float)
    d_vat3 = pd.get_dummies(sub_rq3["vat_stance_en"], prefix="stance").reindex(
        columns=["stance_Targets men", "stance_Targets women", "stance_Targets both genders", "stance_Targets institutions/other"],
        fill_value=0.0,
    ).astype(float)
    d_fmt3 = pd.get_dummies(sub_rq3["video_format"].astype(int), prefix="format", drop_first=True).astype(float)
    X_rq3_main_df = pd.concat([
        pd.Series(1.0, index=sub_rq3.index, name="Intercept"),
        sub_rq3[EMOTIONS + ["gender_generalization", "log_duration", "log_likes", "log_comments"]].astype(float),
        d_nar3,
        d_vat3,
        d_fmt3,
    ], axis=1)

    main_tabs = []
    for y_col, y_label in [
        ("n_gender_any", "Any gender hostility"),
        ("n_women_any", "Anti-women hostility"),
        ("n_men_any", "Anti-men hostility"),
    ]:
        t_m, _, _, _ = logit_cluster_or_fractional(
            sub_rq3[y_col].values, sub_rq3["n_det"].values, X_rq3_main_df.values, list(X_rq3_main_df.columns)
        )
        t_m["outcome"] = y_label
        main_tabs.append(t_m)
    pd.concat(main_tabs, ignore_index=True).to_csv(output_dir / "rq3_shaping_main_effects_logit.csv", index=False, encoding="utf-8-sig")

    # 4) Moderation interaction omnibus tests + stratified emotion slopes by Narrative Object & Hostile Stance
    rq3_mod_rows = []
    for y_col, y_label in [
        ("n_gender_any", "Any gender hostility"),
        ("n_women_any", "Anti-women hostility"),
        ("n_men_any", "Anti-men hostility"),
    ]:
        for emo in EMOTIONS:
            # Emotion x Narrative Object
            inter_n = d_nar3.mul(sub_rq3[emo], axis=0).add_suffix(f"_x_{emo}")
            Xn_df = pd.concat([
                pd.Series(1.0, index=sub_rq3.index, name="Intercept"),
                sub_rq3[[emo, "log_duration", "log_likes", "log_comments"]].astype(float),
                d_nar3,
                inter_n,
            ], axis=1)
            _, cov_n, b_n, _ = logit_cluster_or_fractional(sub_rq3[y_col].values, sub_rq3["n_det"].values, Xn_df.values, list(Xn_df.columns))
            w_n = wald_joint(b_n, cov_n, [Xn_df.columns.get_loc(c) for c in inter_n.columns])
            rq3_mod_rows.append({
                "outcome": y_label,
                "emotion": emo,
                "moderator": "Narrative object",
                "wald_chi2": w_n["chi2"],
                "df": w_n["df"],
                "p": w_n["p"],
            })

            # Emotion x Video Hostile Stance (focal 3 stances: None, Targets men, Targets women)
            sub_st = sub_rq3[sub_rq3["vat_stance_en"].isin(["No hostile stance", "Targets men", "Targets women"])].copy()
            dv_st = pd.get_dummies(sub_st["vat_stance_en"], prefix="st").reindex(
                columns=["st_Targets men", "st_Targets women"], fill_value=0.0
            ).astype(float)
            inter_s = dv_st.mul(sub_st[emo], axis=0).add_suffix(f"_x_{emo}")
            Xs_df = pd.concat([
                pd.Series(1.0, index=sub_st.index, name="Intercept"),
                sub_st[[emo, "log_duration", "log_likes", "log_comments"]].astype(float),
                dv_st,
                inter_s,
            ], axis=1)
            _, cov_s, b_s, _ = logit_cluster_or_fractional(sub_st[y_col].values, sub_st["n_det"].values, Xs_df.values, list(Xs_df.columns))
            w_s = wald_joint(b_s, cov_s, [Xs_df.columns.get_loc(c) for c in inter_s.columns])
            rq3_mod_rows.append({
                "outcome": y_label,
                "emotion": emo,
                "moderator": "Video hostile stance",
                "wald_chi2": w_s["chi2"],
                "df": w_s["df"],
                "p": w_s["p"],
            })
    pd.DataFrame(rq3_mod_rows).to_csv(output_dir / "rq3_moderation_interactions_logit.csv", index=False, encoding="utf-8-sig")

    strat_nar_rows = []
    for nar_code, nar_en in nar_en_map.items():
        g = sub_rq3[sub_rq3["narrative_object"] == nar_code]
        for emo in EMOTIONS:
            Xg = pd.concat([
                pd.Series(1.0, index=g.index, name="Intercept"),
                g[[emo, "log_comments", "log_likes"]].astype(float),
            ], axis=1)
            for y_col, y_label in [
                ("n_gender_any", "Any gender hostility"),
                ("n_women_any", "Anti-women hostility"),
                ("n_men_any", "Anti-men hostility"),
            ]:
                tg, _, _, _ = logit_cluster_or_fractional(g[y_col].values, g["n_det"].values, Xg.values, list(Xg.columns))
                r = tg[tg["term"] == emo].iloc[0]
                strat_nar_rows.append({
                    "narrative_code": nar_code,
                    "narrative_en": nar_en,
                    "n_videos": int(len(g)),
                    "n_det_comments": int(g["n_det"].sum()),
                    "emotion": emo,
                    "outcome": y_label,
                    "OR": round(float(r["OR"]), 4),
                    "OR_ci95_low": round(float(r["OR_ci95_low"]), 4),
                    "OR_ci95_high": round(float(r["OR_ci95_high"]), 4),
                    "p": float(r["p"]),
                })
    pd.DataFrame(strat_nar_rows).to_csv(output_dir / "rq3_stratified_emotion_by_narrative.csv", index=False, encoding="utf-8-sig")

    strat_st_rows = []
    for st_name in ["No hostile stance", "Targets men", "Targets women"]:
        g = sub_rq3[sub_rq3["vat_stance_en"] == st_name]
        for emo in EMOTIONS:
            Xg = pd.concat([
                pd.Series(1.0, index=g.index, name="Intercept"),
                g[[emo, "log_comments", "log_likes"]].astype(float),
            ], axis=1)
            for y_col, y_label in [
                ("n_gender_any", "Any gender hostility"),
                ("n_women_any", "Anti-women hostility"),
                ("n_men_any", "Anti-men hostility"),
            ]:
                tg, _, _, _ = logit_cluster_or_fractional(g[y_col].values, g["n_det"].values, Xg.values, list(Xg.columns))
                r = tg[tg["term"] == emo].iloc[0]
                strat_st_rows.append({
                    "stance_en": st_name,
                    "n_videos": int(len(g)),
                    "n_det_comments": int(g["n_det"].sum()),
                    "emotion": emo,
                    "outcome": y_label,
                    "OR": round(float(r["OR"]), 4),
                    "OR_ci95_low": round(float(r["OR_ci95_low"]), 4),
                    "OR_ci95_high": round(float(r["OR_ci95_high"]), 4),
                    "p": float(r["p"]),
                })
    pd.DataFrame(strat_st_rows).to_csv(output_dir / "rq3_stratified_emotion_by_stance.csv", index=False, encoding="utf-8-sig")

    summary = {
        "audit": audit,
        "rq1_fits": {
            "ols_m1_emotions_only": fit_ols1,
            "ols_m2_controls": fit_ols2,
            "ols_m3_context_fe": fit_ols3,
            "fractional_logit_m3": fit_frac3,
            "cluster_logit_m2": fit_cl2,
            "cluster_logit_m3": fit_cl3,
            "decomp_nongender_ols": fit_ols_ng,
            "decomp_gender_hostile_ols": fit_ols_gd,
        },
        "rq2_interactions": rq2_inter_summary,
        "rq3_tests": {
            "contingency_5cat_chi2": round(float(chi2_5), 3),
            "contingency_5cat_dof": int(dof_5),
            "contingency_5cat_p": float(p_5),
            "contingency_5cat_cramers_v": round(cv_5, 4),
            "women_severity_lvl2_vs_lvl1_chi2": round(float(chi2_wsev), 3),
            "women_severity_dof": int(dof_wsev),
            "women_severity_p": float(p_wsev),
            "men_severity_lvl2_vs_lvl1_chi2": round(float(chi2_msev), 3),
            "men_severity_dof": int(dof_msev),
            "men_severity_p": float(p_msev),
            "stance_target_4x4_chi2": round(float(chi2_st), 3),
            "stance_target_4x4_dof": int(dof_st),
            "stance_target_4x4_p": float(p_st),
            "stance_target_4x4_cramers_v": round(cv_st, 4),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/derived/ica2027_rq123_v1"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    res = run_all(args.output, overwrite=args.overwrite)
    print(json.dumps({
        "audit": res["audit"],
        "rq1_fits": res["rq1_fits"],
        "rq3_tests": res["rq3_tests"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
