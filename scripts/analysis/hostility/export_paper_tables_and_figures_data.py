"""Export 100% model-consistent Table 1 and Figure 1-4 CSV datasets for ICA 2027 manuscript."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from hostility.ica2027_rq123_analysis import (
    CONTEXT_LABELS,
    EMOTIONS,
    FORMAT_LABELS,
    NARRATIVE_LABELS,
    design_matrix,
    load_merged_dataset,
    logit_cluster_or_fractional,
    wald_joint,
)

OUT_DIR = Path("output/paper_tables_and_figure_data")

CONTEXT_EN = {
    1: "Marriage & Family",
    2: "Violence & Safety",
    3: "Work & Social Roles",
    4: "Gender Norms & Policy",
}

NARRATIVE_CN = {
    1: "女性处境",
    2: "男性处境",
    3: "男女关系",
    4: "制度与社会",
}

NARRATIVE_EN = {
    1: "Women's experience",
    2: "Men's experience",
    3: "Gender relations",
    4: "Institutions & society",
}

EMOTION_CN = {
    "anger": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "sadness": "悲伤",
}

EMOTION_EN = {
    "anger": "Anger",
    "disgust": "Disgust",
    "fear": "Fear",
    "sadness": "Sadness",
}


def export_table1(v: pd.DataFrame, cdf: pd.DataFrame, audit: dict) -> pd.DataFrame:
    rows = []
    ordinal_specs = [
        ("anger", "愤怒强度 (Anger, 0–3)"),
        ("disgust", "厌恶强度 (Disgust, 0–3)"),
        ("fear", "恐惧强度 (Fear, 0–3)"),
        ("sadness", "悲伤强度 (Sadness, 0–3)"),
        ("gender_generalization", "性别群体化 (Gender Generalization, 0–3)"),
        ("video_hostility", "视频自身敌意 (Video Hostility, 0–3, 控制变量)"),
    ]
    for col, label in ordinal_specs:
        s = v[col].dropna()
        vc = s.astype(int).value_counts().reindex([0, 1, 2, 3], fill_value=0)
        breakdown = "; ".join([f"{k}:{int(vc[k])}({100.0 * vc[k] / len(s):.1f}%)" for k in [0, 1, 2, 3]])
        rows.append({
            "panel": "A. 视频层连续与等级变量",
            "variable": label,
            "valid_n": int(len(s)),
            "mean_or_count": round(float(s.mean()), 2),
            "sd_or_pct": round(float(s.std(ddof=1)), 2),
            "median": round(float(s.median()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "level_breakdown": breakdown,
        })

    cont_specs = [
        ("duration_seconds", "视频时长/秒 (Duration in seconds, 控制变量)", ""),
        ("like_count_snapshot", "视频点赞数 (Likes, 控制变量)", ""),
        ("n_eligible", "单视频合格评论数 (Eligible comments per video)", ""),
        ("incivil_pct", "单视频不文明率：视频等权均值/% (Unweighted video-mean incivility %)", "视频等权均值；全样本评论合并不文明率为 4.99%"),
        ("women_pct", "单视频针对女性敌意率：视频等权均值/% (Unweighted video-mean anti-women %)", "视频等权均值；全样本评论合并针对女性敌意率为 0.98%"),
        ("men_pct", "单视频针对男性敌意率：视频等权均值/% (Unweighted video-mean anti-men %)", "视频等权均值；全样本评论合并针对男性敌意率为 0.54%"),
    ]
    for col, label, note in cont_specs:
        s = v[col].dropna()
        rows.append({
            "panel": "A. 视频层连续与等级变量",
            "variable": label,
            "valid_n": int(len(s)),
            "mean_or_count": round(float(s.mean()), 2),
            "sd_or_pct": round(float(s.std(ddof=1)), 2),
            "median": round(float(s.median()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "level_breakdown": note,
        })

    # Panel B: Categorical video variables
    s_ctx = v["content_context"].dropna().astype(int)
    for k in [1, 2, 3, 4]:
        cnt = int((s_ctx == k).sum())
        rows.append({
            "panel": f"B. 视频层分类变量 — 内容情境 (Content Context) (有效 N={len(s_ctx)})",
            "variable": f"{CONTEXT_LABELS[k]} ({CONTEXT_EN[k]})",
            "valid_n": int(len(s_ctx)),
            "mean_or_count": cnt,
            "sd_or_pct": round(100.0 * cnt / len(s_ctx), 2),
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "level_breakdown": f"{cnt} / {len(s_ctx)} ({100.0 * cnt / len(s_ctx):.1f}%)",
        })

    s_nar = v["narrative_object"].dropna().astype(int)
    for k in [1, 2, 3, 4]:
        cnt = int((s_nar == k).sum())
        rows.append({
            "panel": f"B. 视频层分类变量 — 主要叙事对象 (Narrative Object) (有效 N={len(s_nar)})",
            "variable": f"{NARRATIVE_CN[k]} ({NARRATIVE_EN[k]})",
            "valid_n": int(len(s_nar)),
            "mean_or_count": cnt,
            "sd_or_pct": round(100.0 * cnt / len(s_nar), 2),
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "level_breakdown": f"{cnt} / {len(s_nar)} ({100.0 * cnt / len(s_nar):.1f}%)",
        })

    fmt_en = {
        1: "News & event report",
        2: "Opinion & commentary",
        3: "Knowledge & explanation",
        4: "Drama & personal narrative",
    }
    s_fmt = v["video_format"].dropna().astype(int)
    for k in [1, 2, 3, 4]:
        cnt = int((s_fmt == k).sum())
        rows.append({
            "panel": f"B. 视频层分类变量 — 视频形式 (Video Format, 控制变量) (有效 N={len(s_fmt)})",
            "variable": f"{FORMAT_LABELS[k]} ({fmt_en[k]})",
            "valid_n": int(len(s_fmt)),
            "mean_or_count": cnt,
            "sd_or_pct": round(100.0 * cnt / len(s_fmt), 2),
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "level_breakdown": f"{cnt} / {len(s_fmt)} ({100.0 * cnt / len(s_fmt):.1f}%)",
        })

    # Panel C: Comment-level dependent variables (pooled rates)
    n_raw = int(audit["total_raw_comments_corpus"])
    n_elig = int(len(cdf))
    n_det = int(cdf["is_det"].sum())
    n_inc = int(cdf["is_incivil"].sum())
    n_civ = n_det - n_inc
    n_ng = int(cdf["is_nongender"].sum())
    n_wo = int(cdf["is_women_only"].sum())
    n_mo = int(cdf["is_men_only"].sum())
    n_bo = int(cdf["is_both_gender"].sum())
    n_tu = int(cdf["is_target_u"].sum())
    n_wa = int(cdf["is_women_any"].sum())
    n_w1 = int(cdf["is_women_1"].sum())
    n_w2 = int(cdf["is_women_2"].sum())
    n_ma = int(cdf["is_men_any"].sum())
    n_m1 = int(cdf["is_men_1"].sum())
    n_m2 = int(cdf["is_men_2"].sum())

    c_rows = [
        ("原始采集一级评论总数 (Raw first-level comments)", n_raw, n_raw, 100.0, ""),
        ("清洗后合格文本评论数 (Eligible text comments)", n_raw, n_elig, round(100.0 * n_elig / n_raw, 2), "占原始评论比例"),
        ("明确可判定文明/不文明评论数 (Determinate comments)", n_elig, n_det, round(100.0 * n_det / n_elig, 2), f"其余 {n_elig - n_det} 条为待定/去标识后不可判"),
        ("文明评论 (Civil = 0)", n_det, n_civ, round(100.0 * n_civ / n_det, 2), "占明确可判定评论比例（合并口径）"),
        ("评论合并不文明率 / 不文明评论合计 (Pooled incivility, Incivil = 1)", n_det, n_inc, round(100.0 * n_inc / n_det, 2), "评论合并不文明率 4.99%（视频等权均值为 4.69%）"),
        ("  └ 非性别指向不文明 (Non-gendered incivility)", n_det, n_ng, round(100.0 * n_ng / n_det, 2), f"占不文明评论 {100.0 * n_ng / n_inc:.2f}%"),
        ("  └ 仅针对女性群体敌意 (Anti-women only)", n_det, n_wo, round(100.0 * n_wo / n_det, 2), f"占不文明评论 {100.0 * n_wo / n_inc:.2f}%"),
        ("  └ 仅针对男性群体敌意 (Anti-men only)", n_det, n_mo, round(100.0 * n_mo / n_det, 2), f"占不文明评论 {100.0 * n_mo / n_inc:.2f}%"),
        ("  └ 同时攻击男女双方 (Both genders)", n_det, n_bo, round(100.0 * n_bo / n_det, 2), f"占不文明评论 {100.0 * n_bo / n_inc:.2f}%"),
        ("  └ 攻击对象待定 (Target undetermined)", n_det, n_tu, round(100.0 * n_tu / n_det, 2), f"占不文明评论 {100.0 * n_tu / n_inc:.2f}%"),
        ("含针对女性敌意合计 (Any anti-women = 仅反女+双向)", n_det, n_wa, round(100.0 * n_wa / n_det, 2), f"1级一般贬损 {n_w1} ({100.0 * n_w1 / n_wa:.1f}%), 2级严重敌意 {n_w2} ({100.0 * n_w2 / n_wa:.1f}%)"),
        ("含针对男性敌意合计 (Any anti-men = 仅反男+双向)", n_det, n_ma, round(100.0 * n_ma / n_det, 2), f"1级一般贬损 {n_m1} ({100.0 * n_m1 / n_ma:.1f}%), 2级严重敌意 {n_m2} ({100.0 * n_m2 / n_ma:.1f}%)"),
    ]
    for label, denom, cnt, pct, note in c_rows:
        rows.append({
            "panel": "C. 评论层因变量分布",
            "variable": label,
            "valid_n": denom,
            "mean_or_count": cnt,
            "sd_or_pct": pct,
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "level_breakdown": note,
        })

    df_t1 = pd.DataFrame(rows)
    df_t1.to_csv(OUT_DIR / "table1_sample_descriptives.csv", index=False, encoding="utf-8-sig")
    return df_t1


def export_rq1(v: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Fig 1A: Pooled incivility rates across 0..3 emotion intensity (with cluster-robust SE & 95% CI)
    rows_1a = []
    for emo in EMOTIONS:
        sub = v.dropna(subset=[emo]).copy()
        D = np.column_stack([(sub[emo].astype(int) == sc).astype(float).values for sc in [0, 1, 2, 3]])
        _, cov_d, beta_d, _ = logit_cluster_or_fractional(
            sub["n_incivil"].values, sub["n_det"].values, D, [f"s{sc}" for sc in [0, 1, 2, 3]], fractional=False
        )
        Xl = np.column_stack([np.ones(len(sub)), sub[emo].values.astype(float)])
        tabl, _, _, _ = logit_cluster_or_fractional(
            sub["n_incivil"].values, sub["n_det"].values, Xl, ["Intercept", emo], fractional=False
        )
        uni_or = float(tabl.loc[1, "OR"])
        uni_p = float(tabl.loc[1, "p"])
        rp, pp = stats.pearsonr(sub[emo], sub["incivil_pct"])
        rs, ps = stats.spearmanr(sub[emo], sub["incivil_pct"])

        for sc in [0, 1, 2, 3]:
            grp = sub[sub[emo].astype(int) == sc]
            n_det_c = int(grp["n_det"].sum())
            n_inc_c = int(grp["n_incivil"].sum())
            eta = float(beta_d[sc])
            se_eta = float(np.sqrt(cov_d[sc, sc]))
            p_hat = 1.0 / (1.0 + np.exp(-eta))
            ci_lo = 100.0 / (1.0 + np.exp(-(eta - 1.96 * se_eta)))
            ci_hi = 100.0 / (1.0 + np.exp(-(eta + 1.96 * se_eta)))
            se_pct = 100.0 * p_hat * (1.0 - p_hat) * se_eta
            rows_1a.append({
                "emotion": emo,
                "emotion_en": EMOTION_EN[emo],
                "emotion_cn": EMOTION_CN[emo],
                "score": sc,
                "n_videos": int(len(grp)),
                "n_det_comments": n_det_c,
                "n_incivil_comments": n_inc_c,
                "pooled_incivil_pct": round(100.0 * n_inc_c / n_det_c, 3),
                "pooled_cluster_se_pct": round(se_pct, 3),
                "pooled_ci95_low_pct": round(ci_lo, 3),
                "pooled_ci95_high_pct": round(ci_hi, 3),
                "pooled_nongender_pct": round(100.0 * float(grp["n_nongender"].sum()) / n_det_c, 3),
                "pooled_gender_any_pct": round(100.0 * float(grp["n_gender_any"].sum()) / n_det_c, 3),
                "univariate_weighted_OR": round(uni_or, 4),
                "univariate_weighted_p": uni_p,
                "video_mean_incivil_pct": round(float(grp["incivil_pct"].mean()), 3),
                "video_sd_incivil_pct": round(float(grp["incivil_pct"].std(ddof=1)), 3),
                "video_se_incivil_pct": round(float(grp["incivil_pct"].std(ddof=1) / np.sqrt(len(grp))), 3),
                "pearson_r_video": round(float(rp), 4),
                "pearson_p_video": float(pp),
                "spearman_rho_video": round(float(rs), 4),
                "spearman_p_video": float(ps),
            })
    df_1a = pd.DataFrame(rows_1a)
    df_1a.to_csv(OUT_DIR / "fig1a_rq1_emotion_intensity_means.csv", index=False, encoding="utf-8-sig")

    # Fig 1B & Table 2: Full controlled weighted binomial logit Model M3
    vc = v.dropna(subset=EMOTIONS + ["video_hostility", "gender_generalization", "content_context", "video_format"]).copy()
    X_m3, n_m3 = design_matrix(vc, EMOTIONS, controls=True, context_fe=True)
    t_cl3, _, _, _ = logit_cluster_or_fractional(vc["n_incivil"].values, vc["n_det"].values, X_m3, n_m3, fractional=False)

    term_labels = {
        "Intercept": ("Intercept", "截距"),
        "anger": ("Anger (0–3)", "愤怒强度 (0–3)"),
        "disgust": ("Disgust (0–3)", "厌恶强度 (0–3)"),
        "fear": ("Fear (0–3)", "恐惧强度 (0–3)"),
        "sadness": ("Sadness (0–3)", "悲伤强度 (0–3)"),
        "video_hostility": ("Video hostility (0–3)", "视频自身敌意 (0–3)"),
        "gender_generalization": ("Gender generalization (0–3)", "性别群体化 (0–3)"),
        "log_duration": ("Log(Duration + 1)", "视频时长对数"),
        "log_likes": ("Log(Likes + 1)", "视频点赞数对数"),
        "log_comments": ("Log(Comments + 1)", "评论规模对数"),
        "format_2": ("Format: Opinion & commentary (ref: News)", "形式：观点与评论（参照：新闻报道）"),
        "format_3": ("Format: Knowledge & explanation (ref: News)", "形式：知识与解释（参照：新闻报道）"),
        "format_4": ("Format: Drama & personal narrative (ref: News)", "形式：剧情与个人叙事（参照：新闻报道）"),
        "context_2": ("Context: Violence & Safety (ref: Marriage)", "情境：暴力与安全（参照：婚恋家庭）"),
        "context_3": ("Context: Work & Social Roles (ref: Marriage)", "情境：职业与社会角色（参照：婚恋家庭）"),
        "context_4": ("Context: Gender Norms & Policy (ref: Marriage)", "情境：性别观念与公共制度（参照：婚恋家庭）"),
    }
    t_cl3["label_en"] = t_cl3["term"].map(lambda k: term_labels[k][0])
    t_cl3["label_cn"] = t_cl3["term"].map(lambda k: term_labels[k][1])
    t_cl3.to_csv(OUT_DIR / "fig1b_rq1_controlled_logit_m3_overall.csv", index=False, encoding="utf-8-sig")
    return df_1a, t_cl3


def export_rq2(v: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Exact model behind chi2(3) = 15.61, p = .0014:
    # Full M3 (all 4 emotions + controls + context FE) + Emotion x Content Context weighted binomial logit
    sub = v.dropna(subset=EMOTIONS + ["video_hostility", "gender_generalization", "content_context", "video_format"]).copy()
    X_base, names_base = design_matrix(sub, EMOTIONS, controls=True, context_fe=True)
    w_weights = sub["n_det"].values.astype(float)
    w_norm = w_weights / np.sum(w_weights)

    or_rows = []
    pred_rows = []

    for emo in ["sadness", "anger", "fear", "disgust"]:
        inter_cols, inter_names = [], []
        for cc in [2, 3, 4]:
            inter_names.append(f"{emo}_x_ctx{cc}")
            inter_cols.append(sub[emo].values.astype(float) * (sub["content_context"] == cc).astype(float).values)
        X_int = np.column_stack([X_base] + inter_cols)
        names_int = names_base + inter_names
        idx_int = [names_int.index(nm) for nm in inter_names]

        _, cov_cl, b_cl, fit_cl = logit_cluster_or_fractional(
            sub["n_incivil"].values, sub["n_det"].values, X_int, names_int, fractional=False
        )
        w_cl = wald_joint(b_cl, cov_cl, idx_int, df_resid=None)

        idx_e = names_int.index(emo)
        for cc in [1, 2, 3, 4]:
            c = np.zeros(len(names_int))
            c[idx_e] = 1.0
            if cc in [2, 3, 4]:
                c[names_int.index(f"{emo}_x_ctx{cc}")] = 1.0
            est = float(c @ b_cl)
            se = float(np.sqrt(c @ cov_cl @ c))
            z = est / se
            pval = float(2.0 * stats.norm.sf(abs(z)))
            ctx_sub = sub[sub["content_context"] == cc]
            n_det_ctx = int(ctx_sub["n_det"].sum())
            n_inc_ctx = int(ctx_sub["n_incivil"].sum())
            or_rows.append({
                "emotion": emo,
                "emotion_en": EMOTION_EN[emo],
                "emotion_cn": EMOTION_CN[emo],
                "content_context": cc,
                "context_label_en": CONTEXT_EN[cc],
                "context_label_cn": CONTEXT_LABELS[cc],
                "n_videos": int(len(ctx_sub)),
                "n_det_comments": n_det_ctx,
                "n_incivil_comments": n_inc_ctx,
                "context_pooled_incivil_pct": round(100.0 * n_inc_ctx / n_det_ctx, 3),
                "coef_log_odds": round(est, 6),
                "se_cluster_robust": round(se, 6),
                "OR": round(float(np.exp(est)), 4),
                "OR_ci95_low": round(float(np.exp(est - 1.96 * se)), 4),
                "OR_ci95_high": round(float(np.exp(est + 1.96 * se)), 4),
                "z": round(z, 4),
                "p": pval,
                "omnibus_wald_chi2": w_cl["chi2"],
                "omnibus_df": w_cl["df"],
                "omnibus_p": w_cl["p"],
                "model_clusters_G": fit_cl["clusters_G"],
                "model_observations_N": fit_cl["observations_N"],
            })

            # Marginal standardized adjusted predicted incivility % across score = 0..3 from the EXACT SAME model
            for sc in [0, 1, 2, 3]:
                Xp = X_int.copy()
                Xp[:, idx_e] = float(sc)
                for c2 in [2, 3, 4]:
                    Xp[:, names_int.index(f"context_{c2}")] = float(1.0 if cc == c2 else 0.0)
                    Xp[:, names_int.index(f"{emo}_x_ctx{c2}")] = float(sc if cc == c2 else 0.0)
                eta = Xp @ b_cl
                p_i = 1.0 / (1.0 + np.exp(-eta))
                p_bar = float(np.sum(w_norm * p_i))
                dp_db = Xp.T @ (w_norm * p_i * (1.0 - p_i))
                dlogit_db = dp_db / (p_bar * (1.0 - p_bar))
                se_logit = float(np.sqrt(dlogit_db @ cov_cl @ dlogit_db))
                logit_p = float(np.log(p_bar / (1.0 - p_bar)))
                ci_lo = 100.0 / (1.0 + np.exp(-(logit_p - 1.96 * se_logit)))
                ci_hi = 100.0 / (1.0 + np.exp(-(logit_p + 1.96 * se_logit)))

                cell = sub[(sub["content_context"] == cc) & (sub[emo].astype(int) == sc)]
                c_det = int(cell["n_det"].sum())
                c_inc = int(cell["n_incivil"].sum())
                obs_pool = round(100.0 * c_inc / c_det, 3) if c_det > 0 else np.nan
                pred_rows.append({
                    "emotion": emo,
                    "emotion_en": EMOTION_EN[emo],
                    "emotion_cn": EMOTION_CN[emo],
                    "content_context": cc,
                    "context_label_en": CONTEXT_EN[cc],
                    "context_label_cn": CONTEXT_LABELS[cc],
                    "score": sc,
                    "adjusted_pred_pct": round(100.0 * p_bar, 3),
                    "pred_ci95_low_pct": round(ci_lo, 3),
                    "pred_ci95_high_pct": round(ci_hi, 3),
                    "observed_n_videos": int(len(cell)),
                    "observed_n_det_comments": c_det,
                    "observed_n_incivil_comments": c_inc,
                    "observed_pooled_incivil_pct": obs_pool,
                    "omnibus_wald_chi2": w_cl["chi2"],
                    "omnibus_p": w_cl["p"],
                })

    df_or = pd.DataFrame(or_rows)
    df_pred = pd.DataFrame(pred_rows)
    df_or.to_csv(OUT_DIR / "fig2_rq2_weighted_interaction_context_or.csv", index=False, encoding="utf-8-sig")
    df_pred.to_csv(OUT_DIR / "fig2_rq2_sadness_context_adjusted_predictions.csv", index=False, encoding="utf-8-sig")
    return df_or, df_pred


def export_rq3a(v: pd.DataFrame, cdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    inc = cdf[cdf["incivil"] == "1"].copy()
    # Reconstruct 5 mutually exclusive attack target categories exactly as in ica2027_rq123_analysis.py
    conditions = [
        (inc["hostility_women"] == "0") & (inc["hostility_men"] == "0"),
        inc["hostility_women"].isin(["1", "2"]) & (inc["hostility_men"] == "0"),
        inc["hostility_men"].isin(["1", "2"]) & (inc["hostility_women"] == "0"),
        inc["hostility_women"].isin(["1", "2"]) & inc["hostility_men"].isin(["1", "2"]),
    ]
    choices_cn = ["非性别", "女性", "男性", "男女双方"]
    inc["target_5cn"] = np.select(conditions, choices_cn, default="待定")

    tgt_order_cn = ["非性别", "女性", "男性", "男女双方", "待定"]
    tgt_en_map = {
        "非性别": "Non-gendered",
        "女性": "Anti-women",
        "男性": "Anti-men",
        "男女双方": "Both genders",
        "待定": "Undetermined",
    }

    ct5 = pd.crosstab(inc["content_context"].astype(int), inc["target_5cn"])[tgt_order_cn]
    chi2_5, p_5, dof_5, expected_5 = stats.chi2_contingency(ct5.values)
    obs_mat = ct5.values.astype(float)
    n_grand = obs_mat.sum()
    row_sums = obs_mat.sum(axis=1, keepdims=True)
    col_sums = obs_mat.sum(axis=0, keepdims=True)
    adj_std_resid = (obs_mat - expected_5) / np.sqrt(
        expected_5 * (1.0 - row_sums / n_grand) * (1.0 - col_sums / n_grand)
    )

    cell_rows = []
    for r_idx, cc in enumerate(ct5.index):
        r_tot = int(row_sums[r_idx, 0])
        for c_idx, tgt_cn in enumerate(ct5.columns):
            cnt = int(obs_mat[r_idx, c_idx])
            rp = cnt / float(r_tot)
            cell_rows.append({
                "content_context": int(cc),
                "context_label_en": CONTEXT_EN[int(cc)],
                "context_label_cn": CONTEXT_LABELS[int(cc)],
                "target_cn": tgt_cn,
                "target_label_en": tgt_en_map[tgt_cn],
                "n": cnt,
                "context_total_incivil": r_tot,
                "row_percent": round(rp, 6),
                "within_context_pct": round(100.0 * rp, 2),
                "expected": round(float(expected_5[r_idx, c_idx]), 3),
                "standardized_residual": round(float(adj_std_resid[r_idx, c_idx]), 4),
                "chi2_12df": round(float(chi2_5), 3),
                "chi2_p": float(p_5),
            })
    df_mat = pd.DataFrame(cell_rows)
    df_mat.to_csv(OUT_DIR / "fig3_rq3a_context_target_matrix.csv", index=False, encoding="utf-8-sig")

    # Supplementary: Gender generalization (0..3) -> pooled & within-incivil gender attack rates
    D_gg = np.column_stack([(v["gender_generalization"].astype(int) == sc).astype(float).values for sc in [0, 1, 2, 3]])
    _, cov_gg, beta_gg, _ = logit_cluster_or_fractional(
        v["n_gender_any"].values, v["n_det"].values, D_gg, [f"gg{sc}" for sc in [0, 1, 2, 3]], fractional=False
    )
    gg_rows = []
    for sc in [0, 1, 2, 3]:
        grp = v[v["gender_generalization"].astype(int) == sc]
        nd = int(grp["n_det"].sum())
        ni = int(grp["n_incivil"].sum())
        ngd = int(grp["n_gender_any"].sum())
        eta = float(beta_gg[sc])
        se_eta = float(np.sqrt(cov_gg[sc, sc]))
        ci_lo = 100.0 / (1.0 + np.exp(-(eta - 1.96 * se_eta)))
        ci_hi = 100.0 / (1.0 + np.exp(-(eta + 1.96 * se_eta)))
        gg_rows.append({
            "gender_generalization_score": sc,
            "n_videos": int(len(grp)),
            "n_det_comments": nd,
            "n_incivil_comments": ni,
            "n_gender_hostile_comments": ngd,
            "within_incivil_gender_attack_pct": round(100.0 * ngd / ni, 2),
            "pooled_gender_hostility_pct": round(100.0 * ngd / nd, 3),
            "pooled_ci95_low_pct": round(ci_lo, 3),
            "pooled_ci95_high_pct": round(ci_hi, 3),
            "pooled_women_pct": round(100.0 * float(grp["n_women_any"].sum()) / nd, 3),
            "pooled_men_pct": round(100.0 * float(grp["n_men_any"].sum()) / nd, 3),
            "pooled_nongender_pct": round(100.0 * float(grp["n_nongender"].sum()) / nd, 3),
            "video_mean_gender_hostility_pct": round(float(grp["gender_any_pct"].mean()), 3),
            "video_se_gender_hostility_pct": round(float(grp["gender_any_pct"].std(ddof=1) / np.sqrt(len(grp))), 3),
            "video_mean_women_pct": round(float(grp["women_pct"].mean()), 3),
            "video_mean_men_pct": round(float(grp["men_pct"].mean()), 3),
            "video_mean_nongender_pct": round(float(grp["nongender_pct"].mean()), 3),
        })
    df_gg = pd.DataFrame(gg_rows)
    df_gg.to_csv(OUT_DIR / "fig3_rq3a_gender_generalization_means.csv", index=False, encoding="utf-8-sig")
    return df_mat, df_gg


def export_rq3b(v: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Exact same weighted binomial interaction model for BOTH interaction Wald chi2(3) AND narrative-specific ORs + 95% CIs!
    sub_a = v.dropna(subset=EMOTIONS + ["narrative_object", "gender_generalization", "video_format"]).copy()
    d_nar_a = pd.get_dummies(sub_a["narrative_object"].astype(int), prefix="narrative", drop_first=True).astype(float)

    or_rows_a = []
    test_rows_a = []

    outcomes = [
        ("n_women_any", "Anti-women hostility", "针对女性敌意"),
        ("n_men_any", "Anti-men hostility", "针对男性敌意"),
        ("n_gender_any", "Any gender hostility", "总体性别群体敌意"),
    ]

    for y_col, y_en, y_cn in outcomes:
        for emo in EMOTIONS:
            inter_n = d_nar_a.mul(sub_a[emo], axis=0).add_suffix(f"_x_{emo}")
            Xn_df = pd.concat([
                pd.Series(1.0, index=sub_a.index, name="Intercept"),
                sub_a[[emo, "log_duration", "log_likes", "log_comments"]].astype(float),
                d_nar_a,
                inter_n,
            ], axis=1)
            cols = list(Xn_df.columns)
            _, cov_n, b_n, fit_n = logit_cluster_or_fractional(
                sub_a[y_col].values, sub_a["n_det"].values, Xn_df.values, cols, fractional=False
            )
            w_n = wald_joint(b_n, cov_n, [cols.index(c) for c in inter_n.columns], df_resid=None)

            test_rows_a.append({
                "outcome": y_en,
                "outcome_cn": y_cn,
                "emotion": emo,
                "emotion_en": EMOTION_EN[emo],
                "emotion_cn": EMOTION_CN[emo],
                "moderator": "Narrative object",
                "wald_chi2": w_n["chi2"],
                "df": w_n["df"],
                "p": w_n["p"],
                "model_clusters_G": fit_n["clusters_G"],
                "model_observations_N": fit_n["observations_N"],
            })

            for nc in [1, 2, 3, 4]:
                c = np.zeros(len(cols))
                c[cols.index(emo)] = 1.0
                if nc in [2, 3, 4]:
                    c[cols.index(f"narrative_{nc}_x_{emo}")] = 1.0
                est = float(c @ b_n)
                se = float(np.sqrt(c @ cov_n @ c))
                z = est / se
                pval = float(2.0 * stats.norm.sf(abs(z)))
                nar_sub = sub_a[sub_a["narrative_object"].astype(int) == nc]
                nd = int(nar_sub["n_det"].sum())
                ny = int(nar_sub[y_col].sum())
                or_rows_a.append({
                    "outcome": y_en,
                    "outcome_cn": y_cn,
                    "emotion": emo,
                    "emotion_en": EMOTION_EN[emo],
                    "emotion_cn": EMOTION_CN[emo],
                    "narrative_code": nc,
                    "narrative_en": NARRATIVE_EN[nc],
                    "narrative_cn": NARRATIVE_CN[nc],
                    "n_videos": int(len(nar_sub)),
                    "n_det_comments": nd,
                    "n_target_hostile_comments": ny,
                    "pooled_target_hostility_pct": round(100.0 * ny / nd, 3),
                    "coef_log_odds": round(est, 6),
                    "se_cluster_robust": round(se, 6),
                    "OR": round(float(np.exp(est)), 4),
                    "OR_ci95_low": round(float(np.exp(est - 1.96 * se)), 4),
                    "OR_ci95_high": round(float(np.exp(est + 1.96 * se)), 4),
                    "z": round(z, 4),
                    "p": pval,
                    "omnibus_wald_chi2": w_n["chi2"],
                    "omnibus_df": w_n["df"],
                    "omnibus_p": w_n["p"],
                    "model_clusters_G": fit_n["clusters_G"],
                    "model_observations_N": fit_n["observations_N"],
                })

    df_or_a = pd.DataFrame(or_rows_a)
    df_test_a = pd.DataFrame(test_rows_a)
    df_or_a.to_csv(OUT_DIR / "fig4_rq3b_emotion_by_narrative_or.csv", index=False, encoding="utf-8-sig")
    df_test_a.to_csv(OUT_DIR / "fig4_rq3b_interaction_tests.csv", index=False, encoding="utf-8-sig")

    # Robustness: Full M3 controls (all 4 emotions + video hostility + gender generalization + format + context + narrative + emo x narrative)
    sub_b = v.dropna(subset=EMOTIONS + ["narrative_object", "video_hostility", "gender_generalization", "content_context", "video_format"]).copy()
    d_nar_b = pd.get_dummies(sub_b["narrative_object"].astype(int), prefix="narrative", drop_first=True).astype(float)
    X_m3_b, names_m3_b = design_matrix(sub_b, EMOTIONS, controls=True, context_fe=True)
    X_m3_nar_df = pd.concat([pd.DataFrame(X_m3_b, columns=names_m3_b, index=sub_b.index), d_nar_b], axis=1)

    or_rows_b = []
    for y_col, y_en, y_cn in outcomes:
        for emo in EMOTIONS:
            inter_n = d_nar_b.mul(sub_b[emo], axis=0).add_suffix(f"_x_{emo}")
            Xn_df = pd.concat([X_m3_nar_df, inter_n], axis=1)
            cols = list(Xn_df.columns)
            _, cov_n, b_n, fit_n = logit_cluster_or_fractional(
                sub_b[y_col].values, sub_b["n_det"].values, Xn_df.values, cols, fractional=False
            )
            w_n = wald_joint(b_n, cov_n, [cols.index(c) for c in inter_n.columns], df_resid=None)
            for nc in [1, 2, 3, 4]:
                c = np.zeros(len(cols))
                c[cols.index(emo)] = 1.0
                if nc in [2, 3, 4]:
                    c[cols.index(f"narrative_{nc}_x_{emo}")] = 1.0
                est = float(c @ b_n)
                se = float(np.sqrt(c @ cov_n @ c))
                z = est / se
                pval = float(2.0 * stats.norm.sf(abs(z)))
                or_rows_b.append({
                    "outcome": y_en,
                    "outcome_cn": y_cn,
                    "emotion": emo,
                    "emotion_en": EMOTION_EN[emo],
                    "narrative_code": nc,
                    "narrative_en": NARRATIVE_EN[nc],
                    "narrative_cn": NARRATIVE_CN[nc],
                    "OR": round(float(np.exp(est)), 4),
                    "OR_ci95_low": round(float(np.exp(est - 1.96 * se)), 4),
                    "OR_ci95_high": round(float(np.exp(est + 1.96 * se)), 4),
                    "z": round(z, 4),
                    "p": pval,
                    "omnibus_wald_chi2": w_n["chi2"],
                    "omnibus_df": w_n["df"],
                    "omnibus_p": w_n["p"],
                    "model_clusters_G": fit_n["clusters_G"],
                    "model_observations_N": fit_n["observations_N"],
                })
    df_or_b = pd.DataFrame(or_rows_b)
    df_or_b.to_csv(OUT_DIR / "fig4_rq3b_full_controls_robustness_or.csv", index=False, encoding="utf-8-sig")
    return df_or_a, df_test_a, df_or_b


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v, cdf, audit = load_merged_dataset()
    t1 = export_table1(v, cdf, audit)
    f1a, f1b = export_rq1(v)
    f2_or, f2_pred = export_rq2(v)
    f3_mat, f3_gg = export_rq3a(v, cdf)
    f4_or, f4_test, f4_rob = export_rq3b(v)
    print(f"Exported all datasets to {OUT_DIR}:")
    print(f"  table1_sample_descriptives.csv ({len(t1)} rows)")
    print(f"  fig1a_rq1_emotion_intensity_means.csv ({len(f1a)} rows)")
    print(f"  fig1b_rq1_controlled_logit_m3_overall.csv ({len(f1b)} rows)")
    print(f"  fig2_rq2_weighted_interaction_context_or.csv ({len(f2_or)} rows)")
    print(f"  fig2_rq2_sadness_context_adjusted_predictions.csv ({len(f2_pred)} rows)")
    print(f"  fig3_rq3a_context_target_matrix.csv ({len(f3_mat)} rows)")
    print(f"  fig3_rq3a_gender_generalization_means.csv ({len(f3_gg)} rows)")
    print(f"  fig4_rq3b_emotion_by_narrative_or.csv ({len(f4_or)} rows)")
    print(f"  fig4_rq3b_interaction_tests.csv ({len(f4_test)} rows)")
    print(f"  fig4_rq3b_full_controls_robustness_or.csv ({len(f4_rob)} rows)")


if __name__ == "__main__":
    main()
