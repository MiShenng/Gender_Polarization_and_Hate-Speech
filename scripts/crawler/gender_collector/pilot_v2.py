from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import uuid

from .sampling import atomic_json
from .storage import now


DRAFT = {"include", "exclude", "uncertain"}
REVIEW = DRAFT | {"pending"}
BASIS = {"metadata_only", "metadata_asr", "metadata_asr_visual", "human_video"}


def batch_hits(store, batch_id):
    return [h for h in store.rows("search_hits") if h.get("batch_id") == batch_id]


def export_review_template(store, batch_id):
    hits = batch_hits(store, batch_id)
    by_video = defaultdict(list)
    for hit in hits:
        by_video[hit["video_id"]].append(hit)
    selected = {c["video_id"] for c in store.candidates(batch_id)}
    if selected:
        by_video = {video_id: by_video[video_id] for video_id in selected}
    fields = ["video_id", "desc_raw", "canonical_url", "published_at_utc", "matched_keywords",
              "source_groups", "provenance_statuses", "content_topics", "relevance_draft",
              "relevance_review", "relevance_basis", "reason", "evidence", "draft_model",
              "human_reviewer", "annotation_version", "annotated_at_utc", "reviewed_at_utc"]
    target = store.root / "annotations" / f"{batch_id}_relevance_template_{uuid.uuid4().hex[:8]}.csv"
    with target.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for video_id in sorted(by_video):
            post = store.get("posts", video_id) or {}
            matches = by_video[video_id]
            writer.writerow({"video_id": video_id, "desc_raw": post.get("desc_raw", post.get("description")),
                             "canonical_url": post.get("canonical_url"), "published_at_utc": post.get("published_at_utc"),
                             "matched_keywords": ";".join(sorted({h["keyword"] for h in matches})),
                             "source_groups": ";".join(sorted({h["group"] for h in matches})),
                             "provenance_statuses": ";".join(sorted({h.get("provenance_status", "legacy_unverified") for h in matches})),
                             "relevance_review": "pending", "annotation_version": "v2.1"})
    return target, len(by_video)


def import_review(store, batch_id, path):
    allowed_ids = {h["video_id"] for h in batch_hits(store, batch_id)}
    accepted = 0
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            video_id = str(row["video_id"])
            if video_id not in allowed_ids:
                raise ValueError(f"审阅表含非本批次视频: {video_id}")
            draft = row.get("relevance_draft") or None
            review = row.get("relevance_review") or "pending"
            basis = row.get("relevance_basis") or None
            if draft not in DRAFT | {None} or review not in REVIEW or basis not in BASIS | {None}:
                raise ValueError(f"无效的相关性取值: {video_id}")
            draft_model = row.get("draft_model") or row.get("reviewer_or_model")
            if draft and (not basis or not row.get("reason") or not draft_model):
                raise ValueError(f"初审意见缺少证据依据、理由或模型: {video_id}")
            if review != "pending" and (not basis or not row.get("reason") or not row.get("human_reviewer")):
                raise ValueError(f"人工审核缺少证据依据、理由或审核者: {video_id}")
            if not draft and review == "pending":
                continue
            version = row.get("annotation_version") or "v2.1"
            annotation = {"annotation_id": f"{batch_id}:{video_id}:{version}", "video_id": video_id,
                          "source_batch_id": batch_id, "relevance_draft": draft,
                          "relevance_review": review, "relevance_basis": basis,
                          "content_topics": [x for x in (row.get("content_topics") or "").split(";") if x],
                          "reason": row.get("reason"), "evidence": row.get("evidence"),
                          "draft_model": draft_model, "human_reviewer": row.get("human_reviewer"),
                          "annotation_version": version,
                          "annotated_at_utc": row.get("annotated_at_utc") or now(),
                          "reviewed_at_utc": row.get("reviewed_at_utc") if review != "pending" else None}
            store.put("relevance_annotations", batch_id, annotation)
            accepted += 1
    return accepted


def eligible_pool(store, batch_id):
    by_video = defaultdict(list)
    for hit in batch_hits(store, batch_id):
        if hit.get("source") == "main":
            by_video[hit["video_id"]].append(hit)
    annotations = {}
    for annotation in store.rows("relevance_annotations"):
        if annotation.get("source_batch_id") != batch_id:
            continue
        previous = annotations.get(annotation["video_id"])
        if previous is None or (annotation.get("annotated_at_utc") or annotation.get("collected_at") or "") > (
                previous.get("annotated_at_utc") or previous.get("collected_at") or ""):
            annotations[annotation["video_id"]] = annotation
    assets = defaultdict(list)
    for asset in store.rows("media_assets"):
        if asset.get("status") == "video_verified":
            assets[asset["video_id"]].append(asset)
    counts = Counter()
    eligible = {}
    for video_id, hits in by_video.items():
        post = store.get("posts", video_id) or {}
        published = post.get("published_at_utc")
        if not store.config.within_published_window(published):
            counts["outside_or_unknown_video_window"] += 1
            continue
        if not any(h.get("provenance_status") in ("request_verified", "navigation_only") for h in hits):
            counts["unverified_or_mismatch_provenance"] += 1
            continue
        annotation = annotations.get(video_id) or {}
        review = annotation.get("relevance_review", "pending")
        draft = annotation.get("relevance_draft")
        if review == "pending" and draft != "include" or review != "pending" and review != "include":
            counts[f"relevance_{review if review != 'pending' else draft or 'not_drafted'}"] += 1
            continue
        checkpoint = store.checkpoint_get(batch_id, "media:" + video_id) or {}
        valid = checkpoint.get("status") == "done" and any(
            (store.root / asset.get("relative_path", "")).is_file() and
            hashlib.sha256((store.root / asset["relative_path"]).read_bytes()).hexdigest() == asset.get("sha256")
            for asset in assets.get(video_id, []) if asset.get("relative_path"))
        if not valid:
            counts["media_not_verified_in_batch"] += 1
            continue
        eligible[video_id] = {"video_id": video_id, "content_topics": annotation.get("content_topics", []),
                              "matched_keywords": sorted({h["keyword"] for h in hits}),
                              "provenance_statuses": sorted({h.get("provenance_status") for h in hits}),
                              "review_status": review, "relevance_draft": draft,
                              "annotation_id": annotation.get("annotation_id")}
    return eligible, counts


def freeze_sample(store, batch_id, *, formal=False):
    if store.config.profile != "pilot_v2":
        raise ValueError("此抽样入口只适用于 pilot_v2")
    if formal and not store.config.values.get("formal_rule_frozen", False):
        raise ValueError("正式纳入规则尚未冻结；配置 formal_rule_frozen=true 后方可显式抽取")
    if store.candidates(batch_id):
        raise ValueError("批次已有冻结样本")
    batch = store.batch(batch_id)
    if formal and batch["mode"] != "exploration":
        raise ValueError("正式等概率抽样只能来自完整主词发现批次")
    required = (store.config["smoke_terms"] if batch["mode"] == "validation" else
                [word for words in store.config["keywords"]["main"].values() for word in words])
    incomplete = [word for word in required if (store.checkpoint_get(batch_id, "search:" + word) or {}).get("status") != "done"]
    if incomplete:
        raise ValueError("检索未完成，不能冻结样本：" + ",".join(incomplete[:6]))
    eligible, excluded = eligible_pool(store, batch_id)
    if formal:
        eligible = {video_id: row for video_id, row in eligible.items() if row["review_status"] == "include"}
    rng = random.Random(store.config["seed"])
    pool = sorted(eligible)
    rng.shuffle(pool)
    target = min(store.config["formal_sample_size"] if formal else store.config["sample_size"], len(pool))
    selected = []
    if formal:
        selected = pool[:target]
        method = "equal_probability_without_replacement_from_frozen_eligible_search_pool"
    else:
        uncovered = {topic for item in eligible.values() for topic in item["content_topics"]}
        while uncovered and len(selected) < target:
            candidates = [video_id for video_id in pool if video_id not in selected and
                          uncovered.intersection(eligible[video_id]["content_topics"])]
            if not candidates:
                break
            video_id = max(candidates, key=lambda v: len(uncovered.intersection(eligible[v]["content_topics"])))
            selected.append(video_id)
            uncovered.difference_update(eligible[video_id]["content_topics"])
        for video_id in pool:
            if len(selected) >= target:
                break
            if video_id not in selected:
                selected.append(video_id)
        method = "seeded_topic_coverage_then_seeded_pool_order; content_topics_from_annotations"
    for video_id in selected:
        store.select(batch_id, video_id, "formal_main" if formal else "provisional_main")
    manifest = {"batch_id": batch_id, "created_at": now(), "sample_source": "formal_main" if formal else "provisional_main",
                "requested": store.config["formal_sample_size"] if formal else store.config["sample_size"],
                "selected": len(selected), "eligible_pool_size": len(pool), "excluded_counts": dict(excluded),
                "seed": store.config["seed"], "method": method,
                "inclusion_probability": min(1.0, target / len(pool)) if formal and pool else None,
                "human_review_pending_count": sum(eligible[v]["review_status"] == "pending" for v in selected),
                "content_topic_counts": dict(Counter(t for v in selected for t in eligible[v]["content_topics"])),
                "selected_video_ids": selected,
                "reserve_order": [v for v in pool if v not in selected],
                "selected_rows": [eligible[v] for v in selected],
                "status": "frozen_provisional_not_human_confirmed" if not formal else "frozen_formal_pool_sample_requires_final_analysis_rule"}
    path = store.root / "manifests" / f"{batch_id}_{'formal' if formal else 'provisional'}_sample_{uuid.uuid4().hex[:8]}.json"
    atomic_json(path, manifest)
    return path, manifest
