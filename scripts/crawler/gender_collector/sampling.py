from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
from pathlib import Path

from .storage import now


def atomic_json(path: Path, value):
    import os
    import uuid
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def choose(store, batch_id, size=None):
    batch = store.batch(batch_id)
    if store.candidates(batch_id):
        raise ValueError("此批次已抽样；续跑请使用 crawl/resume")
    groups = list(store.config["keywords"]["main"])
    required = [w for _, _, w in store.config.terms if batch["mode"] != "validation" or w in batch.get("validation_terms", [])]
    incomplete = [w for w in required if (store.checkpoint_get(batch_id, "search:" + w) or {}).get("status") != "done"]
    if incomplete:
        raise ValueError("检索尚未完整结束；不可抽样：" + ",".join(incomplete[:5]))
    hits = [h for h in store.rows("search_hits") if h["batch_id"] == batch_id]
    main = defaultdict(set)
    supp = set()
    for hit in hits:
        if hit["source"] == "main":
            main[hit["video_id"]].add(hit["group"])
        else:
            supp.add(hit["video_id"])
    start, end = store.config["published_from_utc"], store.config["published_before_utc"]
    eligible = {}
    unknown_time = []
    for video_id, memberships in main.items():
        posted = (store.get("posts", video_id) or {}).get("published_at_utc")
        if start and (posted is None or not (start <= posted < end)):
            if posted is None:
                unknown_time.append(video_id)
            continue
        eligible[video_id] = memberships
    primary = {video_id: next(g for g in groups if g in memberships)
               for video_id, memberships in eligible.items()}
    queues = defaultdict(list)
    for video_id, group in primary.items():
        queues[group].append(video_id)
    seed = store.config["seed"]
    rng = random.Random(seed)
    for group in groups:
        queues[group].sort()
        rng.shuffle(queues[group])
    target = min(size or store.config["sample_size"], len(eligible))
    selected = []
    while len(selected) < target and any(queues.values()):
        for group in groups:
            if queues[group] and len(selected) < target:
                selected.append((queues[group].pop(), group))
    for video_id, group in selected:
        store.select(batch_id, video_id, group)
    reserve = [{"video_id": video_id, "assigned_group": group}
               for group in groups for video_id in reversed(queues[group])]
    unique_supp = sorted(supp - set(main))
    rng.shuffle(unique_supp)
    review_supp = unique_supp[:store.config["supplementary_review_size"]]
    manifest = {
        "batch_id": batch_id, "created_at": now(), "seed": seed,
        "method": "main-only stratified round-robin; primary group is first matching main group in config order; seeded shuffle within primary groups; no comment-derived criteria",
        "requested": size or store.config["sample_size"], "selected": len(selected),
        "main_unique_candidates": len(main), "main_window_eligible": len(eligible),
        "unknown_publish_time_excluded_when_window_set": len(unknown_time),
        "group_counts": dict(Counter(group for _, group in selected)),
        "selected_video_ids": [video_id for video_id, _ in selected],
        "reserve_order": reserve,
        "supplementary_unique_candidates": len(unique_supp),
        "supplementary_review_ids": review_supp,
        "relevance_status": "pending",
    }
    target_path = store.root / "manifests" / f"{batch_id}_sample.json"
    atomic_json(target_path, manifest)
    queue_path = store.root / "annotations" / f"{batch_id}_review.csv"
    with queue_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "assigned_group", "matched_main_groups", "matched_keywords", "review_status", "reason", "reviewer_code", "reviewed_at"])
        writer.writeheader()
        for video_id, group in selected:
            related = [h for h in hits if h["video_id"] == video_id]
            writer.writerow({"video_id": video_id, "assigned_group": group,
                             "matched_main_groups": ";".join(sorted(eligible[video_id])),
                             "matched_keywords": ";".join(sorted({h["keyword"] for h in related})),
                             "review_status": "pending"})
    supp_path = store.root / "annotations" / f"{batch_id}_supplementary_review.csv"
    with supp_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "matched_keywords", "review_status"])
        writer.writeheader()
        for video_id in review_supp:
            writer.writerow({"video_id": video_id,
                             "matched_keywords": ";".join(sorted({h["keyword"] for h in hits if h["video_id"] == video_id})),
                             "review_status": "pending"})
    return manifest
