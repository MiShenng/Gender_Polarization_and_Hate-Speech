from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import uuid

from .sampling import atomic_json
from .storage import now, TABLES


def comments_for_batch(store, batch_id):
    path = store.root / "raw" / batch_id / "comments.jsonl"
    if not path.exists():
        return []
    latest = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            latest[row["comment_key"]] = row
    return list(latest.values())


def report(store, batch_id, verify_files=False):
    hits = [h for h in store.rows("search_hits") if h["batch_id"] == batch_id]
    candidates = store.candidates(batch_id)
    selected = {c["video_id"] for c in candidates}
    comments = [c for c in comments_for_batch(store, batch_id) if c["video_id"] in selected and c["is_top_level"]]
    count = Counter(c["video_id"] for c in comments)
    posts = {p["video_id"]: p for p in store.rows("posts")}
    assets = [a for a in store.rows("media_assets") if a["video_id"] in selected and a["kind"] == "video"]
    verified = set()
    checks = []
    for asset in assets:
        if asset["status"] != "video_verified":
            continue
        path = store.root / asset["relative_path"]
        good = path.is_file()
        if good and verify_files:
            good = hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]
        if good:
            verified.add(asset["video_id"])
        checks.append({"video_id": asset["video_id"], "valid": good})
    group_hits = Counter()
    for hit in hits:
        if hit["source"] == "main":
            group_hits[hit["group"]] += 1
    creator_counts = Counter(posts[v].get("creator_id") for v in selected if v in posts and posts[v].get("creator_id"))
    months = Counter((posts[v].get("published_at_utc") or "unknown")[:7] for v in selected if v in posts)
    missing = Counter(field for video_id in selected for field in posts.get(video_id, {}).get("missing_fields", []))
    review = {}
    annotations = {a["video_id"]: a for a in store.rows("relevance_annotations")
                   if a.get("source_batch_id") == batch_id}
    review_path = store.root / "annotations" / f"{batch_id}_review.csv"
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            review = {row["video_id"]: row["review_status"] for row in csv.DictReader(handle)}
    per_video = []
    for candidate in candidates:
        video_id = candidate["video_id"]
        related = [h for h in hits if h["video_id"] == video_id]
        annotation = annotations.get(video_id) or {}
        scope = store.checkpoint_get(batch_id, "comments:" + video_id) or {}
        completeness = scope.get("completeness")
        if completeness is None:
            reason = scope.get("termination_reason")
            if not scope:
                completeness = "not_attempted"
            elif scope.get("status") == "blocked":
                completeness = "access_blocked"
            elif reason == "ParseError":
                completeness = "parse_failure"
            elif scope.get("status") == "failed":
                completeness = "request_failure"
            else:
                completeness = "interrupted_unknown"
        failed_assets = [a for a in assets if a["video_id"] == video_id and a["status"] != "video_verified"]
        per_video.append({"video_id": video_id, "assigned_group": candidate["group_name"],
                          "search_sources": sorted({h["keyword"] for h in related}),
                          "search_hit_refs": [{"search_run_id": h.get("search_run_id"), "page_number": h.get("page_number"), "retrieval_rank": h.get("retrieval_rank")} for h in related],
                          "search_provenance_statuses": sorted({h.get("provenance_status", "legacy_unverified") for h in related}),
                          "content_topics": annotation.get("content_topics", []),
                          "relevance_draft": annotation.get("relevance_draft"),
                          "relevance_review": annotation.get("relevance_review", review.get(video_id, "pending")),
                          "relevance_basis": annotation.get("relevance_basis"),
                          "review_status": annotation.get("relevance_review", review.get(video_id, "pending")), "detail_status": (store.checkpoint_get(batch_id, "detail:" + video_id) or {}).get("status", "not_attempted"),
                          "media_status": "verified" if video_id in verified else (store.checkpoint_get(batch_id, "media:" + video_id) or {}).get("status", "not_attempted"),
                          "media_failure_reason": failed_assets[-1].get("verification_reason", failed_assets[-1].get("failure_reason")) if failed_assets else None,
                          "top_level_comments": count[video_id],
                          "comment_completeness": completeness,
                          "comment_stop_reason": scope.get("termination_reason"),
                          "comment_pages": scope.get("pages_observed"),
                          "comment_page_limit": scope.get("configured_page_limit"),
                          "comment_unique_limit": scope.get("configured_unique_limit")})
    failures = Counter()
    path = store.root / "raw" / batch_id / "failures.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            failures[row["stage"] + ":" + row["failure_type"]] += 1
    vals = [count[v] for v in selected]
    return {"batch_id": batch_id, "generated_at": now(), "batch_status": store.batch(batch_id)["status"],
            "candidate_unique_main": len({h["video_id"] for h in hits if h["source"] == "main"}),
            "candidate_unique_supplementary": len({h["video_id"] for h in hits if h["source"] == "supplementary"}),
            "selected_videos": len(selected), "media_verified": len(verified),
            "media_success_rate": len(verified) / len(selected) if selected else None,
            "top_level_comments": len(comments),
            "group_selected": dict(Counter(c["group_name"] for c in candidates)),
            "group_hit_observations": dict(group_hits),
            "creator_known_count": sum(creator_counts.values()),
            "creator_unique_count": len(creator_counts),
            "largest_creator_share": max(creator_counts.values()) / len(selected) if creator_counts and selected else None,
            "published_months": dict(sorted(months.items())),
            "unknown_published_at": sum(not posts.get(v, {}).get("published_at_utc") for v in selected),
            "missing_post_fields": dict(missing),
            "comment_count_median": median(vals) if vals else None,
            "comment_completeness_counts": dict(Counter(v["comment_completeness"] for v in per_video)),
            "failures": dict(failures), "media_file_checks": checks, "per_video": per_video,
            "sampling_limit": "logged-in web search, default ordering and possible personalization; not a platform probability sample"}


def write_report(store, batch_id, verify_files=False):
    result = report(store, batch_id, verify_files)
    path = store.root / "logs" / f"{batch_id}_audit_{uuid.uuid4().hex[:8]}.json"
    atomic_json(path, result)
    write_file_manifest(store, batch_id)
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_video", "media_file_checks")}, ensure_ascii=False, indent=2))
    print(f"审计：{path}")
    return path


def write_file_manifest(store, batch_id):
    paths = list((store.root / "raw" / batch_id).glob("*.jsonl"))
    for asset in store.rows("media_assets"):
        if asset.get("relative_path"):
            paths.append(store.root / asset["relative_path"])
    files = []
    for path in sorted(set(paths)):
        if not path.is_file() or path.name.startswith("._"):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        files.append({"path": str(path.relative_to(store.root)), "bytes": path.stat().st_size,
                      "sha256": digest.hexdigest()})
    target = store.root / "manifests" / f"{batch_id}_files_{uuid.uuid4().hex[:8]}.json"
    atomic_json(target, {"batch_id": batch_id, "generated_at": now(), "files": files})
    return target


def normalize(store, batch_id):
    target = store.root / "derived" / f"export_{batch_id}_{uuid.uuid4().hex[:8]}"
    temporary = target.with_name(target.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False, mode=0o700)
    hits = [h for h in store.rows("search_hits") if h["batch_id"] == batch_id]
    found = {h["video_id"] for h in hits}
    for table in TABLES:
        rows = comments_for_batch(store, batch_id) if table == "comments" else store.rows(table)
        if table in ("search_runs", "search_hits"):
            rows = [r for r in rows if r["batch_id"] == batch_id]
        else:
            rows = [r for r in rows if r["video_id"] in found]
        rows = [dict(row) for row in rows]
        if table == "posts":
            for row in rows:
                public = row.pop("creator_public", None) or {}
                row["creator_public_counts"] = {key: public.get(key) for key in ("follower_count", "following_count")}
                row.pop("share_url_raw", None)
                row.pop("media_sources", None)
        if table == "media_assets":
            for row in rows:
                row.pop("source_url", None)
        if table == "comments":
            rows = [r for r in rows if r["is_top_level"]]
            text_counts = Counter(row.get("text_raw") for row in rows if row.get("text_raw") is not None)
            for row in rows:
                images = row.pop("comment_images", None) or []
                row["comment_image_count"] = len(images)
                text_value = row.get("text_raw")
                row["duplicate_text_group"] = (hashlib.sha256(text_value.encode()).hexdigest()[:16]
                                               if text_value is not None and text_counts[text_value] > 1 else None)
                row["duplicate_text_group_size"] = text_counts[text_value] if text_value is not None else None
                if "created_at_raw" not in row and "published_at_raw" in row:
                    row["created_at_raw"] = row.pop("published_at_raw")
                    row["created_at_utc"] = row.pop("published_at_utc", None)
                    row["created_at_timezone"] = row.pop("published_at_timezone", "UTC")
        with (temporary / f"{table}.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if rows:
            fields = sorted({key for row in rows for key in row})
            with (temporary / f"{table}.csv").open("x", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)
    with (temporary / "per_video.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        rows = report(store, batch_id)["per_video"]
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows({**row, "search_sources": ";".join(row["search_sources"]),
                          "search_hit_refs": json.dumps(row["search_hit_refs"], ensure_ascii=False),
                          "search_provenance_statuses": ";".join(row["search_provenance_statuses"]),
                          "content_topics": ";".join(row["content_topics"])} for row in rows)
    temporary.replace(target)
    return target
