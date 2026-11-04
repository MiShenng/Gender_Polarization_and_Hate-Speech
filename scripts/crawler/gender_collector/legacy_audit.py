from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
import uuid

from .parsing import search_items
from .sampling import atomic_json
from .storage import now


ANOMALY_TERMS = ("圆周率", "抖音号", "手机号找到", "证监会重罚", "崩坏星穹铁道", "光遇我的世界", "农电", "专硕")


def audit_legacy_search(store, batch_id):
    path = store.root / "raw" / batch_id / "responses.jsonl"
    if not path.is_file():
        raise ValueError("该批次没有原始响应文件")
    observations = defaultdict(list)
    search_responses = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("kind") != "search" or not isinstance(event.get("payload"), dict):
                continue
            search_responses += 1
            cursor = event.get("params", {}).get("offset", event.get("params", {}).get("cursor", "0"))
            source_rows = event["payload"].get("data") or []
            for rank, item in search_items(event["payload"]):
                key = (event.get("search_run_id"), str(cursor), rank, str(item["aweme_id"]))
                observations[key].append({"response_observation_id": event.get("observation_id"),
                                          "response_query": event.get("params", {}).get("keyword"),
                                          "response_status": event.get("status"),
                                          "response_collected_at": event.get("collected_at"),
                                          "desc_raw": item.get("desc"),
                                          "search_row_type": source_rows[rank - 1].get("type") if rank <= len(source_rows) else None})
    hits = [h for h in store.rows("search_hits") if h.get("batch_id") == batch_id]
    rows = []
    for hit in hits:
        key = (hit.get("search_run_id"), str(hit.get("request_cursor", "0")),
               hit.get("retrieval_rank"), str(hit["video_id"]))
        matches = observations.get(key, [])
        obs = matches[0] if len(matches) == 1 else {}
        desc = obs.get("desc_raw") or (store.get("posts", hit["video_id"]) or {}).get("desc_raw") or ""
        flags = [term for term in ANOMALY_TERMS if term in desc]
        rows.append({"video_id": hit["video_id"], "search_run_id": hit.get("search_run_id"),
                     "hit_id": hit["hit_id"], "source_group": hit.get("group"),
                     "keyword": hit.get("keyword"), "page_number": hit.get("page_number"),
                     "request_cursor": hit.get("request_cursor"), "retrieval_rank": hit.get("retrieval_rank"),
                     "matching_raw_response_count": len(matches),
                     "response_observation_id": obs.get("response_observation_id"),
                     "response_query": obs.get("response_query"),
                     "response_query_matches_keyword": obs.get("response_query") == hit.get("keyword") if obs else None,
                     "response_status": obs.get("response_status"),
                     "search_row_type": obs.get("search_row_type"),
                     "response_collected_at": obs.get("response_collected_at"),
                     "request_event_available": False, "navigation_event_available": False,
                     "desc_raw": desc, "title_anomaly_flags_for_review": ";".join(flags),
                     "semantic_relevance_confirmed": False})
    suffix = uuid.uuid4().hex[:8]
    target = store.root / "annotations" / f"{batch_id}_legacy_search_provenance_{suffix}.csv"
    with target.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["video_id"])
        writer.writeheader()
        writer.writerows(rows)
    anomalies = target.with_name(target.stem + "_title_flags.csv")
    with anomalies.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["video_id"])
        writer.writeheader()
        writer.writerows(row for row in rows if row["title_anomaly_flags_for_review"])
    summary = {"batch_id": batch_id, "generated_at": now(), "raw_search_responses": search_responses,
               "search_hits": len(hits),
               "unique_raw_response_match": sum(r["matching_raw_response_count"] == 1 for r in rows),
               "response_query_mismatch": sum(r["response_query_matches_keyword"] is False for r in rows),
               "search_row_types": dict(Counter(str(r["search_row_type"]) for r in rows)),
               "title_flag_csv": str(anomalies),
               "manual_review_title_flags": dict(Counter(flag for r in rows for flag in r["title_anomaly_flags_for_review"].split(";") if flag)),
               "limit": "旧版只保存响应 URL 查询字段与当前 run_id，未独立保存请求启动和导航事件；无法判定平台为何返回偏题结果。"}
    atomic_json(store.root / "annotations" / f"{batch_id}_legacy_search_provenance_summary_{suffix}.json", summary)
    return target, summary
