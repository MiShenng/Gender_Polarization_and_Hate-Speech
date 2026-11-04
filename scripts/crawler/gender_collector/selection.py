"""Validate a separately frozen collection selection without changing discovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def selected_video_ids(path: Path, batch_id: str, available_ids: set[str]) -> list[str]:
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(selection, dict):
        raise ValueError("采集筛选清单必须是 JSON 对象")
    batches = selection.get("batches")
    if selection.get("schema_version") != 1 or not isinstance(batches, dict) or batch_id not in batches:
        raise ValueError("采集筛选清单版本无效或缺少当前批次")
    seen = set()
    for ids in batches.values():
        if not isinstance(ids, list):
            raise ValueError("采集筛选批次必须是视频 ID 列表")
        for video_id in ids:
            if not isinstance(video_id, str) or not video_id.isascii() or not video_id.isdigit():
                raise ValueError("采集筛选清单含无效视频 ID")
            if video_id in seen:
                raise ValueError("采集筛选清单含批次内或跨批次重复视频 ID")
            seen.add(video_id)
    if not seen or selection.get("video_count") != len(seen):
        raise ValueError("采集筛选清单为空或总数不一致")
    ids = batches[batch_id]
    if not set(ids) <= available_ids:
        raise ValueError("采集筛选清单含原冻结发现队列之外的视频")
    return ids


def selection_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
