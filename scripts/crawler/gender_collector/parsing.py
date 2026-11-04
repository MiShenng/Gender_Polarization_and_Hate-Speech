from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any


class ParseError(ValueError):
    pass


def identifier(value: Any) -> str | None:
    if value is None or value == "" or value == 0 or value == "0":
        return None
    if isinstance(value, float) or isinstance(value, (dict, list, bool)):
        raise ParseError("invalid identifier type; refusing lossy IDs")
    return str(value)


def timestamp(value: Any) -> dict:
    result = {"published_at_raw": value, "published_at_utc": None,
              "published_at_timezone": "UTC", "time_status": "missing"}
    if value in (None, "", 0, "0"):
        return result
    try:
        epoch = float(value)
        if epoch > 10_000_000_000:
            epoch /= 1000
        result.update(published_at_utc=datetime.fromtimestamp(epoch, timezone.utc).isoformat(), time_status="epoch")
    except (ValueError, TypeError, OverflowError, OSError):
        result["time_status"] = "unparsed"
    return result


def search_items(payload: dict) -> list[tuple[int, dict]]:
    rows = payload.get("data", payload.get("aweme_list"))
    if not isinstance(rows, list):
        raise ParseError("search list absent or changed")
    result = []
    for position, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ParseError("search item is not an object")
        item = row.get("aweme_info", row)
        if isinstance(item, dict) and item.get("aweme_id"):
            result.append((position, item))
        elif row.get("aweme_mix_info"):
            mix = row["aweme_mix_info"].get("mix_items", [])
            for child in mix:
                item = child.get("aweme_info", child)
                if item.get("aweme_id"):
                    result.append((position, item))
    return result


def post(item: dict, anonymous) -> dict:
    video_id = identifier(item.get("aweme_id"))
    if video_id is None:
        raise ParseError("video has no aweme_id")
    author = item.get("author") or {}
    user_id = identifier(author.get("sec_uid") or author.get("uid"))
    video = item.get("video") or {}
    desc = item.get("desc")
    duration = video.get("duration", item.get("duration"))
    return {"platform": "douyin", "video_id": video_id, "post_id": video_id,
            "url": f"https://www.douyin.com/video/{video_id}",
            "canonical_url": f"https://www.douyin.com/video/{video_id}",
            "share_url_raw": item.get("share_url"), "title": desc, "description": desc,
            "desc_raw": desc, "title_source": "platform_desc_not_independent_title",
            "hashtags": [x.get("hashtag_name") for x in (item.get("text_extra") or []) if x.get("hashtag_name")],
            **timestamp(item.get("create_time")),
            "duration_ms_raw": duration, "duration_seconds": duration / 1000 if isinstance(duration, (int, float)) else None,
            "visible_statistics": item.get("statistics") or {},
            "creator_id": anonymous(user_id), "creator_anon_id": anonymous(user_id),
            "creator_public": {k: author.get(k) for k in ("nickname", "signature", "follower_count", "following_count", "verification_type")},
            "availability_status": "available", "deletion_status":"not_reported",
            "platform_status_raw":item.get("status"), "media_status": "pending",
            "review_status": "pending", "missing_fields": [k for k,v in {"title":desc,"create_time":item.get("create_time"),"duration":duration,"creator_id":user_id}.items() if v is None]}


def comment(item: dict, video_id: str, anonymous, parent: str | None = None) -> dict:
    cid = identifier(item.get("cid"))
    if cid is None:
        raise ParseError("comment has no cid")
    user = item.get("user") or {}
    root = identifier(item.get("reply_id")) or parent
    text = item.get("text")
    time = timestamp(item.get("create_time"))
    return {"platform":"douyin", "comment_id":cid, "video_id":video_id, "post_id":video_id,
            "parent_comment_id":root, "thread_root_comment_id":root,
            "reply_to_comment_id":identifier(item.get("reply_to_reply_id")),
            "parent_relation_source":"response_reply_id" if identifier(item.get("reply_id")) else ("request_comment_id" if parent else "root"),
            "level":"reply" if root else "root", "is_top_level":not bool(root), "parent_id":root, "text_raw":text,
            "text_clean":None, "created_at_raw":time["published_at_raw"],
            "created_at_utc":time["published_at_utc"], "created_at_timezone":time["published_at_timezone"],
            "time_status":time["time_status"],
            "like_count":item.get("digg_count"), "reply_count":item.get("reply_comment_total"),
            "reply_count_visible":item.get("reply_comment_total"),
            "user_key":anonymous(identifier(user.get("sec_uid") or user.get("uid"))),
            "record_status":"observed" if text is not None else "text_missing",
            "deletion_status":"not_reported", "platform_status_raw":item.get("status"),
            "comment_images":item.get("image_list") or [],
            "missing_fields":[k for k,v in {"text":text,"create_time":item.get("create_time"),"user_id":user.get("sec_uid") or user.get("uid")}.items() if v is None]}


def media_sources(item: dict) -> list[dict]:
    video = item.get("video") or {}
    if not isinstance(video, dict):
        return []
    sources = []
    for key in ("play_addr", "play_addr_h264", "download_addr"):
        field = video.get(key)
        urls = field.get("url_list") if isinstance(field, dict) else None
        for url in urls if isinstance(urls, list) else []:
            if isinstance(url, str) and url.startswith("https://"):
                sources.append({"url":url, "kind":"video", "source_field":f"video.{key}"})
    cover = video.get("cover")
    cover_urls = cover.get("url_list") if isinstance(cover, dict) else None
    for url in cover_urls[:1] if isinstance(cover_urls, list) else []:
        sources.append({"url":url, "kind":"cover", "source_field":"video.cover"})
    return sources
