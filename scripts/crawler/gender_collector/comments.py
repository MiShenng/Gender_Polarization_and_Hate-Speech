from __future__ import annotations

import hashlib
import json
import time

from .browser import AccessBlocked, ManualVerificationNeeded
from .parsing import ParseError, comment


def checkpoint_complete(old, page_limit, unique_limit=None):
    if not old:
        return False
    if old.get("completeness") == "capped":
        if old.get("termination_reason") != "configured_unique_limit":
            return False
        previous = old.get("configured_unique_limit")
        return bool(unique_limit and previous and unique_limit <= previous)
    if old.get("completeness") == "truncated":
        previous_limit = old.get("configured_page_limit")
        return bool(page_limit and previous_limit and page_limit <= previous_limit)
    return old.get("status") == "done"


def ingest(store, batch_id, event, video_id, page_number):
    payload = event["payload"]
    if payload is None or payload.get("status_code", 0) != 0:
        raise ParseError("root comment response absent or unsuccessful")
    items = payload.get("comments")
    if items is None and payload.get("total") == 0 and payload.get("has_more") in (False, 0):
        items = []
    if not isinstance(items, list):
        raise ParseError("root comment list absent or changed")
    count = 0
    for rank, item in enumerate(items, 1):
        row = comment(item, video_id, store.anonymous)
        if not row["is_top_level"]:
            continue
        row.update(comment_key=f"douyin:{video_id}:{row['comment_id']}",
                   page_or_cursor=event["params"].get("cursor"), page_number=page_number,
                   retrieval_rank=rank, sort_mode="web_default_unverified",
                   source_run_id=batch_id,
                   source_response_observation_id=event.get("observation_id"),
                   source_response_collected_at=event.get("collected_at"))
        store.put("comments", batch_id, row)
        count += 1
    return count, payload.get("has_more"), payload.get("cursor")


async def collect(browser, video_id):
    if browser.config.profile == "pilot_v2":
        return await collect_v2(browser, video_id)
    store, batch_id = browser.store, browser.batch_id
    job = "comments:" + video_id
    old = store.checkpoint_get(batch_id, job)
    if checkpoint_complete(old, browser.config["comment_max_pages_per_video"]):
        return
    tab = browser.page.get_by_role("tab", name="评论", exact=True)
    if await tab.count() and await tab.first.is_visible():
        await tab.first.click()
    else:
        icon = browser.page.locator('[data-e2e="feed-comment-icon"]').first
        if await icon.count() and await icon.is_visible():
            await icon.click()
    await browser.pause()
    consumed = set()
    pages = 0
    visible = 0
    idle = 0
    root_end = False
    reason = "ui_stalled"
    while True:
        await browser.guard()
        await browser.flush()
        new = []
        for index, event in enumerate(browser.events):
            if index in consumed or event["kind"] != "comments":
                continue
            params = event["params"]
            if params.get("aweme_id", params.get("item_id")) != video_id:
                continue
            consumed.add(index)
            new.append(event)
        for event in new:
            pages += 1
            count, has_more, cursor = ingest(store, batch_id, event, video_id, pages)
            visible += count
            if has_more in (False, 0):
                root_end = True
            store.checkpoint(batch_id, job, "running", pages_observed=pages,
                             visible_on_this_attempt=visible, next_cursor=cursor)
        idle = 0 if new else idle + 1
        limit = browser.config["comment_max_pages_per_video"]
        if limit and pages >= limit:
            reason = "configured_page_limit"
            break
        if root_end:
            reason = "platform_root_end"
            break
        pane = browser.page.locator('[data-e2e="comment-list"]').first
        if not await pane.count():
            closed = browser.page.get_by_text("评论已关闭", exact=False)
            reason = "comments_closed" if await closed.count() and await closed.first.is_visible() else "comment_panel_unavailable"
            break
        await pane.hover()
        await browser.page.mouse.wheel(0, 1000)
        await browser.pause()
        if idle >= browser.config["idle_rounds"]:
            reason = "ui_stalled"
            break
    total = sum(c["video_id"] == video_id for c in store.rows("comments"))
    post = store.get("posts", video_id) or {}
    platform_count = (post.get("visible_statistics") or {}).get("comment_count")
    if reason == "comments_closed":
        completeness = "closed"
    elif reason == "platform_root_end" and total == 0 and platform_count == 0:
        completeness = "true_no_comments_at_snapshot"
    elif reason == "platform_root_end":
        completeness = "page_end_overall_unknown"
    elif reason == "configured_page_limit":
        completeness = "truncated"
    else:
        completeness = "request_or_ui_failure"
    scope = {"video_id": video_id, "pages_observed": pages,
             "top_level_visible": total, "sort_mode": "web_default_unverified",
             "termination_reason": reason, "completeness": completeness,
             "configured_page_limit": limit,
             "claimed_all_comments": False}
    store.append("comment_scopes", batch_id, scope)
    terminal = reason in ("platform_root_end", "configured_page_limit", "comments_closed")
    store.checkpoint(batch_id, job, "done" if terminal else "partial", **scope)
    if not terminal:
        store.failure(batch_id, "comments", reason, video_id)


def ingest_v2(store, batch_id, event, video_id, page_number, seen_ids, pinned_policy):
    payload = event.get("payload")
    if not isinstance(payload, dict) or event.get("status") not in (None, 200) or payload.get("status_code", 0) != 0:
        raise ParseError("root comment response absent or unsuccessful")
    items = payload.get("comments")
    if items is None and payload.get("total") == 0 and payload.get("has_more") in (False, 0):
        items = []
    if not isinstance(items, list):
        raise ParseError("root comment list absent or changed")
    new_rows = []
    new_ids = set()
    valid = 0
    skipped_pinned = 0
    ids = []
    for rank, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ParseError("root comment row is not an object")
        item_video = item.get("aweme_id")
        if item_video is not None and str(item_video) != video_id:
            raise ParseError("root comment belongs to another video")
        row = comment(item, video_id, store.anonymous)
        if not row["is_top_level"]:
            continue
        if pinned_policy == "exclude" and (item.get("stick_position") or 0) > 0:
            skipped_pinned += 1
            continue
        valid += 1
        ids.append(row["comment_id"])
        if row["comment_id"] in seen_ids or row["comment_id"] in new_ids:
            continue
        row.update(comment_key=f"douyin:{video_id}:{row['comment_id']}",
                   page_or_cursor=event["params"].get("cursor"), page_number=page_number,
                   retrieval_rank=rank, sort_mode="unknown", source_run_id=batch_id,
                   snapshot_id=batch_id, stick_position=item.get("stick_position"),
                   source_response_observation_id=event.get("observation_id"),
                   source_response_collected_at=event.get("collected_at"))
        new_rows.append(row)
        new_ids.add(row["comment_id"])
    store.put_many("comments", batch_id, new_rows)
    seen_ids.update(row["comment_id"] for row in new_rows)
    signature = hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()
    page = {"video_id": video_id, "page_number": page_number,
            "request_cursor": event["params"].get("cursor"), "response_cursor": payload.get("cursor"),
            "response_observation_id": event.get("observation_id"),
            "request_observation_id": event.get("request_observation_id"),
            "has_more": payload.get("has_more"), "raw_count": len(items),
            "valid_top_level_count": valid, "new_unique_count": len(new_rows),
            "skipped_pinned_count": skipped_pinned, "ids_signature": signature,
            "reported_total_including_possible_replies": payload.get("total")}
    store.append("comment_pages", batch_id, page)
    return page


async def scroll_comment_pane(browser, pane):
    scrolled = await pane.evaluate("""element => {
        let current = element;
        while (current) {
            const style = getComputedStyle(current);
            if (current.scrollHeight > current.clientHeight + 50 &&
                (style.overflowY === 'auto' || style.overflowY === 'scroll')) {
                current.scrollTop = current.scrollHeight;
                return true;
            }
            current = current.parentElement;
        }
        return false;
    }""")
    if not scrolled:
        await pane.hover()
        await browser.page.mouse.wheel(0, 1000)


async def collect_v2(browser, video_id):
    store, batch_id = browser.store, browser.batch_id
    job = "comments:" + video_id
    limit = browser.config["comment_max_unique_per_video"]
    page_limit = browser.config["comment_max_pages_per_video"]
    old = store.checkpoint_get(batch_id, job)
    if checkpoint_complete(old, page_limit, limit):
        return
    if getattr(browser, "comment_only", False):
        await browser.page.add_style_tag(content=(
            '[data-e2e="comment-item"] {'
            'content-visibility: auto; contain-intrinsic-size: auto 80px;}'
        ))
    seen_ids = store.comment_ids(batch_id, video_id)
    tab = browser.page.get_by_role("tab", name="评论", exact=True)
    if await tab.count() and await tab.first.is_visible():
        await tab.first.click()
    else:
        icon = browser.page.locator('[data-e2e="feed-comment-icon"]').first
        if await icon.count() and await icon.is_visible():
            await icon.click()
    await browser.pause()
    cursors = set()
    page_signatures = set()
    pages = 0
    idle = 0
    reason = "ui_stalled"
    observed_zero = False
    service_error_retried = False
    while True:
        if getattr(browser, "deadline", None) and time.monotonic() >= browser.deadline:
            reason = "runtime_budget"
            break
        await browser.guard()
        await browser.flush()
        events, browser.events = browser.events, []
        new = []
        for event in events:
            if event.get("kind") != "comments":
                continue
            params = event.get("params", {})
            if params.get("aweme_id", params.get("item_id")) != video_id:
                continue
            new.append(event)
        retry_requested = False
        for event_index, event in enumerate(new):
            if event.get("payload") is None:
                login_gate = browser.page.get_by_text("登录后可查看更多评论", exact=False)
                if await login_gate.count() and await login_gate.first.is_visible():
                    reason = "login_required"
                    break
                if not service_error_retried and await browser.retry_comment_service_error(video_id):
                    service_error_retried = True
                    retry_requested = True
                    browser.events[0:0] = new[event_index + 1:]
                    break
            request_cursor = event["params"].get("cursor")
            if request_cursor in cursors:
                reason = "cursor_cycle"
                break
            cursors.add(request_cursor)
            pages += 1
            page = ingest_v2(store, batch_id, event, video_id, pages, seen_ids,
                             browser.config["comment_pinned_policy"])
            if page["ids_signature"] in page_signatures and page["raw_count"]:
                reason = "repeated_page"
                break
            page_signatures.add(page["ids_signature"])
            observed_zero = bool(page["raw_count"] == 0 and page["reported_total_including_possible_replies"] == 0)
            store.checkpoint(batch_id, job, "running", pages_observed=pages,
                             unique_top_level=len(seen_ids), next_cursor=page["response_cursor"])
            if limit and len(seen_ids) >= limit:
                reason = "configured_unique_limit"
                break
            if page_limit and pages >= page_limit:
                reason = "configured_page_limit"
                break
            if page["has_more"] in (False, 0):
                reason = "platform_root_end"
                break
            if not page["raw_count"]:
                reason = "empty_page_with_more"
                break
            if page["response_cursor"] is not None and str(page["response_cursor"]) == str(request_cursor):
                reason = "cursor_not_advanced"
                break
        if retry_requested:
            await browser.pause()
            continue
        if new and reason != "ui_stalled":
            break
        login_gate = browser.page.get_by_text("登录后可查看更多评论", exact=False)
        if await login_gate.count() and await login_gate.first.is_visible():
            reason = "login_required"
            break
        idle = 0 if new else idle + 1
        pane = browser.page.locator('[data-e2e="comment-list"]').first
        if not await pane.count():
            closed = browser.page.get_by_text("评论已关闭", exact=False)
            reason = "comments_closed" if await closed.count() and await closed.first.is_visible() else "comment_panel_unavailable"
            break
        await scroll_comment_pane(browser, pane)
        await browser.pause()
        if idle >= browser.config["idle_rounds"]:
            break
    completeness = ("observed_end_overall_unknown" if reason == "platform_root_end" else
                    "capped" if reason in ("configured_unique_limit", "configured_page_limit", "runtime_budget") else
                    "blocked" if reason in ("comments_closed", "login_required") else
                    "failed" if reason in ("ui_stalled", "comment_panel_unavailable") else "unknown")
    scope = {"video_id": video_id, "pages_observed": pages,
             "top_level_visible": len(seen_ids), "sort_mode": "unknown",
             "termination_reason": reason, "completeness": completeness,
             "configured_page_limit": page_limit, "configured_unique_limit": limit,
             "pinned_policy": browser.config["comment_pinned_policy"],
             "observed_zero": observed_zero, "claimed_all_comments": False,
             "snapshot_id": batch_id}
    store.append("comment_scopes", batch_id, scope)
    terminal = reason in ("platform_root_end", "configured_unique_limit", "configured_page_limit", "comments_closed")
    store.checkpoint(batch_id, job, "done" if terminal else "partial", **scope)
    if not terminal:
        if reason == "comment_panel_unavailable":
            await browser.record_comment_ui_failure(video_id, reason)
        store.failure(batch_id, "comments", reason, video_id)
    if reason == "login_required":
        if getattr(browser, "manual_verification", False):
            raise ManualVerificationNeeded(reason, browser.page.url)
        raise AccessBlocked(reason)
