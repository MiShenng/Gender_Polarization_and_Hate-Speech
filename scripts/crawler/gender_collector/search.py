from __future__ import annotations

import hashlib
import uuid
from urllib.parse import quote

from .browser import AccessBlocked
from .parsing import ParseError, search_items, post, media_sources
from .storage import now


async def discover(browser, source, group, keyword):
    if browser.config.profile == "pilot_v2":
        return await discover_v2(browser, source, group, keyword)
    store, batch_id = browser.store, browser.batch_id
    job = "search:" + keyword
    old = store.checkpoint_get(batch_id, job)
    if old and old["status"] == "done":
        return
    run_id = hashlib.sha256(f"{batch_id}:{keyword}".encode()).hexdigest()[:24]
    run = store.get("search_runs", run_id) or {
        "search_run_id": run_id, "platform": "douyin", "source": source,
        "group": group, "keyword": keyword, "started_at": now(),
        "sort_mode": "web_default_unverified", "login_state": "browser_profile_unverified",
        "pages": 0, "status": "running", "termination_reason": None,
        "search_depth_limit": browser.config["search_max_results_per_term"],
    }
    store.put("search_runs", batch_id, run)
    browser.search_run_id = run_id
    seen_pages = {}
    seen_hits = {h["hit_id"] for h in store.rows("search_hits") if h.get("search_run_id") == run_id}
    count = len(seen_hits)
    try:
        marker = len(browser.events)
        await browser.goto(f"https://www.douyin.com/search/{quote(keyword, safe='')}?type=video")
        events = await browser.wait_events("search", marker, lambda e: e["params"].get("keyword") == keyword)
        reason = "configured_page_limit"
        for ui_round in range(1, browser.config["search_max_pages_per_term"] + 1):
            if not events:
                reason = "no_search_response"
                break
            for event in events:
                payload = event["payload"]
                if payload is None or payload.get("status_code", 0) != 0:
                    raise ParseError("search response absent or unsuccessful")
                cursor = event["params"].get("offset", event["params"].get("cursor", "0"))
                page_key = (event.get("endpoint"), cursor)
                if page_key not in seen_pages:
                    seen_pages[page_key] = len(seen_pages) + 1
                page_number = seen_pages[page_key]
                for rank, item in search_items(payload):
                    video = post(item, store.anonymous)
                    video_id = video["video_id"]
                    hit_id = hashlib.sha256(f"{run_id}:{cursor}:{rank}:{video_id}".encode()).hexdigest()
                    if hit_id in seen_hits:
                        continue
                    if count >= browser.config["search_max_results_per_term"]:
                        break
                    if store.get("posts", video_id) is None:
                        video["media_sources"] = media_sources(item)
                        store.put("posts", batch_id, video)
                    store.put("search_hits", batch_id, {
                        "hit_id": hit_id, "search_run_id": run_id, "source": source,
                        "group": group, "keyword": keyword, "video_id": video_id,
                        "page_number": page_number, "ui_load_round": ui_round,
                        "request_cursor": cursor, "retrieval_rank": rank,
                        "sort_mode": "web_default_unverified", "search_url": browser.page.url,
                        "search_endpoint": event.get("endpoint"),
                        "observed_query": event["params"], "has_more": payload.get("has_more"),
                    })
                    seen_hits.add(hit_id)
                    count += 1
                run.update(pages=len(seen_pages), results_saved=count,
                           next_cursor=payload.get("cursor", payload.get("offset")),
                           has_more=payload.get("has_more"))
                store.put("search_runs", batch_id, run)
                store.checkpoint(batch_id, job, "running", page=page_number, results_saved=count)
                if count >= browser.config["search_max_results_per_term"]:
                    reason = "configured_result_limit"
                    break
            if reason == "configured_result_limit":
                break
            if events[-1]["payload"].get("has_more") in (False, 0):
                reason = "platform_has_more_false"
                break
            if ui_round < browser.config["search_max_pages_per_term"]:
                marker = len(browser.events)
                await browser.page.mouse.wheel(0, 1000)
                await browser.pause()
                events = await browser.wait_events("search", marker, lambda e: e["params"].get("keyword") == keyword)
        status = "failed" if reason == "no_search_response" else "done"
        run.update(status=status, termination_reason=reason, ended_at=now())
        store.put("search_runs", batch_id, run)
        store.checkpoint(batch_id, job, status, termination_reason=reason, results_saved=count)
        if status == "failed":
            store.failure(batch_id, "search", reason, search_run_id=run_id)
    except AccessBlocked as exc:
        run.update(status="blocked", termination_reason=str(exc), ended_at=now())
        store.put("search_runs", batch_id, run)
        store.checkpoint(batch_id, job, "blocked", termination_reason=str(exc), results_saved=count)
        raise
    finally:
        browser.search_run_id = None


async def discover_v2(browser, source, group, keyword):
    store, batch_id = browser.store, browser.batch_id
    job = "search:" + keyword
    if (store.checkpoint_get(batch_id, job) or {}).get("status") == "done":
        return
    run_id = hashlib.sha256(f"{batch_id}:{keyword}".encode()).hexdigest()[:24]
    session_id = uuid.uuid4().hex
    navigation_url = f"https://www.douyin.com/search/{quote(keyword, safe='')}?type=video"
    limit = (browser.config["smoke_max_results_per_term"] if store.batch(batch_id)["mode"] == "validation"
             else browser.config["search_max_results_per_term"])
    run = store.get("search_runs", run_id) or {
        "search_run_id": run_id, "platform": "douyin", "source": source, "group": group,
        "keyword": keyword, "query_version": browser.config["query_version"], "started_at": now(),
        "sort_mode": "unknown", "login_state": "browser_profile_unverified", "pages": 0,
        "status": "running", "search_depth_limit": limit}
    run.update(search_session_id=session_id, navigation_url=navigation_url, status="running")
    store.put("search_runs", batch_id, run)
    store.append("search_sessions", batch_id, {"search_session_id": session_id, "search_run_id": run_id,
                 "query": keyword, "query_version": browser.config["query_version"],
                 "navigation_url": navigation_url, "sort_mode": "unknown", "started_at": now()})
    browser.search_session = {"search_session_id": session_id, "search_run_id": run_id,
                              "query": keyword, "navigation_url": navigation_url}
    seen_hits = {h["hit_id"] for h in store.rows("search_hits") if h.get("search_run_id") == run_id}
    seen_videos = {h["video_id"] for h in store.rows("search_hits") if h.get("search_run_id") == run_id}
    seen_pages = set()
    rejected = set()
    reason = "configured_page_limit"
    page_limit = browser.config["search_max_pages_per_term"]
    no_response_rounds = 0
    try:
        marker = len(browser.events)
        await browser.goto(navigation_url)
        run["actual_navigation_url"] = browser.page.url
        run["login_state"] = await browser.login_state()
        store.put("search_runs", batch_id, run)
        ui_round = 1
        while not page_limit or ui_round <= page_limit:
            events = await browser.wait_events("search", marker,
                        lambda e: e.get("search_session_id") == session_id)
            if not events:
                if not page_limit and no_response_rounds < browser.config["idle_rounds"]:
                    no_response_rounds += 1
                    marker = len(browser.events)
                    await browser.page.mouse.wheel(0, 1000)
                    await browser.pause()
                    continue
                reason = "no_attributed_search_response"
                break
            no_response_rounds = 0
            accepted = []
            for event in events:
                provenance = event.get("provenance_status", "unverified")
                if provenance in ("request_verified", "navigation_only"):
                    accepted.append(event)
                elif event.get("observation_id") not in rejected:
                    store.append("search_rejections", batch_id, {
                        "search_session_id": session_id, "search_run_id": run_id,
                        "response_observation_id": event.get("observation_id"),
                        "provenance_status": provenance, "observed_query": event.get("params", {}).get("keyword")})
                    rejected.add(event.get("observation_id"))
            if not accepted:
                reason = "unverified_or_mismatched_responses"
                break
            new_pages = 0
            for event in accepted:
                payload = event.get("payload")
                if payload is None or event.get("status") != 200 or payload.get("status_code", 0) != 0:
                    raise ParseError("attributed search response absent or unsuccessful")
                cursor = event["params"].get("offset", event["params"].get("cursor", "0"))
                page_key = (event.get("endpoint"), cursor)
                if page_key in seen_pages:
                    continue
                seen_pages.add(page_key)
                new_pages += 1
                data = payload.get("data")
                if not isinstance(data, list):
                    raise ParseError("v2 search data list absent or changed")
                for rank, row in enumerate(data, 1):
                    if not isinstance(row, dict) or row.get("type") != 1 or not isinstance(row.get("aweme_info"), dict):
                        store.append("search_rejections", batch_id, {
                            "search_session_id": session_id, "search_run_id": run_id,
                            "response_observation_id": event.get("observation_id"),
                            "retrieval_rank": rank, "reason": "non_video_search_row"})
                        continue
                    item = row["aweme_info"]
                    video = post(item, store.anonymous)
                    video_id = video["video_id"]
                    if limit and len(seen_videos) >= limit and video_id not in seen_videos:
                        break
                    hit_id = hashlib.sha256(f"{run_id}:{cursor}:{rank}:{video_id}".encode()).hexdigest()
                    if hit_id in seen_hits:
                        continue
                    if store.get("posts", video_id) is None:
                        video["media_sources"] = media_sources(item)
                        store.put("posts", batch_id, video)
                    store.put("search_hits", batch_id, {
                        "hit_id": hit_id, "search_run_id": run_id, "search_session_id": session_id,
                        "query_version": browser.config["query_version"], "source": source,
                        "group": group, "keyword": keyword, "video_id": video_id,
                        "page_number": len(seen_pages), "ui_load_round": ui_round,
                        "request_cursor": cursor, "retrieval_rank": rank, "sort_mode": "unknown",
                        "search_url": run["actual_navigation_url"], "search_endpoint": event.get("endpoint"),
                        "request_observation_id": event.get("request_observation_id"),
                        "response_observation_id": event.get("observation_id"),
                        "provenance_status": event["provenance_status"],
                        "observed_query": event["params"], "has_more": payload.get("has_more")})
                    seen_hits.add(hit_id)
                    seen_videos.add(video_id)
                run.update(pages=len(seen_pages), results_saved=len(seen_videos),
                           next_cursor=payload.get("cursor", payload.get("offset")),
                           has_more=payload.get("has_more"))
                store.put("search_runs", batch_id, run)
                store.checkpoint(batch_id, job, "running", pages=len(seen_pages),
                                 unique_results=len(seen_videos))
                if limit and len(seen_videos) >= limit:
                    reason = "configured_unique_result_limit"
                    break
            if reason == "configured_unique_result_limit":
                break
            if accepted[-1]["payload"].get("has_more") in (False, 0, "0"):
                reason = "platform_has_more_false"
                break
            if new_pages == 0:
                reason = "repeated_search_page"
                break
            if page_limit and ui_round >= page_limit:
                break
            marker = len(browser.events)
            await browser.page.mouse.wheel(0, 1000)
            await browser.pause()
            ui_round += 1
        if not limit and reason == "platform_has_more_false" and not seen_videos:
            reason = "empty_search_results_unverified"
        status = "failed" if reason in ("no_attributed_search_response", "unverified_or_mismatched_responses",
                                        "repeated_search_page", "empty_search_results_unverified") else "done"
        run.update(status=status, termination_reason=reason, ended_at=now())
        store.put("search_runs", batch_id, run)
        store.checkpoint(batch_id, job, status, termination_reason=reason,
                         unique_results=len(seen_videos))
        if status == "failed":
            store.failure(batch_id, "search", reason, search_run_id=run_id)
    except AccessBlocked as exc:
        run.update(status="blocked", termination_reason=str(exc), ended_at=now())
        store.put("search_runs", batch_id, run)
        store.checkpoint(batch_id, job, "blocked", termination_reason=str(exc),
                         unique_results=len(seen_videos))
        raise
    finally:
        browser.search_session = None
