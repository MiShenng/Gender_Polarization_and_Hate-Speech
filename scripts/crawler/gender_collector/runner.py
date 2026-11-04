from __future__ import annotations

import asyncio
import json
import random
import time
from collections import defaultdict

from playwright.async_api import Error as BrowserError

from . import comments, detail, media, search
from .browser import AccessBlocked, Browser, ManualVerificationNeeded
from .parsing import ParseError
from .pilot_v2 import batch_hits
from .sampling import atomic_json
from .selection import selected_video_ids, selection_sha256


MAX_MANUAL_HANDOFFS = 1
SCREEN_MEDIA_TIMEOUT_SECONDS = 120


async def handoff(config, store, batch_id, request):
    browser = Browser(config, store, batch_id)
    await browser.wait_for_person(request.reason, request.url)


async def discover_batch(config, store, batch_id, manual_verification=False, *, search_unlimited=False):
    if search_unlimited and config.profile != "pilot_v2":
        raise ValueError("无本地检索上限只适用于 v2")
    started = time.monotonic()
    batch = store.batch(batch_id)
    terms = list(config.terms)
    if batch["mode"] == "validation":
        terms = [item for item in terms if item[2] in batch["validation_terms"]]
    elif config.profile == "pilot_v2":
        terms = [item for item in terms if item[0] == ("discovery_enriched" if batch["mode"] == "discovery_enriched" else "main")]
    try:
        for attempt in range(MAX_MANUAL_HANDOFFS + 1):
            browser = Browser(config, store, batch_id)
            browser.manual_verification = manual_verification
            try:
                async with browser:
                    for source, group, word in terms:
                        if (config.profile == "pilot_v2" and not search_unlimited
                                and time.monotonic() - started >= config["max_runtime_seconds"]):
                            store.finish(batch_id, "discovery_runtime_budget_reached")
                            return
                        try:
                            await search.discover(browser, source, group, word)
                            print(f"检索 {word} 完成", flush=True)
                        except AccessBlocked:
                            raise
                        except (ParseError, BrowserError) as exc:
                            store.failure(batch_id, "search", type(exc).__name__)
                store.finish(batch_id, "discovery_finished")
                return
            except ManualVerificationNeeded as request:
                if attempt == MAX_MANUAL_HANDOFFS:
                    raise AccessBlocked("repeated_manual_verification") from request
                await handoff(config, store, batch_id, request)
    except AccessBlocked as exc:
        store.failure(batch_id, "access", str(exc))
        store.finish(batch_id, "blocked")
        print(f"访问阻断：{exc}", flush=True)
    except (KeyboardInterrupt, asyncio.CancelledError):
        store.finish(batch_id, "interrupted")
        raise


def ordered_candidates(store, batch_id):
    candidates = store.candidates(batch_id)
    sample_path = store.root / "manifests" / f"{batch_id}_sample.json"
    if not sample_path.exists():
        alternatives = sorted((store.root / "manifests").glob(f"{batch_id}_provisional_sample_*.json"))
        alternatives += sorted((store.root / "manifests").glob(f"{batch_id}_formal_sample_*.json"))
        if alternatives:
            sample_path = alternatives[-1]
    if sample_path.exists():
        selected_order = json.loads(sample_path.read_text(encoding="utf-8"))["selected_video_ids"]
        ranks = {video_id: index for index, video_id in enumerate(selected_order)}
        candidates.sort(key=lambda row: ranks.get(row["video_id"], len(ranks)))
    return candidates


def all_discovered_candidates(config, store, batch_id):
    mode = store.batch(batch_id)["mode"]
    if config.profile != "pilot_v2" or mode not in ("exploration", "discovery_enriched"):
        raise ValueError("全量检索视频采集只适用于 v2 主词或补充词发现批次")
    source = "main" if mode == "exploration" else "discovery_enriched"
    required = [word for term_source, _, word in config.terms if term_source == source]
    if any((store.checkpoint_get(batch_id, "search:" + word) or {}).get("status") != "done"
           for word in required):
        raise ValueError("本批检索词尚未全部完成，不能冻结全量视频队列")
    video_ids = sorted({hit["video_id"] for hit in batch_hits(store, batch_id) if hit.get("source") == source})
    if not video_ids:
        raise ValueError("此批次没有检索视频")
    manifest = store.root / "manifests" / f"{batch_id}_all_discovered.json"
    if manifest.exists():
        frozen = json.loads(manifest.read_text(encoding="utf-8"))["video_ids"]
        if frozen != video_ids:
            raise ValueError("全量视频队列与已冻结清单不一致")
    else:
        atomic_json(manifest, {"batch_id": batch_id, "source": f"all_{source}_search_hits_unreviewed",
                               "video_ids": video_ids, "video_count": len(video_ids)})
    return manifest, [{"video_id": video_id} for video_id in video_ids]


def prioritize_comment_candidates(store, candidates, batch_id):
    """Visit unattempted in-window videos first, retaining every frozen candidate."""
    ordered = sorted(candidates, key=lambda item: (
        (store.get("posts", item["video_id"]) or {}).get("published_at_utc") or "",
        item["video_id"]), reverse=True)
    ordered.sort(key=lambda item: bool(store.checkpoint_get(batch_id, "comments:" + item["video_id"])))
    if store.config["published_from_utc"]:
        ordered.sort(key=lambda item: not store.config.within_published_window(
            (store.get("posts", item["video_id"]) or {}).get("published_at_utc")))
    return ordered


def stage_complete(store, batch_id, stage, video_id, config):
    old = store.checkpoint_get(batch_id, stage + ":" + video_id)
    if stage == "comments":
        return comments.checkpoint_complete(old, config["comment_max_pages_per_video"],
                                            config["comment_max_unique_per_video"])
    return bool(old and old.get("status") == "done")


def capture_jobs(capture):
    jobs = {"detail": detail.fetch, "media": media.save, "comments": comments.collect}
    return tuple((stage, jobs[stage]) for stage in (
        ("detail", "media", "comments") if capture == "all" else (capture,)))


async def collect_parallel(master, candidates, workers, store, batch_id, config, *, capture):
    queue = asyncio.Queue()
    stages = capture_jobs(capture)
    for index, candidate in enumerate(candidates, 1):
        video_id = candidate["video_id"]
        if any(not stage_complete(store, batch_id, stage, video_id, config) for stage, _ in stages):
            queue.put_nowait((index, video_id))
    navigation_lock = asyncio.Lock()

    async def run_worker(browser):
        try:
            while not queue.empty():
                if browser.deadline is not None and time.monotonic() >= browser.deadline:
                    return
                try:
                    index, video_id = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await browser.prepare_video()
                    for stage, operation in stages:
                        if stage_complete(store, batch_id, stage, video_id, config):
                            continue
                        print(f"采集 {stage} {index}/{len(candidates)} {video_id}", flush=True)
                        try:
                            if stage == "detail":
                                await operation(browser, video_id)
                            else:
                                if stage == "comments" and video_id not in browser.page.url:
                                    async with navigation_lock:
                                        await browser.goto(f"https://www.douyin.com/video/{video_id}")
                                await operation(browser, video_id)
                        except AccessBlocked:
                            raise
                        except (ParseError, BrowserError, OSError) as exc:
                            reason = type(exc).__name__
                            if stage == "comments":
                                await browser.record_comment_ui_failure(video_id, reason)
                            store.failure(batch_id, stage, reason, video_id)
                            store.checkpoint(batch_id, stage + ":" + video_id, "failed",
                                             termination_reason=reason)
                except AccessBlocked:
                    raise
                finally:
                    queue.task_done()
        finally:
            browser.closing = True
            try:
                await browser.flush()
            finally:
                try:
                    await browser.page.close()
                except BrowserError:
                    pass

    pages = [await master.new_page_worker() for _ in range(min(workers, queue.qsize()))]
    tasks = [asyncio.create_task(run_worker(page)) for page in pages]
    if tasks:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        errors = [task.exception() for task in done if not task.cancelled() and task.exception()]
        if errors:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise errors[0]
    return queue.qsize()


async def crawl_batch(config, store, batch_id, manual_verification=False, *, screened_only=False, workers=1,
                      no_runtime_limit=False, all_discovered=False, capture="all", selection_manifest=None):
    if selection_manifest is not None and not all_discovered:
        raise ValueError("采集筛选清单须与 --all-discovered 同用")
    if screened_only and all_discovered:
        raise ValueError("已筛查评论与全量视频采集不能同时选择")
    if capture not in ("all", "detail", "media", "comments"):
        raise ValueError("未知采集阶段")
    if capture != "all" and not all_discovered:
        raise ValueError("分阶段采集只适用于 --all-discovered")
    if workers not in (1, 2, 3, 4, 5, 6) or workers > 1 and not (screened_only or all_discovered):
        raise ValueError("并发页面采集只适用于已筛查评论或全量视频，workers 可为 1 至 6")
    if no_runtime_limit and (not (screened_only or all_discovered) or config.profile != "pilot_v2"):
        raise ValueError("无时长上限只适用于 v2 已筛查评论或全量视频采集")
    started = time.monotonic()
    if screened_only:
        if config.profile != "pilot_v2":
            raise ValueError("筛查视频评论采集只适用于 pilot_v2")
        manifest = store.root / "manifests" / f"{batch_id}_screen_order.json"
        if not manifest.is_file():
            raise ValueError("缺少已冻结的媒体筛查顺序")
        video_ids = json.loads(manifest.read_text(encoding="utf-8"))["video_ids"]
        if not video_ids or len(video_ids) != len(set(video_ids)):
            raise ValueError("媒体筛查顺序为空或含重复视频")
        candidates = [{"video_id": video_id} for video_id in video_ids]
        store.append("execution_snapshots", batch_id, {"collection_scope": "screened_provisional_not_relevance_reviewed",
                                                      "screen_manifest": manifest.name, "video_count": len(video_ids),
                                                      "workers": workers,
                                                      "runtime_limit_seconds": None if no_runtime_limit else config["max_runtime_seconds"]})
    elif all_discovered:
        manifest, candidates = all_discovered_candidates(config, store, batch_id)
        selection_record = {}
        if selection_manifest is not None:
            ids = selected_video_ids(selection_manifest, batch_id, {row["video_id"] for row in candidates})
            candidates = [{"video_id": video_id} for video_id in ids]
            selection_record = {"selection_manifest": str(selection_manifest),
                                "selection_sha256": selection_sha256(selection_manifest)}
        if capture == "comments":
            candidates = prioritize_comment_candidates(store, candidates, batch_id)
        store.append("execution_snapshots", batch_id, {"collection_scope": "selected_retained_videos" if selection_manifest
                                                      else "all_discovered_search_unreviewed",
                                                      "search_source": "main" if store.batch(batch_id)["mode"] == "exploration"
                                                      else "discovery_enriched",
                                                      "candidate_manifest": manifest.name, "video_count": len(candidates),
                                                      "capture": capture,
                                                      "workers": workers,
                                                      **selection_record,
                                                      "runtime_limit_seconds": None if no_runtime_limit else config["max_runtime_seconds"]})
    else:
        candidates = ordered_candidates(store, batch_id)
    if not candidates:
        raise ValueError("此批次没有已抽样视频")
    selected_capture = "comments" if screened_only else capture
    scope = "selected" if selection_manifest else "all_discovered"
    collecting_status = (f"{scope}_{capture}_collecting" if all_discovered and capture != "all" else
                         "screen_comments_collecting" if screened_only else
                         f"{scope}_collecting" if all_discovered else "crawling")
    finished_status = (f"{scope}_{capture}_finished_with_recorded_limits"
                       if all_discovered and capture != "all" else
                       "screen_comments_finished_with_recorded_limits" if screened_only else
                       f"{scope}_finished_with_recorded_limits" if all_discovered else
                       "crawl_finished_with_recorded_limits")
    runtime_status = (f"{scope}_{capture}_runtime_budget_reached"
                      if all_discovered and capture != "all" else
                      "screen_comments_runtime_budget_reached" if screened_only else
                      f"{scope}_runtime_budget_reached" if all_discovered else
                      "crawl_runtime_budget_reached")
    try:
        for attempt in range(MAX_MANUAL_HANDOFFS + 1):
            browser = Browser(config, store, batch_id)
            browser.comment_only = selected_capture == "comments"
            browser.manual_verification = manual_verification
            if config.profile == "pilot_v2":
                browser.deadline = None if no_runtime_limit else started + config["max_runtime_seconds"]
            store.finish(batch_id, collecting_status)
            try:
                async with browser:
                    if workers > 1:
                        remaining = await collect_parallel(browser, candidates, workers, store, batch_id,
                                                           config, capture=selected_capture)
                        runtime_stage = "comments" if selected_capture == "all" else selected_capture
                        runtime_limited = remaining or any(
                            (store.checkpoint_get(batch_id, runtime_stage + ":" + item["video_id"]) or {}).get(
                                "termination_reason") == "runtime_budget" for item in candidates)
                        store.finish(batch_id, runtime_status if runtime_limited else finished_status)
                        return
                    for index, candidate in enumerate(candidates, 1):
                        if (config.profile == "pilot_v2" and not no_runtime_limit
                                and time.monotonic() - started >= config["max_runtime_seconds"]):
                            store.finish(batch_id, runtime_status)
                            return
                        video_id = candidate["video_id"]
                        jobs = capture_jobs(selected_capture)
                        prepared = False
                        for stage, operation in jobs:
                            job = f"{stage}:{video_id}"
                            old = store.checkpoint_get(batch_id, job)
                            if stage == "comments":
                                skip = comments.checkpoint_complete(old, config["comment_max_pages_per_video"],
                                                                    config.values.get("comment_max_unique_per_video") if config.profile == "pilot_v2" else None)
                            else:
                                skip = bool(old and old.get("status") == "done")
                            if skip:
                                continue
                            if not prepared:
                                await browser.prepare_video()
                                prepared = True
                            print(f"尝试 {stage} {index}/{len(candidates)} {video_id}", flush=True)
                            try:
                                if stage == "comments" and video_id not in browser.page.url:
                                    await browser.goto(f"https://www.douyin.com/video/{video_id}")
                                await operation(browser, video_id)
                            except AccessBlocked:
                                raise
                            except (ParseError, BrowserError, OSError) as exc:
                                reason = type(exc).__name__
                                if stage == "comments":
                                    await browser.record_comment_ui_failure(video_id, reason)
                                store.failure(batch_id, stage, reason, video_id)
                                store.checkpoint(batch_id, job, "failed", termination_reason=reason)
                store.finish(batch_id, finished_status)
                return
            except ManualVerificationNeeded as request:
                if attempt == MAX_MANUAL_HANDOFFS:
                    raise AccessBlocked("repeated_manual_verification") from request
                await handoff(config, store, batch_id, request)
    except AccessBlocked as exc:
        store.failure(batch_id, "access", str(exc))
        store.finish(batch_id, "blocked")
        print(f"访问阻断：{exc}", flush=True)
    except (KeyboardInterrupt, asyncio.CancelledError):
        store.finish(batch_id, "interrupted")
        raise


def screen_order(config, store, batch_id):
    memberships = defaultdict(set)
    for hit in batch_hits(store, batch_id):
        if hit["source"] == "main" and hit.get("provenance_status") in ("request_verified", "navigation_only"):
            post = store.get("posts", hit["video_id"]) or {}
            published = post.get("published_at_utc")
            if config.within_published_window(published):
                memberships[hit["video_id"]].add(hit["group"])
    groups = list(config["keywords"]["main"])
    queues = defaultdict(list)
    for video_id, matches in memberships.items():
        queues[next(group for group in groups if group in matches)].append(video_id)
    rng = random.Random(config["seed"])
    for group in groups:
        queues[group].sort()
        rng.shuffle(queues[group])
    result = []
    while any(queues.values()):
        for group in groups:
            if queues[group]:
                result.append(queues[group].pop())
    return result[:config["pilot_screen_limit"]]


async def screen_batch(config, store, batch_id, manual_verification=False):
    if config.profile != "pilot_v2":
        raise ValueError("screen 只适用于 pilot_v2")
    order = screen_order(config, store, batch_id)
    if not order:
        raise ValueError("没有通过来源和时间窗口核验的主词候选")
    manifest = store.root / "manifests" / f"{batch_id}_screen_order.json"
    if not manifest.exists():
        from .sampling import atomic_json
        atomic_json(manifest, {"batch_id": batch_id, "seed": config["seed"],
                               "limit": config["pilot_screen_limit"], "video_ids": order,
                               "method": "seeded_round_robin_by_search_source_group_for_media_screening_only"})
    started = time.monotonic()
    try:
        for attempt in range(MAX_MANUAL_HANDOFFS + 1):
            browser = Browser(config, store, batch_id)
            browser.manual_verification = manual_verification
            try:
                async with browser:
                    for index, video_id in enumerate(order, 1):
                        if time.monotonic() - started >= config["max_runtime_seconds"]:
                            store.finish(batch_id, "screen_runtime_budget_reached")
                            return
                        print(f"媒体筛查 {index}/{len(order)} {video_id}", flush=True)
                        for stage, operation in (("detail", detail.fetch), ("media", media.save)):
                            job = f"{stage}:{video_id}"
                            if (store.checkpoint_get(batch_id, job) or {}).get("status") == "done":
                                continue
                            try:
                                if stage == "media":
                                    async with asyncio.timeout(SCREEN_MEDIA_TIMEOUT_SECONDS):
                                        await operation(browser, video_id)
                                else:
                                    await operation(browser, video_id)
                            except AccessBlocked:
                                raise
                            except (ParseError, BrowserError, OSError) as exc:
                                store.failure(batch_id, stage, type(exc).__name__, video_id)
                                store.checkpoint(batch_id, job, "failed", termination_reason=type(exc).__name__)
                store.finish(batch_id, "screen_finished")
                return
            except ManualVerificationNeeded as request:
                if attempt == MAX_MANUAL_HANDOFFS:
                    raise AccessBlocked("repeated_manual_verification") from request
                await handoff(config, store, batch_id, request)
    except AccessBlocked as exc:
        store.failure(batch_id, "access", str(exc))
        store.finish(batch_id, "blocked")
