from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import sys

from playwright.async_api import Error as BrowserError

from .audit import normalize, write_report
from .browser import AccessBlocked, Browser
from .config import Config
from .runner import crawl_batch, discover_batch
from .runner import screen_batch
from .sampling import choose
from .pilot_v2 import export_review_template, freeze_sample, import_review
from .legacy_audit import audit_legacy_search
from .storage import Store


@contextmanager
def local_lock(config):
    config.private.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (config.private / "collector.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


async def login(config, store):
    batch_id = store.start("login")
    browser = Browser(config, store, batch_id)
    browser.visible_login = True
    async with browser:
        await browser.login()
    store.finish(batch_id, "login_finished")


def enable_unlimited_search(config, store, batch_id):
    if config.profile != "pilot_v2":
        raise ValueError("无本地检索上限只适用于 v2")
    config.values["search_max_pages_per_term"] = 0
    config.values["search_max_results_per_term"] = 0
    store.append("execution_snapshots", batch_id, {"search_max_pages_per_term": 0,
                                                  "search_max_results_per_term": 0,
                                                  "runtime_limit_seconds": None,
                                                  "search_termination_policy": "platform_end_or_recorded_failure"})


def set_comment_run_interval(config, store, batch_id, seconds, *, capture, screened_comments):
    if seconds is None:
        return
    if seconds <= 0 or not (capture == "comments" or screened_comments):
        raise ValueError("评论翻页等待须大于零，且仅用于单独采集评论")
    config.values["request_interval_seconds"] = seconds
    store.append("execution_snapshots", batch_id,
                 {"comment_request_interval_seconds": seconds, "capture": "comments"})


def main(argv=None):
    parser = argparse.ArgumentParser(description="性别议题抖音视频及一级评论探索采集")
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("login", "discover", "sample", "screen", "review-template", "review-import",
                    "audit-legacy", "crawl", "normalize", "audit", "resume", "batches"):
        sub = subs.add_parser(command)
        sub.add_argument("--config", default="config.example.toml")
        if command in ("sample", "screen", "review-template", "review-import", "audit-legacy",
                       "crawl", "normalize", "audit", "resume"):
            sub.add_argument("--batch", required=True)
        if command == "discover":
            sub.add_argument("--validation", action="store_true", help="只检索三个预定议题词")
            sub.add_argument("--enriched", action="store_true", help="v2 单独检索富集词")
            sub.add_argument("--search-unlimited", action="store_true",
                             help="v2 检索不设本地条数、页数或单次时长上限；未到平台末页则记失败")
        if command == "sample":
            sub.add_argument("--size", type=int)
            sub.add_argument("--formal", action="store_true", help="显式正式候选池等概率抽样")
        if command == "review-import":
            sub.add_argument("--file", required=True)
        if command in ("discover", "screen", "crawl", "resume"):
            sub.add_argument("--manual-verification", action=argparse.BooleanOptionalAction, default=True,
                             help="默认仅在验证码或登录提示时显示浏览器；--no-manual-verification 遇到提示即停止")
            sub.add_argument("--visible", action="store_true", help="本次运行使用可见浏览器；不更改批次配置快照")
        if command in ("crawl", "resume"):
            sub.add_argument("--comment-page-cap", type=int, help="本次执行每视频最多采集的一级评论页数；截断逐视频记录")
            sub.add_argument("--comment-unlimited", action="store_true", help="v2 显式关闭每视频 500 条唯一一级评论上限")
            sub.add_argument("--comment-interval-seconds", type=float,
                             help="本次单独采集评论的翻页等待秒数；不修改发现批次配置快照")
            sub.add_argument("--no-runtime-limit", action="store_true", help="v2 已筛查评论或全量视频采集不设置单次运行时长上限")
            sub.add_argument("--screened-comments", action="store_true",
                             help="按已冻结的媒体筛查顺序收一级评论，不提前冻结相关性样本")
            sub.add_argument("--all-discovered", action="store_true",
                             help="冻结本批全部主词或补充词检索视频，并采集所选数据")
            sub.add_argument("--selection-manifest", type=Path,
                             help="在原发现队列内使用另存的筛选清单；须与 --all-discovered 同用")
            sub.add_argument("--capture", choices=("all", "detail", "media", "comments"), default="all",
                             help="与 --all-discovered 同用；可先采视频详情，再采一级评论，媒体文件最后采")
            sub.add_argument("--workers", type=int, choices=(1, 2, 3, 4, 5, 6), default=1,
                             help="已筛查评论或全量视频采集的页面数；默认 1，最多 6")
        if command == "resume":
            sub.add_argument("--stage", choices=("discover", "screen", "crawl"))
            sub.add_argument("--search-unlimited", action="store_true",
                             help="续跑 v2 无本地上限检索；仅与 --stage discover 同用")
        if command == "audit":
            sub.add_argument("--verify-files", action="store_true")
    args = parser.parse_args(argv)
    store = None
    try:
        config = Config(args.config)
        config.visible_browser = getattr(args, "visible", False)
        with local_lock(config):
            store = Store(config)
            if args.command == "login":
                asyncio.run(login(config, store))
            elif args.command == "discover":
                if args.validation and args.enriched:
                    raise ValueError("validation 与 enriched 不可同时使用")
                if args.search_unlimited and (args.validation or config.profile != "pilot_v2"):
                    raise ValueError("--search-unlimited 只适用于 v2 主词或富集词发现批次")
                if args.enriched and config.profile != "pilot_v2":
                    raise ValueError("富集词独立队列只适用于 v2")
                batch_id = store.start("validation" if args.validation else "discovery_enriched" if args.enriched else "exploration")
                if args.validation:
                    batch = store.batch(batch_id)
                    batch["validation_terms"] = config["smoke_terms"] if config.profile == "pilot_v2" else ["性别平等", "彩礼", "性骚扰"]
                    store.db.execute("UPDATE batches SET record=? WHERE id=?", (json.dumps(batch, ensure_ascii=False), batch_id))
                    store.db.commit()
                print(f"批次：{batch_id}", flush=True)
                if args.search_unlimited:
                    enable_unlimited_search(config, store, batch_id)
                asyncio.run(discover_batch(config, store, batch_id, args.manual_verification,
                                           search_unlimited=args.search_unlimited))
                write_report(store, batch_id)
            elif args.command == "sample":
                batch = store.batch(args.batch)
                if batch["mode"] not in ("validation", "exploration"):
                    raise ValueError("只可对发现批次抽样")
                if config.profile == "pilot_v2":
                    if args.size is not None:
                        raise ValueError("v2 样本规模须在配置中冻结，不使用 --size 覆盖")
                    path, result = freeze_sample(store, args.batch, formal=args.formal)
                    print(json.dumps({"manifest": str(path), "selected": result["selected"],
                                      "eligible_pool_size": result["eligible_pool_size"],
                                      "excluded_counts": result["excluded_counts"]}, ensure_ascii=False, indent=2))
                else:
                    result = choose(store, args.batch, args.size)
                    print(json.dumps({k: v for k, v in result.items() if k not in ("reserve_order", "selected_video_ids", "supplementary_review_ids")}, ensure_ascii=False, indent=2))
            elif args.command == "screen":
                asyncio.run(screen_batch(config, store, args.batch, args.manual_verification))
            elif args.command == "review-template":
                path, count = export_review_template(store, args.batch)
                print(f"审阅模板：{path}；视频 {count} 条")
            elif args.command == "review-import":
                print(f"导入相关性审阅：{import_review(store, args.batch, args.file)} 条")
            elif args.command == "audit-legacy":
                path, summary = audit_legacy_search(store, args.batch)
                print(json.dumps({"path": str(path), **summary}, ensure_ascii=False, indent=2))
            elif args.command == "crawl":
                if args.selection_manifest is not None and not args.all_discovered:
                    raise ValueError("--selection-manifest 须与 --all-discovered 同用")
                if args.screened_comments and args.all_discovered:
                    raise ValueError("--screened-comments 与 --all-discovered 不可同时使用")
                if args.capture != "all" and not args.all_discovered:
                    raise ValueError("--capture 分阶段只适用于 --all-discovered")
                if args.workers > 1 and not (args.screened_comments or args.all_discovered):
                    raise ValueError("并发页面采集须使用 --screened-comments 或 --all-discovered")
                if args.no_runtime_limit and (not (args.screened_comments or args.all_discovered)
                                              or config.profile != "pilot_v2"):
                    raise ValueError("--no-runtime-limit 只适用于 v2 已筛查评论或全量视频采集")
                if config.profile == "pilot_v2" and store.batch(args.batch)["config"] != config.values:
                    raise ValueError("v2 采集配置必须与发现批次快照相同")
                set_comment_run_interval(config, store, args.batch, args.comment_interval_seconds,
                                         capture=args.capture, screened_comments=args.screened_comments)
                if args.comment_page_cap is not None:
                    if args.comment_page_cap < 1:
                        raise ValueError("评论页数上限须大于零")
                    config.values["comment_max_pages_per_video"] = args.comment_page_cap
                    store.append("execution_snapshots", args.batch, {"comment_page_cap": args.comment_page_cap})
                if args.comment_unlimited:
                    if config.profile != "pilot_v2":
                        raise ValueError("comment-unlimited 只适用于 v2")
                    config.values["comment_max_unique_per_video"] = 0
                    store.append("execution_snapshots", args.batch, {"comment_max_unique_per_video": 0})
                asyncio.run(crawl_batch(config, store, args.batch, args.manual_verification,
                                        screened_only=args.screened_comments, workers=args.workers,
                                        no_runtime_limit=args.no_runtime_limit,
                                        all_discovered=args.all_discovered, capture=args.capture,
                                        selection_manifest=args.selection_manifest))
                write_report(store, args.batch)
            elif args.command == "resume":
                if args.selection_manifest is not None and (not args.all_discovered or args.stage != "crawl"):
                    raise ValueError("--selection-manifest 须与 --stage crawl --all-discovered 同用")
                if args.search_unlimited and (args.stage != "discover" or config.profile != "pilot_v2"):
                    raise ValueError("--search-unlimited 只适用于 v2 --stage discover")
                if args.screened_comments and args.all_discovered:
                    raise ValueError("--screened-comments 与 --all-discovered 不可同时使用")
                if args.capture != "all" and not args.all_discovered:
                    raise ValueError("--capture 分阶段只适用于 --all-discovered")
                if args.workers > 1 and not (args.screened_comments or args.all_discovered):
                    raise ValueError("并发页面采集须使用 --screened-comments 或 --all-discovered")
                if args.no_runtime_limit and (not (args.screened_comments or args.all_discovered)
                                              or args.stage != "crawl"
                                              or config.profile != "pilot_v2"):
                    raise ValueError("--no-runtime-limit 只适用于 v2 --stage crawl 已筛查评论或全量视频采集")
                batch = store.batch(args.batch)
                if batch["config"] != config.values:
                    raise ValueError("续跑配置必须与原批次快照相同")
                if args.comment_interval_seconds is not None and args.stage != "crawl":
                    raise ValueError("评论翻页等待仅适用于 --stage crawl")
                if config.profile == "pilot_v2" and not args.stage:
                    raise ValueError("v2 续跑须明确 --stage discover|screen|crawl")
                if args.stage == "screen":
                    asyncio.run(screen_batch(config, store, args.batch, args.manual_verification))
                elif args.stage == "discover" or config.profile != "pilot_v2" and not store.candidates(args.batch):
                    if args.search_unlimited:
                        enable_unlimited_search(config, store, args.batch)
                    asyncio.run(discover_batch(config, store, args.batch, args.manual_verification,
                                               search_unlimited=args.search_unlimited))
                else:
                    set_comment_run_interval(config, store, args.batch, args.comment_interval_seconds,
                                             capture=args.capture, screened_comments=args.screened_comments)
                    if args.comment_page_cap is not None:
                        if args.comment_page_cap < 1:
                            raise ValueError("评论页数上限须大于零")
                        config.values["comment_max_pages_per_video"] = args.comment_page_cap
                        store.append("execution_snapshots", args.batch, {"comment_page_cap": args.comment_page_cap})
                    if args.comment_unlimited:
                        if config.profile != "pilot_v2":
                            raise ValueError("comment-unlimited 只适用于 v2")
                        config.values["comment_max_unique_per_video"] = 0
                        store.append("execution_snapshots", args.batch, {"comment_max_unique_per_video": 0})
                    asyncio.run(crawl_batch(config, store, args.batch, args.manual_verification,
                                            screened_only=args.screened_comments, workers=args.workers,
                                            no_runtime_limit=args.no_runtime_limit,
                                            all_discovered=args.all_discovered, capture=args.capture,
                                            selection_manifest=args.selection_manifest))
                write_report(store, args.batch)
            elif args.command == "normalize":
                print(f"规范表：{normalize(store, args.batch)}")
            elif args.command == "audit":
                write_report(store, args.batch, args.verify_files)
            else:
                for row in store.db.execute("SELECT id, mode, status FROM batches ORDER BY id"):
                    print(json.dumps(dict(row), ensure_ascii=False))
    except (ValueError, OSError, AccessBlocked, BrowserError) as exc:
        print(f"运行受阻：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已中断；请使用 resume 继续。", file=sys.stderr)
        return 130
    finally:
        if store:
            store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
