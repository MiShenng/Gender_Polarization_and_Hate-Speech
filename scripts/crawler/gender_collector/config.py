from __future__ import annotations

import hashlib
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
import tomllib
from zoneinfo import ZoneInfo

from . import __version__


class Config:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.values = tomllib.loads(self.path.read_text(encoding="utf-8"))
        self.project = (self.path.parent / self.values["project_root"]).resolve()
        self.root = (self.path.parent / self.values["data_root"]).resolve()
        if self.root == self.project:
            raise ValueError("项目路径与数据路径必须明确区分")
        self.private = Path(os.environ.get("ICA_PRIVATE_DIR", "~/.local/share/ica2027-private")).expanduser().resolve()
        self.browser_profile = Path(os.environ.get(
            "ICA_BROWSER_PROFILE", str(self.private / "browser_profile"))).expanduser().resolve()
        self.tz = ZoneInfo(self.values["timezone"])
        self.profile = self.values.get("profile", "legacy_v1")
        main = self.values["keywords"]["main"]
        supplementary = self.values["keywords"].get("supplementary", [])
        enriched = self.values["keywords"].get("discovery_enriched", [])
        if self.profile == "legacy_v1":
            if len(main) != 12 or any(len(words) != 5 for words in main.values()) or len(supplementary) != 11:
                raise ValueError("旧词表必须为 12 组各 5 个主词及 11 个补充词")
        elif self.profile == "pilot_v2":
            layout = (len(main), {len(words) for words in main.values()}, len(enriched))
            if supplementary or layout not in ((12, {3}, 5), (12, {5}, 20)):
                raise ValueError("试收词表须为 12 组各 3 个主词加 5 个富集词，或 12 组各 5 个主词加 20 个补充词")
            if layout == (12, {5}, 20):
                topics = Counter(group.partition("__")[0] for group in main)
                if topics != {"labor": 3, "violence": 3, "public": 3, "culture": 3}:
                    raise ValueError("60 主词版本须含四个一级议题，每类三个子领域")
            smoke = self.values["smoke_terms"]
            if len(smoke) != 6 or len(set(smoke)) != 6 or len({group for group, terms in main.items() for word in smoke if word in terms}) != 6:
                raise ValueError("冒烟验证须使用来自六个不同来源组的六个主词")
            for key in ("smoke_max_results_per_term", "pilot_screen_limit", "formal_sample_size", "max_runtime_seconds"):
                if self.values[key] < 1:
                    raise ValueError(f"{key} 必须至少为 1")
            if self.values["comment_max_unique_per_video"] < 0:
                raise ValueError("comment_max_unique_per_video 不可小于零；零表示显式无条数上限")
            if self.values["comment_pinned_policy"] not in ("include", "exclude"):
                raise ValueError("comment_pinned_policy 须为 include 或 exclude")
        else:
            raise ValueError(f"未知配置 profile: {self.profile}")
        words = [word for group in main.values() for word in group] + supplementary + enriched
        if len(set(words)) != len(words):
            raise ValueError("检索词必须互不重复")
        for key in ("request_interval_seconds", "navigation_timeout_seconds", "response_wait_seconds"):
            if self.values[key] <= 0:
                raise ValueError(f"{key} 必须大于零")
        for key in ("network_retries", "idle_rounds", "search_max_pages_per_term", "search_max_results_per_term", "sample_size", "seed"):
            if self.values[key] < 1:
                raise ValueError(f"{key} 必须至少为 1")
        if self.values["comment_max_pages_per_video"] < 0:
            raise ValueError("comment_max_pages_per_video 不可小于零")
        start, end = self.values["published_from_utc"], self.values["published_before_utc"]
        if bool(start) != bool(end):
            raise ValueError("发布时间窗口须同时设置上下界，或都留空")
        if start and self._aware_time(start) >= self._aware_time(end):
            raise ValueError("发布时间窗口上界须晚于下界")
        if self.profile == "pilot_v2":
            start, end = self.values["comment_published_from_utc"], self.values["comment_published_before_utc"]
            if bool(start) != bool(end) or start and self._aware_time(start) >= self._aware_time(end):
                raise ValueError("评论发表时间窗口须同时设置有效上下界，或都留空")

    @staticmethod
    def _aware_time(value):
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            raise ValueError("时间窗口必须包含时区")
        return parsed

    def within_published_window(self, value):
        if not value:
            return False
        return (self._aware_time(self.values["published_from_utc"]) <= self._aware_time(value)
                < self._aware_time(self.values["published_before_utc"]))

    def __getitem__(self, key):
        return self.values[key]

    @property
    def terms(self):
        for group, words in self.values["keywords"]["main"].items():
            for word in words:
                yield "main", group, word
        for word in self.values["keywords"].get("supplementary", []):
            yield "supplementary", "supplementary", word
        for word in self.values["keywords"].get("discovery_enriched", []):
            yield "discovery_enriched", "discovery_enriched", word

    @property
    def version(self):
        digest = hashlib.sha256()
        for path in sorted(Path(__file__).parent.glob("*.py")):
            if path.name.startswith("._"):
                continue
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        return f"{__version__}+{digest.hexdigest()[:12]}"
