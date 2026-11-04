"""Code one selected video per Qwen request using the v1.2 video codebook."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
COLLECTION = ROOT / "collection_400_20261030"
CODEBOOK = ROOT / "data" / "annotations" / "video_codebook_v1_2.md"
MODEL = "qwen3.8-omni-flash"
SCORE_FIELDS = (
    "anger", "disgust", "fear", "sadness", "video_hostility",
    "gender_generalization",
)
LABELS = {
    "content_context": {-1: "无法判定", 1: "婚恋与家庭", 2: "暴力与安全", 3: "职业与社会角色", 4: "性别观念与公共制度"},
    "narrative_object": {-1: "无法判定", 1: "女性", 2: "男性", 3: "男女关系", 4: "制度与社会"},
    "video_attack_target": {
        -1: "无法判定", 1: "男性群体", 2: "女性群体", 3: "具体男性",
        4: "具体女性", 5: "具体人物（性别不明）", 6: "制度与组织",
        7: "其他对象", "NA": "NA",
    },
    "video_format": {-1: "无法判定", 1: "新闻与事件报道", 2: "观点与评论", 3: "知识与解释", 4: "剧情与个人叙事"},
}


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def response_schema() -> dict[str, Any]:
    score = object_schema({
        "score": {"type": "integer", "enum": [-1, 0, 1, 2, 3]},
        "evidence": {"type": "string"},
    })
    properties: dict[str, Any] = {"video_id": {"type": "string"}}
    for field in SCORE_FIELDS:
        properties[field] = score
    for field, labels in LABELS.items():
        if field == "video_attack_target":
            targets = [code for code in labels if type(code) is int and code > 0]
            codes = {"anyOf": [
                {"type": "array", "items": {"type": "integer", "enum": targets},
                 "minItems": 1, "uniqueItems": True},
                {"type": "integer", "enum": [-1]},
                {"type": "string", "enum": ["NA"]},
            ]}
            label_schema = {"anyOf": [
                {"type": "array", "items": {"type": "string",
                 "enum": [labels[code] for code in targets]},
                 "minItems": 1, "uniqueItems": True},
                {"type": "string", "enum": ["无法判定", "NA"]},
            ]}
        else:
            codes = {"type": "integer", "enum": [code for code in labels if type(code) is int]}
            label_schema = {"type": "string", "enum": list(labels.values())}
        properties[field] = object_schema({
            "code": codes,
            "label": label_schema,
            "evidence": {"type": "string"},
        })
    return object_schema(properties)


def validate_result(result: Any, video_id: str) -> None:
    expected = {"video_id", *SCORE_FIELDS, *LABELS}
    if not isinstance(result, dict) or set(result) != expected:
        raise ValueError("Video coding fields do not match the codebook")
    if result["video_id"] != video_id:
        raise ValueError("Returned video_id does not match the submitted video")
    for field in SCORE_FIELDS:
        item = result[field]
        if not isinstance(item, dict) or set(item) != {"score", "evidence"}:
            raise ValueError(f"Invalid structure for {field}")
        if type(item["score"]) is not int or item["score"] not in (-1, 0, 1, 2, 3):
            raise ValueError(f"Invalid score for {field}")
        if not isinstance(item["evidence"], str):
            raise ValueError(f"Invalid evidence for {field}")
        if item["score"] != 0 and not item["evidence"].strip():
            raise ValueError(f"Missing evidence for {field}")
    for field, labels in LABELS.items():
        item = result[field]
        if not isinstance(item, dict) or set(item) != {"code", "label", "evidence"}:
            raise ValueError(f"Invalid structure for {field}")
        code = item["code"]
        if field == "video_attack_target" and isinstance(code, list):
            if (not code or any(type(value) is not int or value not in range(1, 8)
                                for value in code)
                    or len(code) != len(set(code))
                    or item["label"] != [labels[value] for value in code]):
                raise ValueError(f"Invalid code and label for {field}")
        elif (type(code) not in (int, str) or code not in labels
              or item["label"] != labels[code]
              or (field == "video_attack_target" and type(code) is int and code > 0)):
            raise ValueError(f"Invalid code and label for {field}")
        if not isinstance(item["evidence"], str):
            raise ValueError(f"Invalid evidence for {field}")
        if code == -1 and not item["evidence"].strip():
            raise ValueError(f"Missing explanation for indeterminate {field}")
    hostility = result["video_hostility"]["score"]
    target = result["video_attack_target"]["code"]
    if (hostility == 0 and target != "NA") or (hostility == -1 and target != -1):
        raise ValueError("V8 must be NA for V5=0 and -1 for V5=-1")
    if hostility > 0 and target == "NA":
        raise ValueError("V8 cannot be NA when V5 is positive")


def load_video_ids(manifest_path: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = manifest["video_ids"]
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or not all(
        isinstance(video_id, str) and video_id.isdecimal() for video_id in ids
    ):
        raise ValueError("Manifest must contain unique string video IDs")
    return ids


def load_api_key(config: dict[str, Any], config_path: Path) -> str:
    filename = config.get("api_key_file")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Set api_key_file in the Qwen config")
    path = Path(filename).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    key = path.read_text(encoding="utf-8").strip()
    if not key or len(key) > 1000 or "\n" in key or "\r" in key:
        raise ValueError("API key file must contain exactly one nonempty line")
    return key


def build_prompt(codebook: str, video_id: str, metadata: dict[str, Any]) -> str:
    title = metadata.get("item_title") or ""
    description = metadata.get("desc") or metadata.get("description") or ""
    single_video_codebook = codebook.partition("\n## 十一、批量视频输出格式")[0]
    return (
        f"{single_video_codebook}\n\n"
        "本次只编码视频侧 V1–V10。评论侧 C1–C2 不属于本次输出。"
        "以视频画面和声音为主要依据，以下文字仅供辅助，不得据此替代观看。"
        "只返回一个 JSON 对象，字段和取值必须符合下列 JSON Schema。"
        "无法判定时在 score 或 code 填整数 -1，并在 evidence 说明原因；"
        "确认没有攻击时，video_attack_target 的 code 和 label 均填字符串 NA。"
        "V5大于0且攻击对象可识别时，video_attack_target 的 code 和 label 均输出对应数组；"
        "每个 evidence 写出可观察依据，没有观察到时可以说明未观察到。\n"
        f"本次 video_id：{video_id}\n"
        f"平台独立标题：{title}\n"
        f"发布文案：{description}\n"
        f"JSON Schema：{json.dumps(response_schema(), ensure_ascii=False)}\n"
    )


class UploadError(RuntimeError):
    def __init__(self, exit_code: int, http_status: int | None):
        super().__init__("Temporary video upload failed")
        self.exit_code = exit_code
        self.http_status = http_status


def curl_config_value(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ValueError("Invalid upload policy field")
    return value.replace("\\", "\\\\").replace('"', '\\"')


class QwenClient:
    def __init__(self, session: Any, api_key: str, chat_url: str, upload_policy_url: str):
        self.session = session
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.chat_url = chat_url
        self.upload_policy_url = upload_policy_url
        self.last_usage: dict[str, Any] | None = None
        self.last_stage: str | None = None

    def upload_video(self, video_path: Path, model: str) -> str:
        self.last_stage = "upload_policy"
        policy_response = self.session.get(
            self.upload_policy_url, headers=self.headers,
            params={"action": "getPolicy", "model": model}, timeout=30,
        )
        policy_response.raise_for_status()
        policy = policy_response.json()["data"]
        object_key = f"{policy['upload_dir']}/{video_path.name}"
        fields = {
            "OSSAccessKeyId": policy["oss_access_key_id"],
            "Signature": policy["signature"],
            "policy": policy["policy"],
            "x-oss-object-acl": policy["x_oss_object_acl"],
            "x-oss-forbid-overwrite": policy["x_oss_forbid_overwrite"],
            "key": object_key,
            "success_action_status": "200",
        }
        config_lines = [f'url = "{curl_config_value(policy["upload_host"])}"']
        config_lines.extend(
            f'form = "{curl_config_value(name)}={curl_config_value(str(value))}"'
            for name, value in fields.items()
        )
        config_lines.append(
            f'form = "file=@{curl_config_value(str(video_path.resolve()))};type=video/mp4"'
        )
        self.last_stage = "video_upload"
        transfer = subprocess.run(
            ["curl", "--config", "-", "--silent", "--show-error",
             "--connect-timeout", "30", "--max-time", "1200",
             "--output", "/dev/null", "--write-out", "%{http_code}"],
            input="\n".join(config_lines) + "\n", capture_output=True,
            text=True, timeout=1230,
        )
        http_status = int(transfer.stdout.strip()) if transfer.stdout.strip().isdigit() else None
        if transfer.returncode or http_status != 200:
            raise UploadError(transfer.returncode, http_status)
        return f"oss://{object_key}"

    def create(self, video_url: str, prompt: str, model: str) -> str:
        self.last_usage = None
        self.last_stage = "model_request"
        response = self.session.post(
            self.chat_url,
            headers={**self.headers, "X-DashScope-OssResourceResolve": "enable"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": video_url}},
                    {"type": "text", "text": prompt},
                ]}],
                "modalities": ["text"],
                "response_format": {"type": "json_object"},
                "reasoning_effort": "none",
                "stream": False,
            },
            timeout=(30, 1800),
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage")
        if isinstance(usage, dict):
            summary = {key: value for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                       if type(value := usage.get(key)) is int and value >= 0}
            for group in ("prompt_tokens_details", "completion_tokens_details"):
                details = usage.get(group)
                if isinstance(details, dict):
                    selected = {key: value for key in ("cached_tokens", "audio_tokens",
                                "video_tokens", "image_tokens", "text_tokens", "reasoning_tokens")
                                if type(value := details.get(key)) is int and value >= 0}
                    if selected:
                        summary[group] = selected
            self.last_usage = summary or None
        return body["choices"][0]["message"]["content"]


def code_video(
    client: Any, video_id: str, video_path: Path, metadata_path: Path,
    codebook: str, model: str,
) -> tuple[dict[str, Any], str]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    prompt = build_prompt(codebook, video_id, metadata)
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    video_url = client.upload_video(video_path, model)
    output_text = client.create(video_url, prompt, model)
    if not output_text:
        raise ValueError("Model returned no output text")
    result = json.loads(output_text)
    validate_result(result, video_id)
    return result, prompt_sha256


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def record_status(output_dir: Path, event: dict[str, Any]) -> None:
    with (output_dir / "status.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def run_batch(
    client: Any, ids: list[str], videos_dir: Path, metadata_dir: Path,
    codebook: str, output_dir: Path, model: str = MODEL,
) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"complete": 0, "skipped": 0, "failed": 0}
    for video_id in ids:
        target = output_dir / f"{video_id}.json"
        if target.exists():
            validate_result(json.loads(target.read_text(encoding="utf-8")), video_id)
            counts["skipped"] += 1
            continue
        if hasattr(client, "last_usage"):
            client.last_usage = None
        if hasattr(client, "last_stage"):
            client.last_stage = None
        video_path = videos_dir / f"{video_id}.mp4"
        metadata_path = metadata_dir / f"{video_id}.json"
        try:
            if not video_path.is_file() or not metadata_path.is_file():
                raise FileNotFoundError("Video or metadata file is missing")
            result, prompt_sha256 = code_video(
                client, video_id, video_path, metadata_path, codebook, model,
            )
            write_json_atomic(target, result)
            event = {"video_id": video_id, "status": "complete", "model": model,
                     "prompt_sha256": prompt_sha256}
            counts["complete"] += 1
        except Exception as exc:
            event = {"video_id": video_id, "status": "failed", "model": model,
                     "error_type": type(exc).__name__}
            stage = getattr(client, "last_stage", None)
            if stage in {"upload_policy", "video_upload", "model_request"}:
                event["stage"] = stage
            status_code = getattr(exc, "http_status", None)
            if status_code is None:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if type(status_code) is int and 100 <= status_code <= 599:
                event["http_status"] = status_code
            exit_code = getattr(exc, "exit_code", None)
            if type(exit_code) is int:
                event["curl_exit"] = exit_code
            detail = str(exc)
            if isinstance(exc, json.JSONDecodeError):
                event["error_detail"] = "Invalid JSON response"
            elif type(exc) is ValueError and (
                detail in {"Video coding fields do not match the codebook",
                           "Returned video_id does not match the submitted video",
                           "V8 must be NA for V5=0 and -1 for V5=-1",
                           "V8 cannot be NA when V5 is positive",
                           "Model returned no output text"}
                or detail.startswith(("Invalid structure for ", "Invalid score for ",
                                      "Invalid evidence for ", "Missing evidence for ",
                                      "Invalid code and label for ",
                                      "Missing explanation for indeterminate "))
            ):
                event["error_detail"] = detail
            counts["failed"] += 1
        usage = getattr(client, "last_usage", None)
        if usage:
            event["usage"] = usage
        event["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
        record_status(output_dir, event)
        print(json.dumps({"video_id": video_id, "status": event["status"]}), flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=COLLECTION / "approved_manifest_v3.json")
    parser.add_argument("--videos-dir", type=Path, default=COLLECTION / "video" / "videos")
    parser.add_argument("--metadata-dir", type=Path, default=COLLECTION / "video" / "metadata")
    parser.add_argument("--codebook", type=Path, default=CODEBOOK)
    parser.add_argument("--output-dir", type=Path, default=COLLECTION / "video_coding1_results")
    parser.add_argument("--video-id", action="append", help="Select one or more video IDs")
    parser.add_argument("--limit", type=int, help="Process at most this many selected videos")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without API calls")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model = config["model"]
    if not isinstance(model, str) or not model.strip():
        parser.error("Config model must be a nonempty string")
    ids = load_video_ids(args.manifest)
    if args.video_id:
        unknown = set(args.video_id) - set(ids)
        if unknown:
            parser.error("--video-id contains IDs outside the manifest")
        ids = [video_id for video_id in ids if video_id in set(args.video_id)]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        ids = ids[:args.limit]
    codebook = args.codebook.read_text(encoding="utf-8")
    missing = [video_id for video_id in ids if not (
        (args.videos_dir / f"{video_id}.mp4").is_file()
        and (args.metadata_dir / f"{video_id}.json").is_file()
    )]
    if missing:
        parser.error(f"Missing local video or metadata for {len(missing)} selected IDs")
    if args.dry_run:
        print(json.dumps({"selected": len(ids), "model": model, "api_calls": 0}))
        return
    try:
        api_key = load_api_key(config, args.config)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    url_suffixes = {"chat_completions_url": "/chat/completions",
                    "upload_policy_url": "/uploads"}
    for field, suffix in url_suffixes.items():
        if (not isinstance(config.get(field), str)
                or not config[field].startswith("https://")
                or not config[field].rstrip("/").endswith(suffix)):
            parser.error(f"Set {field} to the HTTPS URL for your Alibaba Cloud region")
    try:
        import requests
    except ImportError:
        parser.error("Install requests before a live run")
    client = QwenClient(requests.Session(), api_key, config["chat_completions_url"],
                        config["upload_policy_url"])
    counts = run_batch(client, ids, args.videos_dir, args.metadata_dir,
                       codebook, args.output_dir, model)
    print(json.dumps(counts))
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
