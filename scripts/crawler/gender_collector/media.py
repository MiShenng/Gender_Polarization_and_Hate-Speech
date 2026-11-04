from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import uuid

from playwright.async_api import Error as BrowserError

from .browser import AccessBlocked


def inspect_video(path: Path, expected_seconds: float | None) -> tuple[bool,dict]:
    executable=shutil.which("ffprobe")
    if executable is None:
        return False,{"verification_reason":"ffprobe_unavailable"}
    try:
        result=subprocess.run([executable,"-v","error","-show_entries","format=duration,format_name:stream=codec_type,width,height",
                               "-of","json",str(path)],capture_output=True,text=True,timeout=30)
        details=json.loads(result.stdout) if result.returncode==0 else {}
        if not any(s.get("codec_type")=="video" and s.get("width",0)>0 for s in details.get("streams",[])):
            return False,{"verification_reason":"no_decodable_video_stream"}
        duration=float(details.get("format",{}).get("duration",0))
        if duration<=0:
            return False,{"verification_reason":"unknown_duration"}
        if expected_seconds and abs(duration-expected_seconds)>max(2,expected_seconds*0.02):
            return False,{"verification_reason":"duration_mismatch","observed_duration_seconds":duration}
        return True,{"verification_reason":"ffprobe_video_and_duration_validated","probe":details}
    except (subprocess.TimeoutExpired,ValueError,OSError):
        return False,{"verification_reason":"probe_failed"}


async def save(browser,video_id):
    store,batch_id=browser.store,browser.batch_id
    post=store.get("posts",video_id)
    existing=[a for a in store.rows("media_assets") if a["video_id"]==video_id and a["status"]=="video_verified"]
    if existing and all((store.root/a["relative_path"]).exists() and
                        hashlib.sha256((store.root/a["relative_path"]).read_bytes()).hexdigest()==a["sha256"] for a in existing):
        await save_cover(browser,video_id,post)
        store.checkpoint(batch_id,"media:"+video_id,"done",reused_assets=[a["asset_id"] for a in existing])
        return
    sources=[s for s in post.get("media_sources",[]) if s["kind"]=="video"] if post else []
    seen=set()
    success=False
    for source in sources:
        url=source["url"]
        if url in seen:
            continue
        seen.add(url)
        asset_id=uuid.uuid4().hex
        row={"asset_id":asset_id,"video_id":video_id,"kind":"video","source_url":url,
             "source_field":source["source_field"],"status":"failed","relative_path":None,
             "sha256":None,"bytes":None,"format":None,"failure_reason":None}
        response=None
        for attempt in range(browser.config["network_retries"]):
            try:
                await browser.pause()
                response=await browser.context.request.get(url,headers={"Referer":"https://www.douyin.com/"},timeout=60000)
                if response.status in (401,403,429):
                    row["failure_reason"]=f"media_http_{response.status}"
                    store.put("media_assets",batch_id,row)
                    raise AccessBlocked(row["failure_reason"])
                if response.status!=200:
                    row["failure_reason"]=f"media_http_{response.status}"
                    if response.status>=500:
                        await response.dispose()
                        response=None
                        continue
                    break
                content_type=response.headers.get("content-type","")
                data=await response.body()
                if "text/" in content_type or "json" in content_type or len(data)<100:
                    row["failure_reason"]="non_video_body"
                    break
                digest=hashlib.sha256(data).hexdigest()
                destination=store.root/"media"/video_id/f"{digest}.mp4"
                destination.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                if not destination.exists():
                    temporary=destination.with_name(destination.name+"."+uuid.uuid4().hex+".tmp")
                    with temporary.open("xb") as handle:
                        handle.write(data)
                        handle.flush()
                        import os
                        os.fsync(handle.fileno())
                    temporary.chmod(0o600)
                    temporary.replace(destination)
                verified,probe=inspect_video(destination,post.get("duration_seconds"))
                row.update(relative_path=str(destination.relative_to(store.root)),bytes=len(data),sha256=digest,
                           format=probe.get("probe",{}).get("format",{}).get("format_name"),content_type=content_type,
                           status="video_verified" if verified else "video_unverified",
                           audio_track_status="present" if any(s.get("codec_type")=="audio" for s in probe.get("probe",{}).get("streams",[])) else ("absent" if verified else "unknown"),**probe)
                if verified:
                    success=True
                break
            except BrowserError:
                row["failure_reason"]="media_network_error"
                await asyncio.sleep(browser.config["request_interval_seconds"]*(2**attempt))
            finally:
                if response is not None:
                    await response.dispose()
                    response=None
        store.put("media_assets",batch_id,row)
        if success:
            break
    if not sources:
        store.put("media_assets",batch_id,{"asset_id":uuid.uuid4().hex,"video_id":video_id,"kind":"video",
            "status":"unavailable","source_url":post.get("url") if post else None,"relative_path":None,
            "sha256":None,"bytes":None,"format":None,"failure_reason":"no_full_video_url_in_observed_response"})
    if post:
        post["media_status"]="video_verified" if success else "unavailable_or_unverified"
        store.put("posts",batch_id,post)
    await save_cover(browser,video_id,post)
    store.checkpoint(batch_id,"media:"+video_id,"done" if success else "failed",termination_reason=None if success else "media_not_verified")
    if not success:
        store.failure(batch_id,"media","media_not_verified",video_id)
    print(f"媒体 {video_id}: {'完整视频校验通过' if success else '未取得经验证的完整视频'}",flush=True)


async def save_cover(browser,video_id,post):
    store,batch_id=browser.store,browser.batch_id
    if any(a["video_id"]==video_id and a["kind"]=="cover" and a["status"]=="cover_verified" for a in store.rows("media_assets")):
        return
    sources=[s for s in (post or {}).get("media_sources",[]) if s["kind"]=="cover"]
    if not sources:
        store.put("media_assets",batch_id,{"asset_id":uuid.uuid4().hex,"video_id":video_id,"kind":"cover",
            "status":"unavailable","failure_reason":"no_cover_url_in_observed_response","relative_path":None})
        return
    url=sources[0]["url"]
    response=await browser.context.request.get(url,headers={"Referer":"https://www.douyin.com/"},timeout=60000)
    try:
        if response.status in (401,403,429):
            raise AccessBlocked(f"cover_http_{response.status}")
        data=await response.body() if response.status==200 else b""
        suffix=".jpg" if data.startswith(b"\xff\xd8\xff") else ".png" if data.startswith(b"\x89PNG") else ".webp" if data[:4]==b"RIFF" and data[8:12]==b"WEBP" else None
        row={"asset_id":uuid.uuid4().hex,"video_id":video_id,"kind":"cover","source_url":url,
             "status":"failed","failure_reason":None,"relative_path":None}
        if suffix is None:
            row["failure_reason"]=f"invalid_image_or_http_{response.status}"
        else:
            digest=hashlib.sha256(data).hexdigest()
            destination=store.root/"media"/video_id/f"{digest}{suffix}"
            destination.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            if not destination.exists():
                with destination.open("xb") as handle:
                    handle.write(data)
            row.update(status="cover_verified",sha256=digest,bytes=len(data),relative_path=str(destination.relative_to(store.root)))
        store.put("media_assets",batch_id,row)
    finally:
        await response.dispose()
