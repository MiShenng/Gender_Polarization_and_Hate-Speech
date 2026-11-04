from __future__ import annotations

from .parsing import ParseError, post, media_sources


async def fetch(browser, video_id):
    store,batch_id=browser.store,browser.batch_id
    marker=len(browser.events)
    # The matching captured detail response determines readiness, not a fixed sleep.
    await browser.goto(f"https://www.douyin.com/video/{video_id}", pause_after_navigation=False)
    await browser.dismiss_guide()
    events=await browser.wait_events("detail",marker,lambda e:e["params"].get("aweme_id")==video_id)
    await browser.guard()
    for event in reversed(events):
        payload=event["payload"] or {}
        item=payload.get("aweme_detail")
        if item and str(item.get("aweme_id"))==video_id:
            row=post(item,store.anonymous)
            previous=store.get("posts",video_id) or {}
            row.update(media_status=previous.get("media_status","pending"),detail_status="response_observed",media_sources=media_sources(item))
            store.put("posts",batch_id,row)
            store.checkpoint(batch_id,"detail:"+video_id,"done")
            return
    # Search metadata remain usable; absence of detail is recorded, not treated as deletion.
    previous=store.get("posts",video_id)
    if previous:
        previous.update(detail_status="detail_response_unavailable",availability_status="not_confirmed_on_detail_page")
        store.put("posts",batch_id,previous)
    store.failure(batch_id,"detail","detail_response_unavailable",video_id)
    store.checkpoint(batch_id,"detail:"+video_id,"failed",termination_reason="detail_response_unavailable")
