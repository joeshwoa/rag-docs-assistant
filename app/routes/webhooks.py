import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from ..controllers.nlp import NLPController
from ..controllers.projects import ProjectController
from ..core.container import Container
from ..integrations.whatsapp import SeenMessages, WhatsAppSender, extract_text_messages, format_reply, valid_signature
from .deps import get_container

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/webhooks", tags=["webhooks"])
_seen = SeenMessages()


@router.get("/whatsapp", response_class=PlainTextResponse)
async def whatsapp_verify(mode: str = Query(alias="hub.mode"), token: str = Query(alias="hub.verify_token"),
                          challenge: str = Query(alias="hub.challenge"), c: Container = Depends(get_container)):
    """Meta calls this once when you register the webhook URL."""
    if mode == "subscribe" and c.settings.whatsapp_verify_token and token == c.settings.whatsapp_verify_token:
        return challenge
    raise HTTPException(403, "verification failed")


@router.post("/whatsapp")
async def whatsapp_incoming(request: Request, background: BackgroundTasks, c: Container = Depends(get_container)):
    raw = await request.body()
    if not valid_signature(c.settings.whatsapp_app_secret, raw, request.headers.get("X-Hub-Signature-256")):
        raise HTTPException(401, "bad signature")
    messages = [m for m in extract_text_messages(await request.json()) if _seen.first_time(m["id"])]
    for m in messages:
        background.add_task(answer_and_reply, request.app.state, m)
    return {"received": len(messages)}  # answer Meta fast; replies go out in the background


async def answer_and_reply(state, message: dict) -> None:
    c: Container = state.container
    s = c.settings
    sender = getattr(state, "whatsapp_sender", None) or WhatsAppSender(s.whatsapp_graph_url, s.whatsapp_phone_number_id, s.whatsapp_access_token)
    try:
        async with c.sessions() as session:
            await ProjectController(c).get_or_create_default(session, s.whatsapp_project_id)
            result = await NLPController(c).answer(session, s.whatsapp_project_id, message["text"], channel="whatsapp")
        d = result.to_dict()
        await sender.send_text(message["from"], format_reply(d["answer"], d["sources"]))
    except Exception:
        log.exception("WhatsApp reply to message %s failed", message["id"])
