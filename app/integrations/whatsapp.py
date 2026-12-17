"""WhatsApp Cloud API: verify Meta's webhook, read incoming text messages, reply with a cited answer."""

import hashlib
import hmac
import logging
import time
from collections import OrderedDict

import httpx

log = logging.getLogger(__name__)
MAX_BODY = 4096  # WhatsApp text message limit


def valid_signature(app_secret: str, raw_body: bytes, header: str | None) -> bool:
    """Meta signs each POST with HMAC-SHA256 of the raw body: X-Hub-Signature-256: sha256=<hex>."""
    if not app_secret:
        return True  # signature check disabled (local testing only)
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def extract_text_messages(payload: dict) -> list[dict]:
    """Return [{id, from, text}] for every incoming text message in a webhook payload."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []) or []:
                if msg.get("type") == "text" and msg.get("text", {}).get("body"):
                    out.append({"id": msg["id"], "from": msg["from"], "text": msg["text"]["body"]})
    return out


def format_reply(answer: str, sources: list[dict]) -> str:
    """WhatsApp has no rich citations: keep the [S#] marks and add a short sources footer."""
    cited = [s for s in sources if s.get("cited")] or sources[:3]
    lines = []
    for s in cited:
        page = f" p.{s['page']}" if s.get("page") else ""
        lines.append(f"[{s['label']}] {s['filename']}{page}")
    body = answer.strip()
    if lines:
        body += "\n\n📄 " + "\n📄 ".join(lines)
    return body[: MAX_BODY - 1]


class SeenMessages:
    """Meta retries deliveries; remember recent message ids so each is answered once (per process)."""

    def __init__(self, ttl_seconds: int = 3600, max_items: int = 10_000):
        self.ttl, self.max = ttl_seconds, max_items
        self._items: OrderedDict[str, float] = OrderedDict()

    def first_time(self, msg_id: str) -> bool:
        now = time.time()
        while self._items and (len(self._items) > self.max or next(iter(self._items.values())) < now - self.ttl):
            self._items.popitem(last=False)
        if msg_id in self._items:
            return False
        self._items[msg_id] = now
        return True


class WhatsAppSender:
    def __init__(self, graph_url: str, phone_number_id: str, access_token: str, transport: httpx.AsyncBaseTransport | None = None):
        self.url = f"{graph_url.rstrip('/')}/{phone_number_id}/messages"
        self.headers = {"Authorization": f"Bearer {access_token}"}
        self.transport = transport

    async def send_text(self, to: str, body: str) -> dict:
        async with httpx.AsyncClient(timeout=30, transport=self.transport) as client:
            r = await client.post(self.url, headers=self.headers, json={
                "messaging_product": "whatsapp", "to": to, "type": "text", "text": {"preview_url": False, "body": body}})
            r.raise_for_status()
            return r.json()
