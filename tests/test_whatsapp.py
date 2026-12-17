import hashlib
import hmac
import json

import httpx

from app.integrations.whatsapp import SeenMessages, WhatsAppSender, extract_text_messages, format_reply, valid_signature

PAYLOAD = {"object": "whatsapp_business_account", "entry": [{"changes": [{"value": {"messages": [
    {"id": "wamid.1", "from": "201000000000", "type": "text", "text": {"body": "كم تكلفة الشحن؟"}},
    {"id": "wamid.2", "from": "201000000000", "type": "image", "image": {"id": "x"}},
]}}]}]}


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def test_signature():
    body = json.dumps(PAYLOAD).encode()
    assert valid_signature("s3cret", body, sign("s3cret", body))
    assert not valid_signature("s3cret", body, sign("other", body))
    assert not valid_signature("s3cret", body, None)


def test_extract_only_text_messages():
    assert extract_text_messages(PAYLOAD) == [{"id": "wamid.1", "from": "201000000000", "text": "كم تكلفة الشحن؟"}]


def test_format_reply_lists_cited_sources():
    out = format_reply("الشحن ٥٠ جنيه [S1]", [{"label": "S1", "filename": "shipping.txt", "page": None, "cited": True},
                                              {"label": "S2", "filename": "x.pdf", "page": 2, "cited": False}])
    assert out.endswith("[S1] shipping.txt") and "x.pdf" not in out


def test_seen_messages_dedupes():
    seen = SeenMessages()
    assert seen.first_time("a") and not seen.first_time("a") and seen.first_time("b")


async def test_sender_posts_graph_api_message():
    captured = {}

    def handler(request):
        captured["url"], captured["auth"], captured["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
        return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})

    sender = WhatsAppSender("https://graph.facebook.com/v21.0", "123", "TOKEN", transport=httpx.MockTransport(handler))
    await sender.send_text("201000000000", "hello")
    assert captured["url"] == "https://graph.facebook.com/v21.0/123/messages"
    assert captured["auth"] == "Bearer TOKEN" and captured["body"]["text"]["body"] == "hello"
