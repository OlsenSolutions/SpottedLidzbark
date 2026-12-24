"""Panel moderatora (po angielsku): podłączona strona, webhook, ostatnie rozmowy i wysyłanie odpowiedzi."""
import asyncio
import hashlib
import hmac
import json
import secrets
import time
from datetime import datetime
from html import escape
from typing import Awaitable, Callable, Optional
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

import httpx
import redis.asyncio as redis
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

ACTIVITY_KEY = "spotted:panel:activity"
ACTIVITY_TTL_SECONDS = 7200  # 2 godziny — tyle samo, ile żyje szkic zgłoszenia
SESSION_TTL_SECONDS = 28800  # 8 godzin
SESSION_COOKIE = "panel_session"
MIN_PASSWORD_LENGTH = 12
MAX_MESSAGE_LENGTH = 2000  # limit Messengera
WEBHOOK_FIELDS = ("messages", "messaging_postbacks")
WARSAW_TZ = ZoneInfo("Europe/Warsaw")

NOTICES = {
    "sent": ("ok", "Message sent. It is now visible in the resident's Messenger chat."),
    "send_failed": ("error", "Facebook did not accept the message. Details are in the server log."),
    "empty": ("error", "Choose a conversation and type a message first."),
    "expired": ("error", "This conversation is no longer in the panel. Ask the resident to write again."),
    "subscribed": ("ok", "The app is subscribed to this Page's events."),
    "subscribe_failed": ("error", "Facebook did not accept the subscription. Details are in the server log."),
}

STYLE = """
body{font-family:system-ui,sans-serif;background:#f0f2f5;color:#1c1e21;margin:0;line-height:1.5}
main{max-width:900px;margin:0 auto;padding:24px 16px}
header{display:flex;justify-content:space-between;align-items:center}
section{background:#fff;border-radius:10px;padding:16px 20px;margin:16px 0;box-shadow:0 1px 2px rgba(0,0,0,.15)}
h1{font-size:24px}h2{font-size:19px;margin:0 0 4px}
.hint{color:#5b616a;margin:0 0 12px}
.page{display:flex;gap:14px;align-items:center}.page img{width:60px;height:60px;border-radius:50%}
button,.button{background:#0a66d8;color:#fff;border:0;border-radius:6px;padding:9px 16px;font-size:15px;cursor:pointer;text-decoration:none}
button.small{padding:4px 10px;font-size:13px}button.plain{background:#e4e6eb;color:#1c1e21}
textarea,input{width:100%;box-sizing:border-box;font:inherit;padding:9px;border:1px solid #bcc0c4;border-radius:6px;margin:6px 0 10px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-top:1px solid #e4e6eb;vertical-align:top}
.ok{background:#e3f5e6}.error{background:#fde8e8}.notice{padding:10px 14px;border-radius:6px}
.text{white-space:pre-wrap;overflow-wrap:anywhere}
"""

SCRIPT = """
const activity = document.getElementById("activity");
activity.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-event]");
  if (!button) return;
  document.getElementById("event_id").value = button.dataset.event;
  document.getElementById("recipient").textContent = button.dataset.resident;
  document.getElementById("message").focus();
});
setInterval(async () => {
  const response = await fetch("/panel/activity");
  if (response.ok && !response.redirected) activity.innerHTML = await response.text();
}, 3000);
"""


def resident_label(user_id: str) -> str:
    """Stały pseudonim rozmówcy, żeby panel nie pokazywał jego identyfikatora."""
    return "Resident " + hashlib.sha256(user_id.encode()).hexdigest()[:6].upper()


async def record_activity(
    rdb: redis.Redis, direction: str, user_id: str, text: str, image_count: int = 0
) -> None:
    """Zapisuje wiadomość na liście w panelu na maksymalnie 2 godziny."""
    now = time.time()
    entry = {
        "id": secrets.token_hex(8),
        "ts": now,
        "direction": direction,
        "user_id": user_id,
        "text": text,
        "images": image_count,
    }
    async with rdb.pipeline() as pipe:
        pipe.zadd(ACTIVITY_KEY, {json.dumps(entry): now})
        pipe.zremrangebyscore(ACTIVITY_KEY, "-inf", now - ACTIVITY_TTL_SECONDS)
        pipe.expire(ACTIVITY_KEY, ACTIVITY_TTL_SECONDS)
        await pipe.execute()


async def recent_activity(rdb: redis.Redis) -> list[dict]:
    raw = await rdb.zrevrangebyscore(
        ACTIVITY_KEY, "+inf", time.time() - ACTIVITY_TTL_SECONDS, start=0, num=50
    )
    return [json.loads(item) for item in raw]


def render_activity(entries: list[dict]) -> str:
    if not entries:
        return "<p>No messages in the last 2 hours. Send the Page a message in Messenger and it will appear here.</p>"
    rows = []
    for entry in entries:
        label = resident_label(entry["user_id"])
        at = datetime.fromtimestamp(entry["ts"], tz=WARSAW_TZ).strftime("%H:%M:%S")
        incoming = entry["direction"] == "in"
        text = escape(entry["text"])
        if entry["images"]:
            text += f" <em>[photos: {entry['images']}]</em>"
        reply = (
            f'<button type="button" class="small" data-event="{entry["id"]}" data-resident="{label}">Reply</button>'
            if incoming
            else ""
        )
        rows.append(
            f"<tr><td>{at}</td><td>{'Received from' if incoming else 'Sent to'} {label}</td>"
            f'<td class="text">{text}</td><td>{reply}</td></tr>'
        )
    return (
        "<table><tr><th>Time</th><th>Event</th><th>Message</th><th></th></tr>"
        + "".join(rows)
        + "</table>"
    )


def html_page(title: str, body: str, script: str = "", status_code: int = 200) -> HTMLResponse:
    nonce = secrets.token_urlsafe(16)
    script_tag = f'<script nonce="{nonce}">{script}</script>' if script else ""
    return HTMLResponse(
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta name="robots" content="noindex"><title>{escape(title)}</title>'
        f"<style>{STYLE}</style></head><body><main>{body}</main>{script_tag}</body></html>",
        status_code=status_code,
        headers={
            "Cache-Control": "no-store",
            "Referrer-Policy": "same-origin",
            "Content-Security-Policy": (
                f"default-src 'none'; style-src 'unsafe-inline'; img-src https:; connect-src 'self'; "
                f"form-action 'self'; frame-ancestors 'none'; base-uri 'none'; script-src 'nonce-{nonce}'"
            ),
        },
    )


def create_panel_router(
    rdb: redis.Redis,
    password: str,
    graph_api_base: str,
    page_access_token: Optional[str],
    send_message: Callable[[str, str], Awaitable[bool]],
) -> APIRouter:
    router = APIRouter(prefix="/panel", include_in_schema=False)
    password_hash = hashlib.sha256(password.encode()).hexdigest()

    async def is_logged_in(request: Request) -> bool:
        session = request.cookies.get(SESSION_COOKIE, "")
        if not session:
            return False
        # Zmiana hasła w Railway unieważnia wcześniejsze logowania
        stored = await rdb.get(f"spotted:panel:session:{session}")
        return bool(stored) and hmac.compare_digest(stored, password_hash)

    async def form_fields(request: Request) -> dict[str, str]:
        parsed = parse_qs((await request.body()).decode("utf-8", "replace"))
        return {name: values[0] for name, values in parsed.items()}

    async def graph(method: str, path: str, **params: str) -> dict:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.request(
                    method,
                    f"{graph_api_base}/{path}",
                    params={"access_token": page_access_token, **params},
                )
                data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            print("PANEL GRAPH ERROR:", path, type(exc).__name__)
            return {"error": {}}
        if "error" in data:
            print("PANEL GRAPH ERROR:", path, data["error"])
        return data

    async def subscribed_fields() -> Optional[list[str]]:
        """Pola webhooka tej aplikacji; None, gdy Facebook nie odpowiedział."""
        app_info, data = await asyncio.gather(
            graph("GET", "app", fields="id"), graph("GET", "me/subscribed_apps")
        )
        if "error" in data or "id" not in app_info:
            return None
        for item in data.get("data", []):
            if item.get("id") == app_info["id"]:
                return item.get("subscribed_fields", [])
        return []

    def back(notice: str) -> RedirectResponse:
        return RedirectResponse(f"/panel/page?notice={notice}", status_code=303)

    login_redirect = RedirectResponse("/panel/login", status_code=303)

    def page_card(page: dict) -> str:
        if "id" not in page:
            return "<p>Could not load the Page from Facebook. Details are in the server log.</p>"
        picture = page.get("picture", {}).get("data", {}).get("url", "")
        image = f'<img src="{escape(picture)}" alt="">' if picture else ""
        return (
            f'<div class="page">{image}<div><strong>{escape(page.get("name", ""))}</strong><br>'
            f'Page ID: {escape(page["id"])}<br>Followers: {page.get("followers_count", "not available")}</div></div>'
        )

    async def load_page() -> dict:
        return await graph("GET", "me", fields="id,name,followers_count,picture{url}")

    @router.get("/login")
    async def login_form(failed: bool = False):
        error = '<p class="notice error">Wrong password.</p>' if failed else ""
        return html_page(
            "Sign in",
            f"""<section><h1>Spotted Lidzbark Bot: moderator panel</h1>
<p class="hint">This panel is for the Page's moderators. It uses its own password, not Facebook Login: the app works server-to-server with an access token stored on the server.</p>
{error}<form method="post" action="/panel/login"><label for="password">Panel password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required autofocus>
<button>Sign in</button></form></section>""",
            status_code=401 if failed else 200,
        )

    @router.post("/login")
    async def login(request: Request):
        given = (await form_fields(request)).get("password", "")
        if not hmac.compare_digest(given.encode(), password.encode()):
            await asyncio.sleep(1)  # spowalnia zgadywanie hasła
            return RedirectResponse("/panel/login?failed=1", status_code=303)
        session = secrets.token_urlsafe(32)
        await rdb.set(f"spotted:panel:session:{session}", password_hash, ex=SESSION_TTL_SECONDS)
        response = RedirectResponse("/panel", status_code=303)
        response.set_cookie(
            SESSION_COOKIE,
            session,
            max_age=SESSION_TTL_SECONDS,
            path="/panel",
            httponly=True,
            secure=True,
            samesite="strict",
        )
        return response

    @router.post("/logout")
    async def logout(request: Request):
        session = request.cookies.get(SESSION_COOKIE, "")
        if session:
            await rdb.delete(f"spotted:panel:session:{session}")
        response = RedirectResponse("/panel/login", status_code=303)
        response.delete_cookie(SESSION_COOKIE, path="/panel")
        return response

    @router.get("")
    async def pages(request: Request):
        if not await is_logged_in(request):
            return login_redirect
        page = await load_page()
        select = '<p><a class="button" href="/panel/page">Select this Page</a></p>' if "id" in page else ""
        return html_page(
            "Connected Pages",
            f"""<h1>Connected Pages</h1>
<section><h2>Choose a Page to manage</h2><p class="hint">Pages this app has access to.</p>
{page_card(page)}{select}</section>""",
        )

    @router.get("/page")
    async def dashboard(request: Request, notice: str = ""):
        if not await is_logged_in(request):
            return login_redirect
        page, fields, posts, entries = await asyncio.gather(
            load_page(),
            subscribed_fields(),
            graph("GET", "me/posts", fields="message,created_time,permalink_url", limit="5"),
            recent_activity(rdb),
        )
        kind, notice_text = NOTICES.get(notice, ("", ""))
        notice_html = f'<p class="notice {kind}" role="status">{notice_text}</p>' if notice_text else ""
        if fields is None:
            status = "Could not check the subscription."
        elif fields:
            status = f"Subscribed to: <strong>{escape(', '.join(fields))}</strong>"
        else:
            status = "Not subscribed yet."
        post_rows = "".join(
            f'<tr><td>{escape(post.get("created_time", "")[:16].replace("T", " "))} UTC</td>'
            f'<td class="text">{escape(post.get("message", "(photo without text)"))}</td>'
            f'<td><a href="{escape(post.get("permalink_url", ""))}" target="_blank" rel="noopener">View on Facebook</a></td></tr>'
            for post in posts.get("data", [])
        )
        if "error" in posts:
            posts_html = "<p>Could not load posts from Facebook.</p>"
        elif post_rows:
            posts_html = f"<table><tr><th>Published</th><th>Post</th><th></th></tr>{post_rows}</table>"
        else:
            posts_html = "<p>The Page has no posts yet.</p>"
        return html_page(
            "Page dashboard",
            f"""<header><h1>Page dashboard</h1><form method="post" action="/panel/logout"><button class="plain">Sign out</button></form></header>
{notice_html}
<section><h2>Selected Page</h2><p class="hint">Everything below belongs to this Page.</p>{page_card(page)}</section>
<section><h2>Page events (webhook)</h2><p class="hint">The subscription lets the app receive messages that residents send to the Page.</p>
<p>{status}</p><form method="post" action="/panel/subscribe"><button>Subscribe to Page events</button></form></section>
<section><h2>Messages</h2><p class="hint">Events received from the Page's webhook and replies sent by the app in the last 2 hours. The list refreshes every 3 seconds.</p>
<div id="activity">{render_activity(entries)}</div></section>
<section><h2>Send a message as the Page</h2><p class="hint">Press Reply next to a message above, type your answer and press Send. The resident receives it in Messenger.</p>
<form method="post" action="/panel/send"><p>To: <strong id="recipient">no conversation chosen</strong></p>
<input type="hidden" id="event_id" name="event_id">
<label for="message">Message</label><textarea id="message" name="message" rows="3" maxlength="{MAX_MESSAGE_LENGTH}" required></textarea>
<button>Send to Messenger</button></form></section>
<section><h2>Latest Page posts</h2><p class="hint">Content read from the selected Page.</p>{posts_html}</section>""",
            script=SCRIPT,
        )

    @router.get("/activity")
    async def activity(request: Request):
        if not await is_logged_in(request):
            raise HTTPException(status_code=401)
        return HTMLResponse(
            render_activity(await recent_activity(rdb)), headers={"Cache-Control": "no-store"}
        )

    @router.post("/subscribe")
    async def subscribe(request: Request):
        if not await is_logged_in(request):
            return login_redirect
        current = await subscribed_fields()
        if current is None:
            return back("subscribe_failed")
        # Zapis zastępuje całą listę, więc zachowujemy pola włączone wcześniej
        fields = list(dict.fromkeys([*current, *WEBHOOK_FIELDS]))
        result = await graph("POST", "me/subscribed_apps", subscribed_fields=",".join(fields))
        return back("subscribed" if result.get("success") is True else "subscribe_failed")

    @router.post("/send")
    async def send(request: Request):
        if not await is_logged_in(request):
            return login_redirect
        fields = await form_fields(request)
        text = fields.get("message", "").strip()[:MAX_MESSAGE_LENGTH]
        event_id = fields.get("event_id", "")
        if not text or not event_id:
            return back("empty")
        for entry in await recent_activity(rdb):
            if entry["id"] == event_id:
                return back("sent" if await send_message(entry["user_id"], text) else "send_failed")
        return back("expired")

    return router
