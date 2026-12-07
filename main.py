import hashlib
import hmac
import json
import os
from datetime import datetime, timedelta
from typing import Literal, Optional
from zoneinfo import ZoneInfo

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Spotted Lidzbark Warmiński Bot")

# === ZMIENNE ŚRODOWISKOWE ===
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
PAGE_ACCESS_TOKEN = os.getenv("PAGE_ACCESS_TOKEN")
PAGE_ID = os.getenv("PAGE_ID")
APP_SECRET = os.getenv("APP_SECRET")  # Opcjonalnie: Klucz tajny aplikacji z Meta Basic Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

GRAPH_API_BASE = "https://graph.facebook.com/v21.0"
WARSAW_TZ = ZoneInfo("Europe/Warsaw")
CONTACT_EMAIL = "spotted.lidzbarkw@gmail.com"
SESSION_TTL_SECONDS = 7200  # 2 godziny — po tym czasie niedokończony szkic wygasa

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
rdb = redis.from_url(REDIS_URL, decode_responses=True)


# === MODEL DECYZJI GEMINI ===
class BotDecision(BaseModel):
    action: Literal["ask_time", "publish_now", "schedule", "reject_ad", "reject_violation", "chat"] = Field(
        description=(
            "ask_time: użytkownik wysłał treść lub zdjęcie ogłoszenia (lub dopisał kolejne szczegóły do bieżącego zgłoszenia), ale NIE określił jeszcze terminu publikacji; "
            "publish_now: użytkownik wyraźnie potwierdził publikację TERAZ (np. 'teraz', 'od razu', 'wrzucaj', 'ok wrzuć'); "
            "schedule: użytkownik wyraźnie podał konkretną datę lub godzinę w przyszłości (np. 'jutro o 18', 'za godzinę', 'o 20:00'); "
            "reject_ad: reklama firmy, usługi, ogłoszenie komercyjne/sprzedażowe; "
            "reject_violation: hejt, wyzywanie konkretnych osób z imienia/nazwiska, groźby, RODO, NSFW, treści nielegalne; "
            "chat: powitanie lub pytanie ogólne bez treści zgłoszenia."
        )
    )
    reply_text: str = Field(
        description="Krótka, naturalna odpowiedź po polsku do wysłania na Messengerze."
    )
    clean_post_text: Optional[str] = Field(
        default=None,
        description="Pełna, połączona treść całego posta ze wszystkich dotychczasowych wiadomości z bieżącej sesji (bez zwrotów typu 'hej wrzucisz to').",
    )
    scheduled_iso: Optional[str] = Field(
        default=None,
        description="Jeśli action='schedule', dokładny czas publikacji w ISO 8601 w strefie Europe/Warsaw.",
    )


def build_system_prompt(now_warsaw: datetime) -> str:
    return f"""Jesteś moderatorem fanpage'a 'Spotted Lidzbark Warmiński i okolice'.
Aktualna data i godzina w Polsce: {now_warsaw.strftime('%Y-%m-%d %H:%M (%A)')}.

Zasady działania:
1. Składasz zgłoszenie z wszystkich wiadomości i zdjęć wysłanych w bieżącej sesji. Jeśli użytkownik wysyła zgłoszenie w kilku wiadomościach z rzędu (np. najpierw tekst, potem doprecyzowanie, potem zdjęcie), połącz wszystkie te informacje w spójny tekst w polu `clean_post_text`.
2. ZAWSZE PYTAJ O TERMIN (action='ask_time'): Dopóki użytkownik w aktualnej wiadomości wyraźnie nie napisze, kiedy opublikować (np. "teraz", "od razu", "jutro o 19:00"), NIGDY nie ustawiaj `publish_now` ani `schedule`. Po każdej nowej części zgłoszenia lub zdjęciu zaktualizuj `clean_post_text` i zapytaj krótko: "Dodałem! Czy wrzucić to teraz, czy zaplanować na konkretną godzinę? (Jeśli chcesz coś jeszcze dopisać lub dosłać zdjęcie, śmiało)".
3. PUBLIKACJA TERAZ (action='publish_now'): Ustaw TYLKO wtedy, gdy użytkownik wyraźnie odpowie, że chce wrzucić post teraz/od razu, i istnieje treść lub zdjęcie do wrzucenia.
4. PLANOWANIE (action='schedule'): Ustaw TYLKO wtedy, gdy użytkownik poda godzinę/dzień. Wylicz dokładną datę względem {now_warsaw.strftime('%Y-%m-%d %H:%M')} w `scheduled_iso`.
5. ODRZUCAJ REKLAMY (action='reject_ad'): promocje firm, usług, ogłoszenia komercyjne. Odpisz: "W sprawach reklam i ogłoszeń komercyjnych prosimy o kontakt mailowy: {CONTACT_EMAIL}".
6. ODRZUCAJ NARUSZENIA (action='reject_violation'): hejt, wyzywanie, pełne dane osobowe (imię i nazwisko, telefon, adres, tablice rejestracyjne przy oskarżeniach), groźby, treści 18+/NSFW (również na zdjęciach). Uprzejmie odmów."""


# === FUNKCJE POMOCNICZE FACEBOOK API ===
def verify_fb_signature(raw_body: bytes, signature_header: Optional[str]) -> bool:
    """Weryfikuje podpis X-Hub-Signature-256 przesyłany przez serwery Meta."""
    if not APP_SECRET:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected_sig = hmac.new(
        APP_SECRET.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected_sig}", signature_header)


async def send_fb_message(recipient_id: str, text: str) -> None:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"{GRAPH_API_BASE}/me/messages",
            params={"access_token": PAGE_ACCESS_TOKEN},
            json={"recipient": {"id": recipient_id}, "message": {"text": text}},
        )
        if resp.status_code >= 400:
            print("FB SEND MESSAGE ERROR:", resp.status_code, resp.text)


async def publish_to_facebook(
    post_text: str,
    image_urls: list[str],
    scheduled_dt: Optional[datetime] = None,
) -> dict:
    """Publikuje post tekstowy, z jednym zdjęciem lub albumem wielu zdjęć."""
    post_number = await rdb.incr("spotted:post_counter")
    final_message = f"#{post_number}\n{post_text}".strip()

    schedule_params = {}
    if scheduled_dt:
        min_time = datetime.now(WARSAW_TZ) + timedelta(minutes=11)
        if scheduled_dt < min_time:
            scheduled_dt = min_time
        schedule_params["published"] = "false"
        schedule_params["scheduled_publish_time"] = int(scheduled_dt.timestamp())

    async with httpx.AsyncClient(timeout=25.0) as client:
        if not image_urls:
            payload = {"access_token": PAGE_ACCESS_TOKEN, "message": final_message, **schedule_params}
            resp = await client.post(f"{GRAPH_API_BASE}/me/feed", data=payload)
            return resp.json()

        if len(image_urls) == 1:
            payload = {
                "access_token": PAGE_ACCESS_TOKEN,
                "url": image_urls[0],
                "caption": final_message,
                **schedule_params,
            }
            resp = await client.post(f"{GRAPH_API_BASE}/me/photos", data=payload)
            return resp.json()

        attached_media = []
        for url in image_urls:
            up = await client.post(
                f"{GRAPH_API_BASE}/me/photos",
                data={"access_token": PAGE_ACCESS_TOKEN, "url": url, "published": "false"},
            )
            up_json = up.json()
            if "id" in up_json:
                attached_media.append({"media_fbid": up_json["id"]})

        payload = {
            "access_token": PAGE_ACCESS_TOKEN,
            "message": final_message,
            "attached_media": json.dumps(attached_media),
            **schedule_params,
        }
        resp = await client.post(f"{GRAPH_API_BASE}/me/feed", data=payload)
        return resp.json()


async def download_image_bytes(url: str) -> Optional[tuple[bytes, str]]:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(url)
            if r.status_code == 200:
                mime = r.headers.get("content-type", "image/jpeg").split(";")[0]
                return r.content, mime
    except Exception as exc:
        print("IMAGE DOWNLOAD ERROR:", exc)
    return None


# === LOGIKA ROZMOWY Z GEMINI + REDIS ===
async def process_user_turn(user_id: str, user_text: str, new_image_urls: list[str]) -> None:
    state_key = f"spotted:user:{user_id}"

    if user_text.strip().lower() == "/resetcounterhack":
        await rdb.delete(state_key)
        await rdb.delete("spotted:post_counter")
        await send_fb_message(user_id, "Pamięć sesji i licznik postów zostały wyzerowane.")
        return

    raw_state = await rdb.get(state_key)
    state = json.loads(raw_state) if raw_state else {"history": [], "draft_text": "", "draft_images": []}

    for img_url in new_image_urls:
        if img_url not in state["draft_images"]:
            state["draft_images"].append(img_url)

    now_warsaw = datetime.now(WARSAW_TZ)

    context_lines = []
    if state["draft_text"]:
        context_lines.append(f"[Aktualnie zebrany szkic posta]: {state['draft_text']}")
    if state["draft_images"]:
        context_lines.append(f"[Liczba załączonych zdjęć w tym zgłoszeniu]: {len(state['draft_images'])}")

    for msg in state["history"][-8:]:
        context_lines.append(f"{msg['role']}: {msg['text']}")

    current_input = user_text if user_text else f"(użytkownik wysłał {len(new_image_urls)} zdjęcie/zdjęcia bez tekstu)"
    prompt_text = "\n".join(context_lines) + f"\nNowa wiadomość użytkownika: {current_input}"

    contents = [prompt_text]
    for img_url in new_image_urls:
        img_data = await download_image_bytes(img_url)
        if img_data:
            img_bytes, mime_type = img_data
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))

    try:
        response = ai_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(now_warsaw),
                response_mime_type="application/json",
                response_schema=BotDecision,
                temperature=0.1,
            ),
        )
        decision = BotDecision.model_validate_json(response.text)
    except Exception as exc:
        print("GEMINI API ERROR:", exc)
        await send_fb_message(user_id, "Chwilowy problem z analizą wiadomości. Spróbuj wysłać ją ponownie za chwilę.")
        return

    if decision.clean_post_text:
        state["draft_text"] = decision.clean_post_text

    if decision.action == "publish_now":
        final_text = state["draft_text"].strip()
        if not final_text and not state["draft_images"]:
            await send_fb_message(user_id, "Napisz najpierw treść ogłoszenia lub wyślij zdjęcie, które mam wrzucić.")
            return

        fb_res = await publish_to_facebook(final_text, image_urls=state["draft_images"])
        if "id" in fb_res or "post_id" in fb_res:
            await send_fb_message(user_id, decision.reply_text)
            await rdb.delete(state_key)
        else:
            await send_fb_message(user_id, "Wystąpił błąd techniczny przy publikacji na FB. Spróbuj ponownie za chwilę.")
            print("FB API ERROR:", fb_res)

    elif decision.action == "schedule" and decision.scheduled_iso:
        try:
            sched_dt = datetime.fromisoformat(decision.scheduled_iso)
            if sched_dt.tzinfo is None:
                sched_dt = sched_dt.replace(tzinfo=WARSAW_TZ)

            final_text = state["draft_text"].strip()
            if not final_text and not state["draft_images"]:
                await send_fb_message(user_id, "Napisz najpierw treść ogłoszenia, zanim je zaplanujemy.")
                return

            fb_res = await publish_to_facebook(
                final_text,
                image_urls=state["draft_images"],
                scheduled_dt=sched_dt,
            )
            if "id" in fb_res or "post_id" in fb_res:
                await send_fb_message(user_id, decision.reply_text)
                await rdb.delete(state_key)
            else:
                await send_fb_message(user_id, "Nie udało się zaplanować posta (termin musi być min. 10 min w przód).")
                print("FB SCHEDULE ERROR:", fb_res)
        except Exception as exc:
            print("DATETIME PARSE ERROR:", exc)
            await send_fb_message(user_id, "Nie zrozumiałem dokładnej godziny. Podaj proszę jeszcze raz (np. 'jutro o 18:00').")

    elif decision.action in ("reject_ad", "reject_violation"):
        await send_fb_message(user_id, decision.reply_text)
        await rdb.delete(state_key)

    else:
        state["history"].append({"role": "Użytkownik", "text": current_input})
        state["history"].append({"role": "Moderator", "text": decision.reply_text})
        await rdb.set(state_key, json.dumps(state), ex=SESSION_TTL_SECONDS)
        await send_fb_message(user_id, decision.reply_text)


# === ENDPOINTY FASTAPI ===
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/privacy", response_class=HTMLResponse)
async def privacy_policy():
    return """<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="utf-8">
  <title>Polityka prywatności — Spotted Lidzbark Warmiński</title>
  <style>body{font-family:sans-serif;max-width:720px;margin:40px auto;padding:0 16px;line-height:1.6;}</style>
</head>
<body>
  <h1>Polityka prywatności — Spotted Lidzbark Warmiński i okolice</h1>
  <p>Wiadomości oraz zdjęcia przesyłane na Messengerze do strony <strong>Spotted Lidzbark Warmiński i okolice</strong> są przetwarzane automatycznie wyłącznie w celu moderacji oraz publikacji anonimowych zgłoszeń na tablicy fanpage'a.</p>
  <h2>Przechowywanie i usuwanie danych użytkowników</h2>
  <p>Treść robocza zgłoszenia jest przechowywana tymczasowo w pamięci podręcznej maksymalnie przez 2 godziny (lub do momentu publikacji posta), po czym jest automatycznie i trwale usuwana. Opublikowane posty nie zawierają danych osobowych nadawcy.</p>
  <p>W celu wcześniejszego usunięcia danych lub w innych sprawach związanych z prywatnością skontaktuj się z administratorem: <a href="mailto:spotted.lidzbarkw@gmail.com">spotted.lidzbarkw@gmail.com</a>.</p>
</body>
</html>"""


@app.get("/webhook")
async def verify(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == VERIFY_TOKEN:
        return PlainTextResponse(params.get("hub.challenge"))
    return Response(status_code=403)


@app.post("/webhook")
async def webhook(request: Request):
    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_fb_signature(raw_body, signature):
        raise HTTPException(status_code=401, detail="Invalid signature")

    data = json.loads(raw_body.decode("utf-8"))
    if data.get("object") != "page":
        return {"status": "ignored"}

    for entry in data.get("entry", []):
        for messaging in entry.get("messaging", []):
            if messaging.get("message", {}).get("is_echo"):
                continue

            sender_id = messaging["sender"]["id"]
            msg = messaging.get("message", {})
            text = msg.get("text", "")
            image_urls = []

            for att in msg.get("attachments", []):
                if att.get("type") == "image":
                    url = att.get("payload", {}).get("url")
                    if url:
                        image_urls.append(url)

            if text or image_urls:
                await process_user_turn(sender_id, text, image_urls)

    return {"status": "ok"}
