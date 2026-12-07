import os
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Optional, Literal

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

app = FastAPI()

# === ZMIENNE ŚRODOWISKOWE ===
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
PAGE_ACCESS_TOKEN = os.getenv("PAGE_ACCESS_TOKEN")
PAGE_ID = os.getenv("PAGE_ID")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

WARSAW_TZ = ZoneInfo("Europe/Warsaw")
CONTACT_EMAIL = "spotted.lidzbarkw@gmail.com"

# Klienci AI oraz Redis
ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
rdb = redis.from_url(REDIS_URL, decode_responses=True)


# === MODEL ODPOWIEDZI Z GEMINI (STRUCTURED OUTPUT) ===
class BotDecision(BaseModel):
    action: Literal["ask_time", "publish_now", "schedule", "reject_ad", "reject_violation", "chat"] = Field(
        description=(
            "ask_time: zgłoszenie jest poprawne i bezpieczne, ale użytkownik nie podał jeszcze kiedy je wrzucić; "
            "publish_now: użytkownik chce wrzucić teraz i treść jest gotowa; "
            "schedule: użytkownik podał konkretną datę/godzinę w przyszłości; "
            "reject_ad: reklama firmy, usługi, ogłoszenie komercyjne/sprzedażowe; "
            "reject_violation: hejt, wyzywanie konkretnych osób z imienia/nazwiska, groźby, RODO, NSFW, treści nielegalne; "
            "chat: luźne pytanie niebędące zgłoszeniem na Spotted."
        )
    )
    reply_text: str = Field(
        description="Krótka, naturalna odpowiedź po polsku do wysłania użytkownikowi na Messengerze."
    )
    clean_post_text: Optional[str] = Field(
        default=None,
        description="Wyczyszczona treść samego posta na Spotted (bez zwrotów typu 'hej wrzucisz to', zachowaj sens i styl autora)."
    )
    scheduled_iso: Optional[str] = Field(
        default=None,
        description="Jeśli action='schedule', dokładny czas publikacji w formacie ISO 8601 w strefie Europe/Warsaw, np. '2026-12-08T18:30:00+01:00'."
    )


def build_system_prompt(now_warsaw: datetime) -> str:
    return f"""Jesteś moderatorem fanpage'a 'Spotted Lidzbark Warmiński i okolice'.
Aktualna data i godzina w Polsce: {now_warsaw.strftime('%Y-%m-%d %H:%M (%A)')}.

Zasady działania:
1. Przyjmujesz anonimowe zgłoszenia od mieszkańców (tekst i/lub zdjęcie).
2. ODRZUCAJ REKLAMY (action='reject_ad'): wszelkie promocje firm, usług, linki komercyjne, ogłoszenia kupna/sprzedaży komercyjnej. W reply_text napisz: "W sprawach reklam i ogłoszeń komercyjnych prosimy o kontakt mailowy: {CONTACT_EMAIL}".
3. ODRZUCAJ NARUSZENIA (action='reject_violation'): hejt, nękanie, podawanie pełnych danych osobowych (imię i nazwisko, adres, numer telefonu, tablice rejestracyjne w kontekście oskarżeń), groźby, wulgaryzmy skierowane w kogoś, treści 18+/NSFW (również na załączonym zdjęciu). Uprzejmie odmów publikacji.
4. Jeśli zgłoszenie jest OK, ale użytkownik nie określił jeszcze terminu (action='ask_time'): zapisz czystą treść posta w `clean_post_text` i zapytaj krótko, czy wrzucić to teraz, czy zaplanować na konkretną godzinę/dzień.
5. Jeśli użytkownik potwierdził publikację "teraz" / "od razu" (action='publish_now'): upewnij się, że `clean_post_text` zawiera pełną treść z wcześniejszej wiadomości i potwierdź publikację.
6. Jeśli użytkownik podał godzinę/dzień (action='schedule'): wylicz dokładną datę względem aktualnego czasu ({now_warsaw.strftime('%Y-%m-%d %H:%M')}) i zwróć ją w `scheduled_iso`. Pamiętaj: Facebook wymaga, aby post był zaplanowany minimum 10 minut w przyszłości. Jeśli użytkownik poda godzinę, która już dziś minęła, zaplanuj na jutro lub dopytaj.
7. Odpowiadaj krótko, naturalnie, po ludzku, bez zbędnego lania wody."""


# === FUNKCJE POMOCNICZE FACEBOOK API ===
async def send_fb_message(recipient_id: str, text: str):
    async with httpx.AsyncClient(timeout=15.0) as client:
        await client.post(
            f"https://graph.facebook.com/v21.0/{PAGE_ID}/messages",
            params={"access_token": PAGE_ACCESS_TOKEN},
            json={"recipient": {"id": recipient_id}, "message": {"text": text}},
        )


async def publish_to_facebook(
    post_text: str,
    image_url: Optional[str] = None,
    scheduled_dt: Optional[datetime] = None,
) -> dict:
    """Publikuje post tekstowy lub ze zdjęciem (teraz lub zaplanowany)."""
    post_number = await rdb.incr("spotted:post_counter")
    final_message = f"#{post_number}\n{post_text}".strip()

    payload = {
        "access_token": PAGE_ACCESS_TOKEN,
    }

    if scheduled_dt:
        # Facebook wymaga UNIX timestamp w UTC, min. 10 min do przodu
        min_time = datetime.now(WARSAW_TZ) + timedelta(minutes=11)
        if scheduled_dt < min_time:
            scheduled_dt = min_time
        payload["published"] = "false"
        payload["scheduled_publish_time"] = int(scheduled_dt.timestamp())

    async with httpx.AsyncClient(timeout=20.0) as client:
        if image_url:
            payload["url"] = image_url
            payload["caption"] = final_message
            endpoint = f"https://graph.facebook.com/v21.0/{PAGE_ID}/photos"
        else:
            payload["message"] = final_message
            endpoint = f"https://graph.facebook.com/v21.0/{PAGE_ID}/feed"

        resp = await client.post(endpoint, data=payload)
        return resp.json()


async def download_image_bytes(url: str) -> Optional[tuple[bytes, str]]:
    """Pobiera obrazek z załącznika Messengera do analizy przez Gemini."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(url)
            if r.status_code == 200:
                mime = r.headers.get("content-type", "image/jpeg").split(";")[0]
                return r.content, mime
    except Exception:
        pass
    return None


# === LOGIKA ROZMOWY Z GEMINI + REDIS ===
async def process_user_turn(user_id: str, user_text: str, image_url: Optional[str]):
    state_key = f"spotted:user:{user_id}"
    raw_state = await rdb.get(state_key)
    state = json.loads(raw_state) if raw_state else {"history": [], "draft_text": None, "draft_image": None}

    if image_url:
        state["draft_image"] = image_url

    now_warsaw = datetime.now(WARSAW_TZ)

    # Budujemy kontekst dla Gemini
    context_lines = []
    if state["draft_text"]:
        context_lines.append(f"[Zapisany wcześniej szkic posta]: {state['draft_text']}")
    if state["draft_image"]:
        context_lines.append("[Użytkownik załączył zdjęcie do posta]")

    for msg in state["history"][-6:]:
        context_lines.append(f"{msg['role']}: {msg['text']}")

    prompt_text = "\n".join(context_lines) + f"\nUżytkownik teraz: {user_text or '(wysłał samo zdjęcie)'}"

    contents = [prompt_text]
    if image_url:
        img_data = await download_image_bytes(image_url)
        if img_data:
            img_bytes, mime_type = img_data
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))

    response = ai_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=build_system_prompt(now_warsaw),
            response_mime_type="application/json",
            response_schema=BotDecision,
            temperature=0.2,
        ),
    )

    decision = BotDecision.model_validate_json(response.text)

    if decision.clean_post_text:
        state["draft_text"] = decision.clean_post_text

    # Wykonanie akcji
    if decision.action == "publish_now":
        final_text = state["draft_text"] or user_text
        fb_res = await publish_to_facebook(final_text, image_url=state["draft_image"])
        if "id" in fb_res or "post_id" in fb_res:
            await send_fb_message(user_id, decision.reply_text)
            await rdb.delete(state_key)  # Czyścimy szkic po publikacji
        else:
            await send_fb_message(user_id, "Wystąpił błąd techniczny przy publikacji na FB. Spróbuj ponownie za chwilę.")
            print("FB API ERROR:", fb_res)

    elif decision.action == "schedule" and decision.scheduled_iso:
        try:
            sched_dt = datetime.fromisoformat(decision.scheduled_iso)
            if sched_dt.tzinfo is None:
                sched_dt = sched_dt.replace(tzinfo=WARSAW_TZ)
            final_text = state["draft_text"] or user_text
            fb_res = await publish_to_facebook(
                final_text,
                image_url=state["draft_image"],
                scheduled_dt=sched_dt,
            )
            if "id" in fb_res or "post_id" in fb_res:
                await send_fb_message(user_id, decision.reply_text)
                await rdb.delete(state_key)
            else:
                await send_fb_message(user_id, "Nie udało się zaplanować posta (sprawdź czy termin jest min. 10 min w przód).")
                print("FB SCHEDULE ERROR:", fb_res)
        except Exception as e:
            print("DATETIME PARSE ERROR:", e)
            await send_fb_message(user_id, "Nie zrozumiałem dokładnej godziny. Podaj proszę jeszcze raz (np. 'jutro o 18:00').")

    elif decision.action in ("reject_ad", "reject_violation"):
        await send_fb_message(user_id, decision.reply_text)
        await rdb.delete(state_key)

    else:
        # ask_time lub chat -> zapisujemy stan na 24h
        state["history"].append({"role": "Użytkownik", "text": user_text or "[zdjęcie]"})
        state["history"].append({"role": "Moderator", "text": decision.reply_text})
        await rdb.set(state_key, json.dumps(state), ex=86400)
        await send_fb_message(user_id, decision.reply_text)


# === ENDPOINTY FASTAPI ===
@app.get("/webhook")
async def verify(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == VERIFY_TOKEN:
        return PlainTextResponse(params.get("hub.challenge"))
    return Response(status_code=403)


@app.post("/webhook")
async def webhook(request: Request):
    data = await request.json()
    if data.get("object") != "page":
        return {"status": "ignored"}

    for entry in data.get("entry", []):
        for messaging in entry.get("messaging", []):
            # Ignoruj echa wiadomości wysłanych przez samego bota
            if messaging.get("message", {}).get("is_echo"):
                continue

            sender_id = messaging["sender"]["id"]
            msg = messaging.get("message", {})
            text = msg.get("text", "")
            image_url = None

            for att in msg.get("attachments", []):
                if att.get("type") == "image":
                    image_url = att.get("payload", {}).get("url")
                    break

            if text or image_url:
                await process_user_turn(sender_id, text, image_url)

    return {"status": "ok"}
