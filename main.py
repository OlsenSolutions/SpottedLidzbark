from contextlib import asynccontextmanager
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await rdb.aclose()


app = FastAPI(title="Spotted Lidzbark Warmiński Bot", lifespan=lifespan)


# === MODEL DECYZJI GEMINI ===
class BotDecision(BaseModel):
    action: Literal[
        "ask_time",
        "publish_now",
        "schedule",
        "update_scheduled",
        "delete_scheduled",
        "reject_ad",
        "reject_violation",
        "chat",
    ] = Field(
        description=(
            "ask_time: użytkownik wysłał treść lub zdjęcie NOWEGO ogłoszenia (gdy nie ma zaplanowanego posta lub wyraźnie zaczyna nowy temat), ale NIE określił jeszcze terminu publikacji; "
            "publish_now: użytkownik wyraźnie potwierdził publikację TERAZ (np. 'teraz', 'od razu', 'wrzucaj', 'ok wrzuć'); "
            "schedule: użytkownik wyraźnie podał konkretną datę lub godzinę w przyszłości dla nowego zgłoszenia (np. 'jutro o 18', 'za godzinę', 'o 20:00'); "
            "update_scheduled: w pamięci jest [Ostatnio zaplanowany post użytkownika], a użytkownik dopisuje do niego szczegóły, poprawia treść, zmienia godzinę lub dosyła zdjęcie (np. 'dopisz, że...', 'a dodaj jeszcze...', 'popraw na...', 'zmień godzinę na...'); "
            "delete_scheduled: użytkownik prosi o usunięcie, anulowanie lub skasowanie swojego zaplanowanego posta (np. 'usuń post', 'anuluj to ogłoszenie', 'skasuj zaplanowany wpis'); "
            "reject_ad: reklama firmy, usługi, ogłoszenie komercyjne/sprzedażowe; "
            "reject_violation: hejt, wyzywanie konkretnych osób z imienia/nazwiska, groźby, RODO, NSFW, treści nielegalne; "
            "chat: powitanie, podziękowanie ('dziękuję', 'ok', 'to wszystko') lub pytanie ogólne bez treści ogłoszenia."
        )
    )
    reply_text: str = Field(
        description="Krótka, naturalna odpowiedź po polsku do wysłania na Messengerze."
    )
    clean_post_text: Optional[str] = Field(
        default=None,
        description=(
            "Czysta, gotowa do publikacji treść samego ogłoszenia — BEZ poleceń kierowanych do bota "
            "(usuń zwroty typu 'Dopisz, że...', 'A dodaj jeszcze, że...', 'Popraw...', 'Wrzuć to'). "
            "Przy action='update_scheduled' zredaguj spójnie dotychczasową treść posta z nową informacją."
        ),
    )
    scheduled_iso: Optional[str] = Field(
        default=None,
        description="Jeśli action='schedule' lub jeśli przy action='update_scheduled' użytkownik poprosił także o zmianę godziny publikacji — dokładny czas w ISO 8601 w strefie Europe/Warsaw.",
    )


def build_system_prompt(now_warsaw: datetime) -> str:
    return f"""Jesteś moderatorem fanpage'a 'Spotted Lidzbark Warmiński i okolice'.
Aktualna data i godzina w Polsce: {now_warsaw.strftime('%Y-%m-%d %H:%M (%A)')}.

Zasady działania:
1. Składasz zgłoszenie z wszystkich wiadomości i zdjęć wysłanych w bieżącej sesji. Jeśli użytkownik wysyła zgłoszenie w kilku wiadomościach z rzędu (np. najpierw tekst, potem doprecyzowanie, potem zdjęcie), zredaguj wszystkie te informacje w spójny tekst w polu `clean_post_text`, usuwając zwroty skierowane do Ciebie (np. "dopisz jeszcze", "wrzuć to").
2. EDYCJA ZAPLANOWANEGO POSTA (action='update_scheduled'): Jeśli w kontekście znajduje się informacja `[Ostatnio zaplanowany post użytkownika]` i użytkownik dopisuje lub poprawia szczegóły (np. "dopisz, że to był Samsung X11", "a dodaj jeszcze...", "popraw...", "zmień godzinę na...", "dorzuć to zdjęcie") zamiast zaczynać zupełnie nowy, niezwiązany temat — OBOWIĄZKOWO ustaw `action='update_scheduled'` (NIGDY `ask_time` ani `schedule`!). Zredaguj czystą, finalną treść posta w `clean_post_text` BEZ słów polecenia skierowanego do Ciebie (np. z "Zgubiłem telefon" + "Dopisz, że to był Samsung X11" ma powstać: "Zgubiłem telefon Samsung X11."). Jeśli dodatkowo zmienił godzinę publikacji, podaj ją w `scheduled_iso` (w przeciwnym razie zostaw `scheduled_iso` puste).
3. USUWANIE ZAPLANOWANEGO POSTA (action='delete_scheduled'): Jeśli użytkownik prosi o usunięcie, skasowanie lub anulowanie zaplanowanego posta (np. "usuń post", "anuluj", "skasuj to"), ustaw `action='delete_scheduled'`.
4. PODZIĘKOWANIA I POTWIERDZENIA (action='chat'): Jeśli użytkownik pisze tylko "dziękuję", "ok", "nie, to wszystko", "super" bez nowej treści zgłoszenia, ustaw `action='chat'` i odpowiedz krótko.
5. ZAWSZE PYTAJ O TERMIN DLA NOWEGO POSTA (action='ask_time'): Jeśli użytkownik wysyła zupełnie NOWE ogłoszenie (nie jest to dopisek do `[Ostatnio zaplanowany post użytkownika]`), dopóki wyraźnie nie napisze, kiedy opublikować (np. "teraz", "od razu", "jutro o 19:00"), ustaw `action='ask_time'`, zaktualizuj `clean_post_text` i zapytaj krótko: "Dodałem! Czy wrzucić to teraz, czy zaplanować na konkretną godzinę? (Jeśli chcesz coś jeszcze dopisać lub dosłać zdjęcie, śmiało)".
6. PUBLIKACJA TERAZ (action='publish_now'): Ustaw TYLKO wtedy, gdy użytkownik wyraźnie odpowie, że chce wrzucić nowy szkic teraz/od razu.
7. PLANOWANIE NOWEGO POSTA (action='schedule'): Ustaw TYLKO wtedy, gdy użytkownik poda godzinę/dzień dla nowego szkicu. Wylicz dokładną datę względem {now_warsaw.strftime('%Y-%m-%d %H:%M')} w `scheduled_iso`.
8. ODRZUCAJ REKLAMY (action='reject_ad'): promocje firm, usług, ogłoszenia komercyjne. Odpisz: "W sprawach reklam i ogłoszeń komercyjnych prosimy o kontakt mailowy: {CONTACT_EMAIL}".
9. ODRZUCAJ NARUSZENIA (action='reject_violation'): hejt, wyzywanie, pełne dane osobowe (imię i nazwisko, telefon, adres, tablice rejestracyjne przy oskarżeniach), groźby, treści 18+/NSFW (również na zdjęciach). Uprzejmie odmów."""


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


async def delete_facebook_post(post_id: str) -> bool:
    """Usuwa zaplanowany lub opublikowany post z Facebooka przez Graph API."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.delete(
            f"{GRAPH_API_BASE}/{post_id}",
            params={"access_token": PAGE_ACCESS_TOKEN},
        )
        if resp.status_code < 400:
            res_json = resp.json()
            if res_json.get("success") is True or res_json is True:
                return True
        print("FB DELETE POST ERROR:", post_id, resp.status_code, resp.text)
        return False


async def publish_to_facebook(
    post_text: str,
    image_urls: list[str],
    scheduled_dt: Optional[datetime] = None,
    existing_post_number: Optional[int] = None,
) -> tuple[dict, int, Optional[int]]:
    """Publikuje post tekstowy, z jednym zdjęciem lub albumem wielu zdjęć.
    Zwraca: (odpowiedź_fb_json, numer_posta, timestamp_publikacji_lub_None).
    """
    post_number = (
        existing_post_number
        if existing_post_number is not None
        else await rdb.incr("spotted:post_counter")
    )
    final_message = f"#{post_number}\n{post_text}".strip()

    schedule_params = {}
    scheduled_ts: Optional[int] = None
    if scheduled_dt:
        min_time = datetime.now(WARSAW_TZ) + timedelta(minutes=11)
        if scheduled_dt < min_time:
            scheduled_dt = min_time
        scheduled_ts = int(scheduled_dt.timestamp())
        schedule_params["published"] = "false"
        schedule_params["scheduled_publish_time"] = scheduled_ts

    async with httpx.AsyncClient(timeout=25.0) as client:
        if not image_urls:
            payload = {
                "access_token": PAGE_ACCESS_TOKEN,
                "message": final_message,
                **schedule_params,
            }
            resp = await client.post(f"{GRAPH_API_BASE}/me/feed", data=payload)
            return resp.json(), post_number, scheduled_ts

        if len(image_urls) == 1:
            payload = {
                "access_token": PAGE_ACCESS_TOKEN,
                "url": image_urls[0],
                "caption": final_message,
                **schedule_params,
            }
            resp = await client.post(f"{GRAPH_API_BASE}/me/photos", data=payload)
            return resp.json(), post_number, scheduled_ts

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
        return resp.json(), post_number, scheduled_ts


async def update_scheduled_facebook_post(
    scheduled_record: dict,
    new_post_text: str,
    merged_images: list[str],
    new_scheduled_dt: Optional[datetime] = None,
) -> tuple[bool, Optional[dict]]:
    """Aktualizuje zaplanowany post na FB (w miejscu dla tekstu lub przez podmianę przy nowych zdjęciach)."""
    old_post_id = scheduled_record["post_id"]
    post_number = scheduled_record["post_number"]
    old_images = scheduled_record.get("image_urls", [])
    target_dt = new_scheduled_dt or datetime.fromtimestamp(
        scheduled_record["scheduled_ts"], tz=WARSAW_TZ
    )

    images_changed = merged_images != old_images
    time_changed = new_scheduled_dt is not None

    # Jeśli zmieniły się tylko słowa (bez zmian zdjęć i bez zmiany godziny), edytujemy post w miejscu
    if not images_changed and not time_changed:
        final_message = f"#{post_number}\n{new_post_text}".strip()
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{GRAPH_API_BASE}/{old_post_id}",
                data={"access_token": PAGE_ACCESS_TOKEN, "message": final_message},
            )
            res_json = resp.json()
            if resp.status_code < 400 and res_json.get("success") is True:
                updated_record = {
                    **scheduled_record,
                    "post_text": new_post_text,
                }
                return True, updated_record
            print("FB IN-PLACE UPDATE ERROR:", res_json)

    # Jeśli doszło nowe zdjęcie (lub zmieniła się godzina / edycja w miejscu nie zadziałała):
    # usuwamy stary zaplanowany wpis i planujemy zaktualizowany pod tym samym numerem #N
    deleted = await delete_facebook_post(old_post_id)
    if not deleted:
        return False, None

    fb_res, _, final_ts = await publish_to_facebook(
        post_text=new_post_text,
        image_urls=merged_images,
        scheduled_dt=target_dt,
        existing_post_number=post_number,
    )
    new_post_id = fb_res.get("post_id") or fb_res.get("id")
    if new_post_id and final_ts:
        updated_record = {
            "post_id": new_post_id,
            "post_number": post_number,
            "post_text": new_post_text,
            "image_urls": merged_images,
            "scheduled_ts": final_ts,
        }
        return True, updated_record

    print("FB RE-SCHEDULE ERROR:", fb_res)
    return False, None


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
    scheduled_key = f"spotted:scheduled:{user_id}"

    if user_text.strip().lower() == "/resetcounterhack":
        await rdb.delete(state_key)
        await rdb.delete(scheduled_key)
        await rdb.delete("spotted:post_counter")
        await send_fb_message(
            user_id,
            "Pamięć sesji, zaplanowane szkice i licznik postów zostały wyzerowane.",
        )
        return

    if not ai_client:
        await send_fb_message(
            user_id,
            "Brak skonfigurowanego klucza GEMINI_API_KEY po stronie serwera.",
        )
        return

    raw_state = await rdb.get(state_key)
    state = (
        json.loads(raw_state)
        if raw_state
        else {"history": [], "draft_text": "", "draft_images": []}
    )

    raw_scheduled = await rdb.get(scheduled_key)
    scheduled_record = json.loads(raw_scheduled) if raw_scheduled else None

    for img_url in new_image_urls:
        if img_url not in state["draft_images"]:
            state["draft_images"].append(img_url)

    now_warsaw = datetime.now(WARSAW_TZ)

    context_lines = []
    if scheduled_record:
        sched_time_str = datetime.fromtimestamp(
            scheduled_record["scheduled_ts"], tz=WARSAW_TZ
        ).strftime("%Y-%m-%d %H:%M")
        context_lines.append(
            f"[Ostatnio zaplanowany post użytkownika (nr #{scheduled_record['post_number']}, publikacja: {sched_time_str})]: {scheduled_record['post_text']}"
        )
        if scheduled_record.get("image_urls"):
            context_lines.append(
                f"[Liczba zdjęć w zaplanowanym poście]: {len(scheduled_record['image_urls'])}"
            )

    if state["draft_text"]:
        context_lines.append(f"[Aktualnie zebrany szkic nowego posta]: {state['draft_text']}")
    if state["draft_images"]:
        context_lines.append(
            f"[Liczba załączonych zdjęć w bieżącej wiadomości/szkicu]: {len(state['draft_images'])}"
        )

    for msg in state["history"][-8:]:
        context_lines.append(f"{msg['role']}: {msg['text']}")

    current_input = (
        user_text
        if user_text
        else f"(użytkownik wysłał {len(new_image_urls)} zdjęcie/zdjęcia bez tekstu)"
    )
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
        await send_fb_message(
            user_id,
            "Chwilowy problem z analizą wiadomości. Spróbuj wysłać ją ponownie za chwilę.",
        )
        return

    # === USUWANIE ZAPLANOWANEGO POSTA ===
    if decision.action == "delete_scheduled":
        if not scheduled_record:
            await rdb.delete(state_key)
            await send_fb_message(
                user_id,
                "Nie masz obecnie żadnego aktywnego zaplanowanego posta do usunięcia (mógł się już opublikować lub wygasnąć).",
            )
            return

        deleted = await delete_facebook_post(scheduled_record["post_id"])
        if deleted:
            await rdb.delete(scheduled_key)
            await rdb.delete(state_key)
            await send_fb_message(
                user_id,
                f"Usunąłem zaplanowany post #{scheduled_record['post_number']} z harmonogramu strony.",
            )
        else:
            await send_fb_message(
                user_id,
                "Nie udało się usunąć posta przez API Facebooka (być może właśnie się publikuje lub został już usunięty ręcznie).",
            )
        return

    # === EDYCJA ZAPLANOWANEGO POSTA ===
    if decision.action == "update_scheduled":
        if not scheduled_record:
            state["draft_text"] = (decision.clean_post_text or state["draft_text"]).strip()
            state["history"].append({"role": "Użytkownik", "text": current_input})
            reply = (
                "Poprzedni post został już opublikowany na tablicy, więc nie mogę go edytować. "
                "Czy wrzucić ten dopisek jako nowy wpis teraz, czy zaplanować na konkretną godzinę?"
            )
            state["history"].append({"role": "Moderator", "text": reply})
            await rdb.set(state_key, json.dumps(state), ex=SESSION_TTL_SECONDS)
            await send_fb_message(user_id, reply)
            return

        updated_text = (decision.clean_post_text or scheduled_record["post_text"]).strip()
        merged_images = list(scheduled_record.get("image_urls", []))
        for img_url in state["draft_images"]:
            if img_url not in merged_images:
                merged_images.append(img_url)

        new_sched_dt: Optional[datetime] = None
        if decision.scheduled_iso:
            try:
                parsed_dt = datetime.fromisoformat(decision.scheduled_iso)
                new_sched_dt = (
                    parsed_dt.replace(tzinfo=WARSAW_TZ)
                    if parsed_dt.tzinfo is None
                    else parsed_dt
                )
            except Exception:
                new_sched_dt = None

        ok, updated_record = await update_scheduled_facebook_post(
            scheduled_record=scheduled_record,
            new_post_text=updated_text,
            merged_images=merged_images,
            new_scheduled_dt=new_sched_dt,
        )
        if ok and updated_record:
            ttl = max(
                60,
                updated_record["scheduled_ts"] - int(datetime.now(WARSAW_TZ).timestamp()),
            )
            await rdb.set(scheduled_key, json.dumps(updated_record), ex=ttl)
            await rdb.delete(state_key)
            await send_fb_message(user_id, decision.reply_text)
        else:
            await send_fb_message(
                user_id,
                "Nie udało się zaktualizować zaplanowanego posta (być może właśnie się publikuje).",
            )
        return

    if decision.clean_post_text:
        state["draft_text"] = decision.clean_post_text

    if decision.action == "publish_now":
        final_text = state["draft_text"].strip()
        if not final_text and not state["draft_images"]:
            await send_fb_message(
                user_id,
                "Napisz najpierw treść ogłoszenia lub wyślij zdjęcie, które mam wrzucić.",
            )
            return

        fb_res, _, _ = await publish_to_facebook(
            final_text, image_urls=state["draft_images"]
        )
        if "id" in fb_res or "post_id" in fb_res:
            await send_fb_message(user_id, decision.reply_text)
            await rdb.delete(state_key)
        else:
            await send_fb_message(
                user_id,
                "Wystąpił błąd techniczny przy publikacji na FB. Spróbuj ponownie za chwilę.",
            )
            print("FB API ERROR:", fb_res)

    elif decision.action == "schedule" and decision.scheduled_iso:
        try:
            sched_dt = datetime.fromisoformat(decision.scheduled_iso)
            if sched_dt.tzinfo is None:
                sched_dt = sched_dt.replace(tzinfo=WARSAW_TZ)

            final_text = state["draft_text"].strip()
            if not final_text and not state["draft_images"]:
                await send_fb_message(
                    user_id, "Napisz najpierw treść ogłoszenia, zanim je zaplanujemy."
                )
                return

            fb_res, post_number, final_ts = await publish_to_facebook(
                final_text,
                image_urls=state["draft_images"],
                scheduled_dt=sched_dt,
            )
            created_post_id = fb_res.get("post_id") or fb_res.get("id")
            if created_post_id and final_ts:
                await send_fb_message(user_id, decision.reply_text)
                await rdb.delete(state_key)

                ttl = max(60, final_ts - int(datetime.now(WARSAW_TZ).timestamp()))
                record = {
                    "post_id": created_post_id,
                    "post_number": post_number,
                    "post_text": final_text,
                    "image_urls": state["draft_images"],
                    "scheduled_ts": final_ts,
                }
                await rdb.set(scheduled_key, json.dumps(record), ex=ttl)
            else:
                await send_fb_message(
                    user_id,
                    "Nie udało się zaplanować posta (termin musi być min. 10 min w przód).",
                )
                print("FB SCHEDULE ERROR:", fb_res)
        except Exception as exc:
            print("DATETIME PARSE ERROR:", exc)
            await send_fb_message(
                user_id,
                "Nie zrozumiałem dokładnej godziny. Podaj proszę jeszcze raz (np. 'jutro o 18:00').",
            )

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
  <p>Treść robocza zgłoszenia jest przechowywana tymczasowo w pamięci podręcznej maksymalnie przez 2 godziny (lub do momentu publikacji zaplanowanego posta), po czym jest automatycznie i trwale usuwana. Opublikowane posty nie zawierają danych osobowych nadawcy.</p>
  <p>W celu wcześniejszego usunięcia danych lub w innych sprawach związanych z prywatnością skontaktuj się z administratorem: <a href="mailto:spotted.lidzbarkw@gmail.com">spotted.lidzbarkw@gmail.com</a>.</p>
</body>
</html>"""


@app.get("/webhook")
async def verify(request: Request):
    params = request.query_params
    if (
        params.get("hub.mode") == "subscribe"
        and params.get("hub.verify_token") == VERIFY_TOKEN
    ):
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
