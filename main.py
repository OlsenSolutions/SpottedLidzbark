import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
from datetime import datetime, timedelta
from typing import Literal, Optional
from weakref import WeakValueDictionary
from zoneinfo import ZoneInfo

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from panel import MIN_PASSWORD_LENGTH, create_panel_router, record_activity

# === ZMIENNE ŚRODOWISKOWE ===
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
PAGE_ACCESS_TOKEN = os.getenv("PAGE_ACCESS_TOKEN")
PAGE_ID = os.getenv("PAGE_ID")
APP_SECRET = os.getenv("APP_SECRET")  # Opcjonalnie: Klucz tajny aplikacji z Meta Basic Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
# Opcjonalnie: tajna komenda zerująca licznik postów. Bez tej zmiennej reset jest wyłączony.
RESET_COMMAND = os.getenv("RESET_COMMAND", "").strip()
# Opcjonalnie: hasło do panelu moderatora pod /panel (min. 12 znaków). Bez niego panel jest wyłączony.
PANEL_PASSWORD = os.getenv("PANEL_PASSWORD", "").strip()
PANEL_ENABLED = len(PANEL_PASSWORD) >= MIN_PASSWORD_LENGTH

GRAPH_API_BASE = "https://graph.facebook.com/v21.0"
WARSAW_TZ = ZoneInfo("Europe/Warsaw")
CONTACT_EMAIL = "spotted.lidzbarkw@gmail.com"
SESSION_TTL_SECONDS = 7200  # 2 godziny — po tym czasie niedokończony szkic wygasa
PROCESSED_TTL_SECONDS = 172800  # 48 godzin — tak długo pamiętamy ID obsłużonych wiadomości

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_RETRY_DELAYS = (1.0, 2.0, 4.0)  # przerwy w sekundach przed kolejnymi próbami
GEMINI_TIMEOUT_MS = 20000

INTRO_TTL_SECONDS = 86400  # 24 godziny — po tym czasie bot przedstawia się ponownie

INTRO_TEXT = (
    "Cześć, jestem inteligentnym asystentem AI Spotted! 🤖\n"
    "Hi, I'm the Spotted AI assistant!"
)
WELCOME_TEXT = (
    "Wyślij mi treść ogłoszenia (możesz dodać zdjęcia), a zapytam, kiedy je opublikować: "
    "od razu czy o wybranej godzinie. Post pojawi się na stronie anonimowo.\n\n"
    "Send me your announcement (photos are welcome) and I will ask when to publish it: "
    "now or at a chosen time. It will appear on the Page anonymously."
)
UNSUPPORTED_TEXT = (
    "Obsługuję tylko tekst i zdjęcia. Filmów, nagrań głosowych, plików i naklejek nie mogę opublikować.\n\n"
    "I can only handle text and photos, not videos, voice messages, files or stickers."
)

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
rdb = redis.from_url(REDIS_URL, decode_responses=True)

# Wiadomości jednej osoby obsługujemy po kolei, żeby szkic się nie nadpisywał
user_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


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
            "update_scheduled: w pamięci jest [Zaplanowany post użytkownika], a użytkownik dopisuje do niego szczegóły, poprawia treść, zmienia godzinę lub dosyła zdjęcie (np. 'dopisz, że...', 'a dodaj jeszcze...', 'popraw na...', 'zmień godzinę na...'); "
            "delete_scheduled: użytkownik prosi o usunięcie, anulowanie lub skasowanie swojego zaplanowanego posta (np. 'usuń post', 'anuluj to ogłoszenie', 'skasuj zaplanowany wpis'); "
            "reject_ad: reklama firmy lub zarobkowo świadczonych usług (NIE dotyczy osób prywatnych, które chcą coś sprzedać, kupić, oddać lub zamienić); "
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
    scheduled_post_number: Optional[int] = Field(
        default=None,
        description=(
            "Przy action='update_scheduled' lub 'delete_scheduled': numer zaplanowanego posta, którego dotyczy prośba "
            "(sama liczba, np. 12 dla #12). Zostaw puste, jeśli użytkownik ma kilka zaplanowanych postów "
            "i nie wiadomo, o który chodzi."
        ),
    )


def build_system_prompt(now_warsaw: datetime) -> str:
    return f"""Jesteś moderatorem fanpage'a 'Spotted Lidzbark Warmiński i okolice'.
Aktualna data i godzina w Polsce: {now_warsaw.strftime('%Y-%m-%d %H:%M (%A)')}.

Zasady działania:
1. Składasz zgłoszenie z wszystkich wiadomości i zdjęć wysłanych w bieżącej sesji. Jeśli użytkownik wysyła zgłoszenie w kilku wiadomościach z rzędu (np. najpierw tekst, potem doprecyzowanie, potem zdjęcie), zredaguj wszystkie te informacje w spójny tekst w polu `clean_post_text`, usuwając zwroty skierowane do Ciebie (np. "dopisz jeszcze", "wrzuć to").
2. EDYCJA ZAPLANOWANEGO POSTA (action='update_scheduled'): Jeśli w kontekście znajduje się informacja `[Zaplanowany post użytkownika]` i użytkownik dopisuje lub poprawia szczegóły (np. "dopisz, że to był Samsung X11", "a dodaj jeszcze...", "popraw...", "zmień godzinę na...", "dorzuć to zdjęcie") zamiast zaczynać zupełnie nowy, niezwiązany temat — OBOWIĄZKOWO ustaw `action='update_scheduled'` (NIGDY `ask_time` ani `schedule`!). Zredaguj czystą, finalną treść posta w `clean_post_text` BEZ słów polecenia skierowanego do Ciebie (np. z "Zgubiłem telefon" + "Dopisz, że to był Samsung X11" ma powstać: "Zgubiłem telefon Samsung X11."). Jeśli dodatkowo zmienił godzinę publikacji, podaj ją w `scheduled_iso` (w przeciwnym razie zostaw `scheduled_iso` puste). Numer edytowanego posta podaj w `scheduled_post_number`; gdy zaplanowanych postów jest kilka i nie wiadomo, o który chodzi, zostaw to pole puste. Jeśli użytkownik podaje całą nową treść (np. "zmień treść na: ..."), zastąp nią starą. Jeśli pisze tylko, że chce coś zmienić, ale nie podaje co, zostaw `clean_post_text` puste. Zmieniona treść i nowe zdjęcia podlegają zasadom 8 i 9 tak samo jak nowe ogłoszenie: jeśli je łamią, ustaw `reject_ad` lub `reject_violation` i dodaj w odpowiedzi, że zaplanowany post pozostaje bez zmian.
3. USUWANIE ZAPLANOWANEGO POSTA (action='delete_scheduled'): Jeśli użytkownik prosi o usunięcie, skasowanie lub anulowanie zaplanowanego posta (np. "usuń post", "anuluj", "skasuj to"), ustaw `action='delete_scheduled'` i podaj numer posta w `scheduled_post_number` (puste, jeśli postów jest kilka i nie wiadomo, o który chodzi).
4. PODZIĘKOWANIA I POTWIERDZENIA (action='chat'): Jeśli użytkownik pisze tylko "dziękuję", "ok", "nie, to wszystko", "super" bez nowej treści zgłoszenia, ustaw `action='chat'` i odpowiedz krótko.
5. ZAWSZE PYTAJ O TERMIN DLA NOWEGO POSTA (action='ask_time'): Jeśli użytkownik wysyła zupełnie NOWE ogłoszenie (nie jest to dopisek do `[Zaplanowany post użytkownika]`), dopóki wyraźnie nie napisze, kiedy opublikować (np. "teraz", "od razu", "jutro o 19:00"), ustaw `action='ask_time'`, zaktualizuj `clean_post_text` i zapytaj krótko: "Dodałem! Czy wrzucić to teraz, czy zaplanować na konkretną godzinę? (Jeśli chcesz coś jeszcze dopisać lub dosłać zdjęcie, śmiało)".
6. PUBLIKACJA TERAZ (action='publish_now'): Ustaw TYLKO wtedy, gdy użytkownik wyraźnie odpowie, że chce wrzucić nowy szkic teraz/od razu.
7. PLANOWANIE NOWEGO POSTA (action='schedule'): Ustaw TYLKO wtedy, gdy użytkownik poda godzinę/dzień dla nowego szkicu. Wylicz dokładną datę względem {now_warsaw.strftime('%Y-%m-%d %H:%M')} w `scheduled_iso`.
8. ODRZUCAJ REKLAMY FIRM (action='reject_ad'): promocje firm, sklepów i zarobkowo świadczonych usług. NIE odrzucaj prywatnych ogłoszeń mieszkańców, którzy chcą coś sprzedać, kupić, oddać, zamienić lub wynająć (np. "Sprzedam bilet", "Sprzedam rower", "Kupię wózek") — to zwykłe zgłoszenia, więc postępuj z nimi według punktów 1–7. Jeśli nie widać wyraźnie, że pisze firma, uznaj ogłoszenie za prywatne. Przy odrzuceniu odpisz: "W sprawach reklam i ogłoszeń komercyjnych prosimy o kontakt mailowy: {CONTACT_EMAIL}".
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


async def record_panel_activity(
    direction: str, user_id: str, text: str, image_count: int = 0
) -> None:
    """Dopisuje wiadomość do listy w panelu; błąd panelu nie może zatrzymać bota."""
    if not PANEL_ENABLED or (RESET_COMMAND and text.strip() == RESET_COMMAND):
        return
    try:
        await record_activity(rdb, direction, user_id, text, image_count)
    except redis.RedisError as exc:
        print("PANEL ACTIVITY ERROR:", type(exc).__name__)


async def send_fb_message(recipient_id: str, text: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{GRAPH_API_BASE}/me/messages",
                params={"access_token": PAGE_ACCESS_TOKEN},
                json={"recipient": {"id": recipient_id}, "message": {"text": text}},
            )
            if resp.status_code >= 400:
                print("FB SEND MESSAGE ERROR:", resp.status_code, resp.text)
                return False
    except httpx.HTTPError as exc:
        # Nieudana odpowiedź nie może przerwać obsługi posta, który już powstał
        print("FB SEND MESSAGE ERROR:", type(exc).__name__)
        return False
    await record_panel_activity("out", recipient_id, text)
    return True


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
            photo_json = resp.json()
            if "id" in photo_json:
                photo_json["photo_ids"] = [photo_json["id"]]
            return photo_json, post_number, scheduled_ts

        attached_media = []
        for url in image_urls:
            up = await client.post(
                f"{GRAPH_API_BASE}/me/photos",
                data={"access_token": PAGE_ACCESS_TOKEN, "url": url, "published": "false"},
            )
            up_json = up.json()
            if "id" in up_json:
                attached_media.append({"media_fbid": up_json["id"]})

        # Edycja nie może po cichu zgubić zdjęć, które były już w poście
        if existing_post_number is not None and len(attached_media) != len(image_urls):
            return {"error": "photo upload failed"}, post_number, scheduled_ts

        payload = {
            "access_token": PAGE_ACCESS_TOKEN,
            "message": final_message,
            "attached_media": json.dumps(attached_media),
            **schedule_params,
        }
        resp = await client.post(f"{GRAPH_API_BASE}/me/feed", data=payload)
        album_json = resp.json()
        album_json["photo_ids"] = [media["media_fbid"] for media in attached_media]
        return album_json, post_number, scheduled_ts


async def refresh_image_urls(image_urls: list[str], photo_ids: list[str]) -> list[str]:
    """Linki do zdjęć z Messengera wygasają, więc bierze świeże linki do kopii na Facebooku."""
    if len(photo_ids) != len(image_urls):
        return image_urls
    fresh = []
    async with httpx.AsyncClient(timeout=20.0) as client:
        for url, photo_id in zip(image_urls, photo_ids):
            try:
                resp = await client.get(
                    f"{GRAPH_API_BASE}/{photo_id}",
                    params={"access_token": PAGE_ACCESS_TOKEN, "fields": "images"},
                )
                fresh.append(resp.json()["images"][0]["source"])
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                print("FB PHOTO REFRESH ERROR:", photo_id, type(exc).__name__)
                fresh.append(url)
    return fresh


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
    # planujemy zaktualizowany wpis pod tym samym numerem #N i dopiero potem usuwamy stary,
    # żeby nieudana edycja nigdy nie skasowała ogłoszenia
    fresh_images = await refresh_image_urls(old_images, scheduled_record.get("photo_ids", []))
    fb_res, _, final_ts = await publish_to_facebook(
        post_text=new_post_text,
        image_urls=fresh_images + merged_images[len(old_images):],
        scheduled_dt=target_dt,
        existing_post_number=post_number,
    )
    new_post_id = fb_res.get("post_id") or fb_res.get("id")
    if new_post_id and final_ts:
        try:
            deleted = await delete_facebook_post(old_post_id)
        except httpx.HTTPError as exc:
            # Nie wiadomo, czy stary wpis zniknął. Lepszy możliwy duplikat niż utrata ogłoszenia
            print("FB DELETE OLD POST UNKNOWN:", old_post_id, type(exc).__name__)
            deleted = True
        if not deleted:
            # Stary wpis już się opublikował albo usunął go administrator: wycofujemy nowy
            await delete_facebook_post(new_post_id)
            return False, None
        updated_record = {
            "post_id": new_post_id,
            "post_number": post_number,
            "post_text": new_post_text,
            "image_urls": merged_images,
            "photo_ids": fb_res.get("photo_ids", []),
            "scheduled_ts": final_ts,
        }
        return True, updated_record

    print("FB RE-SCHEDULE ERROR:", fb_res)
    return False, None


async def download_image_bytes(url: str) -> Optional[tuple[bytes, str]]:
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            r = await client.get(url)
            mime = r.headers.get("content-type", "image/jpeg").split(";")[0]
            if r.status_code == 200 and mime.startswith("image/"):
                return r.content, mime
            print("IMAGE DOWNLOAD ERROR:", r.status_code, mime)
    except Exception as exc:
        print("IMAGE DOWNLOAD ERROR:", exc)
    return None


async def ask_gemini(contents: list, now_warsaw: datetime) -> BotDecision:
    """Pyta Gemini o decyzję, ponawiając próbę przy chwilowym błędzie lub uszkodzonej odpowiedzi."""
    for attempt in range(len(GEMINI_RETRY_DELAYS) + 1):
        try:
            response = await ai_client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=build_system_prompt(now_warsaw),
                    response_mime_type="application/json",
                    response_schema=BotDecision,
                    temperature=0.1,
                    http_options=types.HttpOptions(
                        timeout=GEMINI_TIMEOUT_MS,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                ),
            )
            return BotDecision.model_validate_json(response.text or "")
        except Exception as exc:
            print(f"GEMINI API ERROR (attempt {attempt + 1}):", type(exc).__name__, exc)
            # Błędny klucz lub zapytanie nie naprawi się samo; limit (429) i timeout (408) mogą
            permanent = isinstance(exc, errors.ClientError) and exc.code not in (408, 429)
            if permanent or attempt == len(GEMINI_RETRY_DELAYS):
                raise
        await asyncio.sleep(GEMINI_RETRY_DELAYS[attempt])
    raise RuntimeError("unreachable")


# === ZAPLANOWANE POSTY UŻYTKOWNIKA ===
async def load_scheduled_posts(user_id: str) -> list[dict]:
    """Zwraca posty użytkownika, które jeszcze czekają na publikację."""
    raw = await rdb.get(f"spotted:scheduled:{user_id}")
    records = json.loads(raw) if raw else []
    if isinstance(records, dict):  # starszy zapis: tylko jeden, ostatni post
        records = [records]
    now_ts = datetime.now(WARSAW_TZ).timestamp()
    return [record for record in records if record["scheduled_ts"] > now_ts]


async def save_scheduled_posts(user_id: str, records: list[dict]) -> None:
    key = f"spotted:scheduled:{user_id}"
    if not records:
        await rdb.delete(key)
        return
    last_ts = max(record["scheduled_ts"] for record in records)
    ttl = max(60, last_ts - int(datetime.now(WARSAW_TZ).timestamp()))
    await rdb.set(key, json.dumps(records), ex=ttl)


def format_post_time(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=WARSAW_TZ).strftime("%d.%m.%Y, %H:%M")


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def pick_scheduled_post(records: list[dict], number: Optional[int]) -> Optional[dict]:
    """Wybiera post po numerze; bez numeru tylko wtedy, gdy jest dokładnie jeden."""
    if number is None:
        return records[0] if len(records) == 1 else None
    return next((record for record in records if record["post_number"] == number), None)


def which_post_question(records: list[dict]) -> str:
    lines = [
        f"#{record['post_number']} ({format_post_time(record['scheduled_ts'])}): "
        f"{shorten(record['post_text'], 60) or '(samo zdjęcie)'}"
        for record in records[:15]
    ]
    return "Którego zaplanowanego posta to dotyczy? Podaj jego numer.\n\n" + "\n".join(lines)


# === LOGIKA ROZMOWY Z GEMINI + REDIS ===
async def process_user_turn(user_id: str, user_text: str, new_image_urls: list[str]) -> None:
    state_key = f"spotted:user:{user_id}"
    scheduled_key = f"spotted:scheduled:{user_id}"

    if RESET_COMMAND and user_text.strip() == RESET_COMMAND:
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

    # Zdjęcia, którego nie da się pobrać, nie można zmoderować, więc nie trafia do szkicu
    images = await asyncio.gather(*(download_image_bytes(url) for url in new_image_urls))
    if any(image is None for image in images):
        await send_fb_message(
            user_id,
            "Nie udało mi się pobrać zdjęcia, więc nie dodałem tej wiadomości do ogłoszenia. "
            "Wyślij ją proszę ponownie razem ze zdjęciem.\n\n"
            "I could not download the photo, so this message was not added. Please send it again.",
        )
        return

    raw_state = await rdb.get(state_key)
    state = (
        json.loads(raw_state)
        if raw_state
        else {"history": [], "draft_text": "", "draft_images": []}
    )

    scheduled_posts = await load_scheduled_posts(user_id)

    for img_url in new_image_urls:
        if img_url not in state["draft_images"]:
            state["draft_images"].append(img_url)

    now_warsaw = datetime.now(WARSAW_TZ)

    context_lines = []
    for scheduled_record in scheduled_posts:
        sched_time_str = datetime.fromtimestamp(
            scheduled_record["scheduled_ts"], tz=WARSAW_TZ
        ).strftime("%Y-%m-%d %H:%M")
        context_lines.append(
            f"[Zaplanowany post użytkownika (nr #{scheduled_record['post_number']}, publikacja: {sched_time_str})]: {scheduled_record['post_text']}"
        )
        if scheduled_record.get("image_urls"):
            context_lines.append(
                f"[Liczba zdjęć w zaplanowanym poście #{scheduled_record['post_number']}]: {len(scheduled_record['image_urls'])}"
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
    for img_bytes, mime_type in images:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))

    try:
        decision = await ask_gemini(contents, now_warsaw)
    except Exception:
        await send_fb_message(
            user_id,
            "Chwilowy problem z analizą wiadomości. Spróbuj wysłać ją ponownie za chwilę.",
        )
        return

    async def ask_back(question: str) -> None:
        """Dopytuje, zapamiętując rozmowę, żeby następna odpowiedź miała kontekst."""
        state["history"].append({"role": "Użytkownik", "text": current_input})
        state["history"].append({"role": "Moderator", "text": question})
        await rdb.set(state_key, json.dumps(state), ex=SESSION_TTL_SECONDS)
        await send_fb_message(user_id, question)

    scheduled_record = None
    if decision.action in ("update_scheduled", "delete_scheduled") and scheduled_posts:
        scheduled_record = pick_scheduled_post(scheduled_posts, decision.scheduled_post_number)
        if not scheduled_record:
            await ask_back(which_post_question(scheduled_posts))
            return
    other_posts = [record for record in scheduled_posts if record is not scheduled_record]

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
            await save_scheduled_posts(user_id, other_posts)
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
        # Gdy trwa praca nad innym, nowym szkicem, jego zdjęcia nie należą do edytowanego posta
        has_other_draft = bool(state["draft_text"])
        for img_url in new_image_urls if has_other_draft else state["draft_images"]:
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
        if new_sched_dt and int(new_sched_dt.timestamp()) // 60 == scheduled_record["scheduled_ts"] // 60:
            new_sched_dt = None  # ta sama godzina, więc wystarczy edycja w miejscu

        if (
            updated_text == scheduled_record["post_text"]
            and merged_images == scheduled_record.get("image_urls", [])
            and new_sched_dt is None
        ):
            await ask_back(
                f"Co mam zmienić w zaplanowanym poście #{scheduled_record['post_number']}? "
                "Napisz nową treść, inną godzinę albo dodaj zdjęcie.\n\n"
                f"Obecna treść:\n{shorten(scheduled_record['post_text'], 1500)}"
            )
            return

        ok, updated_record = await update_scheduled_facebook_post(
            scheduled_record=scheduled_record,
            new_post_text=updated_text,
            merged_images=merged_images,
            new_scheduled_dt=new_sched_dt,
        )
        if ok and updated_record:
            await save_scheduled_posts(user_id, other_posts + [updated_record])
            if has_other_draft:
                state["draft_images"] = [
                    url for url in state["draft_images"] if url not in new_image_urls
                ]
                await rdb.set(state_key, json.dumps(state), ex=SESSION_TTL_SECONDS)
            else:
                await rdb.delete(state_key)
            await send_fb_message(
                user_id,
                f"Zmieniłem zaplanowany post #{updated_record['post_number']}. "
                f"Publikacja: {format_post_time(updated_record['scheduled_ts'])}.\n\n"
                f"Aktualna treść:\n{shorten(updated_record['post_text'], 1500) or '(samo zdjęcie)'}",
            )
        else:
            await send_fb_message(
                user_id,
                "Nie udało się zmienić zaplanowanego posta, więc zostaje w poprzedniej wersji "
                "(być może właśnie się publikuje). Spróbuj ponownie za chwilę.",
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
                await rdb.delete(state_key)
                record = {
                    "post_id": created_post_id,
                    "post_number": post_number,
                    "post_text": final_text,
                    "image_urls": state["draft_images"],
                    "photo_ids": fb_res.get("photo_ids", []),
                    "scheduled_ts": final_ts,
                }
                await save_scheduled_posts(user_id, scheduled_posts + [record])
                await send_fb_message(
                    user_id,
                    f"{decision.reply_text}\n\n"
                    f"To post #{post_number}. Do czasu publikacji możesz tu napisać, "
                    "co w nim zmienić, albo poprosić o usunięcie.",
                )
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


async def handle_messaging_event(messaging: dict) -> None:
    """Obsługuje jedno zdarzenie z webhooka, pomijając ponowione dostarczenia."""
    msg = messaging.get("message") or {}
    postback = messaging.get("postback")
    if msg.get("is_echo") or not (msg or postback):
        return

    sender_id = messaging["sender"]["id"]
    text = msg.get("text", "")
    image_urls = []
    unsupported = False
    for att in msg.get("attachments", []):
        payload = att.get("payload") or {}
        if att.get("type") == "image" and not payload.get("sticker_id"):
            if payload.get("url"):
                image_urls.append(payload["url"])
        elif att.get("type") in ("image", "video", "audio", "file") or not text:
            unsupported = True

    event_id = (
        msg.get("mid")
        or (postback or {}).get("mid")
        or f"{sender_id}:{messaging.get('timestamp')}"
    )
    is_new = await rdb.set(
        f"spotted:processed:{event_id}", "1", nx=True, ex=PROCESSED_TTL_SECONDS
    )
    if not is_new:
        return

    if postback:
        await record_panel_activity("in", sender_id, "(Get Started button)")
    else:
        await record_panel_activity("in", sender_id, text or "(no text)", len(image_urls))

    lock = user_locks.setdefault(sender_id, asyncio.Lock())
    async with lock:
        try:
            # Rozmówca musi wiedzieć, że pisze z AI (AI Act, zasady Messengera)
            if await rdb.set(f"spotted:intro:{sender_id}", "1", nx=True, ex=INTRO_TTL_SECONDS):
                await send_fb_message(sender_id, INTRO_TEXT)
            if postback:
                await send_fb_message(sender_id, WELCOME_TEXT)
                return
            if unsupported:
                await send_fb_message(sender_id, UNSUPPORTED_TEXT)
            if text or image_urls:
                await process_user_turn(sender_id, text, image_urls)
        except Exception as exc:
            # Nie zwracamy błędu do Meta: ponowienie mogłoby opublikować post drugi raz
            print("PROCESSING ERROR:", type(exc).__name__, exc)
            await send_fb_message(
                sender_id,
                "Wystąpił błąd techniczny. Zanim wyślesz wiadomość ponownie, sprawdź, "
                "czy post nie pojawił się już na stronie.",
            )


# === PANEL MODERATORA ===
if PANEL_ENABLED:
    app.include_router(
        create_panel_router(
            rdb, PANEL_PASSWORD, GRAPH_API_BASE, PAGE_ACCESS_TOKEN, send_fb_message
        )
    )


# === ENDPOINTY FASTAPI ===
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def home():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Spotted Lidzbark Bot</title>
  <style>body{font-family:sans-serif;max-width:720px;margin:40px auto;padding:0 16px;line-height:1.6;}</style>
</head>
<body>
  <h1>Spotted Lidzbark Bot</h1>
  <p>This is the backend of the Messenger bot for the Facebook Page <strong>Spotted Lidzbark Warmiński i okolice</strong>. Residents use the bot in Messenger. There is no login on this website.</p>
  <h2>How it works</h2>
  <ol>
    <li>Send the Page a message in Messenger with the text of your announcement. You can add photos.</li>
    <li>The bot checks the content and asks when to publish it.</li>
    <li>Reply "teraz" (now) or give a time, for example "jutro o 18:00" (tomorrow at 18:00).</li>
    <li>The post appears on the Page, without the sender's name.</li>
  </ol>
  <p lang="pl">Bot przyjmuje anonimowe ogłoszenia mieszkańców przez Messengera i publikuje je na stronie Spotted Lidzbark Warmiński i okolice.</p>
  <p><a href="/privacy">Privacy policy / Polityka prywatności</a></p>
</body>
</html>"""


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
  <h2>Administrator i podmioty przetwarzające dane</h2>
  <p>Administratorem danych jest <strong>Olsen Solutions Tomasz Rozwadowski</strong> (Polska). Korzystamy z usług:</p>
  <ul>
    <li><strong>Google LLC</strong> (Gemini API): automatyczna moderacja treści i zdjęć oraz przygotowanie odpowiedzi,</li>
    <li><strong>Railway Corp.</strong>: hosting aplikacji i tymczasowej pamięci podręcznej (Redis).</li>
  </ul>
  <p>Wiadomości są wysyłane przez Messengera, a posty publikowane na Facebooku, czyli w usługach firmy Meta.</p>
  <h2>Przechowywanie i usuwanie danych użytkowników</h2>
  <p>Treść robocza zgłoszenia jest przechowywana tymczasowo w pamięci podręcznej maksymalnie przez 2 godziny (lub do momentu publikacji zaplanowanego posta), po czym jest automatycznie i trwale usuwana. Techniczne identyfikatory wiadomości, bez ich treści, przechowujemy do 48 godzin, aby nie opublikować tego samego zgłoszenia dwa razy. Przez 24 godziny pamiętamy też, że bot już się przedstawił danej osobie. Wiadomości z ostatnich 2 godzin może zobaczyć moderator strony w zabezpieczonym hasłem panelu i na nie odpowiedzieć. Opublikowane posty nie zawierają danych osobowych nadawcy.</p>
  <p>W celu wcześniejszego usunięcia danych lub w innych sprawach związanych z prywatnością skontaktuj się z administratorem: <a href="mailto:spotted.lidzbarkw@gmail.com">spotted.lidzbarkw@gmail.com</a>.</p>
  <div lang="en">
    <h2>Privacy policy in English</h2>
    <p>Messages and photos sent in Messenger to the Page <strong>Spotted Lidzbark Warmiński i okolice</strong> are processed automatically, only to moderate and publish anonymous submissions on the Page.</p>
    <p>The data controller is <strong>Olsen Solutions Tomasz Rozwadowski</strong> (Poland). We use <strong>Google LLC</strong> (Gemini API) to moderate text and photos and prepare replies, and <strong>Railway Corp.</strong> to host the application and its temporary storage (Redis). Messages are sent through Messenger and posts are published on Facebook, which are Meta services.</p>
    <p>Draft submissions are kept for up to 2 hours, or until a scheduled post is published, and are then deleted automatically. Technical message identifiers, without message content, are kept for up to 48 hours to prevent duplicate posts. For 24 hours we also remember that the bot has introduced itself to a given person. Messages from the last 2 hours can be seen and answered by the Page's moderator in a password-protected panel. Published posts do not contain the sender's personal data.</p>
    <p>To have your data deleted earlier, or for other privacy questions, contact <a href="mailto:spotted.lidzbarkw@gmail.com">spotted.lidzbarkw@gmail.com</a>.</p>
  </div>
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
            await handle_messaging_event(messaging)

    return {"status": "ok"}
