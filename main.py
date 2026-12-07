import os
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
import httpx

app = FastAPI()

VERIFY_TOKEN = os.getenv("VERIFY_TOKEN", "moj_tajny_token")
PAGE_ACCESS_TOKEN = os.getenv("PAGE_ACCESS_TOKEN")
PAGE_ID = os.getenv("PAGE_ID")

@app.get("/webhook")
async def verify(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == VERIFY_TOKEN:
        return PlainTextResponse(params.get("hub.challenge"))
    return Response(status_code=403)

@app.post("/webhook")
async def webhook(request: Request):
    data = await request.json()
    # Tu później dorzucimy logikę (moderacja + LLM + postowanie)
    print(data)  # na razie tylko log
    return {"status": "ok"}

# Prosta funkcja do wysyłania odpowiedzi na Messenger
async def send_message(recipient_id: str, text: str):
    async with httpx.AsyncClient() as client:
        await client.post(
            f"https://graph.facebook.com/v21.0/{PAGE_ID}/messages",
            params={"access_token": PAGE_ACCESS_TOKEN},
            json={
                "recipient": {"id": recipient_id},
                "message": {"text": text}
            }
        )
