# Stream protocol

`GET /v1/stream` upgrades to a WebSocket. One connection is one live
transcription.

## Connecting

Authenticate with `Authorization: Bearer <token>`. Clients that cannot set
headers (browsers) may use `?token=<token>`; the header is preferred, and the
service strips query strings from its logs. Use `wss://` when the service is
behind TLS.

## Client to server

| Frame | Meaning |
| --- | --- |
| Text, first frame (optional), `{"language": "it"}` | Force the language for the whole stream. The value is a 2-3 letter code. Omit the frame, or the key, to let the language rule choose. |
| Binary | Audio: PCM signed 16-bit little-endian, 16 kHz, mono, any chunk size. |
| Text `{"end": true}` | No more audio: flush, send the final text, close. |

Sending audio first, with no text frame, is fine. A text frame must be a JSON
object.

## Server to client

Text frames carrying JSON:

| Frame | Meaning |
| --- | --- |
| `{"partial": "..."}` | The words heard so far that are not yet agreed on. Replaces the previous partial; it may change or shrink. Sent only when it changes. |
| `{"final": "..."}` | Words that are committed and will not change. Append these. Finals can arrive mid-sentence. |
| `{"done": true}` | The last frame before a normal close. |

About once per second of new audio the service decodes the rolling buffer. A
word becomes final once two consecutive passes agree on it. Streams do not
report the language per frame, but it is applied per sentence: after a final
that ends a sentence (`.`, `?`, `!`) the buffer is cut and the next sentence
chooses its language again (preferred language if recognised, else the
fallback), unless the stream forced one. A second of speech is often too little
to tell the language, so a sentence starts in the preferred language and leaves it
only when the fallback is at least 80% likely, or when 5 seconds of speech are
still not recognised as the preferred language. If the speech stops before that
(a 2-second pause, or the end of the stream), the preferred language is kept.
Until the language is clear you get only partials, and they may change language.
The buffer never holds more than 30 s; when it fills, the oldest unconfirmed words are committed.

## Close codes

| Code | When |
| --- | --- |
| 1000 | Normal end: the client sent `{"end": true}`, or 60 s passed without audio. Both send the remaining finals and `{"done": true}` first. |
| 1001 | The client went away (or the server is stopping); nothing more is sent. |
| 1007 | A text frame was not a JSON object, or `language` was not a 2-3 letter code. |
| 1008 | Missing or invalid token. |
| 1011 | Internal error (for example the token store cannot be read). |
| 1013 | Try again later: 8 streams are already open, or the model is still loading. |

## Minimal Python client

```python
import asyncio
import json
import websockets  # pip install "websockets>=14" (for additional_headers)

URL = "wss://my-box.example.ts.net/v1/stream"
TOKEN = "<the app's token>"


async def main(pcm_path: str) -> None:
    async with websockets.connect(
        URL, additional_headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        await ws.send(json.dumps({"language": "it"}))  # optional

        async def send() -> None:
            with open(pcm_path, "rb") as f:  # raw s16le 16 kHz mono
                while chunk := f.read(3200):  # 100 ms
                    await ws.send(chunk)
                    await asyncio.sleep(0.1)
            await ws.send(json.dumps({"end": True}))

        sender = asyncio.create_task(send())
        async for message in ws:
            event = json.loads(message)
            if "partial" in event:
                print("...", event["partial"])
            elif "final" in event:
                print(event["final"])
            elif event.get("done"):
                break
        await sender


asyncio.run(main("speech.pcm"))
```
