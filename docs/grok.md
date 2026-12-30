# Grok Voice (hosted)

The `grok` engine serves the [`tts` contract](api.md#text-to-speech) by relaying each request to xAI's Grok Voice
API (`POST https://api.x.ai/v1/tts`). It is **hosted, not local**: no model and no GPU, nothing for argus-iris to
place or unload. xAI renders the audio, and every character is billed to the team that owns `XAI_API_KEY`
($15 per million characters as of 2026-11). Clients switch to it by URL, as with Miso, XTTS and Qwen.

When to use it: you want xAI's voices (28 built-in voices, all multilingual), or speech on a host with no GPU. Use
**XTTS** to clone voices locally: it stays the suite's cloning engine ([#51](https://github.com/smk762/argus-echo/issues/51)).
Grok's custom voices are a hosted extra.

## Run it

```sh
echo 'XAI_API_KEY=...' >> .env            # from console.x.ai; or put it in the suite file
echo "ARGUS_ECHO_CLONE_TOKENS=me:$(openssl rand -hex 32)" >> .env   # synthesis needs a named consumer's token
docker compose --profile grok up -d       # published on 127.0.0.1:8145
export ARGUS_ECHO_TOKEN=...               # that token, for the check's --speak
uvx argus-echo check http://localhost:8145 --speak "Hello from Grok." --speaker ara
```

Compose publishes the port on `ECHO_BIND`, which defaults to `127.0.0.1`: only this host reaches the engine until
you set `ECHO_BIND` to a LAN address or `0.0.0.0`. When you widen `ECHO_BIND`, set `ARGUS_ECHO_GROK_PUBLIC_URL` to the URL
clients use to fetch `/synthesise`'s WAV (`audio_url` otherwise stays `http://localhost:8145`, which a remote
client cannot reach). If that URL is not loopback, use an `https://` `ARGUS_ECHO_GROK_PUBLIC_URL`: `audio_url` is the
capability for the token-free `GET /media/{name}`, so the capability (and the audio it grants) is exposed on
that transport. Synthesis is billed, so it needs a consumer's token from
`ARGUS_ECHO_CLONE_TOKENS` wherever the port is. `ARGUS_ECHO_GROK_DAILY_CHARS` is one engine-wide total, not an allowance per
consumer: every caller shares it, and one consumer can spend all of it
([The key and login](#the-key-and-login)).

The peer name is `grok` (`ARGUS_GROK_URL`). Point a client's TTS URL at the engine's https front, e.g. `https://<service>.smk.dog/synthesise/stream`
(`http://<host>:8145` only on loopback or a network you trust). For argus-mask, set `ARGUS_GROK_URL` to that base in `~/.config/argus/mask-editor.env` (or the suite file).
The editor then offers Grok's voices from `GET /speakers` beside the default engine; it never makes Grok the
default, because every character is billed. Leave `ARGUS_MASK_TTS_URL` on a local cloning engine (XTTS): that is
the Voices page's make-a-voice target, and a hosted engine is refused there.

Home Assistant: `docker compose --profile wyoming-grok up -d` starts a Wyoming bridge on `10244` that lists every
built-in voice and custom voice. Give it a consumer's token as `ARGUS_ECHO_WYOMING_GROK_TOKEN` (add a `wyoming:<token>` pair to
`ARGUS_ECHO_CLONE_TOKENS`); without one every utterance is an empty clip, since the engine answers `401`. The bridge
sends the token over https, to loopback, or over plain http only to a host explicitly listed in
`ARGUS_ECHO_WYOMING_GROK_PLAIN_HTTP_HOSTS` (empty by default; set `grok:8031` to opt in on an isolated compose network). Compose
passes that list to this bridge as its `ARGUS_PLAIN_HTTP_KEY_HOSTS`, the name the bridge itself reads and its log
gives; the host's own `ARGUS_PLAIN_HTTP_KEY_HOSTS` does not reach it.

**The bridge's port is a way to spend that token without holding it.** Wyoming has no authentication, so anything
that can reach `10244` can synthesise through the bridge, billed to your xAI team, up to `ARGUS_ECHO_GROK_DAILY_CHARS` a day.
The port is published on `WYOMING_BIND` (`127.0.0.1` by default). Home Assistant on another machine needs it on a
LAN address: before you widen `WYOMING_BIND`, firewall `10244` to that machine, give the bridge its own consumer
(`wyoming:<token>`) so its calls are told apart in the engine's log, and size `ARGUS_ECHO_GROK_DAILY_CHARS` to what you
would let that network spend.

## How it maps onto the contract

| Route | Grok |
| --- | --- |
| `POST /synthesise/stream` | xAI's little-endian 16-bit signed PCM (`s16le`) at 24 kHz, converted chunk by chunk (`int16 / 32768.0`) to little-endian `float32` in `[-1, 1)` and sent as the contract's `pcm_f32le` (24 kHz, mono) as it arrives. Headers name `engine: grok`, `model` as the voice id, the clone, and `renderer: xai` (a third party rendered the audio) |
| `POST /synthesise` | The same audio stored as a WAV under `GROK_DATA_DIR` and served at `GET /media/{name}`; `audio_url` starts with `ARGUS_ECHO_GROK_PUBLIC_URL`. `{name}` is a uuid4 hex (`uuid.uuid4().hex` plus `.wav`). The JSON names `engine`, `model` (the voice id), `clone` and `renderer: xai`. `GET /media/{name}` takes no token: the name is the capability, so anyone who has `audio_url` can fetch the WAV. There is no directory listing. Files are removed after `ARGUS_ECHO_GROK_MEDIA_TTL_S` and beyond `ARGUS_ECHO_GROK_MEDIA_MAX_FILES`. That limit is one count for the engine, not one per consumer: fetch the WAV soon after the answer, because another consumer's requests can push it out before `ARGUS_ECHO_GROK_MEDIA_TTL_S` |
| `GET /speakers` | xAI's built-in voices (`GET /v1/tts/voices`), cached for `ARGUS_ECHO_GROK_VOICES_TTL_S`. Loads nothing, so `argus-echo check` lists them |
| `GET /clones` | The team's custom voices (`GET /v1/custom-voices`), console-made ones included |
| `POST /clone-voice` | `POST /v1/custom-voices`; see [Custom voices](#custom-voices) |
| `DELETE /clones/{voice_id}` | `DELETE /v1/custom-voices/{voice_id}`. A voice made through `/clone-voice` is deleted only by the consumer that made it (`404` to anyone else; the owner is recorded in `GROK_DATA_DIR/owners.json`). A voice with no recorded owner, such as one made in the xAI console, is deleted by no consumer's token (`404`): delete it in the console, or record its owner in `owners.json` ([api.md](api.md#clone-owners)) |
| `GET /health` | `ResidentHealth` and `ServiceHealth`, `capabilities: ["tts"]`, `engine: grok`, `device: remote`, `hosted: true` |

Not served: `/analyze-clips`, `/clones/{id}/download`, `/clones/import` (xAI keeps the voices) and `/admin/*`
(there is nothing to unload, evict or wake). The engine is not in `gpu-tenant.yaml` and doesn't register with
argus-iris.

## Watermarking

Grok adds no mark of its own.
[xAI's watermarking docs](https://docs.x.ai/developers/advanced-api-usage/watermarking) state that audio from
the voice APIs, including custom voices, is watermarked by default. A team admin can opt a voice model out in
the Console, except when the end user's location (from the request IP) is the EU, the EEA or California, or the
request sends `x-watermark: true`. xAI reports the result on its response as `x-watermark`.

This engine's relay does not read a caller's `x-watermark` header, does not send one to xAI, and does not copy
xAI's `x-watermark` onto `/synthesise` or `/synthesise/stream`. The stream says `X-Echo-Watermark: unknown`. A live check of this team's Console setting was
not run: the default above is what the vendor docs state, not a measurement of this deployment.

Echo offers no detection HTTP route for Grok or any other engine. Per-engine marks: [api.md](api.md#security).

### Request fields

| Field | On Grok |
| --- | --- |
| `text` | At most `ARGUS_ECHO_GROK_MAX_CHARS` characters (default 5000; xAI allows 60000), otherwise `413`. xAI's speech tags work inline: `[laugh]`, `[pause]`, `<whisper>…</whisper>` |
| `voice_clone_id`, `speaker` | An xAI voice id (`eve`, `ara`, `rex`, … or a custom voice's id). The clone wins over the speaker, and with neither the engine uses `ARGUS_ECHO_GROK_DEFAULT_VOICE` (`eve`). An id xAI doesn't know is `422` |
| `language` | xAI's codes: `en`, `ar-EG`, `ar-SA`, `ar-AE`, `bn`, `zh`, `fr`, `de`, `hi`, `id`, `it`, `ja`, `ko`, `pt-BR`, `pt-PT`, `ru`, `es-MX`, `es-ES`, `tr`, `vi`, or `auto`. `en-US` becomes `en`, and a bare `pt`, `es` or `ar` becomes `pt-BR`, `es-ES` or `ar-SA`. Anything else is `422` |
| `speed` | Passed to xAI and clamped to its range, 0.7 to 1.5 (the contract's); unset or not positive is not sent |
| `seed` | Accepted and ignored (`/synthesise` always returns `seed: null`): xAI offers no seed, so the output isn't reproducible |
| `text_normalization` | Grok only: speak numbers and abbreviations as words (default `ARGUS_ECHO_GROK_TEXT_NORMALIZATION`) |
| `replace` | Grok only: pronunciations, `{"phrase": "respelling or IPA"}` (xAI allows up to 200 entries) |
| `optimize_streaming_latency` | Grok only, streams only: `0` best quality, `2` fastest first audio (clamped to `0`–`2`, not refused; default `ARGUS_ECHO_GROK_STREAM_LATENCY`, 1) |

The other engines' fields (`voice_description`, `instruction`, `emotion`, `device`, Miso's sampling fields) are
accepted and ignored.

### Errors

Errors from xAI become contract answers before any audio is sent. Once the `200` has gone out, a failure can only
end the stream early: the engine aborts the response (the connection closes without the chunked body's terminator),
so the client sees a transport error, never a clean end of truncated audio.

| Cause | Answer |
| --- | --- |
| `XAI_API_KEY` not set | `503`, and the message names the setting. `/health` is `degraded` (still `200`) with `model_state: "error"` |
| xAI rejects the key (`401`, or its `400` "Incorrect API key provided") | `503`, and the message names the setting. `/health` is `degraded` until xAI accepts the key or it is replaced |
| xAI forbids the call (`403`) | `502`; on `/clone-voice`, `403` (see below) |
| Unknown voice (`404`), any other bad request (`400`) | `422`. xAI's own message is in the engine's log |
| xAI rate limit (`429`) | `503`, with xAI's `Retry-After` or 5 s |
| The day's `ARGUS_ECHO_GROK_DAILY_CHARS` would be passed | `429`, with `Retry-After` set to the seconds until midnight UTC. xAI is not called. The count survives a restart |
| xAI is down (`5xx`), every `ARGUS_ECHO_GROK_CONCURRENCY` slot busy for `ARGUS_ECHO_GROK_QUEUE_TIMEOUT_S` | `503`, `Retry-After: 5` |
| xAI doesn't answer within `ARGUS_ECHO_GROK_TIMEOUT_S` | `504` |

## Custom voices

xAI clones from **one clip** of up to 120 seconds (90 to 120 s recommended), at most 30 voices per team, and only in
the US (not Illinois). **Creating a voice through the API needs an xAI Enterprise plan.** On any other plan,
`/clone-voice` answers `403` and tells you what to do instead: create the voice in the xAI console, then use its id.
`GET /clones` lists console-made voices too.

xAI chooses a custom voice's id (8 lowercase characters), so the `companion_id` sent to `/clone-voice` becomes the
voice's **name**, and the answer's `companion_id` (also `voice_clone_id`) is xAI's id. Use that id from then on.
This is where Grok differs from the other engines, whose answer repeats the `companion_id` you sent: the answer
also carries the id you sent as `requested_companion_id`, so a client that keys its voices by its own id can
store the pair. Your own id is not a `voice_clone_id`, and `DELETE /clones/{voice_id}` does not take it.
Form fields: `audio` (exactly one), `companion_id`, and optionally `voice_name`, `language`, `description` and
`consent_id`. `reference_text` is accepted and ignored. Uploads over `ARGUS_ECHO_GROK_MAX_CLIP_MB` (25) are `413`.

Cloning a real person's voice needs their consent, as on every engine ([api.md#security](api.md#security)).
The clip is sent to xAI, which keeps the voice, so that consent must cover sending the voice to a third party.
Grok keeps no `meta.json`: a named `consent_id` is stored in `GROK_DATA_DIR/consent.json` against xAI's voice id.

## The key and login

The engine authenticates as the operator's xAI team with `XAI_API_KEY` (`Authorization: Bearer`). The key is read
for each request (a new key applies on the next request, without a restart), sent only to `ARGUS_ECHO_GROK_API_BASE`
(redirects aren't followed), and never logged or returned in an answer. It never crosses plain `http://` to a host that
is not loopback or in `ARGUS_PLAIN_HTTP_KEY_HOSTS` (compose doesn't pass that to Grok: set it in the suite file). With
such a `ARGUS_ECHO_GROK_API_BASE` every call that needs xAI answers `503`, and `/health` is `degraded` and says why. Every utterance spends your xAI credit,
so three things bound who can spend it and how much:

- **A consumer's token.** Unlike the GPU engines' synthesis routes, `POST /synthesise` and
  `POST /synthesise/stream` need `Authorization: Bearer <token>` with one of `ARGUS_ECHO_CLONE_TOKENS`
  (`consumer:token` pairs, the same list `/clone-voice` and `DELETE /clones/{voice_id}` take;
  [api.md](api.md#security)). A missing or unknown token is `401`. With no token configured they answer `503`,
  unless `ARGUS_ECHO_GROK_SYNTHESIS_INSECURE=1` opens them for local development (on a loopback bind only, as in
  [api.md](api.md#security)). `ARGUS_ECHO_CLONE_INSECURE=1` opens only `/clone-voice` and `DELETE /clones/{voice_id}`,
  never synthesis. The engine logs the consumer's name on each
  call, never the token. `/health` reports `synthesis_token_required`. A client that switches engines by URL has
  to send the token to this one: the Wyoming bridge takes it as `ARGUS_ECHO_WYOMING_TTS_TOKEN` (`ARGUS_ECHO_WYOMING_GROK_TOKEN` in compose),
  `argus-echo check --speak` as `ARGUS_ECHO_TOKEN` or `--token`. Neither sends it over plain http to a host that
  is not loopback or in its `ARGUS_PLAIN_HTTP_KEY_HOSTS` (for the compose bridge, set `ARGUS_ECHO_WYOMING_GROK_PLAIN_HTTP_HOSTS`).
- **The bind.** Compose publishes the port on `ECHO_BIND`, `127.0.0.1` by default. From another machine, reach
  it over https so the token never crosses the network in cleartext.
- **The daily budget.** The engine counts the characters it sends to xAI each UTC day and refuses synthesis with
  `429` once `ARGUS_ECHO_GROK_DAILY_CHARS` (default 250,000, about $3.75) would be passed, until midnight UTC. Characters xAI
  refused or never received aren't counted. `/health` reports `daily_chars` (`limit`, `used`). The count is one
  total for the engine, shared by every consumer and by every process that shares `GROK_DATA_DIR`: it is not a
  per-consumer budget, so one consumer can use all of it. It is stored under `GROK_DATA_DIR` as
  `daily-chars/<YYYY-MM-DD>.json`, keyed by the UTC date, and reloaded after a restart, crash or redeploy, so
  restarting the process does not reset the day's spend. A request's characters are checked and added in one step,
  before xAI is called, under a lock (`daily-chars/.lock`) that every process sharing the directory takes, so
  requests arriving together can't each pass the check on the same count; what xAI then refuses, or answers with
  no audio, is given back. A client that leaves early is still charged: xAI has its text and may bill it.
  If the count cannot be recorded, or that lock cannot be taken, synthesis is `503` and xAI is not called. A
  record that cannot be read counts as already spent, so a corrupt file cannot clear the day.
  Deleting the day's file, or an empty `GROK_DATA_DIR`, starts the day again. `ARGUS_ECHO_GROK_DAILY_CHARS=0` removes the
  limit.

There is no "login with Grok". xAI documents no OAuth client for third-party apps to call its API, and tokens from
an X or SuperGrok login are often refused by the TTS endpoint. The engine therefore takes an API key only
([#67](https://github.com/smk762/argus-echo/issues/67)).

## Settings

Each `ARGUS_ECHO_GROK_<NAME>` was `GROK_<NAME>`. The old names are still read, with a deprecation warning, and the new one
wins when both are set. An image built before the rename reads only the old names; compose passes both. `GROK_DATA_DIR`
and `GROK_PORT` keep their names.

| Variable | Default | |
| --- | --- | --- |
| `XAI_API_KEY` | (none) | Required. Also read from the suite file |
| `ARGUS_ECHO_GROK_API_BASE` | `https://api.x.ai/v1` | Where the key is sent: https, unless the host is loopback or in `ARGUS_PLAIN_HTTP_KEY_HOSTS` |
| `ARGUS_ECHO_GROK_DEFAULT_VOICE` | `eve` | Voice when a request names none |
| `ARGUS_ECHO_GROK_MAX_CHARS` | `5000` | Longest `text`. Limits what one request can cost |
| `ARGUS_ECHO_GROK_DAILY_CHARS` | `250000` | Most characters sent to xAI per UTC day. One total for the engine, shared by every consumer (not per caller) and by every process that shares `GROK_DATA_DIR`; past it synthesis is `429` until midnight UTC. Stored there as `daily-chars/<YYYY-MM-DD>.json`, keyed by the UTC date, so a restart does not clear it. `0` means no limit |
| `ARGUS_ECHO_GROK_MAX_AUDIO_S` | `1800` | Most audio `/synthesise` holds in memory from one xAI reply; past it the request is a `502` |
| `ARGUS_ECHO_GROK_TIMEOUT_S` | `120` | One xAI call |
| `ARGUS_ECHO_GROK_KEEPALIVE_S` | `300` | How long an idle connection to xAI is kept for the next request. Requests share a pool of connections, so only the first one after an idle spell pays for DNS and TLS |
| `ARGUS_ECHO_GROK_CONCURRENCY` | `8` | xAI calls in flight |
| `ARGUS_ECHO_GROK_QUEUE_TIMEOUT_S` | `30` | How long a request waits for a slot before `503` |
| `ARGUS_ECHO_GROK_TEXT_NORMALIZATION` | `0` | Default for `text_normalization` |
| `ARGUS_ECHO_GROK_STREAM_LATENCY` | `1` | Default for `optimize_streaming_latency` |
| `ARGUS_ECHO_GROK_VOICES_TTL_S` | `3600` | How long `/speakers` is cached |
| `ARGUS_ECHO_GROK_MAX_CLIP_MB` | `25` | `/clone-voice` upload cap |
| `GROK_DATA_DIR` | `/data` in the image | Where `/synthesise` WAVs are kept (compose mounts `./data/grok`) and where the day's character count (`daily-chars`) is stored. The volume has to outlive the process, or a restart clears the budget |
| `ARGUS_ECHO_GROK_PUBLIC_URL` | `http://localhost:8145` | Base of `audio_url`. Set it to the URL clients use when `ECHO_BIND` is not loopback |
| `ARGUS_ECHO_GROK_MEDIA_TTL_S` | `86400` | How long a WAV is kept, in seconds (`0` keeps them) |
| `ARGUS_ECHO_GROK_MEDIA_MAX_FILES` | `500` | Most WAVs kept, oldest removed first (`0` means no limit). The engine refuses to start when both this and `ARGUS_ECHO_GROK_MEDIA_TTL_S` are `0`: WAVs would grow until the volume filled, and the day's character count, on the same volume, could not be recorded. Turning off both `ARGUS_ECHO_GROK_MEDIA_MAX_FILES=0` and `ARGUS_ECHO_GROK_DAILY_CHARS=0` can still fill the volume before `ARGUS_ECHO_GROK_MEDIA_TTL_S` expires |

## Licences

The image contains only permissively licensed Python libraries. The speech it produces is governed by xAI's terms
of service.
