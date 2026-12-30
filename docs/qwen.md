# Qwen3-TTS engine

[Qwen3-TTS](https://huggingface.co/Qwen) (12 Hz, 0.6B or 1.7B) loads two models: **Base**, which clones a voice
from one reference clip, and **CustomVoice**, which has built-in speakers that a delivery `instruction` or a
`voice_description` steers (1.7B only: qwen-tts ignores instructions on 0.6B). 10 languages. The 0.6B pair fits an
8 GB card. The 1.7B pair (`ARGUS_ECHO_QWEN_LOAD_MODELS=both`) was tried on dragon's RTX 4060 (8188 MiB) and did not fit:
Base loaded, then CustomVoice ran out of memory (#6).

Source: [engines/qwen/tts_server.py](../engines/qwen/tts_server.py). Contract: [api.md](api.md). Published on
`8142` by `compose.yaml` (`--profile qwen`). The weights are Apache-2.0 and are baked into the image at build
time (`QWEN_MODEL_SIZE`).

Differences from the other engines:

- `/synthesise/stream` streams one sentence at a time: the text is split at `.`, `!`, `?`, `…`, CJK full stops
  and blank lines (fragments under 24 characters join a neighbour), and each sentence's PCM is sent as soon as it
  is rendered. The first byte comes after the first sentence, not within it as on Miso and XTTS. The first
  sentence is rendered before the `200`, so its errors are JSON errors. A later failure aborts the response: the
  connection closes without the chunked body's terminator, so the client sees a transport error, never a clean
  end of truncated audio (see [api.md](api.md#text-to-speech)).
  One model lease covers the whole stream. When the client disconnects no further sentence starts; the one in
  progress finishes (generation can't be interrupted) and then releases the lease. A cancelled `/synthesise`, or
  a stream cancelled before its first sentence is out, likewise keeps its lease until the render finishes. Sentences are rendered
  independently, so prosody does not carry across a sentence boundary.
- `/clone-voice` takes one `audio` clip (3 s or more): WAV or FLAC (sniffed from the magic bytes), 1 or 2 channels
  (averaged), 8 to 96 kHz, at most `ARGUS_ECHO_QWEN_CLIP_MAX_SECONDS`. It is decoded through argus-cortex's `open_audio` before
  the model is touched: anything else is a `400`, a longer clip a `413` (checked from the header, and decoding
  stops at the cap). With `reference_text` the clone uses in-context learning
  (the clip's codec tokens plus its transcript); without it, only the speaker embedding (x-vector). It refuses
  to overwrite an existing clone unless `replace=true` (`409`), never overwrites another consumer's (`404`,
  [owners](api.md#clone-owners)), and writes a `meta.json` (`voice_name` sets its
  `name`). It needs the Base model: under `ARGUS_ECHO_QWEN_LOAD_MODELS=custom_voice` it answers `503 Base model not loaded`,
  and no request loads Base on demand. A Base checkpoint loaded with `POST /admin/load`
  ([below](#fine-tuned-checkpoints)) counts as that model.
- `voice_description`, `instruction` and `emotion` steer a built-in CustomVoice speaker; the other engines ignore
  them. A `voice_description` is not a new voice: it is the instruction given to a speaker (`speaker`, else
  `ARGUS_ECHO_QWEN_DEFAULT_SPEAKER`, else the first one `/speakers` lists), combined with any `instruction` or `emotion`.
  Only the 1.7B CustomVoice model applies instructions. On 0.6B, qwen-tts drops them: a `voice_description` is a
  `422`, because it is the only steering a request can't be served without (it has no other effect to fall back
  on). `instruction` and `emotion` are accepted and ignored (a delivery hint, not the voice), and the response
  doesn't say so: a client reads `/health` `honoured_fields`, which lists them on 1.7B and drops them on 0.6B, to
  know whether they apply.
  True voice design needs qwen-tts's separate VoiceDesign model (1.7B only), which echo doesn't load (#31).
- `speed` (`0.7` to `1.5`, clamped) time-stretches the rendered audio with the pitch kept: the whole clip on
  `/synthesise`, each sentence on `/synthesise/stream`. Qwen has no speaking-rate control of its own.
- `seed` seeds `/synthesise` once; `/synthesise/stream` seeds sentence *i* (from 0) with `seed + i`, so each
  sentence is reproducible on its own. See [api.md#reproducibility](api.md#reproducibility).

## Clones

`GET /clones`, `GET /clones/{companion_id}/download`, `DELETE /clones/{companion_id}` and `POST /clones/import`
behave as on XTTS (see [miso-api.md](miso-api.md#get-clones) for the shapes), with these Qwen specifics:

- A Qwen clone is qwen-tts's `create_voice_clone_prompt` result: one `VoiceClonePromptItem` (speaker embedding, and
  for ICL clones the reference codec tokens and transcript).
- It is stored, and downloaded, as `prompt.safetensors`: `ref_spk_embedding` (float32) and, for an ICL
  clone, `ref_code` (int64) as tensors, with `x_vector_only_mode`, `icl_mode`, `ref_text` and the embedding's own
  dtype (`ref_spk_embedding_dtype`, so a bfloat16 embedding comes back as bfloat16) as safetensors metadata.
  Parsing it never runs code. A clone an older version stored is a pickled `prompt.pt`, which this engine lists but
  doesn't read (`422`) until [migrated](voice-cloning.md#migrate-stored-clones).
- `GET /clones` lists every clone with a stored prompt. Clones made before Qwen wrote `meta.json` are listed
  from the prompt alone (`name` = id, `created_at` = upload time), and their download carries a generated
  `meta.json`. Every `meta.json` Qwen writes has `"engine": "qwen-tts"`.
- `POST /clones/import` accepts only a Qwen clone: `422` if the archive's `meta.json` or prompt metadata names
  another engine, or if its `prompt.safetensors` doesn't make one valid `VoiceClonePromptItem` (a Miso or XTTS
  prompt has other tensors and fails). An archive with only a pickled `prompt.pt` (a download from before this
  version) is refused unread, since unpickling an upload can run code: re-export it from a current Qwen engine.
  The prompt is re-serialised from the validated fields. `409` if the id is taken and `replace` is not
  `true`; `404` if another consumer owns it, whatever `replace` says; `413` over 17 MiB.

## POST /analyze-clips

Ranks candidate reference clips so a client can pick the one to clone from (Qwen clones from a single clip, so
use the first index in `order`). The response has the XTTS shape (`clips`, `order`, `threshold`,
`gpt_cond_len`) plus `"engine": "qwen-tts"`. How it differs from XTTS:

- **Quality** is engine-independent: clipping, peak, and speech seconds and SNR from an energy gate on 30 ms
  frames (numpy, no Silero VAD). A frame is speech when it is 10 dB over the clip's noise floor and within 35 dB
  of its loud frames; a clip with no pauses counts as all speech, with `snr_db: null`. Clips are decoded as
  `/clone-voice` decodes them (WAV or FLAC, at most `ARGUS_ECHO_QWEN_CLIP_MAX_SECONDS`); anything else is flagged
  `unreadable:…`.
- **Consistency** compares Qwen's own speaker embeddings (the x-vector `create_voice_clone_prompt` computes, from
  at most the first 30 s of each clip), so a clip of another voice, room or microphone is flagged `outlier`.
  It needs the Base model: `503` without it.
- `very_short` flags under 3 s of speech (the `/clone-voice` minimum). `gpt_cond_len` is reported as `15`, the
  speech length that counts fully towards a clip's rank; Qwen has no conditioning window.

## Settings

| Variable | Default | Effect |
| --- | --- | --- |
| `TTS_MODEL_SIZE` | `0.6b` | `0.6b` or `1.7b` (compose: `QWEN_MODEL_SIZE`, also the image build arg) |
| `ARGUS_ECHO_QWEN_DEVICE` | `cuda:0` | `cuda:N` or `cpu` |
| `ARGUS_ECHO_QWEN_LOAD_MODELS` | `both` | `both`, `custom_voice` or `base`. `custom_voice` leaves Base out, so `/clone-voice` answers `503` |
| `ARGUS_ECHO_QWEN_DEFAULT_SPEAKER` | empty | Speaker for requests that name none |
| `ARGUS_ECHO_QWEN_PRELOAD` | `0` | `1` loads at startup |
| `ARGUS_ECHO_QWEN_KEEP_ALIVE_GPU` | `120` | Idle seconds on the GPU before moving to CPU. `-1` = never, `0` = at once |
| `ARGUS_ECHO_QWEN_KEEP_ALIVE_CPU` | `600` | Idle seconds on CPU before unloading. `-1` = never, `0` = at once |
| `ARGUS_ECHO_QWEN_MAX_NEW_TOKENS` | `0` | Codec-token cap per utterance; `0` sizes it from the text (4 per character + 64), so a sample that misses its end token cannot run on for minutes |
| `ARGUS_ECHO_QWEN_MAX_NEW_TOKENS_CEILING` | `1024` | Upper bound on that automatic cap (about 85 s at 12 Hz) |
| `ARGUS_ECHO_QWEN_MAX_CLIPS` | `16` | Most clips per `/analyze-clips`; more is `413` |
| `ARGUS_ECHO_QWEN_CLIP_MAX_BYTES` | `16777216` | Largest clip for `/clone-voice` and `/analyze-clips` (16 MiB); larger is `413` |
| `ARGUS_ECHO_QWEN_CLIP_MAX_SECONDS` | `60` | Longest clip for `/clone-voice` (longer is `413`) and `/analyze-clips` (flagged `unreadable:…`) |
| `ARGUS_ECHO_QWEN_ANALYZE_THRESHOLD` | `60` | `/analyze-clips` score below which a clip is not recommended |
| `TTS_CHECKPOINT_ROOT` | empty | Directory of fine-tuned checkpoints `POST /admin/load` may load; empty, the route answers `503`. Compose sets `/checkpoints` and mounts the host's `QWEN_CHECKPOINT_ROOT` (default `./checkpoints/qwen`) there read-only. See [below](#fine-tuned-checkpoints) |
| `ECHO_VERSION`, `ECHO_REVISION` | empty | The release and git commit, set at image build time (build args); `/health` reports them as `image` |
| `ARGUS_ADMIN_TOKEN`, `ARGUS_ADMIN_INSECURE` | empty | See [api.md#security](api.md#security) |

Storage is S3 only: `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_BUCKET_NAME` (compose:
`QWEN_S3_BUCKET`, default `voice-qwen`) and `S3_PUBLIC_URL` (compose: `QWEN_S3_PUBLIC_URL`). The bucket must exist.
`S3_PUBLIC_URL` is the base of the URLs the engine returns (`<S3_PUBLIC_URL>/<key>`); unset or empty, it is
`<S3_ENDPOINT_URL>/<S3_BUCKET_NAME>`. Set it when clients reach the store by another address than the engine does.
`S3_ACCESS_KEY_ID` and `S3_SECRET_ACCESS_KEY` have no default: the server refuses to start without both, and
likewise when `S3_ENDPOINT_URL` is not an http(s) URL (an empty one used to fail each `/synthesise` after
rendering), `S3_BUCKET_NAME` is empty, or a set `S3_PUBLIC_URL` is not an http(s) URL.

## Fine-tuned checkpoints

`POST /admin/load {"checkpoint": "<name>"}` loads a fine-tune from `TTS_CHECKPOINT_ROOT/<name>`; `/admin/unload`
goes back to stock. Statuses, what happens to requests meanwhile, and how long a checkpoint stays selected:
[api.md](api.md#fine-tuned-checkpoints).

A checkpoint is a Hugging Face model directory that `Qwen3TTSModel.from_pretrained` loads, as the Qwen3-TTS
fine-tuning scripts write it (a copy of the model they started from, with the trained weights and `config.json`
written over it):

| File | Required | What |
| --- | --- | --- |
| `config.json` | yes | `"model_type": "qwen3_tts"`, and `tts_model_type` `base` or `custom_voice` (which model it replaces, below). `voice_design` is refused: this engine doesn't serve that model |
| `model.safetensors` or `model.safetensors.index.json` (+ shards) | yes | The weights |
| `generation_config.json` | yes | Sampling defaults (`from_pretrained` reads it) |
| `tokenizer_config.json` and the tokenizer files it names (`vocab.json`, `merges.txt`, ...) | yes | The text tokenizer the processor loads |
| `speech_tokenizer/` (`config.json`, weights) | yes | The 12 Hz codec (`from_pretrained` loads it from here) |

The checkpoint replaces the model of its `tts_model_type`: a `custom_voice` fine-tune (a new built-in speaker, used
with `speaker`) replaces CustomVoice, a `base` one replaces Base (cloning). The other model loads stock as
`ARGUS_ECHO_QWEN_LOAD_MODELS` says; the checkpoint's own model loads whatever `ARGUS_ECHO_QWEN_LOAD_MODELS` is. The checkpoint loads onto
`ARGUS_ECHO_QWEN_DEVICE` with SDPA attention in bfloat16, as the stock models do.

`/health` `weights.files` lists the sha256 of every file at the top of each loaded model's directory and in its
`speech_tokenizer/` (dotfiles skipped), prefixed with the slot: `custom_voice/model.safetensors`,
`base/speech_tokenizer/model.safetensors`, and so on. Both slots are listed, the stock one included, so the whole
loaded state is pinned. The stock files are read from the Hugging Face cache the image baked. `weights.models` gives each slot's checkpoint and fingerprint; `/synthesise` (`engine`, `model`, `clone`, `renderer`, `checkpoint`, `weights_fingerprint`) and `/synthesise/stream` (`X-Echo-Engine`, `X-Echo-Model`, `X-Echo-Clone`, `X-Echo-Renderer`, `X-Echo-Checkpoint`, `X-Echo-Weights`) report the slot and provenance for each utterance. See [api.md#weights-fingerprint](api.md#weights-fingerprint).

## Home Assistant

`--profile wyoming-qwen` puts Qwen behind the Wyoming TTS bridge on `10242`. Qwen renders the whole clip before
sending any of it, so the first audio arrives only when the utterance is done. Details:
[voice-cloning.md#home-assistant](voice-cloning.md#home-assistant).
