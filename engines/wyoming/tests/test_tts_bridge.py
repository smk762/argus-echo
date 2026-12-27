"""tts_bridge: which voice ids are forwarded as clone keys, and the clone and
speaker caches. The sidecar is a fake httpx client; nothing listens.

Run from engines/wyoming/: python -m pytest tests -q
"""

import asyncio
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tts_bridge  # noqa: E402
from wyoming.tts import Synthesize, SynthesizeVoice  # noqa: E402


class _Response:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


def _sidecar(responses: dict, calls: list, delay: float = 0.0):
    """An httpx.AsyncClient stand-in answering GET by path suffix."""

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            calls.append(url)
            await asyncio.sleep(delay)
            body = responses[url.rsplit("/", 1)[-1]]
            if isinstance(body, Exception):
                raise body
            return _Response(body)

    return mock.patch.object(tts_bridge.httpx, "AsyncClient", Client)


class _CacheCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tts_bridge._CLONE_KEYS.clear()
        tts_bridge._SPEAKER_CACHE.clear()
        self.addCleanup(tts_bridge._CLONE_KEYS.clear)
        self.addCleanup(tts_bridge._SPEAKER_CACHE.clear)


class CloneKeyTests(_CacheCase):
    def test_bare_id_uses_the_well_known_layout(self):
        self.assertEqual(tts_bridge._clone_key(" alice "), "voice_clones/alice/prompt.pt")
        self.assertEqual(tts_bridge._clone_key("A_b-9"), "voice_clones/A_b-9/prompt.pt")

    def test_full_key_in_the_clone_layout_is_accepted(self):
        self.assertEqual(tts_bridge._clone_key("voice_clones/alice/prompt.pt"), "voice_clones/alice/prompt.pt")

    def test_arbitrary_keys_are_refused(self):
        for bad in (
            "generated/voice/x.wav",
            "voice_clones/../secrets/prompt.pt",
            "voice_clones/alice/../bob/prompt.pt",
            "voice_clones/alice/meta.json",
            "voice_clones/alice/extra/prompt.pt",
            "/etc/passwd",
            "a b",
            "..",
            "",
            "x" * 65,
        ):
            with self.assertRaises(ValueError, msg=bad):
                tts_bridge._clone_key(bad)

    def test_keys_the_sidecar_listed_are_accepted_as_given(self):
        tts_bridge._CLONE_KEYS["old voice"] = "legacy/old voice/prompt.pt"
        self.assertEqual(tts_bridge._clone_key("old voice"), "legacy/old voice/prompt.pt")
        self.assertEqual(tts_bridge._clone_key("legacy/old voice/prompt.pt"), "legacy/old voice/prompt.pt")

    async def test_refused_voice_gets_an_empty_clip_and_no_upstream_request(self):
        handler = tts_bridge.XttsEventHandler.__new__(tts_bridge.XttsEventHandler)
        handler.write_event = mock.AsyncMock()
        synth = Synthesize(text="hello", voice=SynthesizeVoice(name="clone:../../secrets/key.pt"))
        with mock.patch.object(tts_bridge.httpx, "AsyncClient") as upstream:
            await handler._synthesize(synth)
        upstream.assert_not_called()
        self.assertEqual([c.args[0].type for c in handler.write_event.call_args_list], ["audio-start", "audio-stop"])

    async def test_a_clone_listing_that_fails_still_answers_with_a_clip(self):
        """An unlisted clone id makes _synthesize ask the engine for its clones first. That lookup ran outside the
        error handling, so a listing it could not use ended the connection with no AudioStart or AudioStop."""
        unusable = {"clones": 5}  # an engine answering 200 with a body that is no list of clones
        for name, listing in (
            ("a body that is no list", _sidecar({"clones": unusable}, [])),
            (
                "a lookup that raises",
                mock.patch.object(tts_bridge, "_fetch_clones", mock.AsyncMock(side_effect=RuntimeError("boom"))),
            ),
        ):
            handler = tts_bridge.XttsEventHandler.__new__(tts_bridge.XttsEventHandler)
            handler.write_event = mock.AsyncMock()
            synth = Synthesize(text="hello", voice=SynthesizeVoice(name="clone:alice"))
            with listing, self.assertLogs(tts_bridge._LOGGER, level="WARNING"):
                await handler._synthesize(synth)
            types = [c.args[0].type for c in handler.write_event.call_args_list]
            self.assertEqual(types, ["audio-start", "audio-stop"], msg=name)

    async def test_blank_text_gets_an_empty_clip_and_no_upstream_request(self):
        for text in ("", "   \n\t"):
            handler = tts_bridge.XttsEventHandler.__new__(tts_bridge.XttsEventHandler)
            handler.write_event = mock.AsyncMock()
            with mock.patch.object(tts_bridge.httpx, "AsyncClient") as upstream:
                await handler._synthesize(Synthesize(text=text))
            upstream.assert_not_called()
            events = [c.args[0] for c in handler.write_event.call_args_list]
            self.assertEqual([e.type for e in events], ["audio-start", "audio-stop"], msg=repr(text))


class StreamRateTests(unittest.TestCase):
    def test_rate_comes_from_the_stream_header(self):
        self.assertEqual(tts_bridge._stream_rate({"x-sample-rate": "16000"}), 16000)

    def test_missing_or_bad_header_falls_back_to_24k(self):
        for headers in ({}, {"x-sample-rate": "fast"}, {"x-sample-rate": "0"}, {"x-sample-rate": "10000000"}):
            self.assertEqual(tts_bridge._stream_rate(headers), 24000, msg=headers)


class SynthesizeStreamTests(unittest.IsolatedAsyncioTestCase):
    async def _synth(self, engine):
        import httpx

        real = httpx.AsyncClient

        def client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(engine)
            return real(**kwargs)

        handler = tts_bridge.XttsEventHandler.__new__(tts_bridge.XttsEventHandler)
        handler.write_event = mock.AsyncMock()
        with mock.patch.object(tts_bridge.httpx, "AsyncClient", client):
            await handler._synthesize(Synthesize(text="hello", voice=SynthesizeVoice(name="ryan")))
        return [c.args[0] for c in handler.write_event.call_args_list]

    async def test_audio_start_carries_the_engines_rate(self):
        import httpx
        import numpy as np

        body = np.zeros(1600, dtype="<f4").tobytes()
        events = await self._synth(lambda r: httpx.Response(200, content=body, headers={"X-Sample-Rate": "16000"}))
        self.assertEqual([e.type for e in events], ["audio-start", "audio-chunk", "audio-stop"])
        self.assertEqual(events[0].data["rate"], 16000)
        self.assertEqual(events[1].data["rate"], 16000)

    async def _sent_authorization(self, url, token, allowed=""):
        import httpx

        seen = []

        def engine(request):
            seen.append(request.headers.get("authorization"))
            return httpx.Response(200, content=b"", headers={"X-Sample-Rate": "24000"})

        with (
            mock.patch.object(tts_bridge, "XTTS_URL", url),
            mock.patch.object(tts_bridge, "TTS_TOKEN", token),
            mock.patch.object(tts_bridge, "_token_refusal_logged", False),
            mock.patch.dict("os.environ", {"ARGUS_ENV_FILE": "off", "ARGUS_PLAIN_HTTP_KEY_HOSTS": allowed}),
        ):
            await self._synth(engine)
        return seen

    async def test_the_token_is_sent_as_a_bearer_and_nothing_is_sent_without_one(self):
        self.assertEqual(
            await self._sent_authorization("https://grok.test", "tok-0123456789abcdef"), ["Bearer tok-0123456789abcdef"]
        )
        self.assertEqual(
            await self._sent_authorization("http://127.0.0.1:8145", "tok-0123456789abcdef"),
            ["Bearer tok-0123456789abcdef"],
        )
        self.assertEqual(await self._sent_authorization("https://grok.test", ""), [None])

    async def test_the_token_never_crosses_plain_http_to_a_host_nobody_allowed(self):
        with self.assertLogs(level="ERROR") as logs:
            self.assertEqual(await self._sent_authorization("http://grok:8031", "tok-0123456789abcdef"), [None])
        self.assertNotIn("tok-0123456789abcdef", "\n".join(logs.output))
        sent = await self._sent_authorization("http://grok:8031", "tok-0123456789abcdef", allowed="grok:8031")
        self.assertEqual(sent, ["Bearer tok-0123456789abcdef"])

    async def test_a_failed_request_still_answers_with_an_empty_clip(self):
        import httpx

        with self.assertLogs(level="ERROR"):
            events = await self._synth(lambda r: httpx.Response(503, json={"error": "busy"}))
        self.assertEqual([e.type for e in events], ["audio-start", "audio-stop"])
        self.assertEqual(events[0].data["rate"], 24000)


class CloneCacheTests(_CacheCase):
    async def test_an_owned_clone_is_offered_only_when_a_token_is_sent(self):
        clones = [
            {"companion_id": "mine", "voice_clone_id": "voice_clones/mine/prompt.pt", "owner": "argus-mask"},
            {"companion_id": "open", "voice_clone_id": "voice_clones/open/prompt.pt", "owner": None},
        ]
        token = "tok-0123456789abcdef"
        for url, held, offered in (
            ("https://xtts.test", token, ["clone:mine", "clone:open"]),
            ("https://xtts.test", "", ["clone:open"]),
            ("http://xtts:8031", token, ["clone:open"]),  # withheld from a plain-http host nobody allowed
        ):
            with (
                self.subTest(url=url, token=bool(held)),
                mock.patch.object(tts_bridge, "XTTS_URL", url),
                mock.patch.object(tts_bridge, "TTS_TOKEN", held),
                mock.patch.dict("os.environ", {"ARGUS_ENV_FILE": "off", "ARGUS_PLAIN_HTTP_KEY_HOSTS": ""}),
                _sidecar({"clones": {"clones": clones}, "health": {"status": "ok"}}, []),
            ):
                info = await tts_bridge._build_info()
            names = [v.name for v in info.tts[0].voices if v.name.startswith("clone:")]
            self.assertEqual(names, offered)

    async def test_deleted_clone_leaves_the_key_cache(self):
        calls = []
        both = {
            "clones": [
                {"companion_id": "alice", "voice_clone_id": "voice_clones/alice/prompt.pt"},
                {"companion_id": "bob", "voice_clone_id": "voice_clones/bob/prompt.pt"},
            ]
        }
        with _sidecar({"clones": both}, calls):
            await tts_bridge._fetch_clones()
        self.assertEqual(set(tts_bridge._CLONE_KEYS), {"alice", "bob"})

        with _sidecar({"clones": {"clones": both["clones"][:1]}}, calls):
            listed = await tts_bridge._fetch_clones()
        self.assertEqual([c["companion_id"] for c in listed], ["alice"])
        self.assertEqual(tts_bridge._CLONE_KEYS, {"alice": "voice_clones/alice/prompt.pt"})

    async def test_failed_fetch_keeps_the_last_known_keys(self):
        tts_bridge._CLONE_KEYS["alice"] = "voice_clones/alice/prompt.pt"
        with _sidecar({"clones": RuntimeError("sidecar down")}, []):
            self.assertEqual(await tts_bridge._fetch_clones(), [])
        self.assertEqual(tts_bridge._CLONE_KEYS, {"alice": "voice_clones/alice/prompt.pt"})

    async def test_malformed_entries_are_skipped(self):
        body = {
            "clones": [
                "junk",
                None,
                {"companion_id": 7, "voice_clone_id": None},
                {"companion_id": "a", "voice_clone_id": "k"},
            ]
        }
        with _sidecar({"clones": body}, []):
            listed = await tts_bridge._fetch_clones()
        self.assertEqual(listed, [{"companion_id": "a", "voice_clone_id": "k"}])
        self.assertEqual(tts_bridge._CLONE_KEYS, {"a": "k"})

    def test_a_whitespace_voice_name_falls_back_to_the_default(self):
        handler = tts_bridge.XttsEventHandler.__new__(tts_bridge.XttsEventHandler)
        payload = handler._resolve_payload(Synthesize(text="hello", voice=SynthesizeVoice(name="   ")))
        self.assertEqual(payload["speaker"], tts_bridge.DEFAULT_VOICE or tts_bridge.DEFAULT_SPEAKER)

    def test_an_explicit_empty_language_list_is_kept(self):
        voice = tts_bridge._voice("ryan", "studio", [])
        self.assertEqual(voice.languages, [])


class UnknownCloneTests(_CacheCase):
    async def test_an_unlisted_clone_is_looked_up_before_its_key_is_guessed(self):
        # After a restart HA can send Synthesize for a clone with no Describe first. Grok's key is its own voice id,
        # not voice_clones/<id>/prompt.pt, so the bridge asks the engine before falling back to that layout.
        import httpx
        import numpy as np

        sent = []
        listing = {"clones": [{"companion_id": "abcd1234", "voice_clone_id": "nlbqfwie"}]}
        body = np.zeros(160, dtype="<f4").tobytes()

        def engine(request):
            if request.url.path.endswith("/clones"):
                return httpx.Response(200, json=listing)
            sent.append(json.loads(request.content))
            return httpx.Response(200, content=body, headers={"X-Sample-Rate": "24000"})

        real = httpx.AsyncClient

        def client(**kwargs):
            kwargs["transport"] = httpx.MockTransport(engine)
            return real(**kwargs)

        handler = tts_bridge.XttsEventHandler.__new__(tts_bridge.XttsEventHandler)
        handler.write_event = mock.AsyncMock()
        with mock.patch.object(tts_bridge.httpx, "AsyncClient", client):
            await handler._synthesize(Synthesize(text="hello", voice=SynthesizeVoice(name="clone:abcd1234")))
        self.assertEqual([b.get("voice_clone_id") for b in sent], ["nlbqfwie"])


class SpeakerCacheTests(_CacheCase):
    async def test_concurrent_fills_fetch_once_and_do_not_duplicate(self):
        calls = []
        body = {"speakers": [{"name": "Ana"}, {"name": "Ben"}, {"id": "no-name"}]}
        with _sidecar({"speakers": body}, calls, delay=0.05):
            results = await asyncio.gather(*(tts_bridge._fetch_speakers() for _ in range(5)))
        self.assertEqual(tts_bridge._SPEAKER_CACHE, ["Ana", "Ben"])
        self.assertEqual([list(r) for r in results], [["Ana", "Ben"]] * 5)
        self.assertEqual(len(calls), 1)  # the model was woken once

    async def test_failed_fetch_is_not_cached(self):
        with _sidecar({"speakers": RuntimeError("loading")}, []):
            self.assertEqual(await tts_bridge._fetch_speakers(), [])
        self.assertEqual(tts_bridge._SPEAKER_CACHE, [])


class LanguageTests(unittest.IsolatedAsyncioTestCase):
    """Advertised languages: WYOMING_TTS_LANGUAGES, else the engine's /health list, else XTTS-v2's."""

    def setUp(self):
        for name, value in (("_ENV_LANGS", []), ("SUPPORTED_LANGS", tts_bridge._XTTS_LANGS), ("_HEALTH_LANGS", [])):
            p = mock.patch.object(tts_bridge, name, list(value))
            p.start()
            self.addCleanup(p.stop)

    async def _describe(self, health):
        with _sidecar({"health": health, "clones": {"clones": [{"companion_id": "a", "voice_clone_id": "k"}]}}, []):
            info = await tts_bridge._build_info()
        return [voice.languages for voice in info.tts[0].voices]

    async def test_the_engines_health_list_is_advertised_on_every_voice(self):
        voices = await self._describe({"status": "ok", "languages": ["en"]})
        self.assertEqual(voices, [["en"], ["en"]])  # the default speaker and the clone

    async def test_an_engine_without_the_field_gets_the_xtts_list(self):
        self.assertEqual(await self._describe({"status": "ok"}), [tts_bridge._XTTS_LANGS] * 2)
        for bad in ([], "en", [""], [3]):
            self.assertEqual(await self._describe({"languages": bad}), [tts_bridge._XTTS_LANGS] * 2, bad)

    async def test_a_failed_read_keeps_the_last_list(self):
        await self._describe({"languages": ["en", "de"]})
        self.assertEqual(await self._describe(RuntimeError("503 loading")), [["en", "de"]] * 2)

    async def test_a_slow_health_check_gives_up_quickly(self):
        # Describe waits on this read, so it must give up fast when the sidecar hangs. The fake
        # client records the timeout it was built with.
        seen = []

        class Hung:
            def __init__(self, **kwargs):
                seen.append(kwargs.get("timeout"))

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get(self, url):
                raise tts_bridge.httpx.ReadTimeout("health is hung", request=None)

        with mock.patch.object(tts_bridge.httpx, "AsyncClient", Hung):
            self.assertEqual(await tts_bridge._fetch_languages(), tts_bridge._XTTS_LANGS)
        self.assertEqual(len(seen), 1)
        self.assertIsNotNone(seen[0])
        self.assertLessEqual(seen[0], 3)

    async def test_the_environment_wins_and_health_is_not_read(self):
        calls = []
        with mock.patch.object(tts_bridge, "_ENV_LANGS", ["en", "fr"]), _sidecar({}, calls):
            self.assertEqual(await tts_bridge._fetch_languages(), ["en", "fr"])
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
