"""Which address `python miso_server.py` listens on. Synthesis is unauthenticated, so a server started by hand stays on
this machine until UVICORN_HOST says otherwise; the image says so itself."""

import os
import re
import runpy
import unittest
from pathlib import Path
from unittest import mock

import uvicorn

import miso_server as srv


def _started_host(value):
    """The host the script hands uvicorn with UVICORN_HOST set to *value* (None: unset)."""
    with mock.patch.dict(os.environ), mock.patch.object(uvicorn, "run") as run:
        os.environ.pop("UVICORN_HOST", None)
        if value is not None:
            os.environ["UVICORN_HOST"] = value
        runpy.run_path(srv.__file__, run_name="__main__")
    run.assert_called_once()
    return run.call_args.kwargs["host"]


class ListenHostTest(unittest.TestCase):
    def test_a_server_started_by_hand_listens_on_loopback_unless_told_otherwise(self):
        self.assertEqual(_started_host(None), "127.0.0.1")
        self.assertEqual(_started_host(""), "127.0.0.1")
        self.assertEqual(_started_host("0.0.0.0"), "0.0.0.0")

    def test_the_default_audio_url_names_an_address_the_server_answers_on(self):
        # Bound to loopback, the hostname's address (a LAN one, or Debian's 127.0.1.1) refuses the connection.
        cases = ((None, "127.0.0.1"), ("127.0.0.1", "127.0.0.1"), ("::1", "[::1]"), ("0.0.0.0", "192.0.2.7"))
        for bind, host in cases:
            with self.subTest(bind=bind), mock.patch.dict(os.environ):
                for name in ("UVICORN_HOST", "MISO_PUBLIC_URL", "MISO_PUBLIC_HOST"):
                    os.environ.pop(name, None)
                if bind:
                    os.environ["UVICORN_HOST"] = bind
                with mock.patch.object(srv.socket, "gethostbyname", return_value="192.0.2.7"):
                    self.assertEqual(srv._default_public_url(), f"http://{host}:{srv.PORT}")

    def test_a_specific_non_loopback_bind_is_the_public_host(self):
        cases = (
            ("192.168.1.50", "192.168.1.50"),
            ("2001:db8::5", "[2001:db8::5]"),
            ("[2001:db8::5]", "[2001:db8::5]"),
        )
        for bind, expected in cases:
            with self.subTest(bind=bind), mock.patch.dict(os.environ):
                for name in ("MISO_PUBLIC_URL", "MISO_PUBLIC_HOST"):
                    os.environ.pop(name, None)
                os.environ["UVICORN_HOST"] = bind
                with mock.patch.object(srv.socket, "gethostbyname", return_value="127.0.1.1"):
                    self.assertEqual(srv._default_public_url(), f"http://{expected}:{srv.PORT}")

    def test_an_ipv6_public_host_is_bracketed_once(self):
        cases = (
            ("2001:db8::5", "[2001:db8::5]"),
            ("[2001:db8::5]", "[2001:db8::5]"),
            ("miso.example", "miso.example"),
            ("192.0.2.7", "192.0.2.7"),
        )
        for public_host, expected in cases:
            with self.subTest(public_host=public_host), mock.patch.dict(os.environ):
                os.environ.pop("MISO_PUBLIC_URL", None)
                os.environ["MISO_PUBLIC_HOST"] = public_host
                self.assertEqual(srv._default_public_url(), f"http://{expected}:{srv.PORT}")

    def test_public_host_refuses_port_or_url(self):
        for bad in ("miso.example:8034", "192.0.2.7:8034", "[2001:db8::5]:8034", "http://miso.example", "miso.example/x"):
            with self.subTest(public_host=bad), mock.patch.dict(os.environ):
                os.environ.pop("MISO_PUBLIC_URL", None)
                os.environ["MISO_PUBLIC_HOST"] = bad
                with self.assertRaises(ValueError):
                    srv._default_public_url()

    def test_a_wildcard_bind_skips_a_loopback_hostname_result(self):
        fake_sock = mock.MagicMock()
        fake_sock.__enter__.return_value = fake_sock
        fake_sock.getsockname.return_value = ("198.51.100.9", 54321)
        for bind in ("0.0.0.0", "::", "[::]"):
            with self.subTest(bind=bind), mock.patch.dict(os.environ):
                for name in ("MISO_PUBLIC_URL", "MISO_PUBLIC_HOST"):
                    os.environ.pop(name, None)
                os.environ["UVICORN_HOST"] = bind
                with (
                    mock.patch.object(srv.socket, "gethostbyname", return_value="127.0.1.1"),
                    mock.patch.object(srv.socket, "socket", return_value=fake_sock),
                ):
                    self.assertEqual(srv._default_public_url(), f"http://198.51.100.9:{srv.PORT}")

        with mock.patch.dict(os.environ):
            for name in ("MISO_PUBLIC_URL", "MISO_PUBLIC_HOST"):
                os.environ.pop(name, None)
            os.environ["UVICORN_HOST"] = "0.0.0.0"
            with (
                mock.patch.object(srv.socket, "gethostbyname", return_value="127.0.1.1"),
                mock.patch.object(srv.socket, "socket", side_effect=OSError("network unreachable")),
            ):
                self.assertEqual(srv._default_public_url(), f"http://127.0.0.1:{srv.PORT}")

    def test_the_admin_gate_still_takes_unset_for_every_interface(self):
        # The gate opens its development opt-out only for a loopback bind someone asked for.
        with mock.patch.dict(os.environ):
            os.environ.pop("UVICORN_HOST", None)
            self.assertEqual(srv._listen_host(), "0.0.0.0")

    def test_the_image_listens_on_every_interface(self):
        # On loopback inside a container, the published port would reach nothing.
        dockerfile = (Path(srv.__file__).parent / "Dockerfile").read_text()
        self.assertTrue(re.search(r"^ENV UVICORN_HOST=0\.0\.0\.0$", dockerfile, re.M))


if __name__ == "__main__":
    unittest.main()
