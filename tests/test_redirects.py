"""Calls that carry a credential never follow a redirect: the credential is for the configured address only."""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from freehand import cli, daemon, session
from freehand.runtime import auth, providers
from freehand.runtime.agent import Agent

KEY = "sk-made-up-redirect-key"
STATUSES = [301, 302, 303, 307, 308]


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    return server


@pytest.fixture(params=STATUSES)
def redirect(request):
    """An address that answers every request with a redirect to another one, which records what reaches it."""
    seen: list[dict] = []

    class Target(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            seen.append({"method": self.command, "headers": dict(self.headers)})
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = answer

    target = serve(Target)
    where = f"http://127.0.0.1:{target.server_port}/elsewhere"

    class Origin(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(request.param)
            self.send_header("Location", where)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = answer

    origin = serve(Origin)
    try:
        yield f"http://127.0.0.1:{origin.server_port}", where, seen
    finally:
        for server in (origin, target):
            server.shutdown()
            server.server_close()


def test_a_model_call_is_not_sent_on_and_the_error_names_the_address(tmp_path, redirect):
    url, where, seen = redirect
    with pytest.raises(providers.HTTPStatusError) as caught:
        providers._post(Agent(tmp_path / "s"), url + "/v1/responses", {"Authorization": f"Bearer {KEY}"}, {}, None)
    assert caught.value.status in STATUSES and where in caught.value.body
    assert seen == []


def test_model_lists_sign_in_and_the_local_server_are_not_sent_on(redirect):
    url, where, seen = redirect
    for call in (lambda: auth.get_json(url + "/v1/models", KEY), lambda: auth.post_form(url + "/token", {"t": KEY}),
                 lambda: daemon._call({"url": url, "token": KEY}, "/api/ping"),
                 lambda: cli.reasoning_round_trip(KEY, "m", url + "/v1")):
        with pytest.raises(auth.Redirected, match=f"redirected to {where}"):
            call()
    assert seen == []


@pytest.mark.parametrize("provider, model", [("openai-chat", "m"), ("openai-responses", "m"),
                                             ("anthropic", "claude-opus-5-5")])
def test_a_session_stops_at_a_redirect_and_says_where_it_pointed(tmp_path, monkeypatch, redirect, provider, model):
    url, where, seen = redirect
    monkeypatch.setenv("REDIRECT_KEY", KEY)
    d = session.create(tmp_path, interactive=True, overrides={
        "provider": provider, "model": model, "api_key_env": "REDIRECT_KEY",
        "api_base": url if provider == "anthropic" else url + "/v1"})
    agent = Agent(d)
    agent.start()
    status, said = agent.submit("hi")
    assert status == "error" and f"redirected to {where}" in said and "set api_base" in said
    assert seen == []
