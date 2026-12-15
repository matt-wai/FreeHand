"""Claude on Amazon Bedrock signed (SigV4) with the person's AWS credentials instead of a Bedrock API key: a profile the
AWS CLI keeps signed in (`aws sso login --profile prod`), read and refreshed by botocore (the optional
freehand-ai[bedrock]), which these tests stand in for unless a real one is installed."""
from __future__ import annotations

import base64
import io
import json
import struct
import sys
import types
import zlib

import pytest

from fake_providers import FakeAnthropic, _Server, text
from fakes import load_runtime, make_session, meta
from freehand import cli, connections, server, session, ui
from freehand.runtime import agent, auth, providers
from freehand.workbench import WorkbenchError

BASE = "https://bedrock-runtime.us-west-2.amazonaws.com"
MODEL = "global.anthropic.claude-opus-5-5"


@pytest.fixture(autouse=True)
def aws_home(tmp_path, monkeypatch):
    """No AWS sign-in unless a test makes one (conftest points botocore at these files); boto3 counts as installed."""
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(auth, "aws_installed", lambda: True)
    monkeypatch.setattr(auth, "_aws", {})
    return tmp_path / "aws"


def sign_in(aws_home):
    aws_home.mkdir(parents=True, exist_ok=True)
    (aws_home / "config").write_text("[profile prod]\nsso_session = corp\nregion = us-west-2\n")


class FakeAWS:
    """botocore as far as Freehand uses it: a session per profile, its credentials (or the error set in .error), the
    profile's region, and a Bedrock control-plane client whose inference profiles are .listing."""

    def __init__(self, monkeypatch):
        e = types.ModuleType("botocore.exceptions")
        e.BotoCoreError, e.ClientError = type("BotoCoreError", (Exception,), {}), type("ClientError", (Exception,), {})
        for name in ("SSOError", "TokenRetrievalError", "ConnectionError", "ProfileNotFound"):
            setattr(e, name, type(name, (e.BotoCoreError,), {}))
        self.exceptions, self.sessions, self.clients, self.error, self.issued = e, [], [], None, 0
        self.listing = lambda kw: {"inferenceProfileSummaries": []}
        fake = self

        class Session:
            def __init__(self, profile=None):
                fake.sessions.append(profile)

            def get_credentials(self):
                if fake.error:
                    raise fake.error
                fake.issued += 1
                frozen = types.SimpleNamespace(access_key=f"AKIA{fake.issued}", secret_key="secret", token="session")
                return types.SimpleNamespace(get_frozen_credentials=lambda: frozen)

            def get_config_variable(self, name):
                assert name == "region"
                return "us-west-2"

            def create_client(self, service, **kwargs):
                fake.clients.append((service, kwargs))
                return types.SimpleNamespace(list_inference_profiles=lambda **kw: fake.listing(kw))

        root = types.ModuleType("botocore")
        root.session, root.exceptions = types.SimpleNamespace(Session=Session), e
        root.config = types.SimpleNamespace(Config=lambda **kw: kw)
        for name, module in {"botocore": root, "botocore.session": root.session, "botocore.exceptions": e,
                             "botocore.config": root.config}.items():
            monkeypatch.setitem(sys.modules, name, module)


def test_credentials_come_from_the_profiles_session_which_is_kept_until_they_are_refused(monkeypatch):
    aws = FakeAWS(monkeypatch)
    assert auth.aws_credentials("prod") == ("AKIA1", "secret", "session")
    assert auth.aws_credentials("prod") == ("AKIA2", "secret", "session") and aws.sessions == ["prod"]
    auth.aws_credentials("prod", force_refresh=True)
    auth.aws_credentials(None)                                   # botocore's default chain
    assert aws.sessions == ["prod", "prod", None]


def test_an_expired_sso_sign_in_names_aws_sso_login_and_an_unreachable_aws_is_worth_retrying(monkeypatch):
    aws = FakeAWS(monkeypatch)
    for error in (aws.exceptions.TokenRetrievalError("Token has expired and refresh failed"),
                  aws.exceptions.SSOError("The SSO session associated with this profile has expired")):
        aws.error = error
        with pytest.raises(auth.NeedLogin, match=r"SSO sign-in for the AWS profile prod .* `aws sso login --profile "
                                                 r"prod`"):
            auth.aws_credentials("prod")
        assert "prod" not in auth._aws                           # read again once the person signs in anew
    aws.error = aws.exceptions.ConnectionError("offline")
    with pytest.raises(auth.AuthError) as raised:
        auth.aws_credentials("prod")
    assert not isinstance(raised.value, auth.NeedLogin)
    aws.error = aws.exceptions.ProfileNotFound("The config profile (nope) could not be found")
    with pytest.raises(auth.NeedLogin, match=r"no AWS profile nope\. Run `aws configure sso --profile nope`"):
        auth.aws_credentials("nope")
    aws.error = aws.exceptions.BotoCoreError("Partial credentials found in env, missing: AWS_SECRET_ACCESS_KEY")
    with pytest.raises(auth.NeedLogin, match=r"\(Partial credentials.*\)\. Run `aws sso login --profile prod`"):
        auth.aws_credentials("prod")
    monkeypatch.setitem(sys.modules, "botocore", None)
    with pytest.raises(auth.NeedLogin, match=r"freehand-ai\[bedrock\]"):
        auth.aws_credentials("prod")


def test_the_sign_in_is_looked_for_where_the_aws_cli_keeps_it(aws_home, monkeypatch):
    assert auth.aws_problem() == auth.AWS_LOGIN
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    assert auth.aws_problem() is None
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    sign_in(aws_home)
    assert auth.aws_problem() is None
    monkeypatch.setattr(auth, "aws_installed", lambda: False)
    assert auth.aws_problem() == auth.AWS_INSTALL


def login(*args):
    return cli.main(["login", *args])


def new_config(tmp_path):
    return json.loads((session.create(tmp_path, interactive=True) / "config.json").read_text())


def test_login_bedrock_sso_saves_the_profile_and_its_region_but_no_secret(tmp_path, aws_home, monkeypatch, capsys):
    FakeAWS(monkeypatch)
    sign_in(aws_home)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert login("bedrock-sso", "--profile", "prod") == 0
    out, err = capsys.readouterr()
    assert "New sessions use Bedrock (AWS sign-in) with the AWS profile prod in us-west-2." in out and not err
    cfg = new_config(tmp_path)
    assert cfg["provider"] == providers.ANTHROPIC and cfg["auth"] == "aws" and cfg["aws_profile"] == "prod"
    assert cfg["api_base"] == BASE and cfg["model"] == MODEL and cfg["context_window"] == 1000000
    assert session.credentials_problem(cfg) is None and auth.Store().api_keys() == {}
    assert "AKIA" not in session.settings_path().read_text() + out
    assert cli.main(["status"]) == 0 and "AWS profile: prod" in capsys.readouterr().out
    assert login("bedrock-sso", "--profile", "prod", "--region", "eu-central-1") == 0
    assert new_config(tmp_path)["api_base"] == "https://bedrock-runtime.eu-central-1.amazonaws.com"


def test_an_expired_sign_in_at_login_is_named_and_a_profile_or_region_that_cannot_be_saves_nothing(
        tmp_path, aws_home, monkeypatch, capsys):
    aws = FakeAWS(monkeypatch)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    aws.error = aws.exceptions.TokenRetrievalError("Token has expired and refresh failed")
    assert login("bedrock-sso", "--profile", "prod") == 0
    assert "`aws sso login --profile prod`" in capsys.readouterr().err
    assert session.load_settings()["aws_profile"] == "prod"
    session.set_default_provider(providers.RESPONSES)
    for args, said in ((["--profile", "two words"], "not an AWS profile name"),
                       (["--profile", "prod", "--region", "evil.com/x"], "not a region name")):
        assert login("bedrock-sso", *args) == 1
        assert said in capsys.readouterr().err
    monkeypatch.setattr(auth, "aws_installed", lambda: False)
    assert login("bedrock-sso", "--profile", "prod") == 1
    assert "pip install 'freehand-ai[bedrock]'" in capsys.readouterr().err
    assert "aws_profile" not in session.load_settings()


def test_the_interactive_sign_in_asks_for_the_profile_then_offers_its_region(tmp_path, monkeypatch):
    FakeAWS(monkeypatch)
    asked, said = [], []

    def ask(title, hint, default=""):
        asked.append((title, default))
        return {"AWS profile": "prod"}.get(title, default)
    me = types.SimpleNamespace(ask=ask, say=lambda text, style="": said.append(text))
    ui.Interactive.login_aws(me, "bedrock-sso")
    assert asked == [("AWS profile", ""), ("Bedrock (AWS sign-in) region", "us-west-2")]
    assert said == ["New sessions use Bedrock (AWS sign-in) with the AWS profile prod."]
    cfg = new_config(tmp_path)
    assert cfg["auth"] == "aws" and cfg["aws_profile"] == "prod" and cfg["api_base"] == BASE


def run_with_credentials(rt, monkeypatch, made, url):
    """The SDK's Bedrock client stood in for by its first-party client at *url*: what it was made with is in *made*."""
    import anthropic
    asked = []

    def bedrock(**kwargs):
        made.append(kwargs)
        return anthropic.Anthropic(api_key="unused", base_url=url, max_retries=0)

    def credentials(profile, force_refresh=False):
        asked.append((profile, force_refresh))
        return f"AKIA{len(asked)}", "secret", "session"
    monkeypatch.setattr(anthropic, "AnthropicBedrock", bedrock)
    monkeypatch.setattr(rt._auth, "aws_credentials", credentials)
    return asked


def test_claude_on_bedrock_is_signed_with_the_profiles_credentials_anew_when_refused_and_priced_as_claude(
        tmp_path, monkeypatch):
    srv = FakeAnthropic([("error", 403, {"message": "The security token included in the request is expired"}),
                         [text("signed ok")]])
    made: list[dict] = []
    try:
        h = make_session(tmp_path, BASE, provider=providers.ANTHROPIC, auth="aws", aws_profile="prod", model=MODEL,
                         pricing_per_token=None)
        rt = load_runtime(h)
        asked = run_with_credentials(rt, monkeypatch, made, srv.url)
        assert rt.Agent(h).run() == 0
    finally:
        srv.close()
    m = meta(h)
    assert m["finish_summary"] == "signed ok" and m["auth"] == "aws" and asked == [("prod", False), ("prod", True)]
    assert [k["aws_access_key"] for k in made] == ["AKIA1", "AKIA2"]
    assert made[0]["aws_secret_key"] == "secret" and made[0]["aws_session_token"] == "session"
    assert made[0]["aws_region"] == "us-west-2" and made[0]["base_url"] == BASE
    assert srv.requests[-1]["model"] == MODEL
    # claude-opus-5-5's list price: 100 plain, 850 cache read and 50 cache write input tokens, 40 output
    assert m["cost_usd"] == pytest.approx(100 * 4e-6 + 850 * 0.2e-6 + 50 * 5e-6 + 40 * 20e-6)


def test_a_headless_run_with_an_expired_sso_sign_in_says_to_run_aws_sso_login(tmp_path, aws_home, monkeypatch,
                                                                              capsys):
    aws = FakeAWS(monkeypatch)
    sign_in(aws_home)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert login("bedrock-sso", "--profile", "prod") == 0
    aws.error = aws.exceptions.TokenRetrievalError("Token has expired and refresh failed")
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    capsys.readouterr()
    assert cli.main(["-p", "reply with OK"]) != 0
    err = capsys.readouterr().err
    assert "The AWS SSO sign-in for the AWS profile prod is missing or has expired." in err
    assert "`aws sso login --profile prod`" in err and "Traceback" not in err


def test_bedrock_model_ids_are_priced_and_sized_as_the_claude_they_name():
    for model in (MODEL, "us.anthropic.claude-opus-5-5"):
        assert agent.base_model(model) == "claude-opus-5-5" and session.context_window(model) == 1000000
    assert agent.base_model("us.anthropic.claude-opus-4-5-20251101-v1:0") == "claude-opus-4-5"
    assert agent.base_model("anthropic.claude-haiku-4-5-20251001-v1:0") == "claude-haiku-4-5"
    assert agent.base_model("claude-mystery-20990101") == "claude-mystery-20990101"
    assert session.model_metadata("global.anthropic.claude-fable-5-2")["context_window"] == 1000000
    assert session.model_efforts({"api_base": BASE, "model": MODEL}) == ["low", "medium", "high", "xhigh", "max"]


def test_the_region_is_read_from_bedrocks_own_hosts_only():
    for host, region in (("bedrock-runtime.eu-west-1.amazonaws.com", "eu-west-1"),
                         ("bedrock-runtime-fips.us-gov-west-1.amazonaws.com", "us-gov-west-1"),
                         ("vpce-0abc-1def.bedrock-runtime.us-east-1.vpce.amazonaws.com", "us-east-1")):
        assert providers.BEDROCK.search(host)["region"] == region
    for host in ("bedrock-runtime.us-east-1.amazonaws.com.evil.com", "evilbedrock-runtime.us-east-1.amazonaws.com",
                 "api.anthropic.com", "127.0.0.1"):
        assert not providers.BEDROCK.search(host)


def test_the_models_are_claudes_inference_profiles_and_a_refused_list_says_to_type_one(monkeypatch, capsys):
    aws = FakeAWS(monkeypatch)
    aws.listing = lambda kw: {"inferenceProfileSummaries": [
        {"inferenceProfileId": "us.anthropic.claude-opus-5-5", "inferenceProfileName": "US Claude Opus 5.5"},
        {"inferenceProfileId": "us.meta.llama4-maverick-17b-instruct-v1:0"},
        {"inferenceProfileId": MODEL, "inferenceProfileName": "Global Claude Opus 5.5"}]}
    cfg = {"provider": providers.ANTHROPIC, "auth": "aws", "aws_profile": "prod", "api_base": BASE}
    assert ui._fetch_models(cfg) == [MODEL, "us.anthropic.claude-opus-5-5"]
    service, made = aws.clients[0]
    assert service == "bedrock" and made["region_name"] == "us-west-2" and made["aws_access_key_id"] == "AKIA1"
    session.set_default_provider(providers.ANTHROPIC, {k: v for k, v in cfg.items() if k != "provider"})
    assert cli.main(["models"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{MODEL}  (Global Claude Opus 5.5)",
                                                    "us.anthropic.claude-opus-5-5  (US Claude Opus 5.5)"]

    def denied(kw):
        error = aws.exceptions.ClientError("denied")
        error.response = {"Error": {"Code": "AccessDeniedException"}}
        raise error
    aws.listing = denied
    with pytest.raises(connections.DiscoveryGuidance, match=r"\(AccessDeniedException\); enter a model ID"):
        ui._fetch_models(cfg)
    assert cli.main(["models"]) == 1 and "AccessDeniedException" in capsys.readouterr().err
    aws.error = aws.exceptions.TokenRetrievalError("Token has expired and refresh failed")
    with pytest.raises(connections.DiscoveryGuidance, match="aws sso login --profile prod"):
        ui._fetch_models(cfg)


def test_the_page_offers_bedrock_with_an_aws_sign_in_and_its_connections_save_no_key(aws_home):
    presets = {p["id"]: p for p in connections.overview()["presets"]}
    sso = presets["bedrock-sso"]
    assert sso["config"]["auth"] == "aws" and "api_key_env" not in sso["config"] and sso["signin"] == auth.AWS_LOGIN
    sign_in(aws_home)
    config = {**sso["config"], "api_base": sso["address"].replace("{region}", "us-west-2"), "aws_profile": "prod"}
    assert connections.mutate({"name": "Bedrock (AWS sign-in)", "default": True, "config": config})["ok"]
    settings = session.load_settings()
    assert settings["auth"] == "aws" and settings["aws_profile"] == "prod" and "api_key_env" not in settings
    assert auth.Store().api_keys() == {} and server.Hub.current_service(settings) == "bedrock-sso"
    assert connections.label(settings) == "Bedrock (AWS sign-in)"
    assert connections.credential(settings) == {"source": "sign-in", "variable": "", "ready": True, "saved": False}
    rows = {r["id"]: r for r in server.Hub.credentials(server.Hub.__new__(server.Hub))}
    assert rows["bedrock-sso"]["present"] and rows["bedrock-sso"]["detail"] == "AWS sign-in"
    assert "bedrock-sso" not in server.KEYS
    session.set_default_provider(providers.ANTHROPIC, {**config, "aws_profile": "dev"})
    profiles = [p["config"].get("aws_profile") for p in session.load_settings()["connections"].values()]
    assert sorted(filter(None, profiles)) == ["dev", "prod"]         # another profile is another connection
    with pytest.raises(WorkbenchError, match="Claude on Bedrock"):
        connections.validate({**config, "api_base": "https://api.anthropic.com"})
    with pytest.raises(WorkbenchError, match="AWS profile"):
        connections.validate({**config, "aws_profile": "two words"})
    assert "aws_profile" not in connections.validate({**config, "auth": "api_key"})


def event_stream(event: dict) -> bytes:
    """One message of AWS's event stream, as Bedrock's invoke-with-response-stream carries each Messages API event."""
    payload = json.dumps({"bytes": base64.b64encode(json.dumps(event).encode()).decode()}).encode()
    headers = b"".join(bytes([len(k)]) + k.encode() + b"\x07" + struct.pack(">H", len(v)) + v.encode() for k, v in (
        (":event-type", "chunk"), (":content-type", "application/json"), (":message-type", "event")))
    prelude = struct.pack(">II", 16 + len(headers) + len(payload), len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + payload
    return message + struct.pack(">I", zlib.crc32(message))


def test_the_sdk_signs_with_sigv4_and_reads_bedrocks_event_stream(tmp_path, monkeypatch):
    pytest.importorskip("botocore")
    usage = types.SimpleNamespace(usage={"input_tokens": 10, "cache_creation_input_tokens": 0,
                                         "cache_read_input_tokens": 0})

    def respond(handler, k, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/vnd.amazon.eventstream")
        handler.end_headers()
        for _, event in FakeAnthropic.events(usage, [text("signed ok")], "end_turn", MODEL):
            handler.wfile.write(event_stream(event))
    srv = _Server(respond)
    monkeypatch.setenv("AWS_REGION", "us-east-1")               # the region of an address that names none
    try:
        h = make_session(tmp_path, srv.url, provider=providers.ANTHROPIC, auth="aws", aws_profile="prod", model=MODEL)
        rt = load_runtime(h)
        monkeypatch.setattr(rt._auth, "aws_credentials",
                            lambda profile, force_refresh=False: ("AKIDEXAMPLE", "secret", "session-token"))
        assert rt.Agent(h).run() == 0
    finally:
        srv.close()
    assert meta(h)["finish_summary"] == "signed ok"
    assert srv.paths == [f"/model/{MODEL}/invoke-with-response-stream"]
    signed = srv.headers[0]["authorization"]
    assert signed.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/") and "/us-east-1/bedrock/aws4_request" in signed
    assert srv.headers[0]["x-amz-security-token"] == "session-token"
    assert srv.requests[0]["anthropic_version"] == "bedrock-2023-05-31" and "model" not in srv.requests[0]
