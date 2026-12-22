# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=1.50", "anthropic>=0.40", "ollama>=0.4", "httpx"]
# ///
"""amafloat-serve against the official OpenAI, Anthropic and Ollama Python clients.

Runs the server with the mock engine (no GPU, no weights): the model answers with the
text of the last <<reply>>...<</reply>> in the prompt, so every test knows the expected
output. Needs a model directory with config.json and tokenizer.json (Qwen3 by default).

    cargo build --release -p amafloat-engine --bin amafloat-serve
    uv run scripts/test_serve.py [--model models/qwen3-0.6b] [-k substring]
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import anthropic
import httpx
import ollama
import openai

ROOT = Path(__file__).resolve().parent.parent
BIN = Path(os.environ.get("AMAFLOAT_SERVE_BIN", ROOT / "target" / "release" / "amafloat-serve"))
DEFAULT = "Hello from the mock model."
KEY = "test-key"


def say(text: str) -> str:
    return f"<<reply>>{text}<</reply>>"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, model: Path, *extra: str, env: dict | None = None):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        cmd = [str(BIN), "--engine", "mock", "--model", str(model), "--port", str(self.port), *extra]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **(env or {})}
        )
        self.log: list[str] = []
        self.ready = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        if not self.ready.wait(60):
            self.stop()
            raise RuntimeError("server did not start:\n" + "".join(self.log))

    def _read(self):
        for line in self.proc.stdout:
            self.log.append(line)
            if "listening on" in line:
                self.ready.set()
        self.ready.set()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


@contextmanager
def server(model: Path, *extra: str, env: dict | None = None):
    s = Server(model, *extra, env=env)
    try:
        yield s
    finally:
        s.stop()


TESTS = []


def test(group: str):
    def wrap(f):
        TESTS.append((group, f))
        return f

    return wrap


# ---------------------------------------------------------------------------
# OpenAI


@test("main")
def openai_chat(s, oa, an, ol):
    r = oa.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])
    assert r.choices[0].message.content == DEFAULT, r
    assert r.choices[0].finish_reason == "stop"
    assert r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0


@test("main")
def openai_reasoning(s, oa, an, ol):
    r = oa.chat.completions.create(model="x", messages=[{"role": "user", "content": say("<think>Two plus two.</think>It is 4.")}])
    m = r.choices[0].message
    assert m.content == "It is 4.", m
    assert m.model_extra["reasoning_content"] == "Two plus two.", m


@test("main")
def openai_stream(s, oa, an, ol):
    text, finish, usage = "", None, None
    stream = oa.chat.completions.create(
        model="x",
        messages=[{"role": "user", "content": say("One, two, three, four, five.")}],
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = 0
    for c in stream:
        chunks += 1
        if c.usage:
            usage = c.usage
        for ch in c.choices:
            text += ch.delta.content or ""
            finish = ch.finish_reason or finish
    assert text == "One, two, three, four, five.", text
    assert finish == "stop" and usage and usage.completion_tokens > 0 and chunks > 3


@test("main")
def openai_stop_and_length(s, oa, an, ol):
    msgs = [{"role": "user", "content": say("alpha beta gamma delta")}]
    r = oa.chat.completions.create(model="x", messages=msgs, stop=[" gamma"])
    assert r.choices[0].message.content == "alpha beta" and r.choices[0].finish_reason == "stop", r
    r = oa.chat.completions.create(model="x", messages=msgs, max_tokens=2)
    assert r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 2, r


@test("main")
def openai_n_and_sampling(s, oa, an, ol):
    r = oa.chat.completions.create(
        model="x", messages=[{"role": "user", "content": "hi"}], n=3, temperature=0.9, top_p=0.95, seed=7
    )
    assert [c.message.content for c in r.choices] == [DEFAULT] * 3, r
    assert [c.index for c in r.choices] == [0, 1, 2]


@test("main")
def openai_logprobs(s, oa, an, ol):
    r = oa.chat.completions.create(
        model="x", messages=[{"role": "user", "content": "hi"}], logprobs=True, top_logprobs=3, max_tokens=4
    )
    lp = r.choices[0].logprobs.content
    assert len(lp) == 4 and lp[0].token == "Hello", lp
    assert abs(lp[0].logprob) < 1e-3 and len(lp[0].top_logprobs) == 3


@test("main")
def openai_echo_scores_the_prompt(s, oa, an, ol):
    prompt = "The quick brown fox " + say("jumps")
    n = len(httpx.post(f"{s.url}/tokenize", json={"content": prompt}, headers=auth()).json()["tokens"])
    # max_tokens 0: a perplexity scorer, every prompt token but the first has a logprob.
    r = oa.completions.create(model="x", prompt=prompt, echo=True, logprobs=2, max_tokens=0)
    c = r.choices[0]
    assert c.text == prompt and c.finish_reason == "length" and r.usage.completion_tokens == 0, r
    lp = c.logprobs
    assert len(lp.tokens) == n and "".join(lp.tokens) == prompt, lp.tokens
    assert lp.token_logprobs[0] is None and lp.top_logprobs[0] is None
    assert all(x is not None and x <= 0 for x in lp.token_logprobs[1:])
    assert all(len(t) >= 1 for t in lp.top_logprobs[1:])
    # With a completion: prompt, then the answer.
    r = oa.completions.create(model="x", prompt=prompt, echo=True, logprobs=1, max_tokens=8)
    c = r.choices[0]
    assert c.text == prompt + "jumps", c.text
    assert len(c.logprobs.tokens) == n + r.usage.completion_tokens
    # Streaming: the first chunk is the prompt.
    chunks = list(oa.completions.create(model="x", prompt=prompt, echo=True, max_tokens=8, stream=True))
    assert chunks[0].choices[0].text == prompt
    assert "".join(ch.choices[0].text for ch in chunks if ch.choices) == prompt + "jumps"


@test("main")
def openai_logit_bias(s, oa, an, ol):
    # Ban the scripted first token: the "model" must say something else.
    ids = httpx.post(f"{s.url}/tokenize", json={"content": "Hello"}, headers=auth()).json()["tokens"]
    r = oa.chat.completions.create(
        model="x", messages=[{"role": "user", "content": "hi"}], logit_bias={str(ids[0]): -100}, max_tokens=3
    )
    assert not r.choices[0].message.content.startswith("Hello"), r


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'


@test("main")
def openai_tools(s, oa, an, ol):
    msgs = [{"role": "user", "content": "Weather in Paris? " + say(CALL)}]
    r = oa.chat.completions.create(model="x", messages=msgs, tools=[WEATHER])
    c = r.choices[0]
    assert c.finish_reason == "tool_calls", r
    call = c.message.tool_calls[0]
    assert call.function.name == "get_weather" and json.loads(call.function.arguments) == {"city": "Paris"}
    # Second turn: the tool result goes back, the model answers.
    msgs += [
        c.message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": "18 C, sunny " + say("It is 18 C and sunny in Paris.")},
    ]
    r = oa.chat.completions.create(model="x", messages=msgs, tools=[WEATHER])
    assert r.choices[0].message.content == "It is 18 C and sunny in Paris.", r


@test("main")
def openai_tool_stream(s, oa, an, ol):
    msgs = [{"role": "user", "content": say(CALL)}]
    name, args, finish = "", "", None
    for c in oa.chat.completions.create(model="x", messages=msgs, tools=[WEATHER], stream=True):
        for ch in c.choices:
            for tc in ch.delta.tool_calls or []:
                name += tc.function.name or ""
                args += tc.function.arguments or ""
            finish = ch.finish_reason or finish
    assert name == "get_weather" and json.loads(args) == {"city": "Paris"} and finish == "tool_calls", (name, args)


@test("main")
def openai_tool_choice_forced(s, oa, an, ol):
    r = oa.chat.completions.create(
        model="x",
        messages=[{"role": "user", "content": say(CALL)}],
        tools=[WEATHER],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    assert r.choices[0].message.tool_calls[0].function.name == "get_weather", r


@test("main")
def openai_json_schema(s, oa, an, ol):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": False,
    }
    r = oa.chat.completions.create(
        model="x",
        messages=[{"role": "user", "content": say('{"name": "Ada", "age": 36}')}],
        response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": schema}},
    )
    assert json.loads(r.choices[0].message.content) == {"name": "Ada", "age": 36}, r


@test("main")
def openai_json_schema_forces_valid_output(s, oa, an, ol):
    # The scripted reply is not JSON: the grammar must still give valid JSON.
    r = oa.chat.completions.create(
        model="x",
        messages=[{"role": "user", "content": say("no json here")}],
        response_format={"type": "json_object"},
        max_tokens=64,
    )
    c = r.choices[0]
    if c.finish_reason == "stop":
        assert isinstance(json.loads(c.message.content), dict), c


@test("main")
def openai_completions(s, oa, an, ol):
    r = oa.completions.create(model="x", prompt="Say: " + say("raw text works"))
    assert r.choices[0].text == "raw text works", r
    text = "".join(c.choices[0].text for c in oa.completions.create(model="x", prompt=say("streamed"), stream=True) if c.choices)
    assert text == "streamed", text


@test("main")
def openai_models_and_errors(s, oa, an, ol):
    assert [m.id for m in oa.models.list().data]
    try:
        oa.chat.completions.create(model="x", messages=[])
        raise AssertionError("empty messages accepted")
    except openai.BadRequestError:
        pass
    try:
        oa.chat.completions.create(model="x", messages=[{"role": "user", "content": "word " * 5000}])
        raise AssertionError("prompt longer than the context accepted")
    except openai.BadRequestError as e:
        assert "context" in str(e)
    bad = openai.OpenAI(base_url=f"{s.url}/v1", api_key="wrong", max_retries=0)
    try:
        bad.models.list()
        raise AssertionError("wrong key accepted")
    except openai.AuthenticationError:
        pass


@test("main")
def conversation_cache(s, oa, an, ol):
    def cached():
        m = httpx.get(f"{s.url}/metrics").text
        return int(next(l.split()[-1] for l in m.splitlines() if l.startswith("amafloat_prompt_cached_tokens_total")))

    long = "Some context. " * 60
    msgs = [{"role": "user", "content": long + say("First answer.")}]
    r = oa.chat.completions.create(model="x", messages=msgs)
    before = cached()
    msgs += [{"role": "assistant", "content": r.choices[0].message.content}, {"role": "user", "content": say("Second answer.")}]
    r = oa.chat.completions.create(model="x", messages=msgs)
    assert r.choices[0].message.content == "Second answer."
    assert cached() - before > 100, (before, cached())


# ---------------------------------------------------------------------------
# Anthropic


@test("main")
def anthropic_messages(s, oa, an, ol):
    r = an.messages.create(model="x", max_tokens=100, messages=[{"role": "user", "content": "hi"}])
    assert r.content[0].type == "text" and r.content[0].text == DEFAULT, r
    assert r.stop_reason == "end_turn" and r.usage.input_tokens > 0 and r.usage.output_tokens > 0
    r = an.messages.create(
        model="x", max_tokens=100, system="Be brief.", messages=[{"role": "user", "content": say("<think>hmm</think>Done.")}]
    )
    kinds = {b.type: b for b in r.content}
    assert kinds["thinking"].thinking == "hmm" and kinds["text"].text == "Done.", r
    r = an.messages.create(model="x", max_tokens=2, messages=[{"role": "user", "content": "hi"}])
    assert r.stop_reason == "max_tokens", r


@test("main")
def anthropic_stream(s, oa, an, ol):
    with an.messages.stream(model="x", max_tokens=100, messages=[{"role": "user", "content": say("Streaming text.")}]) as st:
        text = "".join(st.text_stream)
        final = st.get_final_message()
    assert text == "Streaming text." and final.content[-1].text == "Streaming text." and final.stop_reason == "end_turn"


@test("main")
def anthropic_tools(s, oa, an, ol):
    tool = {"name": "get_weather", "description": "Weather", "input_schema": WEATHER["function"]["parameters"]}
    msgs = [{"role": "user", "content": say(CALL)}]
    r = an.messages.create(model="x", max_tokens=200, tools=[tool], messages=msgs)
    use = next(b for b in r.content if b.type == "tool_use")
    assert r.stop_reason == "tool_use" and use.name == "get_weather" and use.input == {"city": "Paris"}, r
    msgs += [
        {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in r.content]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use.id, "content": "sunny " + say("Sunny.")}]},
    ]
    r = an.messages.create(model="x", max_tokens=200, tools=[tool], messages=msgs)
    assert r.content[-1].text == "Sunny.", r
    with an.messages.stream(model="x", max_tokens=200, tools=[tool], messages=msgs[:1]) as st:
        final = st.get_final_message()
    assert any(b.type == "tool_use" and b.input == {"city": "Paris"} for b in final.content), final


@test("main")
def anthropic_count_tokens(s, oa, an, ol):
    r = an.messages.count_tokens(model="x", messages=[{"role": "user", "content": "hello there"}])
    assert r.input_tokens > 2, r


@test("main")
def anthropic_errors(s, oa, an, ol):
    bad = anthropic.Anthropic(base_url=s.url, api_key="wrong", max_retries=0)
    try:
        bad.messages.create(model="x", max_tokens=10, messages=[{"role": "user", "content": "hi"}])
        raise AssertionError("wrong key accepted")
    except anthropic.AuthenticationError:
        pass


# ---------------------------------------------------------------------------
# Ollama


@test("main")
def ollama_api(s, oa, an, ol):
    r = ol.chat(model="x", messages=[{"role": "user", "content": "hi"}])
    assert r.message.content == DEFAULT and r.done, r
    text = "".join(p.message.content for p in ol.chat(model="x", messages=[{"role": "user", "content": say("Ollama stream.")}], stream=True))
    assert text == "Ollama stream.", text
    r = ol.chat(model="x", messages=[{"role": "user", "content": say("<think>t</think>a")}], think=True)
    assert r.message.thinking == "t" and r.message.content == "a", r
    r = ol.generate(model="x", prompt=say("generated"))
    assert r.response == "generated", r
    r = ol.chat(model="x", messages=[{"role": "user", "content": say(CALL)}], tools=[WEATHER])
    assert r.message.tool_calls[0].function.name == "get_weather", r
    assert r.message.tool_calls[0].function.arguments == {"city": "Paris"}
    assert ol.list().models and ol.show("x").capabilities is not None
    r = ol.chat(model="x", messages=[{"role": "user", "content": say('{"a": 1}')}], format={"type": "object"})
    assert json.loads(r.message.content) == {"a": 1}, r


# ---------------------------------------------------------------------------
# Plain HTTP


@test("main")
def http_misc(s, oa, an, ol):
    h = httpx.get(f"{s.url}/health").json()
    assert h["status"] == "ok" and "requests_queued" in h and h["context"] > 0, h
    m = httpx.get(f"{s.url}/metrics").text
    assert "amafloat_requests_total" in m
    ids = httpx.post(f"{s.url}/tokenize", json={"content": "round trip"}, headers=auth()).json()["tokens"]
    text = httpx.post(f"{s.url}/detokenize", json={"tokens": ids}, headers=auth()).json()["content"]
    assert text == "round trip", text
    r = httpx.post(f"{s.url}/v1/chat/completions", content=b"{not json", headers={**auth(), "content-type": "application/json"})
    assert 400 <= r.status_code < 500, r
    assert any(" POST /v1/chat/completions 200 " in l for l in s.log), "no access log line"


def auth():
    return {"authorization": f"Bearer {KEY}"}


# ---------------------------------------------------------------------------
# Server options (a server each)


def chat_status(url: str, content: str = "hi", key: str = KEY) -> int:
    return httpx.post(
        f"{url}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": content}]},
        headers={"authorization": f"Bearer {key}"},
        timeout=60,
    ).status_code


@test("options")
def rate_limit(model):
    with server(model, "--rate-limit", "3") as s:
        codes = [chat_status(s.url) for _ in range(5)]
        assert codes[:3] == [200] * 3 and codes[3] == 429, codes
        r = httpx.get(f"{s.url}/v1/models")
        assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1, r.headers
        assert httpx.get(f"{s.url}/health").status_code == 200


@test("options")
def queue_limit(model):
    with server(model, "--max-queue", "1", env={"AMAF_MOCK_TOKEN_MS": "40"}) as s:
        codes = []
        th = [threading.Thread(target=lambda: codes.append(chat_status(s.url))) for _ in range(6)]
        for t in th:
            t.start()
            time.sleep(0.05)
        for t in th:
            t.join()
        assert codes.count(503) >= 1 and codes.count(200) >= 2, codes


@test("options")
def parallel_requests(model):
    replies = [" ".join(f"{c}{i}" for i in range(n)) for c, n in (("a", 60), ("b", 40), ("c", 50), ("d", 20), ("e", 10))]

    def ask(url, reply, out, k):
        # Sampling reads the lane's own logits (request 1).
        body = {"messages": [{"role": "user", "content": say(reply)}], "temperature": 0.5 if k == 1 else 0}
        r = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=60).json()
        out[k] = r["choices"][0]["message"]["content"]

    for n in (1, 4):
        with server(model, "--parallel", str(n), env={"AMAF_MOCK_TOKEN_MS": "10"}) as s:
            out, most = {}, 0
            th = [threading.Thread(target=ask, args=(s.url, x, out, k)) for k, x in enumerate(replies)]
            for t in th:
                t.start()
            while any(t.is_alive() for t in th):
                most = max(most, httpx.get(f"{s.url}/health").json()["requests_processing"])
                time.sleep(0.01)
            assert [out[k] for k in range(len(replies))] == replies, out
            assert most == n, f"{most} requests at a time with --parallel {n}"
            assert httpx.get(f"{s.url}/health").json()["requests_processing"] == 0


@test("options")
def graceful_shutdown(model):
    s = Server(model, env={"AMAF_MOCK_TOKEN_MS": "30"})
    try:
        oa = openai.OpenAI(base_url=f"{s.url}/v1", api_key="-", max_retries=0)
        reply = " ".join(f"w{i}" for i in range(40))
        stream = oa.chat.completions.create(model="x", messages=[{"role": "user", "content": say(reply)}], stream=True)
        text = ""
        for i, c in enumerate(stream):
            if i == 3:
                s.proc.send_signal(signal.SIGTERM)
            for ch in c.choices:
                text += ch.delta.content or ""
        assert text == reply, text
        assert s.proc.wait(10) == 0
        assert any("shutting down" in l for l in s.log), s.log
        try:
            httpx.get(f"{s.url}/health", timeout=2)
            raise AssertionError("still serving after shutdown")
        except httpx.ConnectError:
            pass
    finally:
        s.stop()


@test("options")
def config_file(model):
    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
        f.write('api_key = ["k1", "k2"]\nno_access_log = true\nalias = "from-config"\nchat_template_kwargs = { enable_thinking = false }\n')
    try:
        with server(model, "--config", f.name, "--alias", "from-cli") as s:
            assert chat_status(s.url, key="k2") == 200 and chat_status(s.url, key="k3") == 401
            ids = [m["id"] for m in httpx.get(f"{s.url}/v1/models", headers={"authorization": "Bearer k1"}).json()["data"]]
            assert ids == ["from-cli"], ids
            assert not any(" POST /v1/chat/completions " in l for l in s.log), "access log should be off"
    finally:
        os.unlink(f.name)


@test("options")
def cors(model):
    with server(model, "--cors-origin", "http://good.example") as s:
        pre = {"access-control-request-method": "POST"}
        r = httpx.options(f"{s.url}/v1/chat/completions", headers={"origin": "http://good.example", **pre})
        assert r.headers.get("access-control-allow-origin") == "http://good.example", r.headers
        r = httpx.options(f"{s.url}/v1/chat/completions", headers={"origin": "http://evil.example", **pre})
        assert "access-control-allow-origin" not in r.headers, r.headers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "qwen3-0.6b")
    ap.add_argument("-k", default="", help="only tests whose name contains this")
    ap.add_argument("--parallel", default="1", help="run the main tests against a server with this --parallel")
    a = ap.parse_args()
    if not BIN.exists():
        sys.exit(f"{BIN} not found: cargo build --release -p amafloat-engine --bin amafloat-serve")
    if not (a.model / "tokenizer.json").exists():
        sys.exit(f"{a.model}: needs config.json and tokenizer.json")

    picked = [(g, f) for g, f in TESTS if a.k in f.__name__]
    failed = []

    def run(name, fn):
        t = time.time()
        try:
            fn()
            print(f"  ok    {name} ({time.time() - t:.1f}s)")
        except Exception:
            failed.append(name)
            print(f"  FAIL  {name}\n" + "".join("        " + l for l in traceback.format_exc().splitlines(True)))

    main_tests = [f for g, f in picked if g == "main"]
    if main_tests:
        with server(a.model, "--api-key", KEY, "--ctx", "4096", "--parallel", a.parallel) as s:
            oa = openai.OpenAI(base_url=f"{s.url}/v1", api_key=KEY, max_retries=0)
            an = anthropic.Anthropic(base_url=s.url, api_key=KEY, max_retries=0)
            ol = ollama.Client(host=s.url, headers=auth())
            for f in main_tests:
                run(f.__name__, lambda f=f: f(s, oa, an, ol))
            if failed:
                print("server log (tail):\n" + "".join(s.log[-30:]))
    for f in [f for g, f in picked if g == "options"]:
        run(f.__name__, lambda f=f: f(a.model))

    print(f"\n{len(picked) - len(failed)} passed, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
