"""Shared inputs, isolated run outputs and resumable OpenAI-compatible chat requests."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src/config"
PROMPT = (CONFIG / "prompts/babeltele_default.txt").read_text(encoding="utf-8").strip()
DATASETS = {
    "quality": "QuALITY",
    "syncontextqa": "SynContextQA",
    "locomo": "LoCoMo",
    "longbench-v2": "LongBench v2",
}


class Stop(RuntimeError):
    """A recoverable missing prerequisite or incomplete experiment."""


def require(valid, message):
    if not valid:
        raise Stop(message)


def require_modules(*names):
    """Check imports needed by later workers without initializing them here."""
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    require(
        not missing,
        "Missing Python modules " + ", ".join(missing) + ". Install the dependencies in step 1 for this figure.",
    )


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def load(path):
    return Path(path).read_text(encoding="utf-8")


def read(path):
    return json.loads(load(path))


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(content)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def dump(path, value):
    atomic(path, canonical(value) + "\n")


def table(path, data, fields=None):
    import io

    buf = io.StringIO()
    data = list(data)
    require(fields or data, f"No complete observations for {Path(path).name}")
    w = csv.DictWriter(buf, fieldnames=fields or list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    atomic(path, buf.getvalue())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def first(items, limit):
    result = list(items)
    return result[:limit] if limit else result


def usage_value(usage, *keys):
    v = usage
    for key in keys:
        v = v.get(key) if isinstance(v, dict) else None
    return v if type(v) is int and v >= 0 else None


def unpack(data):
    require(isinstance(data, dict) and data.get("choices"), "Empty or malformed provider response")
    choice = data["choices"][0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    if isinstance(text, list):
        text = "".join(block.get("text", "") for block in text if isinstance(block, dict))
    require(isinstance(text, str), "Expected a text completion")
    usage = data.get("usage") or {}
    cost = usage_value(usage, "completion_tokens_details", "reasoning_tokens")
    if cost is None:
        cost = usage_value(usage, "reasoning_tokens")
    return dict(
        text=text.strip(),
        finish=choice.get("finish_reason"),
        model=data.get("model"),
        response_id=data.get("id"),
        context=usage_value(usage, "prompt_tokens"),
        reasoning=cost,
        usage=usage,
        refusal=bool(message.get("refusal")),
    )


class Client:
    """Only an explicitly executed experiment can enter the network transport.

    Each cache key binds the run, logical call, complete payload and base URL. No
    auth values are read from archived workspaces, serialized or sent on redirects.
    """

    def __init__(self, run, config, *, execute=False, retry_uncertain=False, max_calls=None, timeout=300):
        self.run = run
        self.config = config
        self.execute = execute
        self.retry = retry_uncertain
        self.maximum = max_calls
        self.timeout = timeout
        self.calls = self.hits = 0

    def info(self, model):
        info = self.config["models"].get(model)
        require(isinstance(info, dict), f"Missing model configuration for {model}")
        for field in ("id", "name", "provider"):
            value = info.get(field)
            require(
                isinstance(value, str) and value.strip(),
                f"Set models.{model}.{field} in the route configuration",
            )
        return info

    def service(self, model, auth=True):
        info = self.info(model)
        provider = self.config["providers"].get(info["provider"])
        require(isinstance(provider, dict), f"Unknown provider {info['provider']} for {model}")
        for field in ("url_env", "key_env"):
            value = provider.get(field)
            require(isinstance(value, str) and value.strip(), f"Missing {field} for provider {info['provider']}")
        base = os.environ.get(provider["url_env"], provider.get("default_url", ""))
        require(isinstance(base, str), f"Set a valid URL for {provider['url_env']}")
        base = base.rstrip("/")
        try:
            parts = urlsplit(base)
            port = parts.port
        except ValueError:
            raise Stop(f"Invalid URL or port in {provider['url_env']}") from None
        require(
            parts.hostname
            and port != 0
            and not any(c.isspace() for c in base)
            and not parts.path.rstrip("/").endswith("/chat/completions")
            and not (parts.username or parts.password or parts.query or parts.fragment)
            and (
                parts.scheme == "https"
                or (parts.scheme == "http" and parts.hostname in {"127.0.0.1", "localhost", "::1"})
            ),
            f"Set {provider['url_env']} to the /v1 API base (HTTPS or loopback HTTP)",
        )
        key = os.environ.get(provider["key_env"], "").strip()
        if auth:
            require(
                key
                or (
                    provider.get("allow_unauthenticated_local")
                    and parts.hostname in {"127.0.0.1", "localhost", "::1"}
                ),
                f"Set {provider['key_env']} for {model}",
            )
        return base, key

    def send(self, base, key, payload):
        import requests

        headers = {"Authorization": "Bearer " + key} if key else {}
        try:
            started = time.monotonic()
            res = requests.post(
                base + "/chat/completions",
                json=payload,
                headers=headers,
                timeout=(15, self.timeout),
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise Stop(
                f"Uncertain submission ({type(exc).__name__}). Check the provider's receipts "
                "before resuming with --retry-uncertain."
            ) from None
        if not 200 <= res.status_code < 300:
            # Never print arbitrary response bodies, headers, keys or user prompts.
            raise Stop(
                f"Chat endpoint returned HTTP {res.status_code}. Check access, model ID, "
                "context length, rate limits and quota before resuming."
            )
        try:
            return dict(unpack(res.json()), seconds=time.monotonic() - started)
        except (ValueError, IndexError, KeyError, TypeError, AttributeError):
            raise Stop("Unrecognized chat completion. Check the provider receipt before retrying.") from None

    def chat(self, model, label, messages, cap, *, options=None, replace=False, schema=None):
        require(self.execute, "Planning cannot submit model requests")
        info = self.info(model)
        base, key = self.service(model)
        settings = {} if replace else dict(info.get("options", {}))
        settings.update(options or {})
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        payload = dict(settings, model=info["id"], messages=messages, stream=False)
        payload[info.get("limit_field", "max_tokens")] = cap
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        fingerprint = sha(canonical([base, model, label, payload]))
        target = self.run / "receipts" / fingerprint[:2] / (fingerprint + ".json")
        pending = target.with_suffix(".pending")
        if target.exists():
            row = read(target)
            require(
                row.get("digest") == fingerprint and sha(canonical(row["reply"])) == row.get("checksum"),
                "Corrupt receipt " + fingerprint,
            )
            self.hits += 1
            return row["reply"]
        require(
            self.maximum is None or self.calls < self.maximum,
            "Reached --max-calls. Saved receipts are reusable by the same run.",
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.retry:
            pending.unlink(missing_ok=True)
        try:
            with pending.open("x", encoding="utf-8") as stream:
                stream.write(canonical(dict(label=label, digest=fingerprint, model=model)))
        except FileExistsError:
            raise Stop(f"Unresolved submission {label}. Check billing before --retry-uncertain.") from None
        self.calls += 1
        if self.calls == 1 or self.calls % 100 == 0:
            print(f"  {self.calls:,} new calls, {self.hits:,} cached. Current job {label}", flush=True)
        try:
            reply = self.send(base, key, payload)
        except Stop as err:
            if re.search(r"HTTP (?:400|401|402|403|404|413|422|429)\b", str(err)):
                pending.unlink(missing_ok=True)
            raise
        require(
            not info.get("accept") or reply["model"] in info["accept"],
            f"Provider model mismatch on {label}. Inspect deployment before continuing.",
        )
        dump(
            target,
            dict(model=model, digest=fingerprint, label=label, reply=reply, checksum=sha(canonical(reply))),
        )
        pending.unlink()
        return reply

    def complete(self, model, label, messages, cap, **kwargs):
        r = self.chat(model, label, messages, cap, **kwargs)
        require(
            r["finish"] == "stop" and r["text"] and not r["refusal"],
            f"Incomplete {label} ({r['finish']}). Not counted as a valid answer.",
        )
        return r
