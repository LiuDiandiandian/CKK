"""OpenAI-compatible inference with validated structured output and SQLite caching."""

import base64
import hashlib
import json
import os
import sqlite3
import threading
from contextlib import closing
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from .pack_loader import canonical

CALL_AUDIT: ContextVar[list | None] = ContextVar("ckk_call_audit", default=None)


@dataclass(frozen=True)
class Endpoint:
    model: str
    base_url: str
    api_key: str


@dataclass(frozen=True)
class Completion:
    content: str
    model: str
    usage: dict
    cached: bool


class StructuredOutputError(ValueError):
    def __init__(self, role: str, schema_name: str, completion: Completion):
        super().__init__(f"{role} 模型未生成符合 {schema_name} 的 JSON。")
        self.completion = completion


def parse_object(text: str) -> dict:
    text = text.strip().lstrip("\ufeff")
    if text.startswith("```"):
        _, _, text = text.partition("\n")
        text = text.rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise
        parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


class LLMClient:
    def __init__(self, env_path: Path = Path(".env")):
        load_dotenv(env_path, encoding="utf-8")
        key = os.environ.get("OPENAI_API_KEY", "")
        url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.endpoints = {
            role: Endpoint(
                os.environ.get(f"CKK_{role.upper()}_MODEL", ""),
                os.environ.get(f"CKK_{role.upper()}_BASE_URL") or url,
                os.environ.get(f"CKK_{role.upper()}_API_KEY") or key,
            ) for role in ("main", "judge", "embedding")
        }
        main = self.endpoints["main"]
        self.endpoints["vision"] = Endpoint(
            os.environ.get("CKK_VISION_MODEL") or main.model,
            os.environ.get("CKK_VISION_BASE_URL") or main.base_url,
            os.environ.get("CKK_VISION_API_KEY") or main.api_key,
        )
        self.path = Path(os.environ.get("CKK_CACHE_DB", ".cache/llm_cache.sqlite"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clients: dict[str, OpenAI] = {}
        self.local_model = None
        self.local_lock = threading.Lock()
        self.vision_lock = threading.Lock()
        self.unsupported_formats: set[tuple[str, str]] = set()
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.commit()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def _get(self, endpoint: Endpoint, request: dict):
        key = hashlib.sha256(canonical([endpoint.base_url, request]).encode("utf-8")).hexdigest()
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
        return key, json.loads(row[0]) if row else None

    def _save(self, key: str, payload: dict) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("INSERT OR IGNORE INTO responses VALUES (?, ?)", (key, canonical(payload)))

    def _client(self, role: str) -> OpenAI:
        endpoint = self.endpoints[role]
        if not endpoint.api_key or endpoint.api_key == "your_api_key_here" or not endpoint.model:
            raise RuntimeError(f"请在 .env 中配置 {role} 模型及 API Key。")
        if role not in self.clients:
            self.clients[role] = OpenAI(
                api_key=endpoint.api_key, base_url=endpoint.base_url, timeout=120.0, max_retries=3
            )
        return self.clients[role]

    def complete(self, messages: list[dict], *, role: str = "main",
                 response_format: dict | None = None, bypass_cache: bool = False) -> Completion:
        request = {"model": self.endpoints[role].model, "temperature": 0.0, "messages": messages}
        if response_format is not None:
            request["response_format"] = response_format
        return self._complete(request, role, bypass_cache=bypass_cache)

    def complete_vision(self, image_bytes: bytes, mime_type: str, prompt: str, *,
                        role: str = "vision") -> Completion:
        if not image_bytes or mime_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("Vision expects nonempty PNG, JPEG or WebP image bytes")
        request = {
            "model": self.endpoints[role].model, "temperature": 0.0, "kind": "vision",
            "prompt": prompt, "mime_type": mime_type,
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        }

        def wire_request() -> dict:
            data = base64.b64encode(image_bytes).decode("ascii")
            messages = [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{data}"}},
            ]}]
            return {"model": request["model"], "temperature": request["temperature"], "messages": messages}

        with self.vision_lock:
            return self._complete(request, role, wire_request=wire_request)

    def _complete(self, request: dict, role: str, *, bypass_cache: bool = False,
                  wire_request: Callable[[], dict] | None = None) -> Completion:
        endpoint = self.endpoints[role]
        key, cached = self._get(endpoint, request)
        audit = CALL_AUDIT.get()
        event = {"role": role, "request_id": key, "request": request}
        start = perf_counter()
        if cached is not None and not bypass_cache:
            completion = Completion(**cached, cached=True)
            if audit is not None:
                audit.append({**event, **asdict(completion), "seconds": perf_counter() - start})
            return completion
        try:
            response = self._client(role).chat.completions.create(**(wire_request() if wire_request else request))
        except BadRequestError as error:
            if audit is not None:
                audit.append({**event, "status_code": error.status_code, "seconds": perf_counter() - start})
            raise
        choice = response.choices[0]
        message = choice.message.content
        if not message or choice.finish_reason == "length":
            raise ValueError(f"模型未返回完整文本 ({response.model}, {choice.finish_reason})")
        payload = {"content": message, "model": response.model,
                   "usage": response.usage.model_dump(exclude_none=True) if response.usage else {}}
        if not bypass_cache:
            self._save(key, payload)
        completion = Completion(**payload, cached=False)
        if audit is not None:
            audit.append({**event, **asdict(completion), "seconds": perf_counter() - start})
        return completion

    def structured(self, messages: list[dict], schema: type[BaseModel], *,
                   role: str = "main", bypass_cache: bool = False) -> tuple[BaseModel, Completion]:
        schema_json = schema.model_json_schema()
        formats = [
            {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema_json}},
            {"type": "json_object"},
            None,
        ]
        schema_messages = [
            {"role": "system", "content": "只输出一个 JSON 对象。遵循此 JSON Schema：\n" + canonical(schema_json)},
            *messages,
        ]
        failure: Exception | None = None
        invalid_response: Completion | None = None
        for response_format in formats:
            mode = response_format["type"] if response_format else "text"
            if (role, mode) in self.unsupported_formats:
                continue
            try:
                response = self.complete(schema_messages, role=role, response_format=response_format,
                                         bypass_cache=bypass_cache)
            except BadRequestError as error:
                if response_format is None:
                    raise
                failure = error
                error_text = str(error).casefold()
                if any(term in error_text for term in ("response_format", "json_schema", "json_object")):
                    self.unsupported_formats.add((role, mode))
                continue
            try:
                parsed = schema.model_validate_json(canonical(parse_object(response.content)))
                return parsed, response
            except (ValidationError, ValueError) as error:
                failure = error
                invalid_response = response
        if invalid_response is not None:
            raise StructuredOutputError(role, schema.__name__, invalid_response) from failure
        raise ValueError(f"{role} 模型未生成符合 {schema.__name__} 的 JSON。") from failure

    def embed(self, texts: list[str], *, bypass_cache: bool = False) -> list[list[float]]:
        if not texts:
            return []
        endpoint = self.endpoints["embedding"]
        result = []
        for offset in range(0, len(texts), 10):
            batch = texts[offset:offset + 10]
            request = {"model": endpoint.model, "input": batch, "kind": "embedding"}
            key, cached = self._get(endpoint, request)
            cache_hit = cached is not None and not bypass_cache
            usage = {}
            start = perf_counter()
            if cached is None or bypass_cache:
                if endpoint.model.startswith("local:"):
                    with self.local_lock:
                        if self.local_model is None:
                            from sentence_transformers import SentenceTransformer

                            self.local_model = SentenceTransformer(endpoint.model[6:], device="cpu")
                        vectors = self.local_model.encode(batch, normalize_embeddings=True).tolist()
                else:
                    response = self._client("embedding").embeddings.create(model=endpoint.model, input=batch)
                    vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
                    usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
                if len(vectors) != len(batch):
                    raise ValueError("Embedding response length does not match the request")
                cached = {"vectors": vectors, "usage": usage}
                if not bypass_cache:
                    self._save(key, cached)
            result.extend(cached["vectors"])
            audit = CALL_AUDIT.get()
            if audit is not None:
                audit.append({"role": "embedding", "request_id": key, "model": endpoint.model,
                              "cached": cache_hit, "batch_size": len(batch),
                              "usage": cached.get("usage", {}), "seconds": perf_counter() - start})
        return result

    def probe(self) -> dict:
        main, judge = self.endpoints["main"], self.endpoints["judge"]
        if not main.model or not judge.model or main.model.casefold() == judge.model.casefold():
            raise RuntimeError("请配置名称不同的 CKK_MAIN_MODEL 与 CKK_JUDGE_MODEL。")

        class ProbeResult(BaseModel):
            ok: bool

        resolved = {}
        for role in ("main", "judge"):
            parsed, completion = self.structured(
                [{"role": "user", "content": '请返回 {"ok": true}。'}], ProbeResult,
                role=role, bypass_cache=True,
            )
            if not parsed.ok:
                raise RuntimeError(f"{role} 结构化输出探针失败。")
            resolved[role] = completion.model
        if resolved["main"].casefold() == resolved["judge"].casefold():
            raise RuntimeError("两个模型别名解析到相同的服务端模型。")
        resolved["embedding_dimensions"] = len(self.embed(["中文产科检索预检"], bypass_cache=True)[0])
        return resolved
