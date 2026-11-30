"""Thin wrapper around the Ollama Python client (local LLM, CPU).

Only talks to the local Ollama server. Every failure becomes an `LLMError` with a
message that says what to do; nothing is ever fabricated on error.

Time limits (phase 5e). The httpx timeout of the Ollama client is a limit on ONE wait (for
the next streamed piece), not on the whole call, so a slow but steady stream can run far
beyond `llm.timeout_s` (observed: 836 s with timeout_s = 300). Therefore `generate()` takes
an optional `timeout_s`: the maximum wall-clock time for THIS call.

* Non-stream calls (used with a JSON schema): the server sends nothing until generation is
  finished, so the read timeout of a client built with `timeout=timeout_s` bounds the whole call.
* Stream calls: the same client timeout bounds the wait for the first piece, and the elapsed
  time is also checked between pieces.
`llm.timeout_s` stays an upper bound for any single wait.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

NS = 1e9


class LLMError(RuntimeError):
    """The LLM could not produce an answer (server down, model missing, timeout...).

    Optional diagnostics (None when unknown) explain WHERE the time went, so a slow
    question can be understood from its log line alone.
    """

    def __init__(self, message: str, *, kind: str = "error", elapsed_s: float | None = None,
                 limit_s: float | None = None, chunks: int | None = None,
                 first_chunk_s: float | None = None) -> None:
        super().__init__(message)
        self.kind = kind                      # "timeout" | "error"
        self.elapsed_s = elapsed_s
        self.limit_s = limit_s
        self.chunks = chunks
        self.first_chunk_s = first_chunk_s

    @property
    def timed_out(self) -> bool:
        return self.kind == "timeout"

    def details(self) -> dict:
        """Non-empty diagnostics, ready to be merged into a timings dict."""
        raw = {"llm_elapsed_s": self.elapsed_s, "llm_limit_s": self.limit_s,
               "llm_chunks": self.chunks, "llm_first_chunk_s": self.first_chunk_s}
        out = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in raw.items() if v is not None}
        if self.timed_out:
            out["llm_timed_out"] = True
        return out


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_s: float = 0.0          # wall clock of the whole call
    load_s: float = 0.0           # model load time reported by Ollama (cold start)
    prompt_eval_s: float = 0.0    # prefill
    eval_s: float = 0.0           # generation
    truncated: bool = False       # stopped because num_predict was reached
    done_reason: str | None = None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dict or from an Ollama response object."""
    try:
        return obj[key]
    except (KeyError, TypeError, IndexError):
        return getattr(obj, key, default)


def _is_timeout(exc: Exception) -> bool:
    low = str(exc).lower()
    return (isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()
            or "timed out" in low or "timeout" in low)


class OllamaClient:
    def __init__(self, model: str, temperature: float = 0.0, num_ctx: int = 4096,
                 num_predict: int = 300, keep_alive: str = "30m", timeout_s: float = 300.0,
                 client: Any = None, host: str | None = None) -> None:
        self.model = model
        self.options = {"temperature": temperature, "num_ctx": num_ctx,
                        "num_predict": num_predict, "seed": 0}
        self.keep_alive = keep_alive
        self.timeout_s = timeout_s
        self.host = host
        self._client = client
        self._injected = client is not None       # a fake/pre-built client is always used as is

    @classmethod
    def from_settings(cls, settings) -> "OllamaClient":
        llm = settings.llm
        return cls(llm.model, llm.temperature, llm.num_ctx, llm.num_predict,
                   llm.keep_alive, llm.timeout_s)

    @property
    def client(self):
        if self._client is None:
            import ollama                                   # lazy import
            self._client = ollama.Client(host=self.host, timeout=self.timeout_s)
        return self._client

    def _client_for(self, limit_s: float):
        """Client whose httpx timeout equals `limit_s` (an injected client is returned unchanged)."""
        if self._injected:
            return self._client
        import ollama                                       # lazy import
        return ollama.Client(host=self.host, timeout=limit_s)

    # -- diagnostics ---------------------------------------------------------
    def check(self) -> str | None:
        """None if the server answers and the model is installed, else a help message."""
        try:
            listing = self.client.list()
        except Exception as exc:                            # noqa: BLE001
            return self._explain(exc)
        names = set()
        for m in _get(listing, "models", []) or []:
            name = _get(m, "model") or _get(m, "name")
            if name:
                names.add(name)
                names.add(name.removesuffix(":latest"))
        if self.model not in names:
            return f"Model '{self.model}' is not installed. Run: ollama pull {self.model}"
        return None

    def _timeout_message(self, limit_s: float | None, elapsed_s: float | None,
                         chunks: int | None, first_chunk_s: float | None) -> str:
        limit = self.timeout_s if limit_s is None else limit_s
        msg = f"The model did not answer within {limit:.0f} s"
        if elapsed_s is not None:
            msg += f" (gave up after {elapsed_s:.1f} s"
            if chunks is not None:
                first = f"{first_chunk_s:.1f} s" if first_chunk_s is not None else "never"
                msg += f"; {chunks} piece(s) received, first after {first}"
            msg += ")"
        return (msg + ". Increase llm.max_total_s / llm.timeout_s in config.yaml "
                "or ask a shorter question.")

    def _explain(self, exc: Exception, elapsed_s: float | None = None, limit_s: float | None = None,
                 chunks: int | None = None, first_chunk_s: float | None = None) -> str:
        msg = str(exc)
        low = msg.lower()
        if isinstance(exc, ConnectionError) or "connect" in low or "refused" in low:
            return (
                "Cannot reach the Ollama server. Start the Ollama app or run "
                "'ollama serve', then try again.")
        if "not found" in low:
            return f"Model '{self.model}' not found. Run: ollama pull {self.model}"
        if _is_timeout(exc):
            return self._timeout_message(limit_s, elapsed_s, chunks, first_chunk_s)
        return f"Ollama error: {msg}"

    # -- generation ----------------------------------------------------------
    def generate(self, system: str, user: str,
                 on_token: Callable[[str], None] | None = None,
                 history: list[tuple[str, str]] | None = None, *,
                 response_schema: dict | None = None,
                 timeout_s: float | None = None) -> LLMResult:
        """One chat completion.

        `history`: extra (role, content) turns after the user message (used for one repair retry).
        `response_schema`: JSON schema for structured output; such a call is NOT streamed
        (`on_token` is never called) and the whole reply is returned at once.
        `timeout_s`: maximum wall-clock seconds for this call (see the module docstring).
        """
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        messages += [{"role": role, "content": content} for role, content in (history or [])]
        limit = self.timeout_s if timeout_s is None else min(self.timeout_s, max(timeout_s, 0.001))
        stream_mode = response_schema is None
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream_mode,
                                  "options": self.options, "keep_alive": self.keep_alive}
        if response_schema is not None:
            kwargs["format"] = response_schema

        parts: list[str] = []
        final: Any = None
        chunks = 0
        first_chunk_s: float | None = None
        t0 = time.perf_counter()
        try:
            resp = self._client_for(limit).chat(**kwargs)
            if stream_mode:
                for chunk in resp:
                    now = time.perf_counter() - t0
                    chunks += 1
                    piece = _get(_get(chunk, "message", {}), "content", "") or ""
                    if piece:
                        if first_chunk_s is None:
                            first_chunk_s = now
                        parts.append(piece)
                        if on_token:
                            on_token(piece)
                    if _get(chunk, "done", False):
                        final = chunk
                        break
                    if timeout_s is not None and now > limit:
                        raise LLMError(self._timeout_message(limit, now, chunks, first_chunk_s),
                                       kind="timeout", elapsed_s=now, limit_s=limit,
                                       chunks=chunks, first_chunk_s=first_chunk_s)
            else:
                final = resp
                chunks = 1
                parts.append(_get(_get(resp, "message", {}), "content", "") or "")
        except LLMError:
            raise
        except Exception as exc:                            # noqa: BLE001
            elapsed = time.perf_counter() - t0
            timeout = _is_timeout(exc)
            raise LLMError(self._explain(exc, elapsed, limit, chunks, first_chunk_s),
                           kind="timeout" if timeout else "error", elapsed_s=elapsed,
                           limit_s=limit if timeout else None, chunks=chunks if timeout else None,
                           first_chunk_s=first_chunk_s) from exc
        total = time.perf_counter() - t0
        text = "".join(parts).strip()
        if not text:
            raise LLMError("The model returned an empty answer.", elapsed_s=total)
        done_reason = _get(final, "done_reason", None)
        return LLMResult(
            text=text,
            prompt_tokens=int(_get(final, "prompt_eval_count", 0) or 0),
            completion_tokens=int(_get(final, "eval_count", 0) or 0),
            total_s=total,
            load_s=float(_get(final, "load_duration", 0) or 0) / NS,
            prompt_eval_s=float(_get(final, "prompt_eval_duration", 0) or 0) / NS,
            eval_s=float(_get(final, "eval_duration", 0) or 0) / NS,
            truncated=done_reason == "length",
            done_reason=done_reason,
        )
