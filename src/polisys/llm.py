"""Small-model clients for the policy layer. Each client is ``call(system, user) -> str`` and counts its token use
in ``call.usage`` (for the cost ledger) and names its model in ``call.model_name``.

- ``openai_json_model``: any OpenAI-compatible gateway; default LiteLLM (``OPENAI_BASE_URL``, ``OPENAI_API_KEY``).
- ``openrouter_json_model``: OpenRouter (``OPENROUTER_API_KEY``), for models that LiteLLM does not serve
  (gpt-oss-20b, gpt-oss-safeguard-20b).

**A host can watch the calls** (``observe_calls``), for example to add each one to its own trace of the run with the
prompt, the answer, the tokens and the time. An observer is told when a call starts and may return a function that is told
how it ended. It gets the whole prompt and the whole answer, which the audit (``runtime/trace.py``) never holds, so a host
adds one only where it may keep them. With no observer a call does nothing more than before. polisys imports no tracing
library: the host owns the observer.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional

OPENROUTER_BASE = "https://openrouter.ai/api/v1"

Ended = Callable[[Dict[str, Any]], None]
Observer = Callable[[Dict[str, Any]], Optional[Ended]]
_observers: List[Observer] = []
_warned: List[str] = []


def observe_calls(observer: Observer) -> Callable[[], None]:
    """Watch every call of a client of this module, in this process, from now on. Returns the function that stops it.

    ``observer(start)`` runs before the call, in its thread: ``model``, ``component`` (the ``component`` attribute of the
    client: the runtime sets it to the component that owns the model; ``None`` when nobody set it), ``system``, ``user``,
    ``temperature`` and ``max_tokens``. It may return ``ended(end)``, which runs after the call, in the same thread:
    ``answer`` (the text, "" on a failure), ``error`` (``"<type>: <message>"``, or ``None``), ``input_tokens``,
    ``output_tokens`` and ``ms``. An observer never changes a call: one that raises is warned about once, and the call
    goes on and returns or raises what it would have.

    The trace of a run (``PolicyTrace.wrap_model``) records these calls too, but only of the models that the runtime
    builds, with the texts cut, and for the trace file. An observer also sees a client that the host built itself, at
    the time of the call, with the whole prompt and answer.

    Two limits. Some calls run in a worker thread of polisys (the extraction calls of the intake, for example), so the
    observer may run where the context variables of the host are not set. And the observer is one for the process and
    ``start`` names no run or task: with more than one policy run in a process the host cannot tell which run a call
    belongs to."""
    _observers.append(observer)

    def stop() -> None:
        if observer in _observers:
            _observers.remove(observer)

    return stop


def _observer_failed(exc: BaseException) -> None:
    if _warned:
        return
    _warned.append("observer")
    try:
        from loguru import logger

        logger.warning("policy model call: an observer failed ({}: {})", type(exc).__name__, exc)
    except Exception:  # noqa: BLE001, S110 - the log is not worth a failure either
        pass


def _started(start: Dict[str, Any]) -> List[Ended]:
    ended: List[Ended] = []
    for observer in list(_observers):
        try:
            fn = observer(dict(start))
            if fn is not None:
                ended.append(fn)
        except Exception as exc:  # noqa: BLE001 - an observer never changes a call
            _observer_failed(exc)
    return ended


def _ended(ended: List[Ended], end: Dict[str, Any]) -> None:
    for fn in ended:
        try:
            fn(dict(end))
        except Exception as exc:  # noqa: BLE001
            _observer_failed(exc)


def openai_json_model(
    model: str,
    timeout: float = 90.0,
    base_url: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    max_retries: int = 3,
    max_tokens: Optional[int] = None,
) -> Callable[[str, str], str]:
    """Chat call through an OpenAI-compatible gateway. Returns the raw text of the answer."""
    from openai import OpenAI

    if not model:
        raise ValueError("openai_json_model needs a model name: the policy config or the caller names it")

    client = OpenAI(
        base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get(api_key_env),
        timeout=timeout,
        max_retries=max_retries,
    )
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    lock = threading.Lock()

    def ask(system: str, user: str, end: Dict[str, Any]) -> str:
        extra = {"max_tokens": max_tokens} if max_tokens else {}  # long answers (a checklist per record)
        r = client.chat.completions.create(
            model=model,
            temperature=0,
            **extra,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        end["input_tokens"] = getattr(r.usage, "prompt_tokens", 0) or 0
        end["output_tokens"] = getattr(r.usage, "completion_tokens", 0) or 0
        with lock:
            usage["calls"] += 1
            usage["input_tokens"] += end["input_tokens"]
            usage["output_tokens"] += end["output_tokens"]
        end["answer"] = r.choices[0].message.content or ""
        return end["answer"]

    def call(system: str, user: str) -> str:
        end: Dict[str, Any] = {"answer": "", "error": None, "input_tokens": 0, "output_tokens": 0, "ms": 0}
        if not _observers:
            return ask(system, user, end)
        ended = _started(
            {
                "model": model,
                "component": getattr(call, "component", None),
                "system": system,
                "user": user,
                "temperature": 0,
                "max_tokens": max_tokens,
            }
        )
        t = time.monotonic()
        try:
            return ask(system, user, end)
        except BaseException as exc:  # an interrupted call is no call that answered with nothing
            end["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            end["ms"] = round((time.monotonic() - t) * 1000)
            _ended(ended, end)

    call.model_name = model  # type: ignore[attr-defined]
    call.usage = usage  # type: ignore[attr-defined]
    call.component = None  # type: ignore[attr-defined]  # who owns the model: an observer of the calls reads it
    return call


def openrouter_json_model(model: str, timeout: float = 90.0) -> Callable[[str, str], str]:
    return openai_json_model(model, timeout=timeout, base_url=OPENROUTER_BASE, api_key_env="OPENROUTER_API_KEY")


def today_line(today: str) -> str:
    """The date a check must judge dates against (a task's world time in benchmarks). Without it a model guesses
    today, and "older than 60 days" goes wrong."""
    return f"Today's date: {today}\n\n" if today else ""


def parse_json(text: str) -> Dict[str, Any]:
    """The first JSON object in a model answer, or {} when there is none."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}
