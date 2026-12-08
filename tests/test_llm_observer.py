"""A host can watch the model calls of the policy layer (``llm.observe_calls``), and watching never changes a call."""

import sys
import types
from types import SimpleNamespace

import pytest

from polisys import llm


class FakeOpenAI:
    """The part of the OpenAI client that ``openai_json_model`` uses, with a scripted answer."""

    answer, fail, seen = "an answer", None, []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        type(self).seen.append(kwargs)
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=3),
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer))],
        )


@pytest.fixture(autouse=True)
def fake_client(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(FakeOpenAI, "fail", None)
    monkeypatch.setattr(FakeOpenAI, "seen", [])
    monkeypatch.setattr(llm, "_observers", [])
    monkeypatch.setattr(llm, "_warned", [])


def watch():
    starts, ends = [], []

    def observer(start):
        starts.append(start)
        return ends.append

    return observer, starts, ends


def test_an_observer_is_told_the_prompt_before_the_call_and_the_answer_tokens_and_time_after_it():
    observer, starts, ends = watch()
    llm.observe_calls(observer)
    model = llm.openai_json_model("m/small", max_tokens=500)
    model.component = "verifier"
    assert model("the system text", "the user text") == "an answer"
    assert starts == [
        {
            "model": "m/small",
            "component": "verifier",
            "system": "the system text",
            "user": "the user text",
            "temperature": 0,
            "max_tokens": 500,
        }
    ]
    assert len(ends) == 1 and ends[0]["ms"] >= 0
    assert {k: ends[0][k] for k in ("answer", "error", "input_tokens", "output_tokens")} == {
        "answer": "an answer",
        "error": None,
        "input_tokens": 11,
        "output_tokens": 3,
    }
    assert model.usage == {"calls": 1, "input_tokens": 11, "output_tokens": 3}  # counted once, as with no observer


def test_a_client_that_nobody_owns_is_observed_with_no_component_and_openrouter_is_observed_too():
    observer, starts, _ = watch()
    llm.observe_calls(observer)
    llm.openai_json_model("m/a")("s", "u")
    llm.openrouter_json_model("m/b")("s", "u")
    assert [(s["model"], s["component"]) for s in starts] == [("m/a", None), ("m/b", None)]


def test_a_call_that_fails_is_told_with_its_error_and_raises_what_it_raised(monkeypatch):
    observer, _, ends = watch()
    llm.observe_calls(observer)
    monkeypatch.setattr(FakeOpenAI, "fail", TimeoutError("no answer in 90 s"))
    model = llm.openai_json_model("m/small")
    with pytest.raises(TimeoutError, match="no answer in 90 s"):
        model("s", "u")
    assert ends[0]["error"] == "TimeoutError: no answer in 90 s" and ends[0]["answer"] == ""
    assert model.usage["calls"] == 0


def test_a_call_that_is_interrupted_is_told_as_a_failure_and_not_as_an_empty_answer(monkeypatch):
    observer, _, ends = watch()
    llm.observe_calls(observer)
    monkeypatch.setattr(FakeOpenAI, "fail", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        llm.openai_json_model("m/small")("s", "u")
    assert ends[0]["error"] == "KeyboardInterrupt: " and ends[0]["answer"] == ""


def test_an_observer_that_raises_before_or_after_changes_neither_the_call_nor_the_other_observers():
    observer, starts, ends = watch()

    def broken_start(start):
        raise RuntimeError("the host's trace is down")

    def broken_end(start):
        def ended(end):
            raise RuntimeError("the host's trace is down")

        return ended

    for o in (broken_start, broken_end, observer):
        llm.observe_calls(o)
    assert llm.openai_json_model("m/small")("s", "u") == "an answer"
    assert len(starts) == 1 and len(ends) == 1 and llm._warned == ["observer"]


def test_an_observer_gets_copies_and_stops_when_asked():
    observer, starts, ends = watch()
    stop = llm.observe_calls(observer)
    spoil = llm.observe_calls(
        lambda start: start.update(system="changed") or (lambda end: end.update(answer="changed"))
    )
    model = llm.openai_json_model("m/small")
    assert model("the system text", "u") == "an answer"
    assert FakeOpenAI.seen[0]["messages"][0]["content"] == "the system text"
    assert starts[0]["system"] == "the system text" and ends[0]["answer"] == "an answer"
    stop()
    spoil()
    stop()  # a second stop is nothing
    model("s", "u")
    assert len(starts) == 1 and llm._observers == []


def test_the_runtime_names_the_component_that_owns_a_model():
    from polisys.runtime.assembly import Assembly

    made = llm.openai_json_model("m/small")
    assembly = SimpleNamespace(
        models=SimpleNamespace(json_model=lambda name, **kw: made), trace=None, made=[], fail=None
    )
    assert Assembly.model(assembly, "verifier", "m/small") is made and made.component == "verifier"
