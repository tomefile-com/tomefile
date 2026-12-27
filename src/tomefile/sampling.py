from __future__ import annotations

from collections.abc import Callable

from tomefile.errors import BadRequest, TomeError, bad_request, tome_error

Number = int | float
Parser = Callable[[object], Number]


def parse_sampling(
    body: dict,
    defaults: dict[str, Number] | None = None,
    *,
    source: str = "request",
) -> dict[str, Number]:
    incoming = dict(body)
    if "max_tokens" not in incoming and "n_predict" in incoming:
        incoming["max_tokens"] = incoming["n_predict"]
    merged: dict[str, Number] = dict(defaults or {})
    for name, parser in _FIELDS.items():
        if name not in incoming or incoming[name] is None:
            continue
        merged[name] = parser(incoming[name], name, source)
    return merged


def cli_sampling(
    *,
    temperature: float | None,
    max_tokens: int | None,
    top_p: float | None,
    min_p: float | None,
    sample_top_k: int | None,
    seed: int | None,
    repeat_penalty: float | None,
    presence_penalty: float | None,
    frequency_penalty: float | None,
) -> dict[str, Number]:
    raw = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "min_p": min_p,
        "top_k": sample_top_k,
        "seed": seed,
        "repeat_penalty": repeat_penalty,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
    }
    return parse_sampling({key: value for key, value in raw.items() if value is not None}, source="serve")


def _fail(source: str, problem: str, expected: str) -> BadRequest | TomeError:
    if source == "serve":
        flag = problem.split(" ", 1)[0]
        return tome_error(
            "serve the .tome",
            problem,
            expected,
            f"{flag} sets the default chat sampling for this process",
        )
    return bad_request(
        "answer the chat request",
        problem,
        expected,
        "the chat backend receives only valid sampling values",
    )


def _label(name: str, source: str) -> str:
    if source != "serve":
        return name
    return {
        "temperature": "--temperature",
        "max_tokens": "--max-tokens",
        "top_p": "--top-p",
        "min_p": "--min-p",
        "top_k": "--sample-top-k",
        "seed": "--seed",
        "repeat_penalty": "--repeat-penalty",
        "presence_penalty": "--presence-penalty",
        "frequency_penalty": "--frequency-penalty",
    }[name]


def _number(value: object, name: str, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(source, f"{_label(name, source)} must be a number", f"{_label(name, source)} as a number")
    return float(value)


def _integer(value: object, name: str, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise _fail(source, f"{_label(name, source)} must be an integer", f"{_label(name, source)} as an integer")
    return value


def _temperature(value: object, name: str, source: str) -> float:
    number = _number(value, name, source)
    if number < 0:
        raise _fail(source, f"{_label(name, source)} must be >= 0", f"{_label(name, source)} 0 or higher")
    return number


def _max_tokens(value: object, name: str, source: str) -> int:
    number = _integer(value, name, source)
    if number < 1:
        raise _fail(source, f"{_label(name, source)} must be an integer >= 1", f"{_label(name, source)} 1 or higher")
    return number


def _unit(value: object, name: str, source: str) -> float:
    number = _number(value, name, source)
    if number < 0 or number > 1:
        raise _fail(source, f"{_label(name, source)} must be between 0 and 1", f"{_label(name, source)} from 0 to 1")
    return number


def _top_k(value: object, name: str, source: str) -> int:
    number = _integer(value, name, source)
    if number < 0:
        raise _fail(source, f"{_label(name, source)} must be an integer >= 0", f"{_label(name, source)} 0 or higher")
    return number


def _seed(value: object, name: str, source: str) -> int:
    return _integer(value, name, source)


def _non_negative(value: object, name: str, source: str) -> float:
    number = _number(value, name, source)
    if number < 0:
        raise _fail(source, f"{_label(name, source)} must be >= 0", f"{_label(name, source)} 0 or higher")
    return number


_FIELDS: dict[str, Callable[[object, str, str], Number]] = {
    "temperature": _temperature,
    "max_tokens": _max_tokens,
    "top_p": _unit,
    "min_p": _unit,
    "top_k": _top_k,
    "seed": _seed,
    "repeat_penalty": _non_negative,
    "presence_penalty": _number,
    "frequency_penalty": _number,
}
