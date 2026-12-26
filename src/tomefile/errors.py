class TomeError(Exception):
    pass


class BadRequest(TomeError):
    pass


class UpstreamError(TomeError):
    pass


def tome_error(task: str, problem: str, expected: str, why: str) -> TomeError:
    return TomeError(
        f"Cannot {task}.\n\n"
        f"Problem: {problem}\n"
        f"Expected: {expected}\n"
        f"Why: {why}"
    )


def bad_request(task: str, problem: str, expected: str, why: str) -> BadRequest:
    return BadRequest(
        f"Cannot {task}.\n\n"
        f"Problem: {problem}\n"
        f"Expected: {expected}\n"
        f"Why: {why}"
    )


def upstream_error(task: str, problem: str, expected: str, why: str) -> UpstreamError:
    return UpstreamError(
        f"Cannot {task}.\n\n"
        f"Problem: {problem}\n"
        f"Expected: {expected}\n"
        f"Why: {why}"
    )
