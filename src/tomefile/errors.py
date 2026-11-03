class TomeError(Exception):
    pass


class BadRequest(TomeError):
    pass


class UpstreamError(TomeError):
    pass
