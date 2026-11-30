import pytest
from equitylens.finnhub import FinnhubClient, FinnhubError


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
    def json(self):
        return self._payload


def test_finnhub_auth_header_is_query_token(monkeypatch):
    captured = {}
    def fake_get(url, params, timeout, headers):
        captured.update(url=url, params=params, timeout=timeout)
        return FakeResponse(200, {"c": 10})
    monkeypatch.setattr("equitylens.finnhub.requests.get", fake_get)
    result = FinnhubClient("dummy-secret").quote("NSE_INFY")
    assert result["c"] == 10
    assert captured["params"]["token"] == "dummy-secret"


def test_403_has_clear_entitlement_message(monkeypatch):
    monkeypatch.setattr("equitylens.finnhub.requests.get", lambda *a, **k: FakeResponse(403, {}))
    with pytest.raises(FinnhubError, match="may not be included"):
        FinnhubClient("dummy").quote("NSE_INFY")


def test_no_key_fails_cleanly():
    with pytest.raises(FinnhubError, match="not configured"):
        FinnhubClient("").quote("NSE_INFY")
