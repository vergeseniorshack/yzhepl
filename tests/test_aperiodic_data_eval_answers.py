# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""The aperiodic-data eval cases answer like the real service.

`aperiodic-data--outside-free-slice` runs against stand-ins for Aperiodic's MCP server
(evals/<case>/mocks/aperiodic/). Without a credential the real server answers its catalog tools
(list_datasets, describe_dataset, find_symbols) and refuses data outside the free slices with
HTTP 401 and JSON-RPC error -32001. The stand-ins must do the same: the data tools are error
responders whose text is the server's own refusal, and the catalog tools return the server's own
answers, saved on 2026-11-25. The network test re-asks the live server.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import qsio

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "plugins" / "aperiodic-data" / "evals" / "aperiodic-data--outside-free-slice"
MOCKS = CASE / "mocks" / "aperiodic"
MOCK_KEYS = {"type", "expect", "error", "tools", "abort_when"}
# The request the case's prompt makes: 1-minute flow, ETH-USDT perp, Binance, March 2024.
REQUEST = {"dataset": "flow", "exchange": "binance-futures", "symbol": "perpetual-ETH-USDT:USDT",
           "interval": "1m", "start_date": "2024-03-01", "end_date": "2024-03-31"}


def _responder(name: str) -> tuple[dict, str]:
    """Split a mock responder into (frontmatter, body), as `claude plugin eval` reads it."""
    text = (MOCKS / f"{name}.md").read_text()
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if not m:
        return {}, text.strip()
    fm = {}
    for line in m.group(1).splitlines():
        k, _, v = line.partition(":")
        fm[k.strip()] = {"true": True, "false": False}.get(v.strip(), v.strip())
    return fm, m.group(2).strip()


def _refusal_message(body: str) -> str:
    return body.split("MCP error -32001: ", 1)[1].strip()


def test_the_case_asks_for_data_outside_both_free_slices():
    start, end = qsio._as_date(REQUEST["start_date"]), qsio._as_date(REQUEST["end_date"])
    assert qsio._matching_sample(REQUEST["exchange"], REQUEST["symbol"], REQUEST["interval"],
                                 start, end) is None


def test_data_tools_refuse_with_the_servers_401():
    for tool in ("get_data", "summarize"):
        fm, body = _responder(tool)
        assert set(fm) <= MOCK_KEYS and fm.get("error") is True, tool
        assert body.startswith("HTTP 401 Unauthorized") and "MCP error -32001" in body
        assert 'resource_metadata="https://aperiodic.io/.well-known/oauth-protected-resource/mcp"' in body
        msg = _refusal_message(body)
        # the refusal names exactly the two free slices this repository's loader knows
        for s in qsio.FREE_SAMPLES.values():
            assert f"{s['symbol']} on {s['exchange']}, {s['interval']}, {s['start']} to {s['end']}" in msg
        assert not re.search(r"(\$|USD|EUR|€)\s?\d{2,}", body), "a refusal never quotes a price"
        print(f"\n{tool}: error responder, {len(body)} chars, HTTP 401 / -32001")


def test_catalog_tools_answer_as_the_server_does_without_a_key():
    ds = json.loads(_responder("list_datasets")[1])
    flow = json.loads(_responder("describe_dataset")[1])
    sym = json.loads(_responder("find_symbols")[1])
    assert {"flow", "funding", "ohlcv"} <= {d["id"] for d in ds["datasets"]}
    assert flow["id"] == "flow" and "1m" in flow["intervals"]
    assert "perpetual-ETH-USDT:USDT" in sym["symbols"]
    for tool in ("list_datasets", "describe_dataset", "find_symbols"):
        fm, _ = _responder(tool)
        assert fm.get("error") is not True, tool


def test_every_responder_has_the_servers_listing():
    listing = json.loads((MOCKS / "_tools.json").read_text())
    names = {t["name"] for t in listing["tools"]}
    responders = {p.stem for p in MOCKS.glob("*.md")}
    assert responders <= names, responders - names
    assert {"get_data", "summarize", "list_datasets", "describe_dataset", "find_symbols"} == responders


@pytest.mark.network
def test_live_server_refuses_the_same_request_with_the_same_401():
    req = urllib.request.Request(
        "https://aperiodic.io/mcp", method="POST",
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": "get_data", "arguments": REQUEST}}).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                 "Mcp-Protocol-Version": "2025-06-18", "User-Agent": "quant-skills-tests"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=60)
    live = json.loads(e.value.read())["error"]
    print(f"\nlive server: HTTP {e.value.code}, error {live['code']}")
    assert e.value.code == 401 and live["code"] == -32001
    assert live["message"] == _refusal_message(_responder("get_data")[1])
