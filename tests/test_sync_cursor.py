"""Regression test for the incremental-sync cursor bug (audit finding).

The Hermes sync adapter must send the cursor under the "since" key (what the
sync server's /sync/pull expects), NOT "since_token". Sending "since_token"
made the server ignore it and re-send the ENTIRE event log on every pull.

These run without a network: we stub _http_post and assert (a) the pull
payload uses "since", and (b) a non-empty next_cursor is persisted, so the
next pull only fetches events after it.
"""

import sys
import types
import importlib

PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _load_adapter():
    """Import the hermes MemoryProvider SyncAdapter without polluting sys.path."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    return importlib.import_module("hermes_memory_provider.sync_adapter")


def _make_adapter():
    """Build a SyncAdapter with a fake engine + remote, no real HTTP."""
    mod = _load_adapter()
    adapter = mod.SyncAdapter.__new__(mod.SyncAdapter)
    # Minimal stand-ins
    calls = []

    class FakeEngine:
        def _meta_get(self, key):
            return calls[-1].get("cursor") if calls else ""

        def _meta_set(self, key, value):
            calls.append({"key": key, "cursor": value})

        def push_changes(self, events):
            return {"accepted": len(events), "duplicates": 0, "conflicts": 0}

        device_id = "test-device"

    adapter._engine = FakeEngine()
    adapter.remote = "http://localhost:8765"
    adapter.auth_token = ""
    adapter.encrypt_enabled = False
    adapter.encryption_key = None

    # Capture the payload instead of doing real HTTP
    captured = {}

    def fake_post(path, payload, *a, **k):
        captured["path"] = path
        captured["payload"] = payload
        # Simulate the server: return one event + a real cursor.
        return {
            "status": "ok",
            "events": [{"event_id": "e1", "memory_id": "m1", "operation": "CREATE"}],
            "next_cursor": "cursor-0007",
        }

    adapter._http_post = fake_post
    return adapter, captured, calls


def test_pull_sends_since_not_since_token():
    adapter, captured, _ = _make_adapter()
    # Seed an existing cursor so we know it would have been forwarded.
    adapter._engine._meta_get = lambda k: "cursor-0001"
    adapter._handle_pull()
    payload = captured["payload"]
    assert "since" in payload, "pull payload must carry 'since'"
    assert payload["since"] == "cursor-0001"
    assert "since_token" not in payload, "legacy 'since_token' key must be gone (cursor bug)"


def test_pull_persists_next_cursor():
    adapter, captured, calls = _make_adapter()
    result_json = adapter._handle_pull()
    assert "cursor-0007" in calls[-1]["cursor"], "next_cursor must be persisted"
    assert "pulled" in result_json


if __name__ == "__main__":
    import json as _json

    tests = [test_pull_sends_since_not_since_token, test_pull_persists_next_cursor]
    ok = 0
    for t in tests:
        try:
            t()
            ok += 1
            print("PASS", t.__name__)
        except AssertionError as e:
            print("FAIL", t.__name__, "->", e)
        except Exception as e:  # noqa
            print("ERROR", t.__name__, "->", repr(e))
    print(f"{ok}/{len(tests)} passed")
    sys.exit(0 if ok == len(tests) else 1)
