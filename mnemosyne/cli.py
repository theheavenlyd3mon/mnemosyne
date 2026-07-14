#!/usr/bin/env python3
"""
Mnemosyne CLI - v2
==================
Command-line interface for the Mnemosyne memory system.
All commands use the v2 BEAM architecture (Mnemosyne/BeamMemory).
"""

import os
import sys
import json
from pathlib import Path
from typing import NoReturn

def _default_data_dir() -> str:
    """Resolve the default data directory used by the CLI.

    Keep the standalone CLI aligned with Hermes integrations:
    MNEMOSYNE_DATA_DIR wins, then HERMES_HOME/mnemosyne/data, then the
    historical ~/.hermes/mnemosyne/data fallback.
    """
    if data_dir := os.environ.get("MNEMOSYNE_DATA_DIR"):
        return data_dir
    if hermes_home := os.environ.get("HERMES_HOME"):
        return str(Path(hermes_home).expanduser() / "mnemosyne" / "data")
    return str(Path.home() / ".hermes" / "mnemosyne" / "data")


DATA_DIR = _default_data_dir()
os.makedirs(DATA_DIR, exist_ok=True)


def _fail(message: str, exit_code: int = 2) -> NoReturn:
    """Print a CLI error and exit without a Python traceback."""
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def _usage(message: str, exit_code: int = 2) -> NoReturn:
    """Print command usage for invalid invocations and exit."""
    print(message, file=sys.stderr)
    raise SystemExit(exit_code)


def _require_value(rest, i, flag, parser):
    """Extract a value for a CLI flag at position i. Returns (parsed_value, i+2).

    Raises SystemExit if the flag is at the end of the argument list (missing
    value). Used by hygiene audit/status/restore parsers.
    """
    if i + 1 >= len(rest) or rest[i + 1].startswith("--"):
        _fail(f"{flag} requires a value")
    return parser(rest[i + 1], flag.lstrip("-")), i + 2


def _parse_float(value: str, name: str) -> float:
    """Parse a float argument or exit with a user-facing CLI error."""
    try:
        return float(value)
    except ValueError:
        _fail(f"{name} must be a number: {value}")


def _parse_int(value: str, name: str) -> int:
    """Parse an integer argument or exit with a user-facing CLI error."""
    try:
        return int(value)
    except ValueError:
        _fail(f"{name} must be an integer: {value}")


def _resolve_bank_name(bank_override: str | None = None) -> str:
    """Resolve the selected memory bank from an override or MNEMOSYNE_BANK."""
    value = bank_override if bank_override is not None else os.environ.get("MNEMOSYNE_BANK", "")
    return value.strip() or "default"


def _get_memory():
    """Get a Mnemosyne v2 instance, honoring MNEMOSYNE_BANK."""
    from mnemosyne.core.memory import Mnemosyne
    from mnemosyne.core.banks import BankManager

    bank = _resolve_bank_name()
    bm = BankManager(Path(DATA_DIR))
    try:
        db_path = bm.get_bank_db_path(bank)
    except ValueError as e:
        _fail(str(e))

    return Mnemosyne(db_path=str(db_path), bank=bank)


def _resolve_default_scope() -> str:
    """Resolve the default scope for CLI store calls (delegates to shared helper)."""
    from mnemosyne.tool_schemas import resolve_default_scope
    return resolve_default_scope()


def cmd_store(args):
    """Store a new memory."""
    if not args:
        _usage("Usage: mnemosyne store <content> [source] [importance]")
    content = args[0]
    source = args[1] if len(args) > 1 else "cli"
    importance = _parse_float(args[2], "importance") if len(args) > 2 else 0.5

    mem = _get_memory()
    memory_id = mem.remember(
        content,
        source=source,
        importance=importance,
        scope=_resolve_default_scope(),
        extract_entities=True,
    )
    print(f"Stored: {memory_id}")


def cmd_recall(args):
    """Search memories."""
    if not args:
        _usage("Usage: mnemosyne recall <query> [top_k] [--explain] [--json]")

    explain = False
    json_output = False
    positionals = []
    for arg in args:
        if arg == "--explain":
            explain = True
        elif arg == "--json":
            json_output = True
        else:
            positionals.append(arg)

    if not positionals:
        _usage("Usage: mnemosyne recall <query> [top_k] [--explain] [--json]")
    query = positionals[0]
    top_k = _parse_int(positionals[1], "top_k") if len(positionals) > 1 else 5

    mem = _get_memory()
    payload = mem.recall(query, top_k=top_k, explain=explain)
    if explain:
        results = payload.get("results", [])
    else:
        results = payload

    if json_output:
        if explain:
            print(json.dumps(payload, ensure_ascii=False, default=str))
        else:
            print(json.dumps({"query": query, "top_k": top_k, "results": results}, ensure_ascii=False, default=str))
        return

    print(f"\nResults for: {query}\n")
    for r in results:
        content = r.get("content", "")
        score = r.get("score", 0)
        print(f"  ID: {r.get('id', '?')}")
        print(f"  Content: {content[:150]}{'...' if len(content) > 150 else ''}")
        print(f"  Score: {score:.3f}")
        if r.get("entity_match"):
            print(f"  [entity match]")
        print()


def cmd_update(args):
    """Update an existing memory."""
    if len(args) < 2:
        _usage("Usage: mnemosyne update <memory_id> <new_content> [importance]")
    memory_id = args[0]
    content = args[1]
    importance = _parse_float(args[2], "importance") if len(args) > 2 else None

    mem = _get_memory()
    success = mem.update(memory_id, content=content, importance=importance)
    if success:
        print(f"Updated: {memory_id}")
    else:
        _fail(f"Memory not found: {memory_id}", exit_code=1)


def cmd_delete(args):
    """Delete a memory.

    Default: SOFT delete (``mem.forget``) — the memory is retired but audit
    history is preserved.

    With ``--hard``: physically PURGE the memory and its associated structured
    rows (triples where subject == memory_id, annotations where memory_id ==
    memory_id, canonical facts where name == memory_id) in addition to the
    working-memory delete — the right-to-be-forgotten / irreversible path.
    """
    if not args:
        _usage("Usage: mnemosyne delete <memory_id> [--hard]")
    hard = "--hard" in args
    positional = [a for a in args if not a.startswith("--")]
    if not positional:
        _usage("Usage: mnemosyne delete <memory_id> [--hard]")
    memory_id = positional[0]

    mem = _get_memory()
    success = mem.forget(memory_id)
    if success:
        print(f"Deleted: {memory_id}")
    else:
        print(f"Memory not found: {memory_id}")

    if hard:
        # B2: physical purge across the structured stores by id.
        purged = 0
        try:
            from mnemosyne.core.triples import TripleStore
            from mnemosyne.core.annotations import AnnotationStore
            from mnemosyne.core.canonical import CanonicalStore
            ts = TripleStore(db_path=Path(mem.db_path))
            purged += ts.purge(subject=memory_id)
            as_ = AnnotationStore(db_path=Path(mem.db_path))
            purged += as_.purge(memory_id=memory_id)
            # canonical slot, keyed by (owner_id, name); purge by name across owners.
            cs = CanonicalStore(db_path=Path(mem.db_path))
            for owner in {r["owner_id"] for r in cs.export_all(include_history=True)}:
                purged += cs.purge(owner_id=owner, name=memory_id)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: hard-purge of structured stores failed: {exc}")
        print(f"Hard-purged {purged} associated structured row(s).")


def cmd_stats(args):
    """Show memory system statistics."""
    mem = _get_memory()
    stats = mem.get_stats()
    beam = stats.get("beam", {})
    wm = beam.get("working_memory", {})
    ep = beam.get("episodic_memory", {})
    triples = beam.get("triples", {})
    print("\nMnemosyne Stats\n")
    print(f"  Total memories: {stats.get('total_memories', 0)}")
    print(f"  Working memory: {wm.get('total', 0)}")
    print(f"  Episodic memory: {ep.get('total', 0)}")
    print(f"  Knowledge triples: {triples.get('total', 0)}")
    if stats.get("banks"):
        print(f"\n  Banks: {', '.join(stats['banks'])}")
    print(f"  DB path: {stats.get('database', 'N/A')}")


def cmd_sleep(args):
    """Run consolidation cycle."""
    mem = _get_memory()
    force = "--force" in args or "-f" in args
    all_sessions = "--all-sessions" in args
    dry_run = "--dry-run" in args
    result = mem.sleep_all_sessions(dry_run=dry_run, force=force) if all_sessions else mem.sleep(dry_run=dry_run, force=force)
    print(f"Consolidation complete: {result}")


def cmd_diagnose(args):
    """Run PII-safe diagnostics. Use --fix to auto-install missing dependencies."""
    fix_mode = "--fix" in args
    dry_run = "--dry-run" in args
    repair_vec_working = "--repair-vec-working" in args
    clean_args = [a for a in args if not a.startswith("--")]

    try:
        from mnemosyne.diagnose import run_diagnostics, auto_fix
        result = run_diagnostics(repair_vec_working=repair_vec_working, dry_run=dry_run)
        print("\nMnemosyne Diagnostics\n")
        print(f"  Checks passed: {result.get('checks_passed', 0)}/{result.get('checks_total', 0)}")
        if result.get("key_findings"):
            print("\n  Key findings:")
            for finding in result["key_findings"]:
                print(f"    - {finding}")
        else:
            print("\n  No issues detected")

        if repair_vec_working:
            print("\n  vec_working repair requested")

        if fix_mode or (dry_run and not repair_vec_working):
            print("\n--- Auto-fix ---")
            fix_result = auto_fix(result.get("entries", []), dry_run=dry_run)
            if fix_result["fixed"]:
                label = "Would fix" if dry_run else "Fixed"
                for item in fix_result["fixed"]:
                    print(f"  ✅ {item}")
            if fix_result["failed"]:
                for item in fix_result["failed"]:
                    print(f"  ❌ {item['label']}: {item['error']}")
            if not fix_result["fixed"] and not fix_result["failed"]:
                print("  Nothing to fix - all dependencies are healthy.")
    except Exception as e:
        print(f"Diagnostic failed: {e}")


def cmd_export(args):
    """Export memories to JSON.

    Supports --include-sync-events to include the sync event log
    alongside memory data (schema v1.2).
    """
    include_sync = "--include-sync-events" in args
    # Filter out flag args to get positional arguments
    pos_args = [a for a in args if not a.startswith("--")]
    output_path = pos_args[0] if pos_args else os.path.join(DATA_DIR, "mnemosyne_export.json")
    mem = _get_memory()
    result = mem.export_to_file(output_path, include_sync_events=include_sync)
    print(
        f"Exported "
        f"{result.get('working_memory_count', 0)} working, "
        f"{result.get('episodic_memory_count', 0)} episodic, "
        f"{result.get('legacy_memories_count', 0)} legacy, "
        f"{result.get('triples_count', 0)} triples, "
        f"{result.get('annotations_count', 0)} annotations"
    )
    sync_count = result.get("sync_events_count", 0)
    if sync_count:
        print(f"  + {sync_count} sync events")
    print(f"  to {output_path}")


def cmd_import(args):
    """Import memories from a JSON file or a cross-provider importer.

    Usage:
        mnemosyne import <file.json> [--dry-run]
        mnemosyne import --from <provider> [--api-key KEY] [--user-id UID]
                         [--agent-id AID] [--base-url URL] [--channel CID]
                         [--session SID] [--dry-run] [--force]
        mnemosyne import --list-providers
    """
    # --- Flags ---
    from_provider = None
    api_key = None
    user_id = None
    agent_id = None
    base_url = None
    channel_id = None
    session_id = None
    dry_run = False
    force = False
    positional = []

    i = 0
    while i < len(args):
        a = args[i]
        if a == "--from":
            if i + 1 >= len(args):
                _fail("--from requires a provider name")
            from_provider = args[i + 1]
            i += 2
        elif a == "--api-key":
            api_key, i = _require_value(args, i, "--api-key", lambda v, _: v)
        elif a == "--user-id":
            user_id, i = _require_value(args, i, "--user-id", lambda v, _: v)
        elif a == "--agent-id":
            agent_id, i = _require_value(args, i, "--agent-id", lambda v, _: v)
        elif a == "--base-url":
            base_url, i = _require_value(args, i, "--base-url", lambda v, _: v)
        elif a == "--channel":
            channel_id, i = _require_value(args, i, "--channel", lambda v, _: v)
        elif a == "--session":
            session_id, i = _require_value(args, i, "--session", lambda v, _: v)
        elif a == "--list-providers":
            from mnemosyne.core.importers import list_providers, get_provider_info
            print("Supported import providers:")
            for p in list_providers():
                info = get_provider_info(p)
                req = "api_key" if info.get("env_key") else "keyless"
                print(f"  {p:14s} {info.get('name', ''):28s} [{req}]")
            return
        elif a == "--dry-run":
            dry_run = True
            i += 1
        elif a == "--force":
            force = True
            i += 1
        elif a.startswith("--"):
            _fail(f"Unknown import option: {a}")
        else:
            positional.append(a)
            i += 1

    # --- Provider import ---
    if from_provider:
        from_provider = from_provider.strip().lower()
        mem = _get_memory()
        # Resolve api key from explicit flag or provider env var
        if not api_key:
            from mnemosyne.core.importers import get_provider_info as _gpi
            env_key = _gpi(from_provider).get("env_key")
            if env_key:
                api_key = os.environ.get(env_key, "") or None
        try:
            from mnemosyne.core.importers import import_from_provider
            result = import_from_provider(
                from_provider, mem,
                api_key=api_key,
                user_id=user_id,
                agent_id=agent_id,
                base_url=base_url,
                dry_run=dry_run,
                channel_id=channel_id,
                session_id=session_id,
                force=force,
            )
        except ValueError as e:
            _fail(str(e))
        except Exception as e:
            _fail(f"Import from {from_provider} failed: {e}")
        _print_import_result(result)
        if result.errors:
            raise SystemExit(1)
        return

    # --- File import (default) ---
    if not positional:
        _usage("Usage: mnemosyne import <file.json> | --from <provider> | --list-providers")
    mem = _get_memory()
    try:
        result = mem.import_from_file(positional[0])
    except FileNotFoundError:
        _fail(f"Import file not found: {positional[0]}")
    except json.JSONDecodeError as e:
        _fail(f"Invalid JSON in import file {positional[0]}: {e}")
    except ValueError as e:
        _fail(str(e))
    _print_import_result(result)
    if result.errors:
        raise SystemExit(1)


def _print_import_result(result) -> None:
    """Pretty-print an ImporterResult (file or provider import)."""
    if hasattr(result, "to_dict"):
        d = result.to_dict()
        errors = result.errors
        pii = result.skipped_pii
        preview = result.preview
    else:
        d = result
        errors = d.get("errors", [])
        pii = d.get("skipped_pii", [])
        preview = d.get("preview", [])
    print(
        f"Imported: provider={d.get('provider')} "
        f"total={d.get('total', 0)} imported={d.get('imported', 0)} "
        f"skipped={d.get('skipped', 0)} failed={d.get('failed', 0)}"
    )
    if pii:
        print(f"  ⚠ {len(pii)} PII/secret-bearing item(s) skipped")
    if preview:
        print(f"  preview ({len(preview)} of {d.get('total', 0)}):")
        for item in preview:
            content = (item.get("content") or "")[:80]
            print(f"    - {content}")
    if errors:
        print("  Errors:")
        for err in errors[:10]:
            print(f"    - {err}")


def cmd_import_hindsight(args):
    """Import memories from a Hindsight JSON export or API."""
    if not args:
        _usage("Usage: mnemosyne import-hindsight <file.json|base_url> [bank]")
    target = args[0]
    bank = args[1] if len(args) > 1 else "hermes"
    mem = _get_memory()
    from mnemosyne.core.importers.hindsight import import_from_hindsight
    if target.startswith("http://") or target.startswith("https://"):
        result = import_from_hindsight(mem, base_url=target, bank=bank)
    else:
        result = import_from_hindsight(mem, file_path=target, bank=bank)
    print(result.to_json())
    if result.errors:
        raise SystemExit(1)


def cmd_mcp(args):
    """Start MCP server."""
    try:
        from mnemosyne.mcp_server import main as mcp_main
        mcp_main(args)
    except ImportError:
        print("MCP not available. Install with: pip install mnemosyne-memory[mcp]")
        sys.exit(1)


def cmd_sync(args):
    """Sync memories with a remote Mnemosyne instance."""
    import argparse
    parser = argparse.ArgumentParser(prog="mnemosyne sync")
    parser.add_argument("--remote", required=True, help="Remote sync server URL (e.g. http://192.168.1.50:8765)")
    parser.add_argument("--mode", choices=["push", "pull", "bidirectional"], default="bidirectional",
                        help="Sync direction (default: bidirectional)")
    parser.add_argument("--encrypt", help="Encryption key (base64) or path to key file")
    parser.add_argument("--api-key", help="API key for remote server auth")
    parser.add_argument("--insecure", action="store_true", help="Skip TLS verification (not implemented in stdlib impl)")
    parser.add_argument("--interval", type=float, default=0, help="Sync interval in seconds (repeat mode)")

    # Parse known flags from args; remaining are for internal use
    parsed, _ = parser.parse_known_args(args)

    mem = _get_memory()
    from mnemosyne.core.sync import SyncEngine, SyncEncryption

    encryption = None
    if parsed.encrypt:
        encryption = SyncEncryption.from_config(parsed.encrypt)

    engine = SyncEngine(mem, encryption=encryption)

    if parsed.interval > 0:
        # Repeating sync
        import time
        cycle = 0
        print(f"Starting repeating sync every {parsed.interval}s to {parsed.remote}")
        try:
            while True:
                cycle += 1
                print(f"\n--- Sync cycle {cycle} ---")
                result = engine.sync_with(
                    remote_url=parsed.remote,
                    mode=parsed.mode,
                    api_key=parsed.api_key,
                )
                _print_sync_result(result)
                time.sleep(parsed.interval)
        except KeyboardInterrupt:
            print("\nSync stopped.")
    else:
        result = engine.sync_with(
            remote_url=parsed.remote,
            mode=parsed.mode,
            api_key=parsed.api_key,
        )
        _print_sync_result(result)


def _print_sync_result(result: dict) -> None:
    """Print sync results to console."""
    if result.get("interrupted"):
        print("\n  Interrupted by user.")
    print(f"\nSync to {result.get('remote', '?')}")
    print(f"  Mode: {result.get('mode', '?')}")

    push = result.get("push")
    if push is not None:
        print(f"  Push:")
        print(f"    Accepted:   {push.get('accepted', 0)}")
        print(f"    Duplicates: {push.get('duplicates', 0)}")
        print(f"    Conflicts:  {push.get('conflicts', 0)}")

    pull = result.get("pull")
    if pull is not None:
        print(f"  Pull:")
        print(f"    Events fetched: {pull.get('events_fetched', 0)}")
        print(f"    Accepted:       {pull.get('accepted', 0)}")
        print(f"    Duplicates:     {pull.get('duplicates', 0)}")
        print(f"    Conflicts:      {pull.get('conflicts', 0)}")

    errors = result.get("errors", [])
    if errors:
        print(f"  Errors ({len(errors)}):")
        for err in errors:
            print(f"    - {err}")


def cmd_sync_serve(args):
    """Start the Mnemosyne sync HTTP server."""
    import argparse
    parser = argparse.ArgumentParser(prog="mnemosyne sync-serve")
    parser.add_argument("--port", type=int, default=8765, help="Server port (default: 8765)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--api-key", help="API key for bearer-token auth")
    parser.add_argument("--jwt-secret", help="JWT secret for token auth")
    parser.add_argument("--tls-cert", help="TLS certificate file path")
    parser.add_argument("--tls-key", help="TLS key file path")
    parser.add_argument("--device-id", help="Custom device identifier")

    parsed = parser.parse_args(args)

    mem = _get_memory()
    from mnemosyne.core.sync import SyncEngine as _SyncEngine
    from mnemosyne.core.sync_server import run_sync_server as _run_server

    _run_server(
        host=parsed.host,
        port=parsed.port,
        beam_instance=mem,
        device_id=parsed.device_id,
        api_key=parsed.api_key,
        jwt_secret=parsed.jwt_secret,
        tls_cert=parsed.tls_cert,
        tls_key=parsed.tls_key,
    )


def cmd_sync_status(args):
    """Show sync status and statistics."""
    import argparse
    parser = argparse.ArgumentParser(prog="mnemosyne sync-status")
    parser.add_argument("--remote", help="Remote sync server URL to check")
    parser.add_argument("--api-key", help="API key for remote server auth")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    parsed = parser.parse_args(args)

    mem = _get_memory()
    from mnemosyne.core.sync import SyncEngine

    engine = SyncEngine(mem)

    # Log a heartbeat event so we have data to show
    status = engine.get_status(remote_url=parsed.remote if parsed.remote else None)

    if parsed.json:
        print(json.dumps(status, indent=2, default=str))
        return

    print("\nMnemosyne Sync Status\n")
    print(f"  Device ID:        {status.get('device_id', 'N/A')}")
    print(f"  Total events:     {status.get('total_events', 0)}")
    print(f"  Unique devices:   {status.get('device_count', 0)}")
    print(f"  Last event:       {status.get('last_event_time', 'N/A')}")

    if status.get('last_sync'):
        print(f"  Last sync:        {status.get('last_sync')}")

    print(f"  Synced events:    {status.get('synced_events', 0)}")

    op_breakdown = status.get("operation_breakdown", {})
    if op_breakdown:
        print(f"\n  Operations breakdown:")
        for op, cnt in sorted(op_breakdown.items(), key=lambda x: -x[1]):
            print(f"    {op}: {cnt}")

    # Security: show encryption status
    pending = status.get('total_events', 0) - status.get('synced_events', 0)
    if pending:
        print(f"\n  Pending push:     {pending} events")

    if "remote" in status:
        print(f"\n  Remote:           {status.get('remote')}")
        remote_st = status.get("remote_status", {})
        if remote_st:
            pull_info = remote_st.get("pull", {})
            if pull_info:
                print(f"  Remote events:    {pull_info.get('events_fetched', 'N/A')}")
            errors = remote_st.get("errors", [])
            if errors:
                print(f"  Remote errors:")
                for err in errors:
                    print(f"    - {err}")


def cmd_sync_generate_key(args):
    """Generate a random encryption key for sync."""
    from mnemosyne.core.sync import SyncEncryption as _Enc
    key = _Enc.generate_key()
    print(key)
    print(f"\nStore this key securely. It is the only way to decrypt synced payloads.", file=sys.stderr)


def _resolve_dr_key():
    """Resolve an optional DR encryption key from env (mirrors dr/recovery._resolve_dr_key).

    MNEMOSYNE_BACKUP_KEY first, else MNEMOSYNE_SYNC_KEY (reuse sync key).
    Returns None when unset — backups are then cleartext (gap is visible via
    metadata encrypted=False).
    """
    import base64, hashlib, os
    raw = os.environ.get("MNEMOSYNE_BACKUP_KEY") or os.environ.get("MNEMOSYNE_SYNC_KEY")
    if not raw:
        return None
    raw = raw.strip()
    try:
        return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    except Exception:
        return hashlib.sha256(raw.encode("utf-8")).digest()


def cmd_backup(args):
    """Create a compressed backup of the database."""
    from mnemosyne.dr.recovery import create_backup
    output_dir = Path(args[0]) if args else None
    try:
        result = create_backup(backup_dir=output_dir, encryption_key=_resolve_dr_key())
        print(f"Backup created: {result['backup_path']}")
        print(f"  Original size: {result['original_size']:,} bytes")
        print(f"  Backup size:   {result['backup_size']:,} bytes")
        print(f"  Checksum:      {result['db_checksum']}")
        if not result.get("encrypted"):
            print("  Encryption:    NONE (set MNEMOSYNE_BACKUP_KEY/MNEMOSYNE_SYNC_KEY to encrypt at rest)")
    except Exception as e:
        _fail(str(e))


def cmd_restore(args):
    """Restore database from a backup file."""
    if not args:
        _usage("Usage: mnemosyne restore <backup_file.db.gz>")
    from mnemosyne.dr.recovery import restore_backup
    try:
        result = restore_backup(Path(args[0]), encryption_key=_resolve_dr_key())
        status = "valid" if result["integrity_check"] else "corrupt"
        print(f"Restored from: {result['backup_used']}")
        print(f"  Database:     {result['database_path']}")
        print(f"  Integrity:    {status}")
        if not result["integrity_check"]:
            _fail("Restored database failed integrity check. Emergency backup preserved.")
    except FileNotFoundError as e:
        _fail(str(e))


def cmd_verify(args):
    """Verify database integrity."""
    from mnemosyne.dr.recovery import verify_integrity
    db_path = Path(args[0]) if args else None
    quick = "--quick" in args
    try:
        if quick:
            import sqlite3
            db = db_path or Path(DATA_DIR) / "mnemosyne.db"
            conn = sqlite3.connect(str(db))
            cursor = conn.cursor()
            cursor.execute("PRAGMA quick_check")
            result = cursor.fetchone()
            conn.close()
            ok = result[0] == "ok"
        else:
            ok = verify_integrity(db_path)
        if ok:
            print("Database integrity check passed")
        else:
            print("Database is corrupt. Run 'mnemosyne restore' from a backup.")
            raise SystemExit(1)
    except Exception as e:
        _fail(str(e))


def cmd_backups_list(args):
    """List available backups."""
    from mnemosyne.dr.recovery import list_backups
    backup_dir = Path(args[0]) if args else None
    backups = list_backups(backup_dir=backup_dir)
    if not backups:
        print("No backups found.")
        print(f"  Backups directory: {backup_dir or Path.home() / '.mnemosyne' / 'backups'}")
        return
    print(f"\nBackups ({len(backups)} total):\n")
    for b in backups:
        meta = b.get("metadata", {})
        print(f"  {b['name']}")
        print(f"    Size:       {b['size']:,} bytes")
        print(f"    Created:    {meta.get('timestamp', b['modified'])}")
        if meta.get("db_checksum"):
            print(f"    Checksum:   {meta['db_checksum']}")
        print()


def cmd_bank(args):
    """Manage memory banks."""
    if not args:
        _usage("Usage: mnemosyne bank <list|create|delete> [name]")

    from mnemosyne.core.banks import BankManager
    bm = BankManager(Path(DATA_DIR))

    subcmd = args[0]
    try:
        if subcmd == "list":
            banks = bm.list_banks()
            # CLI output should reflect on-disk state: if the default
            # bank file does not exist yet, suppress the phantom
            # virtual 'default' entry here while keeping BankManager's
            # core virtual-default contract unchanged.
            default_db = bm.get_bank_db_path("default")
            if not default_db.exists():
                banks = [b for b in banks if b != "default"]
            print("\nMemory Banks:\n")
            for b in banks:
                print(f"  - {b}")
        elif subcmd == "create":
            if len(args) < 2:
                _fail("Usage: mnemosyne bank create <name>")
            bm.create_bank(args[1])
            print(f"Created bank: {args[1]}")
        elif subcmd == "delete":
            if len(args) < 2:
                _fail("Usage: mnemosyne bank delete <name>")
            if bm.delete_bank(args[1]):
                print(f"Deleted bank: {args[1]}")
            else:
                _fail(f"Bank not found: {args[1]}", exit_code=1)
        else:
            _fail(f"Unknown bank command: {subcmd}")
    except ValueError as e:
        _fail(str(e))


def cmd_reindex(args):
    """Rebuild vector indexes from source text with the active embedding model.

    Usage: mnemosyne reindex [--model NAME] [--dry-run] [--yes] [--no-backup]

    Use after changing the embedding model/dimension. Synchronous and blocking —
    re-embeds working + episodic memory, so it can take minutes on a large DB.
    Run it with any provider/gateway stopped.
    """
    dry_run = "--dry-run" in args
    assume_yes = "--yes" in args or "-y" in args
    no_backup = "--no-backup" in args

    # --model has to win before the embedding module is imported: it freezes the
    # model + dimension from the env at import time.
    if "--model" in args:
        try:
            os.environ["MNEMOSYNE_EMBEDDING_MODEL"] = args[args.index("--model") + 1]
        except IndexError:
            _usage("Usage: mnemosyne reindex [--model NAME] [--dry-run] [--yes] [--no-backup]")

    from mnemosyne.core import embeddings as _emb

    mem = _get_memory()

    if dry_run:
        plan = mem.reindex_vectors(dry_run=True)
        print("Reindex plan (dry run -- nothing written):")
        for key in ("model", "dim", "vec_type", "sqlite_vec",
                    "working_memory", "episodic_memory"):
            if key in plan:
                print(f"  {key}: {plan[key]}")
        return

    print(
        f"Reindex will re-embed working + episodic memory with "
        f"'{_emb._DEFAULT_MODEL}' (dim {_emb.EMBEDDING_DIM}) and rebuild the sqlite-vec "
        f"tables. This is synchronous and may take several minutes on a large DB -- "
        f"run it with any provider/gateway stopped."
    )
    if not assume_yes:
        try:
            resp = input("Proceed? [y/N] ").strip().lower()
        except EOFError:
            resp = "n"
        if resp not in ("y", "yes"):
            print("Aborted.")
            return

    if not no_backup:
        try:
            from mnemosyne.dr.recovery import create_backup
            backup = create_backup(encryption_key=_resolve_dr_key())
            print(f"Backup created: {backup['backup_path']}")
            if not backup.get("encrypted"):
                print("  Encryption: NONE (set MNEMOSYNE_BACKUP_KEY/MNEMOSYNE_SYNC_KEY to encrypt at rest)")
        except Exception as e:
            _fail(f"Backup failed (use --no-backup to skip): {e}")

    import time
    started = time.time()

    def _progress(store, done, total):
        print(f"  {store}: {done}/{total}", flush=True)

    try:
        result = mem.reindex_vectors(progress=_progress)
    except Exception as e:
        _fail(str(e))

    print(f"Reindex complete in {time.time() - started:.1f}s:")
    print(f"  model: {result['model']} (dim {result['dim']})")
    print(f"  working_memory reindexed: {result.get('working_memory_reindexed', 0)}")
    print(f"  episodic_memory reindexed: {result.get('episodic_memory_reindexed', 0)}")
    print(f"  sqlite-vec tables recreated at dim {result['dim']}")


def cmd_hygiene(args):
    """hygiene audit|clean|restore — noise detection and safe cleanup (issue #428)."""
    import sqlite3

    from mnemosyne.core.hygiene import (
        NoiseCandidate,
        audit_noise,
        clean_noise,
        hygiene_status,
        restore_archived,
    )

    if not args or args[0] in ("--help", "-h"):
        print("Usage: mnemosyne hygiene audit|status|clean|restore [options]")
        print("  audit [--limit N] [--offset N] [--all [--batch-size N]] [--min-score F] [--json]")
        print("                                          Scan for noise (dry-run; --batch-size only affects --all)")
        print("  status [--limit N] [--json]             Show PII-safe hygiene status")
        print("  clean --action delete|archive|flag [--confirm] [--dry-run] <candidates.json>")
        print("  restore [--limit N]                     Restore archived memories")
        return

    sub = args[0]
    rest = args[1:]

    if sub == "audit":
        limit = 200
        min_score = 0.3
        offset = 0
        batch_size = 1000
        scan_all = False
        as_json = False
        i = 0
        while i < len(rest):
            if rest[i] == "--limit":
                limit, i = _require_value(rest, i, "--limit", _parse_int)
            elif rest[i] == "--offset":
                offset, i = _require_value(rest, i, "--offset", _parse_int)
            elif rest[i] == "--batch-size":
                batch_size, i = _require_value(rest, i, "--batch-size", _parse_int)
            elif rest[i] == "--min-score":
                min_score, i = _require_value(rest, i, "--min-score", _parse_float)
            elif rest[i] == "--all":
                scan_all = True
                i += 1
            elif rest[i] == "--json":
                as_json = True
                i += 1
            else:
                _fail(f"Unknown hygiene audit option: {rest[i]}")

        db_path = Path(DATA_DIR) / "mnemosyne.db"
        if not db_path.exists():
            _fail(f"Database not found at {db_path}")

        try:
            report = audit_noise(
                db_path=db_path,
                limit=limit,
                min_score=min_score,
                offset=offset,
                scan_all=scan_all,
                batch_size=batch_size,
            )
        except (ValueError, sqlite3.Error) as e:
            _fail(str(e))

        if as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            mode = "all rows" if scan_all else f"limit={limit} offset={offset}"
            print(f"Audited {report.total_scanned} rows across {report.tables_scanned} ({mode})")
            print(f"Found {len(report.candidates)} noise candidates")
            print(f"  with secrets: {report.summary.get('with_secrets', 0)}")
            for table, count in report.summary.get("by_table", {}).items():
                print(f"  candidates in {table}: {count}")
            for action, count in report.summary.get("by_action", {}).items():
                print(f"  suggested {action}: {count}")
            print()
            for c in report.candidates[:20]:
                print(f"  [{c.noise_score:.2f}] {c.suggested_action:8} {c.table_name}:{c.memory_id[:12]}")
                print(f"         {c.content_preview[:80]}")
                if c.secret_flags:
                    print(f"         SECRETS: {', '.join(c.secret_flags)}")
            if len(report.candidates) > 20:
                print(f"  ... and {len(report.candidates) - 20} more (use --json for full list)")

    elif sub == "status":
        as_json = False
        limit = 200
        i = 0
        while i < len(rest):
            if rest[i] == "--json":
                as_json = True
                i += 1
            elif rest[i] == "--limit":
                limit, i = _require_value(rest, i, "--limit", _parse_int)
            else:
                _fail(f"Unknown hygiene status option: {rest[i]}")
        db_path = Path(DATA_DIR) / "mnemosyne.db"
        if not db_path.exists():
            _fail(f"Database not found at {db_path}")
        try:
            status = hygiene_status(db_path=db_path, limit=limit)
        except (ValueError, sqlite3.Error) as e:
            _fail(str(e))
        if as_json:
            print(json.dumps(status, indent=2))
        else:
            audit_log = status.get("audit_log", {})
            print("Hygiene status")
            print(f"  audit log present: {audit_log.get('present', False)}")
            print(f"  audit log entries: {audit_log.get('total_entries', 0)}")
            if audit_log.get("by_action"):
                for action, count in audit_log["by_action"].items():
                    print(f"  logged {action}: {count}")
            noise = status.get("noise_summary", {})
            print(f"  scanned rows: {noise.get('total_scanned', 0)}")
            print(f"  noise candidates: {noise.get('total_candidates', 0)}")
            print(f"  candidate ratio: {noise.get('candidate_ratio', 0.0)}")
            print(f"  with secrets: {noise.get('with_secrets', 0)}")

    elif sub == "clean":
        action = "keep"
        confirm = False
        dry_run = True
        candidates_file = None

        i = 0
        while i < len(rest):
            if rest[i] == "--action" and i + 1 < len(rest):
                action = rest[i + 1]
                i += 2
            elif rest[i] == "--confirm":
                confirm = True
                dry_run = False
                i += 1
            elif rest[i] == "--dry-run":
                dry_run = True
                i += 1
            else:
                candidates_file = rest[i]
                i += 1

        if not candidates_file:
            _fail("candidates JSON file required: mnemosyne hygiene clean <candidates.json>")

        try:
            with open(candidates_file) as f:
                raw = json.load(f)
        except FileNotFoundError:
            _fail(f"Candidates file not found: {candidates_file}")
        except json.JSONDecodeError as e:
            _fail(f"Invalid JSON in candidates file: {e}")

        candidates = []
        for idx, c in enumerate(raw):
            try:
                candidates.append(NoiseCandidate(
                    memory_id=c["memory_id"],
                    table_name=c["table_name"],
                    content_preview=c.get("content_preview", ""),
                    noise_score=c.get("noise_score", 0.0),
                    noise_reasons=c.get("noise_reasons", []),
                    secret_flags=c.get("secret_flags", []),
                    importance=c.get("importance", 0.5),
                    source=c.get("source", ""),
                    timestamp=c.get("timestamp", ""),
                    suggested_action=c.get("suggested_action", "keep"),
                    content_length=c.get("content_length", 0),
                ))
            except KeyError as e:
                _fail(f"Missing required field {e} in candidate #{idx}")

        db_path = Path(DATA_DIR) / "mnemosyne.db"
        if not db_path.exists():
            _fail(f"Database not found at {db_path}")

        result = clean_noise(
            db_path=db_path,
            candidates=candidates,
            action=action,
            confirm=confirm,
            dry_run=dry_run,
        )

        mode = "DRY RUN" if dry_run else "APPLIED"
        print(f"[{mode}] deleted={result.deleted} archived={result.archived} "
              f"flagged={result.flagged} kept={result.kept}")
        if result.errors:
            print(f"Errors ({len(result.errors)}):")
            for e in result.errors[:10]:
                print(f"  {e}")

    elif sub == "restore":
        restore_limit = 100
        i = 0
        while i < len(rest):
            if rest[i] == "--limit":
                restore_limit, i = _require_value(rest, i, "--limit", _parse_int)
            else:
                _fail(f"Unknown hygiene restore option: {rest[i]}")

        db_path = Path(DATA_DIR) / "mnemosyne.db"
        if not db_path.exists():
            _fail(f"Database not found at {db_path}")

        restored = restore_archived(db_path=db_path, limit=restore_limit)
        print(f"Restored {restored} archived memories.")

    else:
        _fail(f"Unknown hygiene subcommand: {sub}. Use 'audit', 'status', 'clean', or 'restore'.")


def cmd_profile(args):
    """profile list|apply|show|create — gamified config templates."""
    from mnemosyne.core.profiles import list_profiles, get_profile, apply_profile, create_profile

    if not args or args[0] in ("--help", "-h"):
        print("Usage: mnemosyne profile <list|apply|show|create> [options]")
        print("  list                           Show all available profiles")
        print("  apply <name> [--dry-run]       Apply a profile to config.yaml")
        print("  show <name>                    Inspect a profile's settings")
        print("  create <name> [description]    Save current config as a profile")
        return

    sub = args[0]
    rest = args[1:]

    if sub == "list":
        profiles = list_profiles()
        print(f"\n{'Name':15s} {'Description'}")
        print("-" * 70)
        for name, meta in profiles.items():
            print(f"{name:15s} {meta.description}")
            # Rating bars
            ratings_str = "  "
            for label, val in meta.ratings.items():
                bar = "█" * (val // 2) + "░" * (10 - val // 2)
                ratings_str += f"  {label:15s} {bar} {val:2d}/20"
            print(ratings_str)
            print(f"{'':15s} Use case: {meta.use_case}")
            print()

    elif sub == "apply":
        if len(rest) < 1:
            _fail("Profile name required: mnemosyne profile apply <name> [--dry-run]")
        name = rest[0]
        dry_run = "--dry-run" in rest
        config_path_arg = None
        if "--config" in rest:
            idx = rest.index("--config")
            if idx + 1 < len(rest):
                config_path_arg = rest[idx + 1]

        success, errors = apply_profile(name, config_path=config_path_arg, dry_run=dry_run)
        if not success:
            print(f"Failed to apply profile '{name}':", file=sys.stderr)
            for e in errors:
                print(f"  {e}", file=sys.stderr)
            raise SystemExit(1)
        mode = "DRY RUN" if dry_run else "APPLIED"
        print(f"[{mode}] Profile '{name}' — {len(get_profile(name))} settings")
        if not dry_run:
            print("Run 'mnemosyne config reload' to apply changes to a running process.")

    elif sub == "show":
        if len(rest) < 1:
            _fail("Profile name required: mnemosyne profile show <name>")
        name = rest[0]
        settings = get_profile(name)
        if settings is None:
            _fail(f"Unknown profile: '{name}'. Run 'mnemosyne profile list' for options.")
        print(f"\nProfile: {name}\n")
        for key in sorted(settings.keys()):
            print(f"  {key:45s} = {settings[key]}")

    elif sub == "create":
        if len(rest) < 1:
            _fail("Profile name required: mnemosyne profile create <name> [description]")
        name = rest[0]
        desc = " ".join(rest[1:]) if len(rest) > 1 else ""
        success = create_profile(name, description=desc)
        if success:
            print(f"Created profile '{name}' from current configuration.")
        else:
            _fail(f"Failed to create profile '{name}' — validation failed.")

    else:
        _fail(f"Unknown profile subcommand: {sub}. Use 'list', 'apply', 'show', or 'create'.")


def cmd_config(args):
    """config reload|get|set|migrate — manage config.yaml."""
    if not args or args[0] in ("--help", "-h"):
        print("Usage: mnemosyne config <reload|get|set|migrate> [options]")
        print("  reload                         Re-read config.yaml (hot-reload)")
        print("  get <key>                      Read a single config value")
        print("  set <key> <value>              Write a value to config.yaml")
        print("  migrate                        Export current env vars to config.yaml")
        return

    sub = args[0]
    rest = args[1:]
    from mnemosyne.core.config import get_config

    if sub == "reload":
        config = get_config()
        changed = config.reload()
        if changed:
            print(f"Reloaded config.yaml — {len(changed)} key(s) changed:")
            for key in sorted(changed):
                print(f"  {key}")
        else:
            print("Config unchanged.")

    elif sub == "get":
        if len(rest) < 1:
            _fail("Key required: mnemosyne config get <key>")
        key = rest[0]
        config = get_config()
        val = config.get(key)
        if val is None:
            print("(not set)")
        else:
            print(f"{key} = {val}")

    elif sub == "set":
        if len(rest) < 2:
            _fail("Key and value required: mnemosyne config set <key> <value>")
        key = rest[0]
        value = rest[1]
        config = get_config()
        config.set(key, value)
        print(f"Set {key} = {value}")
        if key in config.REQUIRES_RESTART:
            print(f"  ⚠ {key} requires restart to take effect.")

    elif sub == "migrate":
        config = get_config()
        migrated = config.migrate_from_env()
        print(f"Migrated {len(migrated)} env vars to config.yaml:")
        for key in migrated:
            print(f"  {key}")

    else:
        _fail(f"Unknown config subcommand: {sub}. Use 'reload', 'get', 'set', or 'migrate'.")


def cmd_migrate(args):
    """Add the 3.11.1 schema tables to an existing bank.

    Bank selection: ``--bank <name>`` flag, else ``$MNEMOSYNE_BANK``,
    else the default bank.
    """
    usage = "Usage: mnemosyne migrate [--bank <name>]"
    bank_override = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--bank":
            if i + 1 >= len(args) or args[i + 1].startswith("--"):
                _usage(usage)
            bank_override = args[i + 1]
            i += 2
        else:
            _usage(usage)

    bank = _resolve_bank_name(bank_override)

    from mnemosyne.core.banks import BankManager
    from mnemosyne.migrations.e7_311_tables import migrate_311_tables

    bm = BankManager(Path(DATA_DIR))
    try:
        db_path = bm.get_bank_db_path(bank)
    except ValueError as e:
        _fail(str(e))

    if not db_path.exists():
        _fail(f"Bank '{bank}' does not exist (no db at {db_path})", exit_code=1)

    try:
        report = migrate_311_tables(db_path)
    except Exception as e:
        _fail(f"Migration failed: {e}", exit_code=1)

    print(f"migrate 311: bank={bank} db={db_path}")
    print(f"  tables added: {', '.join(report['tables_added']) or '(none)'}")
    print(
        "  tables already present: "
        f"{', '.join(report['tables_already_present']) or '(none)'}"
    )
    print(f"  indices added: {report['indices_added']}")


COMMANDS = {
    "store": cmd_store,
    "remember": cmd_store,
    "recall": cmd_recall,
    "search": cmd_recall,
    "update": cmd_update,
    "edit": cmd_update,
    "delete": cmd_delete,
    "forget": cmd_delete,
    "stats": cmd_stats,
    "sleep": cmd_sleep,
    "consolidate": cmd_sleep,
    "diagnose": cmd_diagnose,
    "doctor": cmd_diagnose,
    "export": cmd_export,
    "import": cmd_import,
    "import-hindsight": cmd_import_hindsight,
    "mcp": cmd_mcp,
    "bank": cmd_bank,
    "reindex": cmd_reindex,
    "backup": cmd_backup,
    "restore": cmd_restore,
    "verify": cmd_verify,
    "backups": cmd_backups_list,
    "sync": cmd_sync,
    "sync-serve": cmd_sync_serve,
    "sync-server": cmd_sync_serve,
    "sync-status": cmd_sync_status,
    "sync-generate-key": cmd_sync_generate_key,
    "migrate": cmd_migrate,
    "hygiene": cmd_hygiene,
    "profile": cmd_profile,
    "config": cmd_config,
}


def run_cli():
    """Main CLI entry point."""
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h", "help"):
        print("Mnemosyne - Local AI Memory System\n")
        print("Usage: mnemosyne <command> [args]\n")
        print("Commands:")
        print("  store <content> [source] [importance]  Store a memory")
        print("  recall <query> [top_k]                 Search memories")
        print("  update <id> <content> [importance]     Update a memory")
        print("  delete <id>                            Delete a memory")
        print("  stats                                  Show statistics")
        print("  sleep                                  Run consolidation")
        print("  diagnose [--fix] [--dry-run] [--repair-vec-working]  Run diagnostics / optional repairs")
        print("  export [--include-sync-events] [file.json]    Export memories")
        print("  import <file.json>                     Import memories from a file export")
        print("  import --from <provider> [--api-key KEY] [--dry-run] [--force]")
        print("                                        Import from a provider (mem0, letta, zep, cognee, honcho, supermemory, hindsight, holographic)")
        print("  import --list-providers               List supported import providers")
        print("  import-hindsight <file|url> [bank]     Import Hindsight memories")
        print("  bank list|create|delete [name]         Manage memory banks")
        print("  reindex [--model NAME] [--dry-run] [--yes] [--no-backup]")
        print("                                      Rebuild vector indexes with the active model")
        print("  backup [output_dir]                    Create database backup")
        print("  restore <backup.db.gz>                 Restore from backup")
        print("  verify [db_path] [--quick]             Verify database integrity")
        print("  backups [backup_dir]                   List available backups")
        print("  mcp [--transport sse] [--port 8080]    Start MCP server")
        print("  sync --remote <url> [--mode push|pull|bidirectional]")
        print("                                      Sync with remote server")
        print("  sync-serve [--port 8765] [--host 0.0.0.0]")
        print("                                      Start sync server")
        print("  sync-status [--remote <url>] [--json]")
        print("                                      Show sync status")
        print("  sync-generate-key                    Generate encryption key")
        print("  migrate [--bank <name>]                Add 3.11.1 schema tables to an existing bank")
        print("  hygiene audit|clean                  Noise audit and safe cleanup")
        print("  profile list|apply|show|create       Config templates (gamified)")
        print("  config reload|get|set|migrate         Manage config.yaml")
        return

    command = sys.argv[1]
    handler = COMMANDS.get(command)

    if handler:
        handler(sys.argv[2:])
    else:
        print(f"Unknown command: {command}", file=sys.stderr)
        print("Run 'mnemosyne --help' for usage.", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    run_cli()
