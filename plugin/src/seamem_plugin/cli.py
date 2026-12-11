"""Command line for the SeaMem harness sidecar.

Every subcommand imports its dependencies lazily: hooks stay fast and work even
without the engine's scientific stack.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
_TOKEN_BLOB = re.compile(r'[0-9a-f]{40,64}')


def _config(project: str | None = None, harness: str | None = None):
    from . import config

    return config.load(project, harness)


def _store(cfg):
    from .store import Store

    return Store(cfg.db_path)


def cmd_hook(args: argparse.Namespace) -> int:
    from . import hooks

    return hooks.main(args.event)


def cmd_mcp(args: argparse.Namespace) -> int:
    from . import mcp

    mcp.serve(sys.stdin.buffer, sys.stdout.buffer)
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    cfg = _config(args.project, args.harness)
    with _store(cfg):
        pass
    print(json.dumps({'project_root': cfg.project_root, 'state_dir': cfg.state_dir,
                      'harness': cfg.harness}, indent=2, ensure_ascii=False))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from . import parsers

    cfg = _config(args.project, args.harness)
    path = Path(args.path).expanduser()
    module = parsers.for_harness(args.harness or cfg.harness)
    records, byte_offset, line_offset = module.parse(path)
    with _store(cfg) as store:
        inserted = store.insert_records(records)
        session_id = args.session or (records[0].session_id if records else path.stem)
        key = store.session_key(args.harness or cfg.harness, session_id, str(path))
        store.set_offset(key, byte_offset, line_offset, len(records))
    print(json.dumps({'records': len(records), 'inserted': inserted, 'byte_offset': byte_offset,
                      'line_offset': line_offset}, ensure_ascii=False))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Poll Codex session files and build sessions that gained records."""
    from . import watcher

    cfg = _config(args.project, args.harness or 'codex')
    summary = watcher.watch(cfg, harness=args.harness or 'codex',
                            interval=args.interval, once=args.once)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from . import engine_bridge, shards

    cfg = _config(args.project, args.harness)
    if args.session:
        manifest = engine_bridge.build_session(cfg, args.session, force=args.force)
        print(json.dumps(manifest, ensure_ascii=False))
        return 0
    built = []
    with _store(cfg) as store:
        sessions = [row['session_id'] for row in store.recent_sessions(limit=1000)]
    for session_id in sessions:
        try:
            built.append(engine_bridge.build_session(cfg, session_id, force=args.force)['epoch'])
        except Exception as error:  # keep going; report per-session failures
            built.append({'session': session_id, 'error': str(error)})
    print(json.dumps({'built': built, 'shards': len(shards.load_shards(cfg.state_dir))},
                     ensure_ascii=False))
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    from . import format as renderer, recall, shards

    cfg = _config(args.project, args.harness)
    loaded = shards.load_shards(cfg.state_dir)
    packet = recall.recall(loaded, args.query, budget_chars=args.budget, max_items=args.items)
    if args.json:
        print(json.dumps({'query': packet.query, 'used_chars': packet.used_chars,
                          'evidence': [e.__dict__ for e in packet.evidence],
                          'trace': packet.trace}, ensure_ascii=False, indent=2))
    else:
        text = renderer.render(packet)
        print(text if text else '(no evidence)')
    return 0


def cmd_deep(args: argparse.Namespace) -> int:
    """Opt-in planner deep recall over the configured OpenAI-compatible endpoint."""
    from . import deep_recall

    result = deep_recall.recall(
        args.query, project=args.project, harness=args.harness,
        budget_calls=args.budget_calls, budget_usd=args.budget_usd,
        max_construction_calls=args.max_construction_calls)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    else:
        print(deep_recall.render(result))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from . import shards

    cfg = _config(args.project, args.harness)
    with _store(cfg) as store:
        stats = store.stats()
    stats['shards'] = len(shards.load_shards(cfg.state_dir))
    stats['state_dir'] = cfg.state_dir
    print(json.dumps(stats, indent=2, ensure_ascii=False) if args.json else
          '\n'.join(f'{key}: {value}' for key, value in stats.items()))
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    from . import install

    if args.print_agents_snippet:
        print(install.agents_snippet(args.project))
        return 0
    result = install.install(args.harness, dest=args.dest, apply=args.apply, no_apply=args.no_apply,
                             project=args.project, dry_run=args.dry_run, config=args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.dry_run else '\n'.join(result['summary']))
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    from . import lifecycle

    result = lifecycle.uninstall(args.harness, dry_run=args.dry_run, purge_state=args.purge_state)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _toggle(args: argparse.Namespace, enabled: bool) -> int:
    """Enable or disable SeaMem hooks for one project; dry-run writes nothing."""
    from . import config

    project = Path(args.project or os.environ.get('SEAMEM_PROJECT') or os.getcwd()).expanduser().resolve()
    state_dir = Path(config.state_dir_for(project))
    target = state_dir / 'config.json'
    profile = os.environ.get('SEAMEM_HOOK_PROFILE', 'standard')
    if args.dry_run:
        print(json.dumps({'project_root': str(project), 'state_dir': str(state_dir),
                          'config': str(target), 'enabled': enabled,
                          'hook_profile': profile, 'dry_run': True}, ensure_ascii=False))
        return 0
    updated = config.update(config.load(str(project), args.harness), enabled=enabled)
    print(json.dumps({'project_root': updated.project_root, 'state_dir': updated.state_dir,
                      'enabled': updated.enabled, 'hook_profile': updated.hook_profile},
                     ensure_ascii=False))
    return 0


def cmd_enable(args: argparse.Namespace) -> int:
    """Opt one project into SeaMem hooks."""
    return _toggle(args, True)


def cmd_disable(args: argparse.Namespace) -> int:
    """Make hooks no-op for one project without deleting stored data."""
    return _toggle(args, False)


def cmd_proxy(args: argparse.Namespace) -> int:
    """Run the local OpenAI-compatible proxy (T3 module, imported lazily)."""
    import importlib
    import inspect

    proxy = importlib.import_module('seamem_plugin.proxy')

    options = {'host': args.host, 'port': args.port, 'inject': not args.no_inject,
               'inject_enabled': not args.no_inject, 'ingest': os.environ.get('SEAMEM_PROXY_INGEST') == '1'}
    parameters = inspect.signature(proxy.serve).parameters
    kwargs = {key: value for key, value in options.items() if key in parameters}
    proxy.serve(upstream=args.upstream, **kwargs) if 'upstream' in parameters else proxy.serve(args.upstream, **kwargs)
    return 0


def cmd_bootstrap(args: argparse.Namespace) -> int:
    from . import bootstrap

    result = bootstrap.bootstrap(PLUGIN_ROOT, python=args.python)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get('ok') else 1


def cmd_forget(args: argparse.Namespace) -> int:
    cfg = _config(args.project, args.harness)
    with _store(cfg) as store:
        removed = store.delete_session(args.session)
    print(json.dumps({'session': args.session, 'records_removed': removed}, ensure_ascii=False))
    return 0


def doctor(plugin_root: Path, project: str | None = None) -> dict[str, object]:
    """Read-only health report; ``ok`` is false only when a required check fails."""
    from . import config, lifecycle

    root = Path(plugin_root).expanduser().resolve()
    checks: dict[str, dict[str, object]] = {
        'manifest:plugin.json': lifecycle.manifest_check(root / '.claude-plugin' / 'plugin.json', 'name'),
        'manifest:hooks.json': lifecycle.manifest_check(root / 'hooks' / 'hooks.json', 'hooks'),
        'manifest:.mcp.json': lifecycle.manifest_check(root / '.mcp.json', 'mcpServers'),
    }
    python = root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    checks['venv'] = lifecycle.check(python.is_file(), False, f'{python} exists' if python.is_file() else f'absent: {python}')
    cache = Path(os.environ.get('TIKTOKEN_CACHE_DIR') or os.environ.get('SEAMEM_TIKTOKEN_CACHE')
                 or root / '.cache' / 'tiktoken').expanduser()
    blobs = []
    if cache.is_dir():
        for row in cache.iterdir():
            try:
                if row.is_file() and _TOKEN_BLOB.fullmatch(row.name) and row.stat().st_size:
                    blobs.append(row.name)
            except OSError:
                continue
    checks['tokenizer'] = lifecycle.check(bool(blobs), False, f'{len(blobs)} blob(s) in {cache}',
                                          cache=str(cache), count=len(blobs))
    home = lifecycle.state_home()
    if not home.exists():
        checks['state'] = lifecycle.check(True, False, f'absent (created on first use): {home}', exists=False)
    elif not home.is_dir():
        checks['state'] = lifecycle.check(False, True, f'not a directory: {home}', exists=True)
    else:
        checks['state'] = lifecycle.check(os.access(home, os.R_OK | os.X_OK), True, f'readable: {home}', exists=True)
    projects = home / 'projects'
    count = sum(1 for _ in projects.rglob('manifest.json')) if projects.is_dir() else 0
    checks['shards'] = lifecycle.check(True, False, f'{count} shard(s)', count=count)
    profile = os.environ.get('SEAMEM_HOOK_PROFILE', 'standard')
    disabled = [row.strip() for row in os.environ.get('SEAMEM_DISABLED_HOOKS', '').split(',') if row.strip()]
    checks['hook_profile'] = lifecycle.check(profile in ('off', 'minimal', 'standard', 'full'), False,
                                             f'profile={profile} disabled={",".join(disabled) or "-"}',
                                             profile=profile, disabled=disabled)
    current = Path(project or os.environ.get('SEAMEM_PROJECT') or os.getcwd()).expanduser().resolve()
    config_file = Path(config.state_dir_for(current)) / 'config.json'
    enabled, project_profile = False, profile
    if config_file.is_file():
        try:
            raw = json.loads(config_file.read_text(encoding='utf-8'))
            enabled = bool(raw.get('enabled', False))
            mapping = {'project_root': str(current), 'state_dir': str(config.state_dir_for(current)), **raw}
            project_profile = config.profile_for(config.from_mapping(mapping))
            detail = f'enabled={enabled} profile={project_profile}'
            checks['project'] = lifecycle.check(True, False, detail, project=str(current),
                                       config=str(config_file), enabled=enabled, profile=project_profile)
        except (OSError, ValueError, TypeError) as error:
            checks['project'] = lifecycle.check(False, False, f'cannot read {config_file}: {error}',
                                       project=str(current), config=str(config_file))
    else:
        checks['project'] = lifecycle.check(True, False, f'not initialised: {config_file}', project=str(current),
                                            config=str(config_file), enabled=enabled, profile=project_profile)
    installed = Path.home() / '.claude' / 'plugins' / 'installed_plugins.json'
    if not installed.exists():
        checks['coinstalled'] = lifecycle.check(True, False, 'no installed_plugins.json', plugins=[], claude_mem=False)
    else:
        try:
            raw = json.loads(installed.read_text(encoding='utf-8'))
            names = raw.get('plugins', {}) if isinstance(raw, dict) else {}
            found = sorted(name for name in (names if isinstance(names, dict) else {})
                           if any(memory in name for memory in ('claude-mem', 'ecc')))
            claude_mem = config.claude_mem_enabled(current)
            checks['coinstalled'] = lifecycle.check(True, False, f'{len(found)} memory plugin(s)',
                                           plugins=found, claude_mem=claude_mem, path=str(installed))
        except (OSError, ValueError) as error:
            checks['coinstalled'] = lifecycle.check(False, False, f'cannot read {installed}: {error}',
                                           plugins=[], claude_mem=False, path=str(installed))
    engine = lifecycle.find_engine(root)
    checks['engine'] = (lifecycle.check(True, False, f'engine found: {engine}', root=str(engine)) if engine
                        else lifecycle.check(False, False, 'engine not found; set SEAMEM_ENGINE_ROOT', root=None))
    try:
        ledger = lifecycle.load()
        summary = {'path': str(lifecycle.state_path()), 'items': len(ledger.items),
                   'harnesses': sorted({item.harness for item in ledger.items})}
        checks['install_state'] = lifecycle.check(True, False, f'{len(ledger.items)} recorded item(s)', **summary)
    except lifecycle.StateError as error:
        checks['install_state'] = lifecycle.check(False, True, str(error))
    required_ok = all(row['ok'] for row in checks.values() if row['required'])
    return {'ok': required_ok, 'plugin_root': str(root), 'state_home': str(home),
            'checks': checks}


def cmd_doctor(args: argparse.Namespace) -> int:
    report = doctor(PLUGIN_ROOT, project=getattr(args, 'project', None))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for name, check in report['checks'].items():
            print(f'{"ok  " if check["ok"] else "FAIL"} {name}: {check["detail"]}')
        print(f'overall: {"ok" if report["ok"] else "broken"}')
    return 0 if report['ok'] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='seamem-plugin', description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--project', default=None, help='project root (default: cwd or $SEAMEM_PROJECT)')
    common.add_argument('--harness', default=None, choices=('claude-code', 'codex', 'deepseek'))
    sub = parser.add_subparsers(dest='command', required=True)

    hook = sub.add_parser('hook', help='handle one Claude Code hook event on stdin')
    hook.add_argument('event', choices=('session-start', 'user-prompt-submit', 'stop', 'pre-compact'))
    hook.set_defaults(func=cmd_hook)

    mcp = sub.add_parser('mcp', help='serve MCP over stdio')
    mcp.set_defaults(func=cmd_mcp)

    init = sub.add_parser('init', parents=[common], help='create the project state directory')
    init.set_defaults(func=cmd_init)

    ingest = sub.add_parser('ingest', parents=[common], help='parse a transcript into the local store')
    ingest.add_argument('--path', required=True)
    ingest.add_argument('--session', default=None)
    ingest.set_defaults(func=cmd_ingest)

    watch = sub.add_parser('watch', parents=[common],
                           help='poll Codex session files and ingest new records')
    watch.add_argument('--interval', type=float, default=5.0,
                       help='seconds between scan cycles (default 5)')
    watch.add_argument('--once', action='store_true', help='run one scan cycle and exit')
    watch.set_defaults(func=cmd_watch)

    build = sub.add_parser('build', parents=[common], help='build SeaMem structure shards')
    build.add_argument('--session', default=None)
    build.add_argument('--force', action='store_true')
    build.set_defaults(func=cmd_build)

    recall = sub.add_parser('recall', parents=[common], help='structured recall over built shards')
    recall.add_argument('--query', required=True)
    recall.add_argument('--budget', type=int, default=6000)
    recall.add_argument('--items', type=int, default=8)
    recall.add_argument('--json', action='store_true')
    recall.set_defaults(func=cmd_recall)

    deep = sub.add_parser(
        'deep', parents=[common],
        help='opt-in planner deep recall (needs SEAMEM_DEEP_BASE_URL/API_KEY/MODEL)')
    deep.add_argument('--query', required=True)
    deep.add_argument('--budget-calls', type=int, default=40,
                      help='model calls for this question (hard cap 40)')
    deep.add_argument('--budget-usd', type=float, default=None,
                      help='hard USD ceiling; needs SEAMEM_DEEP_PRICE_INPUT/OUTPUT')
    deep.add_argument('--max-construction-calls', type=int, default=None)
    deep.add_argument('--json', action='store_true')
    deep.set_defaults(func=cmd_deep)

    stats = sub.add_parser('stats', parents=[common], help='store and shard statistics')
    stats.add_argument('--json', action='store_true')
    stats.set_defaults(func=cmd_stats)

    install = sub.add_parser('install', parents=[common], help='one-command install: environment, live integration, project enable')
    install.add_argument('harness', choices=('claude-code', 'codex', 'deepseek'))
    install.add_argument('--dest', default=None)
    install.add_argument('--apply', action='store_true', help='accepted alias; live is the default')
    install.add_argument('--no-apply', action='store_true', help='sandbox only; no live harness change')
    install.add_argument('--dry-run', action='store_true', help='print the exact plan and write nothing')
    install.add_argument('--config', default=None, help='deepseek: explicit config file to set base_url in')
    install.add_argument('--print-agents-snippet', action='store_true',
                         help='print the codex instruction snippet and write nothing')
    install.set_defaults(func=cmd_install)

    uninstall = sub.add_parser('uninstall', help='remove recorded install items only')
    uninstall.add_argument('harness', nargs='?', default='all')
    uninstall.add_argument('--dry-run', action='store_true')
    uninstall.add_argument('--purge-state', action='store_true')
    uninstall.set_defaults(func=cmd_uninstall)

    doctor_parser = sub.add_parser('doctor', help='read-only install health report')
    doctor_parser.add_argument('--json', action='store_true')
    doctor_parser.set_defaults(func=cmd_doctor)

    enable = sub.add_parser('enable', parents=[common], help='opt one project into SeaMem hooks')
    enable.add_argument('--dry-run', action='store_true')
    enable.set_defaults(func=cmd_enable)

    disable = sub.add_parser('disable', parents=[common], help='make hooks no-op for one project')
    disable.add_argument('--dry-run', action='store_true')
    disable.set_defaults(func=cmd_disable)

    proxy = sub.add_parser('proxy', help='serve the local OpenAI-compatible SeaMem proxy')
    proxy.add_argument('--upstream', required=True)
    proxy.add_argument('--port', type=int, default=8765)
    proxy.add_argument('--host', default='127.0.0.1')
    proxy.add_argument('--no-inject', action='store_true')
    proxy.set_defaults(func=cmd_proxy)

    bootstrap = sub.add_parser('bootstrap', help='create the plugin virtualenv')
    bootstrap.add_argument('--python', default='uv')
    bootstrap.set_defaults(func=cmd_bootstrap)

    forget = sub.add_parser('forget', parents=[common], help='delete one session and its records')
    forget.add_argument('--session', required=True)
    forget.set_defaults(func=cmd_forget)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as error:  # hooks must never raise past this point
        print(json.dumps({'error': type(error).__name__, 'detail': str(error)}), file=sys.stderr)
        return 1
