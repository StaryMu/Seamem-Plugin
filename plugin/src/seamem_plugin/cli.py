"""Command line for the SeaMem harness sidecar.

Every subcommand imports its dependencies lazily: hooks stay fast and work even
without the engine's scientific stack.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .health import doctor  # re-exported for tests and callers

PLUGIN_ROOT = Path(__file__).resolve().parents[2]


def _positive_int(text: str) -> int:
    """argparse type for a strictly positive integer."""
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f'expected a positive integer, got {text!r}') from error
    if value < 1:
        raise argparse.ArgumentTypeError(f'expected a positive integer, got {text!r}')
    return value


def _config(project: str | None = None, harness: str | None = None):
    from . import config

    return config.load(project, harness)


def _store(cfg):
    from .store import Store

    return Store(cfg.db_path)


def cmd_hook(args: argparse.Namespace) -> int:
    from . import hooks

    if getattr(args, 'harness', None):
        os.environ['SEAMEM_HARNESS'] = args.harness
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


def cmd_backfill(args: argparse.Namespace) -> int:
    """Ingest historical sessions for a project and optionally build shards."""
    from . import watcher

    harness = args.harness or 'claude-code'
    cfg = _config(args.project, harness)
    summary = watcher.backfill(cfg, harness=harness, paths=args.path,
                               path_dir=args.path_dir, build=not args.no_build)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Poll Codex session files and build sessions that gained records."""
    from . import watcher

    cfg = _config(args.project, args.harness or 'codex')
    summary = watcher.watch(cfg, harness=args.harness or 'codex',
                            interval=args.interval, once=args.once,
                            max_builds=args.max_builds)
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
    print(json.dumps({'built': built, 'shards': shards.count_shards(cfg.state_dir)},
                     ensure_ascii=False))
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    from . import format as renderer, recall, shards

    cfg = _config(args.project, args.harness)
    loaded = shards.load_shards(cfg.state_dir, limit=shards.search_limit(cfg.state_dir))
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
        max_construction_calls=args.max_construction_calls,
        max_sessions=args.max_sessions, since=args.since)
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
    stats['shards'] = shards.count_shards(cfg.state_dir)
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
                             project=args.project, dry_run=args.dry_run, config=args.config,
                             watch=bool(args.watch and not args.no_watch), mode=args.mode)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.dry_run else '\n'.join(result['summary']))
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    from . import dsh_install, install as installer, lifecycle, service

    target = lifecycle.normalize(args.harness)
    plugins = {}
    if target in (None, 'dsh'):
        plugins['dsh'] = dsh_install.uninstall_dsh_plugin(dry_run=args.dry_run)
    if target in (None, 'codex'):
        plugins['codex'] = installer.uninstall_codex_plugin(dry_run=args.dry_run)
    services = service.uninstall_recorded(args.harness, dry_run=args.dry_run)
    result = lifecycle.uninstall(args.harness, dry_run=args.dry_run, purge_state=args.purge_state)
    if services['actions']:
        result['service'] = services
    visible = {name: value for name, value in plugins.items()
               if value.get('action') not in (None, 'absent')}
    if visible:
        result['plugins'] = visible
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _toggle(args: argparse.Namespace, enabled: bool) -> int:
    """Enable or disable SeaMem hooks for one project; dry-run writes nothing."""
    from . import config

    project = Path(args.project or os.environ.get('SEAMEM_PROJECT') or os.getcwd()).expanduser().resolve()
    state_dir = Path(config.state_dir_for(project))
    target = state_dir / 'config.json'
    # find() reads without creating state; only a live toggle may load().
    current = (config.find(str(project)) if args.dry_run
               else config.load(str(project), args.harness))
    requested = getattr(args, 'mode', None)
    mode = requested or (current.mode if current is not None and enabled
                         and current.mode in config.MODES and current.mode != 'off'
                         else 'fast')
    if not enabled or mode == 'off':
        mode, enabled = 'off', False
    if mode not in config.MODES:
        raise SystemExit(f'unknown mode {mode!r}; choose paper, fast or off')
    if args.dry_run:
        if current is not None:
            profile = config.profile_for(current)
        else:
            chosen = (os.environ.get('SEAMEM_HOOK_PROFILE') or '').strip().lower()
            profile = chosen if chosen in config.PROFILE_EVENTS else 'minimal'
        print(json.dumps({'project_root': str(project), 'state_dir': str(state_dir),
                          'config': str(target), 'enabled': enabled, 'mode': mode,
                          'hook_profile': profile, 'dry_run': True}, ensure_ascii=False))
        return 0
    updated = config.update(current, enabled=enabled, mode=mode)
    print(json.dumps({'project_root': updated.project_root, 'state_dir': updated.state_dir,
                      'enabled': updated.enabled, 'mode': updated.mode,
                      'hook_profile': updated.hook_profile}, ensure_ascii=False))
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

    result = bootstrap.bootstrap(PLUGIN_ROOT, python=args.python, paper=args.paper)
    if not result.get('ok'):
        print(result.get('detail') or 'bootstrap failed', file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    cfg = _config(args.project, args.harness)
    with _store(cfg) as store:
        removed = store.delete_session(args.session)
    print(json.dumps({'session': args.session, 'records_removed': removed}, ensure_ascii=False))
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """Capture install-time/known project roots without enabling them."""
    from . import config, watcher

    roots = watcher.legacy_project_roots()
    if not args.dry_run:
        config.ensure_global_defaults(roots)
    print(json.dumps({'legacy_projects': len(roots), 'dry_run': bool(args.dry_run),
                      'settings_file': str(config.settings_path())},
                     indent=2, ensure_ascii=False))
    return 0


def cmd_auto_enable(args: argparse.Namespace) -> int:
    """Read or change the global "new projects start enabled" switch."""
    from . import config

    if args.state == 'on':
        config.set_auto_enable(True)
    elif args.state == 'off':
        config.set_auto_enable(False)
    print(json.dumps({'auto_enable_new_projects': config.auto_enable_new_projects(),
                      'settings_file': str(config.settings_path())}, indent=2, ensure_ascii=False))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    report = doctor(PLUGIN_ROOT, project=getattr(args, 'project', None),
                    harness=getattr(args, 'harness', None))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for name, check in report['checks'].items():
            print(f'{"ok  " if check["ok"] else "FAIL"} {name}: {check["detail"]}')
        print(f'overall: {"ok" if report["ok"] else "broken"}')
    return 0 if report['ok'] else 1


def build_parser() -> argparse.ArgumentParser:
    from . import config

    parser = argparse.ArgumentParser(prog='seamem-plugin', description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--project', default=None, help='project root (default: cwd or $SEAMEM_PROJECT)')
    common.add_argument('--harness', default=None,
                        choices=('claude-code', 'codex', 'deepseek', 'dsh'))
    sub = parser.add_subparsers(dest='command', required=True)

    hook = sub.add_parser('hook', help='handle one harness hook event on stdin')
    hook.add_argument('event', choices=('session-start', 'user-prompt-submit', 'stop', 'pre-compact'))
    hook.add_argument('--harness', default=None,
                      choices=('claude-code', 'codex', 'dsh', 'deepseek'))
    hook.set_defaults(func=cmd_hook)

    mcp = sub.add_parser('mcp', help='serve MCP over stdio')
    mcp.set_defaults(func=cmd_mcp)

    init = sub.add_parser('init', parents=[common], help='create the project state directory')
    init.set_defaults(func=cmd_init)

    ingest = sub.add_parser('ingest', parents=[common], help='parse a transcript into the local store')
    ingest.add_argument('--path', required=True)
    ingest.add_argument('--session', default=None)
    ingest.set_defaults(func=cmd_ingest)

    backfill = sub.add_parser('backfill', parents=[common],
                              help='ingest historical sessions for this project')
    backfill.add_argument('--path', action='append', default=[],
                          help='explicit transcript file (repeatable)')
    backfill.add_argument('--path-dir', default=None,
                          help='directory of transcripts for this harness')
    backfill.add_argument('--no-build', action='store_true',
                          help='ingest only; do not build shards')
    backfill.set_defaults(func=cmd_backfill)

    watch = sub.add_parser('watch', parents=[common],
                           help='poll Codex or DSH session files and ingest new records')
    watch.add_argument('--interval', type=float, default=5.0,
                       help='seconds between scan cycles (default 5)')
    watch.add_argument('--once', action='store_true', help='run one scan cycle and exit')
    watch.add_argument('--max-builds', type=int, default=2,
                       help='concurrent build subprocesses (default 2)')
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
    deep.add_argument('--max-sessions', type=_positive_int, default=None,
                      help='build from only the N latest stored sessions (by session start)')
    deep.add_argument('--since', default=None,
                      help='build from sessions that started at or after this ISO 8601 time')
    deep.add_argument('--json', action='store_true')
    deep.set_defaults(func=cmd_deep)

    stats = sub.add_parser('stats', parents=[common], help='store and shard statistics')
    stats.add_argument('--json', action='store_true')
    stats.set_defaults(func=cmd_stats)

    install = sub.add_parser('install', parents=[common], help='one-command install: environment, live integration, project enable')
    install.add_argument('harness', choices=('claude-code', 'codex', 'deepseek', 'dsh'))
    install.add_argument('--dest', default=None)
    install.add_argument('--apply', action='store_true',
                         help='codex/dsh --watch: load the service; otherwise a back-compat alias (live is default)')
    install.add_argument('--no-apply', action='store_true', help='sandbox only; no live harness change')
    install.add_argument('--dry-run', action='store_true', help='print the exact plan and write nothing')
    install.add_argument('--config', default=None, help='deepseek: explicit config file to set base_url in')
    install.add_argument('--mode', choices=config.MODES, default=None,
                         help='retrieval mode for this project (default: fast)')
    watch = install.add_mutually_exclusive_group()
    watch.add_argument('--watch', action='store_true',
                       help='codex/dsh: write the background ingest service (add --apply to load it)')
    watch.add_argument('--no-watch', action='store_true',
                       help='codex: do not install a background ingest service (default)')
    install.add_argument('--print-agents-snippet', action='store_true',
                         help='print the codex instruction snippet and write nothing')
    install.set_defaults(func=cmd_install)

    uninstall = sub.add_parser('uninstall', help='remove recorded install items only')
    uninstall.add_argument('harness', nargs='?', default='all')
    uninstall.add_argument('--dry-run', action='store_true')
    uninstall.add_argument('--purge-state', action='store_true')
    uninstall.set_defaults(func=cmd_uninstall)

    baseline = sub.add_parser('baseline', help='capture existing projects so they stay old/inert')
    baseline.add_argument('--dry-run', action='store_true')
    baseline.set_defaults(func=cmd_baseline)

    auto = sub.add_parser('auto-enable', help='global switch: enable new projects on first hook/MCP use')
    auto.add_argument('state', nargs='?', choices=('on', 'off', 'status'), default='status')
    auto.set_defaults(func=cmd_auto_enable)

    doctor_parser = sub.add_parser('doctor', help='read-only install health report')
    doctor_parser.add_argument('--json', action='store_true')
    doctor_parser.add_argument('--project', default=None,
                               help='project root (default: cwd or $SEAMEM_PROJECT)')
    doctor_parser.add_argument('--harness', default=None,
                               choices=('claude-code', 'codex', 'deepseek', 'dsh'),
                               help='also report that harness config path')
    doctor_parser.set_defaults(func=cmd_doctor)

    enable = sub.add_parser('enable', parents=[common], help='opt one project into SeaMem hooks')
    enable.add_argument('--mode', choices=config.MODES, default=None)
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
    bootstrap.add_argument('--python', default='auto')
    bootstrap.add_argument('--paper', action='store_true', help='install optional paper-mode extras')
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
