"""End-to-end tests for plugin/get.sh against local file:// remotes.

These cover the slow-network behavior without touching the internet: a local
bare repository stands in for GitHub, the tarball fallback uses file:// (curl),
and every checkout lives under a TemporaryDirectory.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

PLUGIN = Path(__file__).resolve().parents[1]
GET_SH = PLUGIN / 'get.sh'
GIT = shutil.which('git')
CURL = shutil.which('curl')

STUB = """#!/bin/sh
echo "STUB_INSTALL"
for arg in "$@"; do
  printf 'ARG:%s\\n' "$arg"
done
"""


def git(args, cwd, check=True):
    return subprocess.run([GIT, *args], cwd=str(cwd), check=check, capture_output=True, text=True)


@unittest.skipUnless(GIT, 'git is required for the get.sh tests')
class GetShTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.home.mkdir()
        self.src = self.tmp / 'checkout' / 'src'
        self.origin = self.tmp / 'origin'
        self.origin.mkdir()
        git(['init', '-q'], self.origin)
        git(['config', 'user.email', 'test@example.invalid'], self.origin)
        git(['config', 'user.name', 'Test'], self.origin)
        (self.origin / 'README.md').write_text('initial\n', encoding='utf-8')
        plugin = self.origin / 'plugin'
        plugin.mkdir()
        (plugin / 'install.sh').write_text(STUB, encoding='utf-8')
        (plugin / 'install.sh').chmod(0o755)
        (plugin / 'requirements.txt').write_text('tiktoken\n', encoding='utf-8')
        git(['add', '.'], self.origin)
        git(['commit', '-q', '-m', 'initial'], self.origin)
        self.branch = git(['symbolic-ref', '--short', 'HEAD'], self.origin).stdout.strip()
        self.bare = self.tmp / 'origin.git'
        git(['clone', '-q', '--bare', str(self.origin), str(self.bare)], self.tmp)

    # -- helpers ----------------------------------------------------------
    def _env(self, **overrides: str) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items()
               if not key.startswith('SEAMEM_')}
        env.update({
            'HOME': str(self.home),
            'SEAMEM_SRC': str(self.src),
            'SEAMEM_REPO': f'file://{self.bare}',
            'GIT_TERMINAL_PROMPT': '0',
        })
        env.update(overrides)
        return env

    def _run(self, *args: str, **overrides: str) -> subprocess.CompletedProcess:
        return subprocess.run(['sh', str(GET_SH), *args], env=self._env(**overrides),
                              capture_output=True, text=True, timeout=180)

    def _push_new_commit(self) -> None:
        (self.origin / 'NEW.md').write_text('new commit\n', encoding='utf-8')
        git(['add', 'NEW.md'], self.origin)
        git(['commit', '-q', '-m', 'new'], self.origin)
        git(['push', '-q', str(self.bare), f'HEAD:refs/heads/{self.branch}'], self.origin)

    def _archive(self, name: str = 'fake.tar.gz', unsafe: bool = False) -> Path:
        archive = self.tmp / name
        with tarfile.open(archive, 'w:gz') as tar:
            for path, payload, mode in (
                    ('Seamem-Plugin-main/plugin/install.sh', STUB.encode(), 0o755),
                    ('Seamem-Plugin-main/plugin/requirements.txt', b'tiktoken\n', 0o644)):
                info = tarfile.TarInfo(path)
                info.size = len(payload)
                info.mode = mode
                tar.addfile(info, io.BytesIO(payload))
            if unsafe:
                payload = b'escaped\n'
                info = tarfile.TarInfo('../escape.txt')
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        return archive

    def _fake_curl(self, archive: Path) -> tuple[Path, Path]:
        """A curl stand-in that records each URL and copies a prepared archive."""
        bindir = self.tmp / 'fakebin'
        bindir.mkdir(exist_ok=True)
        log = self.tmp / 'curl.log'
        script = bindir / 'curl'
        script.write_text(
            '#!/bin/sh\n'
            "out=''\n"
            "url=''\n"
            'while [ $# -gt 0 ]; do\n'
            '  case $1 in\n'
            '    -o) out=$2; shift 2 ;;\n'
            '    -*) shift ;;\n'
            '    *) url=$1; shift ;;\n'
            '  esac\n'
            'done\n'
            f"printf '<%s>\\n' \"$url\" >> {shlex.quote(str(log))}\n"
            'case $url in\n'
            '  *bad*) exit 22 ;;\n'
            'esac\n'
            f'cp {shlex.quote(str(archive))} "$out"\n',
            encoding='utf-8')
        script.chmod(0o755)
        return bindir, log

    # -- tests ------------------------------------------------------------
    def test_fresh_clone_forwards_the_installer_arguments(self) -> None:
        result = self._run('claude-code', '--no-apply', '--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('STUB_INSTALL', result.stdout)
        self.assertIn('ARG:claude-code', result.stdout)
        self.assertIn('ARG:--no-apply', result.stdout)
        self.assertIn('ARG:--dry-run', result.stdout)
        self.assertTrue((self.src / 'plugin' / 'install.sh').is_file())
        self.assertIn('get: cloning', result.stderr)
        self.assertIn('clone complete', result.stderr)
        self.assertRegex(result.stderr, r'\[\d\d:\d\d:\d\dZ?\] get:')

    def test_skip_update_does_not_fetch_but_still_clones_when_missing(self) -> None:
        result = self._run('claude-code', SEAMEM_SKIP_UPDATE='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.src / 'plugin' / 'install.sh').is_file())

        self._push_new_commit()
        skipped = self._run('claude-code', SEAMEM_SKIP_UPDATE='1')
        self.assertEqual(skipped.returncode, 0, skipped.stderr)
        self.assertFalse((self.src / 'NEW.md').exists())
        self.assertIn('skip-update', skipped.stderr)

        updated = self._run('claude-code')
        self.assertEqual(updated.returncode, 0, updated.stderr)
        self.assertTrue((self.src / 'NEW.md').exists())

    def test_failed_fetch_keeps_the_checkout_and_local_edits(self) -> None:
        first = self._run('claude-code')
        self.assertEqual(first.returncode, 0, first.stderr)
        readme = self.src / 'README.md'
        readme.write_text('LOCAL EDIT\n', encoding='utf-8')
        shutil.move(str(self.bare), str(self.tmp / 'origin.git.gone'))

        result = self._run('claude-code')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(readme.read_text(encoding='utf-8'), 'LOCAL EDIT\n')
        self.assertTrue((self.src / 'plugin' / 'install.sh').is_file())
        self.assertIn('STUB_INSTALL', result.stdout)
        self.assertIn('continuing with the existing checkout unchanged', result.stderr)

    def test_offline_without_a_checkout_refuses_to_touch_the_network(self) -> None:
        result = self._run('claude-code', SEAMEM_OFFLINE='1',
                           SEAMEM_REPO='file:///nonexistent/repo.git')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('SEAMEM_OFFLINE=1', result.stderr)
        self.assertFalse(self.src.exists())

    def test_offline_reuses_a_checkout_without_git_metadata(self) -> None:
        shutil.copytree(self.origin / 'plugin', self.src / 'plugin')
        result = self._run('claude-code', SEAMEM_OFFLINE='1',
                           SEAMEM_REPO='file:///nonexistent/repo.git')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('STUB_INSTALL', result.stdout)
        self.assertIn('no git metadata', result.stderr)

    @unittest.skipUnless(CURL, 'curl is required for the tarball fallback')
    def test_failed_clone_falls_back_to_the_tarball(self) -> None:
        archive = self._archive()
        result = self._run('claude-code', '--no-apply',
                           SEAMEM_REPO='file:///nonexistent/repo.git',
                           SEAMEM_TARBALL_URL=f'file://{archive}')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('STUB_INSTALL', result.stdout)
        self.assertIn('tarball fallback', result.stderr)
        self.assertIn('tarball checkout extracted', result.stderr)
        self.assertTrue((self.src / 'plugin' / 'install.sh').is_file())

    @unittest.skipUnless(CURL, 'curl is required for the tarball fallback')
    def test_unsafe_tarball_paths_are_refused(self) -> None:
        archive = self._archive('unsafe.tar.gz', unsafe=True)
        result = self._run('claude-code',
                           SEAMEM_REPO='file:///nonexistent/repo.git',
                           SEAMEM_TARBALL_URL=f'file://{archive}')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('parent-traversal', result.stderr)
        self.assertFalse((self.tmp / 'escape.txt').exists())
        self.assertFalse(self.src.exists())

    @unittest.skipUnless(CURL, 'curl is required for the tarball fallback')
    def test_failed_download_leaves_an_unrelated_src_untouched(self) -> None:
        self.src.mkdir(parents=True)
        keep = self.src / 'keep.txt'
        keep.write_text('keep me\n', encoding='utf-8')
        result = self._run('claude-code',
                           SEAMEM_REPO='file:///nonexistent/repo.git',
                           SEAMEM_TARBALL_URL='file:///nonexistent/archive.tar.gz')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(keep.read_text(encoding='utf-8'), 'keep me\n')
        self.assertFalse((self.src / '.git').exists())
        self.assertFalse(any(row.name.startswith('src.bak')
                             for row in self.src.parent.iterdir()))

    def test_depth1_fetch_and_reset_advances_a_clean_clone(self) -> None:
        first = self._run('claude-code')
        self.assertEqual(first.returncode, 0, first.stderr)
        old_head = git(['-C', str(self.src), 'rev-parse', 'HEAD'], self.tmp).stdout.strip()
        self._push_new_commit()
        bare_head = git(['-C', str(self.bare), 'rev-parse', self.branch], self.tmp).stdout.strip()
        self.assertNotEqual(old_head, bare_head)

        result = self._run('claude-code')
        self.assertEqual(result.returncode, 0, result.stderr)
        new_head = git(['-C', str(self.src), 'rev-parse', 'HEAD'], self.tmp).stdout.strip()
        self.assertEqual(new_head, bare_head)
        self.assertTrue((self.src / 'NEW.md').is_file())
        self.assertIn('checkout updated to FETCH_HEAD', result.stderr)

    def test_dirty_checkout_is_not_reset_after_a_successful_fetch(self) -> None:
        first = self._run('claude-code')
        self.assertEqual(first.returncode, 0, first.stderr)
        self._push_new_commit()
        readme = self.src / 'README.md'
        readme.write_text('LOCAL EDIT\n', encoding='utf-8')

        result = self._run('claude-code')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(readme.read_text(encoding='utf-8'), 'LOCAL EDIT\n')
        self.assertFalse((self.src / 'NEW.md').exists())
        self.assertIn('checkout has local changes; not resetting it', result.stderr)

    def test_unrelated_git_repo_is_refused_without_changes(self) -> None:
        unrelated = self.tmp / 'unrelated'
        unrelated.mkdir()
        git(['init', '-q'], unrelated)
        git(['config', 'user.email', 'test@example.invalid'], unrelated)
        git(['config', 'user.name', 'Test'], unrelated)
        (unrelated / 'keep.txt').write_text('keep me\n', encoding='utf-8')
        git(['add', '.'], unrelated)
        git(['commit', '-q', '-m', 'unrelated'], unrelated)
        head = git(['rev-parse', 'HEAD'], unrelated).stdout.strip()

        result = self._run('claude-code', SEAMEM_SRC=str(unrelated))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('is not a SeaMem checkout', result.stderr)
        self.assertNotIn('STUB_INSTALL', result.stdout)
        self.assertEqual(git(['rev-parse', 'HEAD'], unrelated).stdout.strip(), head)
        self.assertEqual((unrelated / 'keep.txt').read_text(encoding='utf-8'), 'keep me\n')
        self.assertFalse(any(row.name.startswith('unrelated.bak')
                             for row in self.tmp.iterdir()))

    def test_tarball_url_with_spaces_is_passed_as_one_argument(self) -> None:
        archive = self._archive('spaced archive.tar.gz')
        bindir, log = self._fake_curl(archive)
        url = f'file://{self.tmp}/download dir/spaced archive.tar.gz'
        result = self._run('claude-code',
                           PATH=f'{bindir}:{os.environ.get("PATH", "")}',
                           SEAMEM_REPO='file:///nonexistent/repo.git',
                           SEAMEM_TARBALL_URL=url)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('STUB_INSTALL', result.stdout)
        self.assertIn(f'<{url}>', log.read_text(encoding='utf-8').splitlines())

    def test_newline_separated_tarball_urls_are_all_tried(self) -> None:
        archive = self._archive('fallback archive.tar.gz')
        bindir, log = self._fake_curl(archive)
        first = 'file:///nonexistent/bad-one.tar.gz'
        second = 'file:///nonexistent/second archive.tar.gz'
        result = self._run('claude-code',
                           PATH=f'{bindir}:{os.environ.get("PATH", "")}',
                           SEAMEM_REPO='file:///nonexistent/repo.git',
                           SEAMEM_TARBALL_URL=f'{first}\n{second}')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('STUB_INSTALL', result.stdout)
        lines = log.read_text(encoding='utf-8').splitlines()
        self.assertIn(f'<{first}>', lines)
        self.assertIn(f'<{second}>', lines)

    def test_usage_error_for_unknown_harness(self) -> None:
        result = self._run('not-a-harness')
        self.assertEqual(result.returncode, 2)
        self.assertIn('usage:', result.stderr)


if __name__ == '__main__':
    unittest.main()
