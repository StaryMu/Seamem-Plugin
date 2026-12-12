"""Textual guardrails for plugin/get.ps1 (no PowerShell runtime on macOS).

The shallow-clone update path is the release blocker: ``merge --ff-only``
aborts on a depth-1 clone, so get.ps1 must fetch and then reset only a clean
worktree, exactly like get.sh. These assertions pin that text until a Windows
smoke test can execute it.
"""
from __future__ import annotations

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
GET_PS1 = ROOT / 'get.ps1'


class GetPs1TextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = GET_PS1.read_text(encoding='utf-8')

    def test_shallow_clone_advances_with_reset_not_merge(self) -> None:
        self.assertIn("@('-C', $Src, 'fetch', '--depth', '1', 'origin')", self.text)
        self.assertIn("@('-C', $Src, 'reset', '--hard', 'FETCH_HEAD')", self.text)
        self.assertNotIn("@('-C', $Src, 'merge'", self.text)
        self.assertIn('status --porcelain --untracked-files=no', self.text)

    def test_dirty_checkout_is_not_reset(self) -> None:
        self.assertIn('checkout has local changes; not resetting it', self.text)
        self.assertIn('SEAMEM_SKIP_UPDATE', self.text)

    def test_unrelated_git_repo_is_refused(self) -> None:
        self.assertIn('is not a SeaMem checkout', self.text)
        self.assertIn('plugin\\install.ps1', self.text)
        self.assertIn('exit 1', self.text)

    def test_git_commands_are_bounded(self) -> None:
        self.assertIn('function Invoke-ProcessBounded', self.text)
        self.assertIn('WaitForExit', self.text)
        self.assertIn('SEAMEM_GIT_FETCH_TIMEOUT', self.text)
        self.assertIn('SEAMEM_GIT_CLONE_TIMEOUT', self.text)
        self.assertIn('SEAMEM_OFFLINE', self.text)
        self.assertIn('SEAMEM_SKIP_UPDATE', self.text)

    def test_archive_fallback_uses_expand_archive(self) -> None:
        self.assertIn('Expand-Archive', self.text)
        self.assertIn('SEAMEM_TARBALL_URL', self.text)
        self.assertIn('codeload.github.com/StaryMu/Seamem-Plugin/zip', self.text)


if __name__ == '__main__':
    unittest.main()
