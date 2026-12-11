"""Code locations relative to this repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / 'bridge'
VENDOR = ROOT / 'vendor'
PROFILES = Path(__file__).parent / 'profiles'
