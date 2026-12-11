"""Resolve repository paths, refusing traversal and links."""
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def checked(path):
    path = Path(path)
    if '..' in path.parts:
        raise ValueError('Parent traversal is outside this audit')
    if not path.is_absolute():
        path = REPO / path
    path = Path(path.absolute())
    relative = path.relative_to(REPO)
    if any(part.lower() in ('recovery', 'processed_data') for part in relative.parts):
        raise ValueError('Protected source path')
    current = REPO
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or (current.exists() and
                getattr(current.stat(follow_symlinks=False), 'st_file_attributes', 0) & 0x400):
            raise ValueError('Reparse points are outside this audit')
    return path
