"""Daily report timestamps."""
from datetime import datetime


def stamp() -> str:
    return datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
