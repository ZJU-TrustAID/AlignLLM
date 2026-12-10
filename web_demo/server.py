"""Standalone Alignment demo; reuse the existing console server."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'docs/server.py'), run_name='__main__')
