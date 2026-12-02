#!/usr/bin/env python3
"""Compatibility entry point for the current five-supplement figure layout."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[2]/'rebuild_current.py'),run_name='__main__')
