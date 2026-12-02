#!/usr/bin/env python3
"""Compile the current manuscript with an installed XeLaTeX and Biber."""
from pathlib import Path
import subprocess
import sys

project = Path(__file__).resolve().parents[2]
for name in ('main', 'supplement'):
    for command in (
        ['xelatex', '-halt-on-error', '-interaction=nonstopmode', name + '.tex'],
        ['biber', name],
        ['xelatex', '-halt-on-error', '-interaction=nonstopmode', name + '.tex'],
        ['xelatex', '-halt-on-error', '-interaction=nonstopmode', name + '.tex'],
    ):
        subprocess.run(command, cwd=project / name, check=True)
sys.path.insert(0, str(project / 'figure_update'))
from rebuild_merged_pdf import merge
print(merge(project))
