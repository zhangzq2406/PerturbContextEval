#!/usr/bin/env python3
"""Run the two approved diagnostics sequentially; preserve partial failures."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from importlib import metadata
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.outdir.resolve()
    if not root.is_dir() or out.exists() or not out.is_relative_to(root / "deep_analysis"):
        parser.error("project root must exist; output must be NEW and under project deep_analysis")
    packages = {name: metadata.version(name) for name in ("numpy", "pandas", "scipy")}
    out.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parent
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    write_json(out / "RUN_STARTED.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.executable, packages=packages, project_root=str(root),
        experiments=["OP3_source_only_shrinkage", "sciPlex_context_interaction"],
        original_inputs_read_only=True, synthetic_tests_are_not_real_results=True))
    statuses = []
    for name, script in [("01_OP3_shrinkage", "op3_shrinkage.py"), ("02_context_interaction", "context_interaction.py")]:
        print("START", name, flush=True)
        log = out / (name + ".log")
        with log.open("x", encoding="utf-8") as handle:
            result = subprocess.run([sys.executable, "-u", str(code / script), "--project-root", str(root),
                "--outdir", str(out / name)], env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
        success = (out / name / "SUCCESS.json").is_file() and result.returncode == 0
        statuses.append(dict(experiment=name, returncode=result.returncode, success=success, log=str(log)))
        print("END", name, "PASS" if success else "FAILED", flush=True)
    lines = ["PerturbContextAlign 两组缓存实验", "运行目录=" + str(out),
             "正式结果来自本次本地缓存；打包前的合成测试不代替真实运行。"]
    for status in statuses:
        name = status["experiment"]
        lines.append("\n[" + name + "] " + ("PASS" if status["success"] else "FAILED"))
        summary = out / name / "SUMMARY_CN.txt"
        failure = out / name / "FAILED.json"
        if summary.is_file():
            lines.append(summary.read_text(encoding="utf-8").strip())
        elif failure.is_file():
            error = json.loads(failure.read_text(encoding="utf-8"))
            lines.append(error.get("error_type", "Error") + ": " + error.get("message", ""))
        else:
            lines.append("请检查日志：" + status["log"])
    lines.append("\n可回传 SUMMARY_CN.txt；需要源表复核/后续组图时回传 small_results.zip。原始NPZ未装入结果包。")
    (out / "SUMMARY_CN.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "RUN_COMPLETE.json", dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        success=all(s["success"] for s in statuses), experiments=statuses,
        note="A failure in one experiment does not discard the other; inspect FAILED.json and logs."))
    # TSV/JSON summaries, diagnostics and provenance only; never cached arrays or model weights.
    selected = sorted(path for path in out.rglob("*") if path.is_file()
                      and path.suffix in {".tsv", ".json", ".txt", ".log"})
    digest = {}
    with zipfile.ZipFile(out / "small_results.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in selected:
            relative = str(path.relative_to(out))
            digest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            bundle.write(path, relative)
        for path in sorted(code.glob("*.py")):
            if not path.name.startswith("test_"):
                bundle.write(path, "used_code/" + path.name)
        bundle.writestr("RESULT_SHA256.json", json.dumps(digest, ensure_ascii=False, indent=2) + "\n")
    print("\n".join(lines), flush=True)
    print("RESULT_BUNDLE=" + str(out / "small_results.zip"), flush=True)
    return 0 if all(s["success"] for s in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
