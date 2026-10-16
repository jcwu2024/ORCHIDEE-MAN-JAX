"""Local compact delivery checks only; never deploy, submit, or import JAX."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PREP = OUT.parent / "cpu48-preparation-20261016"
PIN = "2b44546da83ebdda11c2f0071744b22e14d028d3"
SCIENCE = "75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba"
DOC_NAMES = ["CPU48_EXECUTION_RESULT.md", "CPU48_PREPARATION.md", "README.md",
             "SERVER_BENCHMARK.md", "SUPERVISOR_HANDOFF.md", "NEW_PROJECT_PROMPT.md"]
DOCS = [ROOT / "docs/research/global_throughput" / name for name in DOC_NAMES]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, cwd=ROOT):
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", check=False)
    assert result.returncode == 0, (args, result.returncode, result.stdout, result.stderr)
    return result.stdout.strip()


def main():
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    assert Path(run(["git", "rev-parse", "--show-toplevel"])).resolve() == ROOT
    assert run(["git", "branch", "--show-current"]) == "research/global-throughput"
    research_head = run(["git", "rev-parse", "HEAD"])
    assert research_head == "f0cae91b29c2957bad178b0e4adadc90fa334e0e"
    # This script lives below ignored outputs; select the declared checkout explicitly.
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.find_spec("jax_orchidee")
    assert Path(spec.origin).resolve() == ROOT / "jax_orchidee/__init__.py"
    assert not any(name == "jax" or name.startswith("jax.") for name in sys.modules)
    pin_record = json.loads((PREP / "execution-code-pin.json").read_text(encoding="utf-8"))
    checkout = Path(pin_record["local_checkout"])
    assert run(["git", "rev-parse", "HEAD"], checkout) == PIN
    assert run(["git", "status", "--porcelain"], checkout) == ""
    assert run(["git", "rev-parse", f"{PIN}:jax_orchidee"]) == SCIENCE
    expected_small_hashes = {
        PREP / "PROPOSED_CPU48_INDEPENDENT.sh": "9efd4ac017a892b8392fb060fe11a8e7b769a83796aa54644c03efae3b993775",
        PREP / "scalar-admission.json": "f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5",
        OUT / "git-compat": "f08921665d1feae0800c58c785dee68edfa697a29df759fe6810976cb02bc4f7",
    }
    assert all(sha(path) == expected for path, expected in expected_small_hashes.items())
    ledger = json.loads((OUT / "authorization-ledger.json").read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "terminal-analysis.json").read_text(encoding="utf-8"))
    assert ledger["submission_count"] == analysis["submission_count"] == 1
    assert ledger["remaining"] == analysis["remaining"] == 0
    assert ledger["execution_commit"] == PIN and ledger["terminal_status"] == "FAILED"
    assert analysis["rank_count"] == analysis["worker_count"] == analysis["srun_steps"] == 0
    assert analysis["parent_recorded_process_CPU_seconds"] == "0.263"
    for name, expected in analysis["evidence_sha256"].items():
        assert sha(OUT / "terminal-15916204" / name) == expected, name
    for path in OUT.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    shell_files = sorted([*OUT.glob("*.sh"), OUT / "git-compat"])
    bash = Path("C:/Program Files/Git/bin/bash.exe")
    for path in shell_files:
        run([str(bash), "-n", str(path)])
    json_files = sorted(OUT.rglob("*.json"))
    for path in json_files:
        json.loads(path.read_text(encoding="utf-8"))
    run(["git", "diff", "--check"])
    allowed_tracked = {".gitattributes", *(str(path.relative_to(ROOT)).replace("\\", "/") for path in DOCS)}
    assert set(run(["git", "diff", "--name-only"]).splitlines()) <= allowed_tracked
    assert run(["git", "diff", "--cached", "--name-only"]) == ""
    checked_links = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        assert "15916204" in text and "remaining0" in text
        assert "唯一待审批对象" not in text and "终态收集合同（尚未执行）" not in text
        assert not any(line.rstrip() != line for line in text.splitlines()), doc.name
        # Check links in the two new/rewritten CPU48 documents; other entries retain historical links.
        if doc.name in {"CPU48_EXECUTION_RESULT.md", "CPU48_PREPARATION.md"}:
            for target in re.findall(r"\]\(([^)]+)\)", text):
                if "://" not in target and not target.startswith("#"):
                    assert (doc.parent / target.split("#", 1)[0]).exists(), (doc.name, target)
                    checked_links.append([doc.name, target])
    record = {
        "schema": "cpu48-terminal-local-delivery-verification-v1", "status": "PASS",
        "scope": "saved metadata, small proposal/admission/adapter hashes, source pin, AST, bash-n, JSON, changed docs/links, diff whitespace only",
        "research_HEAD": research_head, "branch": "research/global-throughput",
        "python": sys.executable, "actual_package_path_without_import": spec.origin,
        "package_resolution": "explicit declared checkout first on sys.path; no package imported",
        "JAX_imported": False, "execution_pin": PIN, "execution_checkout_clean": True,
        "science_tree": SCIENCE, "small_hashes": {str(path.relative_to(ROOT)).replace("\\", "/"): value for path, value in expected_small_hashes.items()},
        "raw_metadata_hash_count": len(analysis["evidence_sha256"]),
        "AST_files": [path.name for path in sorted(OUT.glob("*.py"))],
        "bash_n_files": [path.name for path in shell_files], "parsed_JSON_files_before_delivery": len(json_files),
        "checked_document_links": checked_links, "diff_check": "PASS", "staged_files": 0,
        "submission_count": 1, "remaining": 0,
        "no_remote_operations_model_compile_or_broad_tests": True,
        "reused_evidence": "previous terminal-analysis assertions and 28 stdlib preparation checks; not rerun",
    }
    (OUT / "verification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = sorted(path for path in OUT.rglob("*") if path.is_file())
    planned = set(files) | {OUT / "stage-files.txt", OUT / "delivery-receipt.json"}
    stage = sorted([ROOT / ".gitattributes", *DOCS, *planned])
    assert len(stage) == len(set(stage))
    manifest = "".join(str(path.relative_to(ROOT)).replace("\\", "/") + "\n" for path in stage)
    (OUT / "stage-files.txt").write_text(manifest, encoding="utf-8")
    assert not any(path.suffix.lower() in {".bundle", ".pkl", ".npy", ".npz", ".pyc"} for path in stage)
    receipt = {"schema": "cpu48-terminal-delivery-receipt-v1", "status": "READY_FOR_PARENT_REVIEW",
               "job_id": "15916204", "submission_count": 1, "remaining": 0,
               "stage_manifest": str((OUT / "stage-files.txt").relative_to(ROOT)).replace("\\", "/"),
               "stage_file_count": len(stage), "receipt_self_excluded_from_hashes": True,
               "files": {str(path.relative_to(ROOT)).replace("\\", "/"): {"bytes": path.stat().st_size, "sha256": sha(path)}
                         for path in stage if path.name != "delivery-receipt.json"},
               "owner_actions": "local docs and compact records only; no staging/commit/push/bundle or further remote action"}
    (OUT / "delivery-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "stage_file_count": len(stage), "submission_count": 1,
                      "remaining": 0, "execution_pin": PIN, "JAX_imported": False}))


if __name__ == "__main__":
    main()
