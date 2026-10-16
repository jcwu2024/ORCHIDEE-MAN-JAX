"""Compact artifact/identity acceptance; reuse completed mechanism tests."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DOCS = [ROOT / "docs/research/global_throughput" / name for name in
        ("CPU48_STARTUP_FIX.md", "README.md", "SERVER_BENCHMARK.md", "SUPERVISOR_HANDOFF.md", "NEW_PROJECT_PROMPT.md")]
OLD_REFS = {"codex/global-cpu48-independent-20261016": "2b44546da83ebdda11c2f0071744b22e14d028d3",
            "codex/global-cpu-scalar-pool-v3": "bae03d9ef78726f00987737cdc58eac705a922ae",
            "codex/global-cpu-physical-binding-v1": "766423b7762ee9ad42ea2bdc9cadb6d805c9ec47",
            "codex/global-cpu-physical-binding-v2": "e5d4d858a7fa760b2739da47489f01222bead021"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args, binary=False, cwd=ROOT):
    value = subprocess.check_output(["git", *args], cwd=cwd)
    return value if binary else value.decode().strip()


def main():
    pin = json.loads((OUT / "execution-code-pin.json").read_text(encoding="utf-8"))
    commit = pin["execution_pin"]
    assert git("branch", "--show-current") == "research/global-throughput"
    assert git("rev-parse", "HEAD") == pin["research_source_HEAD"]
    assert git("rev-parse", "HEAD:jax_orchidee") == pin["research_science_tree"]
    assert git("rev-parse", f"{commit}:jax_orchidee") == pin["execution_science_tree"]
    assert git("rev-parse", f"{commit}:configs") == git("rev-parse", "HEAD:configs") == pin["configs_tree"]
    assert git("rev-parse", f"{commit}^") == pin["old_execution_pin_unchanged"]
    assert git("rev-parse", "refs/heads/" + pin["execution_ref"]) == commit
    assert not git("status", "--porcelain", "--untracked-files=all", cwd=pin["local_clone"])
    for name, value in OLD_REFS.items():
        assert git("rev-parse", "refs/heads/" + name) == value
    for path, value in pin["source_blob_sha256"].items():
        assert sha(ROOT / path) == value
        assert hashlib.sha256(git("show", f"{commit}:{path}", binary=True)).hexdigest() == value
    old_ledger = "outputs/research/global_throughput/cpu48-execution-20261016/authorization-ledger.json"
    assert (ROOT / old_ledger).read_bytes() == git("show", f"2813abc9db1cf46043a4fea3c79277783f20a6a6:{old_ledger}", binary=True)
    ledger = json.loads((ROOT / old_ledger).read_text(encoding="utf-8"))
    assert ledger["submission_count"] == 1 and ledger["remaining"] == 0
    assert sha(OUT / "scalar-admission.json") == pin["scalar_admission"]["sha256"]
    admission = json.loads((OUT / "scalar-admission.json").read_text(encoding="utf-8"))
    assert admission["candidate_identity"]["execution_commit"] == commit
    assert admission["candidate_identity"]["execution_code_dir"] == pin["remote_checkout_proposed_only"]
    assert admission["candidate_identity"]["job_id"] is None and admission["scientific_acceptance"] is False
    assert sha(OUT / "PROPOSED_CPU48_STARTUP_FIXED.sh") == pin["proposal_sha256"]
    reports = {}
    fixture_dir = ROOT / "outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204"
    for platform in ("local", "remote"):
        report = json.loads((OUT / f"launcher-{platform}.json").read_text())
        assert report["passed"] and not report["JAX_imported"]
        assert report["launcher_sha256"] == sha(ROOT / "scripts/hpc/slurm_global_cpu48_independent.sh")
        assert report["test_sha256"] == sha(ROOT / "tests/unit/test_global_cpu48_startup.py")
        assert all(sha(fixture_dir / name) == value for name, value in report["fixture_sha256"].items())
        assert all(case["exit_code"] == case["expected_exit"] and case["srun_count"] == int(case["expected_source"] is not None)
                   for case in report["cases"])
        reports[platform] = {"case_count": report["case_count"], "runtime": report["runtime_versions"],
                             "all_saved_exit_and_dispatch_checks": "PASS", "detailed_case_evidence": f"launcher-{platform}.json"}
    assert reports["remote"]["runtime"]["git"] == "git version 1.8.3.1"
    assert "4.2.46" in reports["remote"]["runtime"]["bash"]
    mechanisms = json.loads((OUT / "entry-mechanism-report.json").read_text())
    assert mechanisms["status"] == "passed" and mechanisms["tests"]["total"] == 37
    for name in ("environment-boundary.json", "proposal-expansion.json"):
        assert json.loads((OUT / name).read_text())["status"] == "PASS"
    for path in [*(ROOT / name for name in pin["changed_paths_from_old_pin"] if name.endswith(".py")), *OUT.glob("*.py")]:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for path in OUT.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    git("diff", "--check")
    checked_links = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        assert "CPU48" in text and not any(line.rstrip() != line for line in text.splitlines())
        if doc.name == "CPU48_STARTUP_FIX.md":
            for link in re.findall(r"\]\(([^)]+)\)", text):
                assert (doc.parent / link).exists(), link
                checked_links.append(link)
    record = {"schema": "cpu48-startup-candidate-verification-v1", "status": "PASS",
        "execution_pin": commit, "source_research_commit": pin["research_source_HEAD"],
        "old_ref_identities_preserved": OLD_REFS, "old_ledger_byte_unchanged": True,
        "execution_clone_clean": True, "research_science_tree": pin["research_science_tree"],
        "execution_science_tree": pin["execution_science_tree"], "configs_tree": pin["configs_tree"],
        "admission_sha256": pin["scalar_admission"]["sha256"], "proposal_sha256": pin["proposal_sha256"],
        "launcher_saved_actual_mechanism_evidence": reports, "entry_tests_reused": mechanisms["tests"],
        "wrapper_and_proposal": "saved actual subprocess evidence PASS", "AST_JSON_diff_check": "PASS",
        "checked_new_document_links": checked_links, "scientific_acceptance": False,
        "JAX_imported": "jax" in sys.modules, "no_test_rerun_no_remote_action": True,
        "submission_grant": "none for this candidate; old15916204 CLOSED1/0",
        "remaining_not_reached": ["12node physical/FS admission", "real worker startup/JAX/cache/memory", "2048task numerical/reset/GPU gates", "first/warm model throughput or completed-work cost"]}
    assert not record["JAX_imported"]
    (OUT / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    excluded = {"delivery-receipt.json", "stage-files.txt", "bundle-receipt.json", "bundle-verify.txt"}
    files = [path for path in OUT.iterdir() if path.is_file() and path.name not in excluded and path.suffix != ".bundle"]
    staged = sorted({ROOT / ".gitattributes", *DOCS, *(ROOT / path for path in pin["changed_paths_from_old_pin"]),
                     *files, OUT / "stage-files.txt", OUT / "delivery-receipt.json"})
    (OUT / "stage-files.txt").write_text("".join(str(path.relative_to(ROOT)).replace("\\", "/") + "\n" for path in staged), encoding="utf-8")
    receipt = {"schema": "cpu48-startup-candidate-delivery-v1", "status": "candidate_ready_pending_supervisor_acceptance_no_paid_grant",
        "execution_pin": commit, "source_research_commit": pin["research_source_HEAD"], "file_count": len(staged),
        "files": {str(path.relative_to(ROOT)).replace("\\", "/"): {"bytes": path.stat().st_size, "sha256": sha(path)}
                  for path in staged if path.name != "delivery-receipt.json"},
        "receipt_self_and_final_bundle_delivery_metadata_excluded": True,
        "bundle_rule": "after final docs/evidence commit create and verify full six-ref bundle; no remote deployment/push/submission"}
    (OUT / "delivery-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "execution_pin": commit, "file_count": len(staged), "no_new_submission_grant": True}))


if __name__ == "__main__":
    main()
