#!/usr/bin/env python3
"""Empirical / wet-lab verification track: schema, compatibility, build, UI hooks."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import build_community as bc  # noqa: E402
import submission_lib as sl  # noqa: E402

SCHEMA = sl.load_schema("submission.schema.json")
PID = "HLTH-20770"
PRED_HANDLE = "wltestalice"
LAB_HANDLE = "wltestlab"
APP = ROOT / "web" / "assets" / "app.js"
CSS = ROOT / "web" / "assets" / "styles.css"
PROBLEMS_HTML = ROOT / "web" / "problems" / "index.html"


def _card(**overrides) -> dict:
    card = {
        "prediction": "A 14-day pulse of compound X raises OPC differentiation at least two-fold versus vehicle in chronic MS lesion-mimic cultures.",
        "falsification_criterion": "If MBP-positive OPC counts at day 14 are not significantly higher than vehicle (p >= 0.05 or fold-change < 1.2), the prediction is refuted.",
        "minimal_protocol": "Primary human OPCs in a chronic-lesion-mimic culture; quantify MBP+ cells at day 14 against a vehicle control, n>=3 wells.",
    }
    card.update(overrides)
    return card


def _base(ctype: str, handle: str, **extra) -> dict:
    d = {
        "schema_version": "1.0",
        "problem_id": PID,
        "contribution_type": ctype,
        "github_handle": handle,
        "models_or_engines": ["human"],
        "summary": "Temporary unit-test submission for the empirical wet-lab track.",
        "date": "2026-11-30",
    }
    d.update(extra)
    return d


def _prediction(**extra) -> dict:
    return _base("wet_lab_prediction", PRED_HANDLE, prediction_card=_card(), **extra)


def _confirmation(ref: str = f"{PID}/{PRED_HANDLE}-opc-prediction", **extra) -> dict:
    conf = {
        "outcome": "confirmed",
        "evidence_doi": "10.5281/zenodo.24686487",
        "lab_or_authors": "Example Lab",
        "prediction_ref": ref,
    }
    conf.update(extra.pop("lab_confirmation", {})) if False else None
    if "lab_confirmation" in extra:
        conf.update(extra.pop("lab_confirmation"))
    return _base("lab_confirmation", LAB_HANDLE, lab_confirmation=conf, **extra)


def _result(path: str, data: dict) -> sl.Result:
    r = sl.Result(path=path)
    r.ok = True
    r.data = data
    return r


def _schema_ok(data: dict) -> list[str]:
    return sl.validate_schema(data, SCHEMA)


class SchemaValidationTests(unittest.TestCase):
    def test_valid_prediction_card_passes(self) -> None:
        self.assertEqual(_schema_ok(_prediction()), [])

    def test_valid_lab_confirmation_with_doi_passes(self) -> None:
        self.assertEqual(_schema_ok(_confirmation()), [])

    def test_valid_lab_confirmation_with_url_only_passes(self) -> None:
        data = _confirmation()
        del data["lab_confirmation"]["evidence_doi"]
        data["lab_confirmation"]["evidence_url"] = "https://doi.org/10.5281/zenodo.24686487"
        self.assertEqual(_schema_ok(data), [])

    def test_prediction_missing_card_fails(self) -> None:
        data = _prediction()
        del data["prediction_card"]
        errs = _schema_ok(data)
        self.assertTrue(any("prediction_card" in e or "missing required" in e for e in errs), errs)

    def test_prediction_missing_field_fails(self) -> None:
        data = _prediction()
        del data["prediction_card"]["falsification_criterion"]
        errs = _schema_ok(data)
        self.assertTrue(any("falsification_criterion" in e for e in errs), errs)

    def test_prediction_too_short_fails(self) -> None:
        data = _prediction()
        data["prediction_card"]["prediction"] = "too short"
        errs = _schema_ok(data)
        self.assertTrue(any("shorter" in e or "minLength" in e or "prediction" in e for e in errs), errs)

    def test_unknown_card_field_fails(self) -> None:
        data = _prediction()
        data["prediction_card"]["secret"] = "nope"
        errs = _schema_ok(data)
        self.assertTrue(any("unknown field" in e for e in errs), errs)

    def test_confirmation_missing_evidence_fails(self) -> None:
        data = _confirmation()
        del data["lab_confirmation"]["evidence_doi"]
        errs = _schema_ok(data)
        self.assertTrue(errs, "expected evidence_doi or evidence_url to be required")

    def test_confirmation_invalid_outcome_fails(self) -> None:
        data = _confirmation()
        data["lab_confirmation"]["outcome"] = "solved"
        errs = _schema_ok(data)
        self.assertTrue(any("outcome" in e or "must be one of" in e for e in errs), errs)

    def test_confirmation_invalid_doi_fails(self) -> None:
        data = _confirmation()
        data["lab_confirmation"]["evidence_doi"] = "not-a-doi"
        errs = _schema_ok(data)
        self.assertTrue(any("evidence_doi" in e or "does not match" in e for e in errs), errs)

    def test_confirmation_missing_prediction_ref_fails(self) -> None:
        data = _confirmation()
        del data["lab_confirmation"]["prediction_ref"]
        errs = _schema_ok(data)
        self.assertTrue(any("prediction_ref" in e for e in errs), errs)

    def test_existing_types_unchanged_and_optional_card_allowed(self) -> None:
        audit = {
            "schema_version": "1.0",
            "problem_id": "CS-0001",
            "contribution_type": "spec_audit",
            "github_handle": "alice",
            "models_or_engines": ["human"],
            "summary": "A valid existing-style spec audit still passes the extended schema.",
            "date": "2026-11-30",
            "spec_issue": {
                "loophole": "The bound is not pinned to a specific norm, so a weaker metric could pass.",
                "proposed_fix": "Require the operator norm used in the original statement and reject substitutes.",
            },
        }
        self.assertEqual(_schema_ok(audit), [])
        audit["prediction_card"] = _card()
        self.assertEqual(_schema_ok(audit), [], "optional prediction_card on older types must stay additive")

    def test_all_existing_submissions_still_validate(self) -> None:
        """Backwards compatibility: every merged solutions file must still pass the schema."""
        failed: list[str] = []
        checked = 0
        for path in sl.all_submission_files():
            if path.parent.parent.name != "solutions":
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            checked += 1
            errs = sl.validate_schema(data, SCHEMA)
            if errs:
                failed.append(f"{sl.rel(path)}: {errs[:3]}")
        self.assertGreater(checked, 50)
        self.assertEqual(failed, [])


class CheckSubmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.paths: list[Path] = []
        self.dirs: list[Path] = []

    def tearDown(self) -> None:
        for p in self.paths:
            p.unlink(missing_ok=True)
        for d in sorted(self.dirs, key=lambda x: len(x.parts), reverse=True):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()

    def _write(self, handle_slug: str, data: dict) -> Path:
        path = sl.SOLUTIONS_DIR / data["problem_id"] / f"{handle_slug}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.paths.append(path)
        self.dirs.append(path.parent)
        return path

    def test_valid_prediction_is_accepted_and_needs_review(self) -> None:
        path = self._write(f"{PRED_HANDLE}-opc-prediction", _prediction())
        res = sl.check_submission(path, lambda _pid: None)
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.contribution_type, "wet_lab_prediction")
        self.assertTrue(any("not a formal solution" in h.lower() or "never mark" in h.lower() for h in res.human_review), res.human_review)
        self.assertIsNone(res.verifier_report)

    def test_confirmation_requires_existing_prediction(self) -> None:
        path = self._write(f"{LAB_HANDLE}-confirm", _confirmation())
        res = sl.check_submission(path, lambda _pid: None)
        self.assertFalse(res.ok)
        self.assertTrue(any("not found" in e for e in res.errors), res.errors)

    def test_confirmation_rejects_non_prediction_ref(self) -> None:
        audit = {
            "schema_version": "1.0",
            "problem_id": PID,
            "contribution_type": "spec_audit",
            "github_handle": PRED_HANDLE,
            "models_or_engines": ["human"],
            "summary": "Temporary audit used only as a wrong prediction_ref target.",
            "date": "2026-11-30",
            "spec_issue": {
                "loophole": "The current wording lets a computational screen count as a cure.",
                "proposed_fix": "Require a wet-lab confirmation before any solved claim on this problem.",
            },
        }
        self._write(f"{PRED_HANDLE}-wrong-ref", audit)
        path = self._write(f"{LAB_HANDLE}-confirm", _confirmation(ref=f"{PID}/{PRED_HANDLE}-wrong-ref"))
        res = sl.check_submission(path, lambda _pid: None)
        self.assertFalse(res.ok)
        self.assertTrue(any("wet_lab_prediction" in e for e in res.errors), res.errors)

    def test_confirmation_accepts_matching_prediction(self) -> None:
        self._write(f"{PRED_HANDLE}-opc-prediction", _prediction())
        path = self._write(f"{LAB_HANDLE}-confirm", _confirmation())
        res = sl.check_submission(path, lambda _pid: None)
        self.assertTrue(res.ok, res.errors)
        self.assertTrue(any("co-credited" in h.lower() or "does not change" in h.lower() for h in res.human_review), res.human_review)

    def test_confirmation_rejects_other_problem_ref(self) -> None:
        self._write(f"{PRED_HANDLE}-opc-prediction", _prediction())
        data = _confirmation(ref="BIO-0005/someone-other")
        path = self._write(f"{LAB_HANDLE}-other-pid", data)
        res = sl.check_submission(path, lambda _pid: None)
        self.assertFalse(res.ok)
        self.assertTrue(any("must refer" in e or "not found" in e for e in res.errors), res.errors)


class CommunityBuildTests(unittest.TestCase):
    def test_points_and_credit_helpers(self) -> None:
        self.assertEqual(sl.points_for({"contribution_type": "wet_lab_prediction"}), 80)
        self.assertEqual(sl.points_for({"contribution_type": "lab_confirmation"}), 150)
        self.assertEqual(
            sl.confirmation_credit("alice", "confirmed", "Example Lab"),
            "Predicted by alice · Confirmed by Example Lab",
        )
        self.assertEqual(
            sl.confirmation_credit("alice", "refuted", "Example Lab"),
            "Predicted by alice · Refuted by Example Lab",
        )

    def test_status_progression_and_co_credit(self) -> None:
        pred = _prediction()
        conf = _confirmation()
        rows = [
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/{LAB_HANDLE}-confirm.json", conf),
        ]
        track = bc.empirical_track(rows)
        self.assertEqual(track["counts"]["predictions"], 1)
        self.assertEqual(track["counts"]["confirmations"], 1)
        self.assertEqual(track["counts"]["experimentally_confirmed"], 1)
        self.assertEqual(track["counts"]["wet_lab_ready"], 0)
        problem = track["problems"][0]
        self.assertEqual(problem["problem_id"], PID)
        self.assertEqual(problem["empirical_status"], "experimentally_confirmed")
        self.assertEqual(track["confirmations"][0]["credit"], "Predicted by wltestalice · Confirmed by Example Lab")
        self.assertEqual(track["predictions"][0]["confirmations"][0]["outcome"], "confirmed")

    def test_prediction_alone_is_wet_lab_ready(self) -> None:
        track = bc.empirical_track([
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", _prediction()),
        ])
        self.assertEqual(track["problems"][0]["empirical_status"], "wet_lab_ready")
        self.assertEqual(track["counts"]["wet_lab_ready"], 1)
        self.assertEqual(track["counts"]["experimentally_confirmed"], 0)

    def test_refuted_then_confirmed_prefers_confirmed(self) -> None:
        pred = _prediction()
        refuted = _confirmation()
        refuted["lab_confirmation"]["outcome"] = "refuted"
        refuted["github_handle"] = "wltestref"
        confirmed = _confirmation()
        confirmed["github_handle"] = "wltestok"
        rows = [
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/wltestref-no.json", refuted),
            _result(f"submissions/solutions/{PID}/wltestok-yes.json", confirmed),
        ]
        track = bc.empirical_track(rows)
        self.assertEqual(track["problems"][0]["empirical_status"], "experimentally_confirmed")

    def test_refutation_without_confirmation(self) -> None:
        pred = _prediction()
        refuted = _confirmation()
        refuted["lab_confirmation"]["outcome"] = "refuted"
        track = bc.empirical_track([
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/{LAB_HANDLE}-no.json", refuted),
        ])
        self.assertEqual(track["problems"][0]["empirical_status"], "experimentally_refuted")

    def test_partial_confirmation_stays_wet_lab_ready(self) -> None:
        pred = _prediction()
        partial = _confirmation()
        partial["lab_confirmation"]["outcome"] = "partially_confirmed"
        track = bc.empirical_track([
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/{LAB_HANDLE}-partial.json", partial),
        ])
        self.assertEqual(track["problems"][0]["empirical_status"], "wet_lab_ready")

    def test_empirical_computational_candidate_not_on_formal_problems(self) -> None:
        formal = _result("submissions/solutions/CS-0001/bob-rank.json", {
            "schema_version": "1.0", "problem_id": "CS-0001", "contribution_type": "solution",
            "github_handle": "bob", "models_or_engines": ["lean4"], "summary": "A formal solution must not enter the wet-lab track.",
            "date": "2026-11-30",
        })
        empirical = _result("submissions/solutions/PHARM-0001/bob-screen.json", {
            "schema_version": "1.0", "problem_id": "PHARM-0001", "contribution_type": "milestone",
            "github_handle": "bob", "models_or_engines": ["rdkit"], "summary": "An in-silico screen on a hybrid-lab problem.",
            "date": "2026-11-30", "milestone_id": "PHARM-0001.M1",
        })
        # PHARM-0001 may or may not have M1; empirical_track does not check milestone ids.
        track = bc.empirical_track([formal, empirical])
        ids = {p["problem_id"]: p["empirical_status"] for p in track["problems"]}
        self.assertNotIn("CS-0001", ids)
        if sl.is_empirical_problem(sl.catalog().get("PHARM-0001")):
            self.assertEqual(ids.get("PHARM-0001"), "computational_candidates")

    def test_progress_summary_does_not_count_lab_work_as_solved(self) -> None:
        pred = _prediction()
        conf = _confirmation()
        rows = [
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/{LAB_HANDLE}-confirm.json", conf),
        ]
        progress = bc.progress_summary(rows, [])
        self.assertEqual(progress["solved"], 0)
        self.assertEqual(progress["verified_solutions"], 0)
        self.assertGreaterEqual(progress["in_progress"], 1)
        self.assertEqual(progress["wet_lab_predictions"], 1)
        self.assertEqual(progress["lab_confirmations"], 1)
        self.assertIn("never count as formally solved", progress["definitions"]["solved"])

    def test_verified_showcase_excludes_empirical_types(self) -> None:
        pred = _prediction()
        conf = _confirmation()
        rows = [
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/{LAB_HANDLE}-confirm.json", conf),
        ]
        feed = bc.verified_showcase(rows)
        self.assertEqual(feed["entries"], [])
        self.assertEqual(feed["counts"]["total"], 0)

    def test_contributor_entries_include_new_types_and_points(self) -> None:
        signer = bc.Signer()
        pred = _prediction()
        conf = _confirmation()
        # same handle on both so badge/points are easy to check
        conf["github_handle"] = PRED_HANDLE
        rows = [
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-opc-prediction.json", pred),
            _result(f"submissions/solutions/{PID}/{PRED_HANDLE}-lab-note.json", conf),
        ]
        people = bc.contributor_entries(rows, signer)
        self.assertEqual(len(people), 1)
        person = people[0]
        self.assertEqual(person["points"], 80 + 150)
        self.assertEqual(person["wet_lab_predictions"], 1)
        self.assertEqual(person["lab_confirmations"], 1)
        self.assertEqual(person["solved_count"], 0)
        self.assertIn(person["badge"], {"Prediction Author", "Lab Confirmer"})


class CliAndUiHookTests(unittest.TestCase):
    def test_cli_help_documents_new_types(self) -> None:
        import subprocess
        help_text = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "unsolved.py"), "submit", "--help"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
        self.assertIn("wet_lab_prediction", help_text)
        self.assertIn("lab_confirmation", help_text)
        self.assertIn("--prediction", help_text)
        self.assertIn("--falsification", help_text)
        self.assertIn("--protocol", help_text)
        self.assertIn("--prediction-ref", help_text)
        self.assertIn("--lab-or-authors", help_text)

    def test_submit_init_writes_valid_prediction(self) -> None:
        import subprocess
        slug = "wl-cli-prediction"
        path = sl.SOLUTIONS_DIR / PID / f"{PRED_HANDLE}-{slug}.json"
        try:
            r = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "unsolved.py"), "submit-init", PID,
                 "--type", "wet_lab_prediction", "--handle", PRED_HANDLE, "--model", "human",
                 "--summary", "CLI test of a structured testable prediction card.",
                 "--prediction", _card()["prediction"],
                 "--falsification", _card()["falsification_criterion"],
                 "--protocol", _card()["minimal_protocol"],
                 "--slug", slug, "--force"],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["contribution_type"], "wet_lab_prediction")
            self.assertEqual(_schema_ok(data), [])
        finally:
            path.unlink(missing_ok=True)

    def test_ui_hooks_present(self) -> None:
        app = APP.read_text(encoding="utf-8")
        html = PROBLEMS_HTML.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")
        for needle in (
            "Ready for Wet Lab",
            "renderEmpiricalBar",
            "renderPredictionCards",
            "empiricalBadge",
            "empirical_track.json",
            "Testable Prediction Card",
            "Falsification criterion",
            "Minimal protocol",
            "renderWetLabHow",
            "id=\"wet-lab\"",
            "state.empirical",
            "EMPIRICAL_HASH",
        ):
            self.assertIn(needle, app, needle)
        self.assertIn('id="empirical-bar"', html)
        for needle in (".wl-badge", ".wl-card", ".empirical-bar", ".wl-wet_lab_ready"):
            self.assertIn(needle, css, needle)

    def _assert_valid_empirical_feed(self, payload: dict) -> None:
        self.assertIsInstance(payload, dict)
        for key in ("updated_at", "note", "counts", "problems", "predictions", "confirmations"):
            self.assertIn(key, payload)
        counts = payload["counts"]
        self.assertNotIn("solved", counts)
        self.assertIn("never marks an empirical problem solved", payload["note"])
        self.assertEqual(counts["predictions"], len(payload["predictions"]))
        self.assertEqual(counts["confirmations"], len(payload["confirmations"]))
        self.assertEqual(counts["problems_in_track"], len(payload["problems"]))
        allowed_statuses = set(sl.EMPIRICAL_STATUSES) - {"open"}
        status_totals: dict[str, int] = {}
        for prob in payload["problems"]:
            st = prob["empirical_status"]
            self.assertIn(st, allowed_statuses, prob)
            self.assertNotEqual(st, "solved")
            status_totals[st] = status_totals.get(st, 0) + 1
        for st in allowed_statuses:
            self.assertEqual(counts.get(st, 0), status_totals.get(st, 0), st)

    def _regenerate_empirical_feed(self) -> dict:
        rows = []
        for src in sl.all_submission_files():
            try:
                data = json.loads(src.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                r = sl.Result(path=sl.rel(src))
                r.ok = True
                r.data = data
                rows.append(r)
        return bc.empirical_track(rows)

    def test_committed_feed_is_valid_and_excludes_formal_solved_semantics(self) -> None:
        """Committed empirical_track.json must stay valid, but may lag new submissions.

        Contributor PRs may only add files under submissions/, and deploy.yml rebuilds
        web/data/empirical_track.json at deploy time without committing it back to main.
        Validate both the committed snapshot and the freshly regenerated feed (strictly
        excluding formal 'solved' semantics), and require the committed snapshot to remain
        a subset of the regenerated feed.
        """
        path = ROOT / "web" / "data" / "empirical_track.json"
        self.assertTrue(path.is_file())
        committed = json.loads(path.read_text(encoding="utf-8"))
        generated = self._regenerate_empirical_feed()
        self._assert_valid_empirical_feed(committed)
        self._assert_valid_empirical_feed(generated)

        for key in ("predictions", "confirmations", "problems_in_track"):
            self.assertLessEqual(committed["counts"][key], generated["counts"][key], key)
        gen_pred_ids = {p["id"] for p in generated["predictions"]}
        gen_conf_ids = {c["id"] for c in generated["confirmations"]}
        for pred in committed["predictions"]:
            self.assertIn(pred["id"], gen_pred_ids)
        for conf in committed["confirmations"]:
            self.assertIn(conf["id"], gen_conf_ids)

    def test_new_wet_lab_prediction_does_not_require_feed_refresh(self) -> None:
        """Adding a wet_lab_prediction submission PR must not fail the empirical-track test."""
        pid = "BIO-0001"
        problem_dir = ROOT / "submissions" / "solutions" / pid
        created_dir = not problem_dir.exists()
        slug = "ci-wetlab-pr-probe"
        sub_path = problem_dir / f"{slug}.json"
        self.assertFalse(sub_path.exists(), "temporary wet-lab fixture path must be free")
        committed = json.loads((ROOT / "web" / "data" / "empirical_track.json").read_text(encoding="utf-8"))
        try:
            problem_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": "1.0",
                "problem_id": pid,
                "contribution_type": "wet_lab_prediction",
                "github_handle": "ci-wetlab-probe",
                "models_or_engines": ["test"],
                "summary": "Temporary wet-lab prediction fixture to verify PRs need not touch web/data/empirical_track.json.",
                "date": "2026-11-30",
                "prediction_card": _card(),
            }
            sub_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            # Must pass even though web/data/empirical_track.json was not edited.
            self.test_committed_feed_is_valid_and_excludes_formal_solved_semantics()
            before = self._regenerate_empirical_feed()
            # Re-check relative to pre-probe regenerated feed so PRs adding wet_lab_prediction pass.
            sub_path.unlink(missing_ok=True)
            before = self._regenerate_empirical_feed()
            sub_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            generated = self._regenerate_empirical_feed()
            self.assertEqual(generated["counts"]["predictions"], before["counts"]["predictions"] + 1)
            self.assertGreaterEqual(generated["counts"]["predictions"], committed["counts"]["predictions"] + 1)
            self.assertNotIn("solved", generated["counts"])
            self.assertTrue(
                any(p["id"] == f"{pid}/{slug}" for p in generated["predictions"]),
                "new wet-lab prediction must appear in regenerated feed",
            )
        finally:
            sub_path.unlink(missing_ok=True)
            if created_dir and problem_dir.exists() and not any(problem_dir.iterdir()):
                problem_dir.rmdir()


if __name__ == "__main__":
    unittest.main()
