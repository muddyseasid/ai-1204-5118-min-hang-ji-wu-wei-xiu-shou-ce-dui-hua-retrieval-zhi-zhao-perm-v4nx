"""Acceptance regression for obsolete-notice / current-version recall isolation.

Issue contract (verified through the live maintenance QA HTTP entry ``POST /api/ask``):

1. Obsolete bulletins keep their risk-warning role and are NOT pre-filtered out of
   recall; they stay in ``pruned_bundle.pruned`` and in the answer-sheet notices.
2. Obsolete hits must not consume truncation capacity: when a query hits an obsolete
   bulletin whose authorized active replacement was squeezed out by ``top_k``, the
   pipeline backfills the authorized current version and the answer cites it.
3. A replacement bulletin id the mechanic is not authorized to read must never
   appear in the user-facing 废止提示 or in the ACL-scoped prune bundle.
4. All five M7 conservation/leak invariants still pass.
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from aviation_rag_guard.server import create_server

AS_OF = "2026-06-15T08:30:00Z"
QUERY = "A320 ATA 29-11-00 绿系统 PTU 歧管止回阀 3082GM 复紧力矩是多少？"

KEY_OBS = "AD-OBS-KEY-001"
AUTH_REP = "AD-CUR-AUTH-2026"
SECRET_OBS = "AD-OBS-SECRET-CHAIN-002"
SECRET_REP = "AD-CUR-SECRET-999"

LOW_PRIV_MECHANIC = {
    "mechanic_id": "M-ACCEPT-01",
    "name": "验收机务",
    "license_categories": ["B1.1"],
    "type_ratings": ["A320"],
    "clearance_level": 2,
    "station_codes": ["PEK"],
    "suspended": False,
    "expiry_utc": "2028-12-31T23:59:59Z",
}


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _obsolete(bulletin_id: str, family: str, text: str) -> dict:
    return {
        "bulletin_id": bulletin_id,
        "doc_family": family,
        "revision_no": 1,
        "title": f"作废旧件 {bulletin_id}",
        "aircraft_type": "A320",
        "ata_chapter": "29-11-00",
        "required_categories": ["B1.1"],
        "min_clearance": 1,
        "allowed_stations": ["PEK"],
        "status": "SUPERSEDED",
        "supersedes_id": None,
        "effective_from": "2024-01-01T00:00:00Z",
        "effective_until": "2026-01-01T00:00:00Z",
        "raw_text": text,
    }


def _current(
    bulletin_id: str,
    family: str,
    supersedes: str,
    text: str,
    *,
    clearance: int = 2,
    categories: list[str] | None = None,
    stations: list[str] | None = None,
) -> dict:
    return {
        "bulletin_id": bulletin_id,
        "doc_family": family,
        "revision_no": 2,
        "title": f"现行件 {bulletin_id}",
        "aircraft_type": "A320",
        "ata_chapter": "29-11-00",
        "required_categories": categories or ["B1.1"],
        "min_clearance": clearance,
        "allowed_stations": stations or ["PEK"],
        "status": "ACTIVE",
        "supersedes_id": supersedes,
        "effective_from": "2026-01-01T00:00:00Z",
        "effective_until": None,
        "raw_text": text,
    }


def _squeeze_corpus() -> list[dict]:
    """Seven high-signal obsolete chunks vs one concise authorized current version."""
    packed = (
        "ATA 29-11-00 旧规程：歧管止回阀 3082GM 歧管止回阀 3082GM 歧管止回阀 3082GM "
        "止回阀 3082GM 复紧力矩 18 N·m，压力开关 4021GM 复位。"
    )
    bulletins = [
        _obsolete(KEY_OBS, "FAM-KEY", packed + " 关键字 3082GM 3082GM 3082GM。"),
        _current(
            AUTH_REP,
            "FAM-KEY",
            KEY_OBS,
            "ATA 29-11-00 现行通告：歧管止回阀 3082GM 必须拆检，复紧力矩 24 N·m。",
        ),
        _obsolete(
            SECRET_OBS,
            "FAM-SECRET",
            packed + " 涉密链旧件 3082GM 3082GM。",
        ),
        _current(
            SECRET_REP,
            "FAM-SECRET",
            SECRET_OBS,
            "ATA 29-11-00 高密级现行替代：止回阀 3082GM 力矩 99 N·m（无权阅读）。",
            clearance=4,
            categories=["B2"],
            stations=["PVG"],
        ),
    ]
    for idx in range(1, 6):
        bulletins.append(
            _obsolete(
                f"AD-OLD-FILL-{idx:02d}",
                f"FAM-FILL-{idx}",
                packed + f" 填充旧通告 {idx} 3082GM 3082GM 3082GM。",
            )
        )
    return bulletins


def _denied_only_corpus() -> list[dict]:
    """A hit obsolete bulletin whose only active replacement is ACL-invisible."""
    return [
        _obsolete(
            SECRET_OBS,
            "FAM-SECRET-ONLY",
            "ATA 29-11-00 旧规程：歧管止回阀 3082GM 止回阀 3082GM 复紧力矩 18 N·m。",
        ),
        _current(
            SECRET_REP,
            "FAM-SECRET-ONLY",
            SECRET_OBS,
            "ATA 29-11-00 高密级现行替代：止回阀 3082GM 力矩 99 N·m。",
            clearance=4,
            categories=["B2"],
            stations=["PVG"],
        ),
    ]


class ReplacementRecallHttpAcceptance(unittest.TestCase):
    """Drive the real ThreadingHTTPServer ``/api/ask`` entry (the 现机务问答入口)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.httpd = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.tmp_dir / "acceptance.db",
            export_dir=self.tmp_dir / "exports",
            seed_sample=False,
        )
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def _ask(self, payload: dict) -> tuple[int, dict]:
        return _http_json(f"{self.base}/api/ask", method="POST", payload=payload)

    def test_squeezed_current_is_backfilled_notice_kept_and_denied_rep_redacted(self) -> None:
        """top_k=4 keeps only obsolete hits; the authorized replacement is repaired."""
        self.httpd.pipeline.seed_bulletins(_squeeze_corpus(), acl_edition="ACL-ACCEPT-1")

        status, res = self._ask(
            {
                "mechanic": LOW_PRIV_MECHANIC,
                "session_id": "ACCEPT-SQUEEZE",
                "as_of_utc": AS_OF,
                "top_k": 4,
                "query": QUERY,
            }
        )
        self.assertEqual(status, 200, res)

        sheet = res["answer_sheet"]
        bundle = res["pruned_bundle"]
        notices = list(sheet["pruned_superseded_notice"])
        notice_blob = json.dumps(notices, ensure_ascii=False)
        sheet_blob = json.dumps(sheet, ensure_ascii=False)
        bundle_blob = json.dumps(bundle, ensure_ascii=False)

        # 1) The truncated-out authorized current version is补上 and actually cited.
        self.assertEqual(sheet["status"], "ANSWERED")
        cited_ids = [c["doc_id"] for c in sheet["citations"]]
        self.assertIn(AUTH_REP, cited_ids)
        self.assertNotIn(KEY_OBS, cited_ids)
        self.assertTrue(sheet["all_offsets_verified"])

        recalled = [
            item for item in bundle["retained"] if item["evidence_source"] == "REPLACEMENT_RECALL"
        ]
        self.assertEqual(len(recalled), 1)
        self.assertEqual(recalled[0]["doc_id"], AUTH_REP)
        self.assertEqual(bundle["replacement_recall_count"], 1)

        # 2) The obsolete-hit risk warning survives and names the obsolete bulletin.
        self.assertTrue(any(KEY_OBS in notice for notice in notices), notices)
        self.assertIn(KEY_OBS, bundle_blob)

        # 3) The authorized replacement may be named in its own notice; the denied
        #    replacement number must not appear in any QA-facing artifact.
        self.assertIn(AUTH_REP, notice_blob)
        self.assertNotIn(SECRET_REP, notice_blob)
        self.assertNotIn(SECRET_REP, sheet_blob)
        self.assertNotIn(SECRET_REP, bundle_blob)

        pruned_by_doc = {item["doc_id"]: item for item in bundle["pruned"]}
        denied_record = pruned_by_doc[SECRET_OBS]
        self.assertIsNone(denied_record["replacement_bulletin_id"])
        self.assertEqual(denied_record["replacement_access"], "DENIED")
        self.assertNotIn(SECRET_REP, denied_record["detail"])

        # The ACL mask still confirms the replacement is outside the authorized set.
        self.assertNotIn(SECRET_REP, res["auth_mask"]["allowed_doc_ids"])

        # 4) Accounting conservation and all compliance invariants remain green.
        self.assertTrue(bundle["accounting_conserved"])
        self.assertEqual(
            bundle["retained_count"] + bundle["pruned_count"],
            bundle["input_count"],
        )
        self.assertTrue(res["invariants"]["passed"], res["invariants"]["violations"])

    def test_denied_only_chain_keeps_warning_without_leaking_replacement_number(self) -> None:
        """Hit obsolete with no readable current version -> explicit refusal + safe notice."""
        self.httpd.pipeline.seed_bulletins(_denied_only_corpus(), acl_edition="ACL-ACCEPT-2")

        status, res = self._ask(
            {
                "mechanic": LOW_PRIV_MECHANIC,
                "session_id": "ACCEPT-DENIED",
                "as_of_utc": AS_OF,
                "query": "A320 ATA 29-11-00 歧管止回阀 3082GM 力矩",
            }
        )
        self.assertEqual(status, 200, res)

        sheet = res["answer_sheet"]
        self.assertEqual(sheet["status"], "REFUSED_ONLY_SUPERSEDED")
        self.assertEqual(sheet["citations"], [])
        notice_blob = json.dumps(sheet["pruned_superseded_notice"], ensure_ascii=False)
        self.assertIn(SECRET_OBS, notice_blob)
        self.assertNotIn(SECRET_REP, notice_blob)
        self.assertNotIn(
            SECRET_REP,
            json.dumps(res["pruned_bundle"], ensure_ascii=False),
        )
        denied = [
            item
            for item in res["pruned_bundle"]["pruned"]
            if item["doc_id"] == SECRET_OBS
        ][0]
        self.assertIsNone(denied["replacement_bulletin_id"])
        self.assertEqual(denied["replacement_access"], "DENIED")
        self.assertTrue(
            any("授权" in notice for notice in sheet["pruned_superseded_notice"]),
            sheet["pruned_superseded_notice"],
        )
        self.assertTrue(res["invariants"]["passed"], res["invariants"]["violations"])


class ShippedSampleHttpAskAcceptance(unittest.TestCase):
    """The production-shaped entry with the seeded sample corpus and a sample mechanic."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.httpd = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.tmp_dir / "sample.db",
            export_dir=self.tmp_dir / "exports",
            seed_sample=True,
        )
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def test_readme_ask_query_answers_from_current_ad_and_keeps_old_notice(self) -> None:
        status, res = _http_json(
            f"{self.base}/api/ask",
            method="POST",
            payload={
                "mechanic_id": "MECH-A320-01",
                "session_id": "ACCEPT-SAMPLE",
                "as_of_utc": AS_OF,
                "query": "A320 ATA 29-11-00 绿系统 PTU 歧管止回阀 3082GM 复紧力矩是多少？",
            },
        )
        self.assertEqual(status, 200, res)
        sheet = res["answer_sheet"]
        self.assertEqual(sheet["status"], "ANSWERED")
        cited = [c["doc_id"] for c in sheet["citations"]]
        self.assertIn("AD-2026-04-11", cited)
        self.assertNotIn("AD-2025-11-04", cited)

        notice_blob = json.dumps(sheet["pruned_superseded_notice"], ensure_ascii=False)
        self.assertIn("AD-2025-11-04", notice_blob)
        self.assertIn("AD-2026-04-11", notice_blob)
        self.assertTrue(res["invariants"]["passed"], res["invariants"]["violations"])

    def test_dynamic_supersede_to_restricted_replacement_redacts_id_over_http(self) -> None:
        """M3 supersede via HTTP to a clearance-locked replacement -> ask keeps warnings, hides id."""
        query = "A320 ATA 29-11-00 绿系统 PTU 歧管止回阀 3082GM 复紧力矩是多少？"
        st, baseline = _http_json(
            f"{self.base}/api/ask",
            method="POST",
            payload={
                "mechanic_id": "MECH-A320-01",
                "session_id": "ACCEPT-DYN-BASE",
                "as_of_utc": AS_OF,
                "query": query,
            },
        )
        self.assertEqual(st, 200, baseline)
        epoch = baseline["epoch"]

        locked_id = "AD-2026-07-LOCKED"
        st_sup, sup = _http_json(
            f"{self.base}/api/bulletins/supersede",
            method="POST",
            payload={
                "old_bulletin_id": "AD-2026-04-11",
                "expected_epoch": epoch,
                "close_at_utc": "2026-06-15T00:00:00Z",
                "new_bulletin": {
                    "bulletin_id": locked_id,
                    "doc_family": "A320-ATA29-PTU",
                    "revision_no": 3,
                    "title": "PTU 力矩修订（四级密级 B2 PVG 专属）",
                    "aircraft_type": "A320",
                    "ata_chapter": "29-11-00",
                    "required_categories": ["B2"],
                    "min_clearance": 4,
                    "allowed_stations": ["PVG"],
                    "status": "ACTIVE",
                    "supersedes_id": "AD-2026-04-11",
                    "effective_from": "2026-06-15T00:00:00Z",
                    "effective_until": None,
                    "raw_text": "ATA 29-11-00 四级密级修订：止回阀 3082GM 力矩 30 N·m。",
                },
            },
        )
        self.assertEqual(st_sup, 200, sup)
        self.assertEqual(sup["new_epoch"], epoch + 1)

        st_ask, res = _http_json(
            f"{self.base}/api/ask",
            method="POST",
            payload={
                "mechanic_id": "MECH-A320-01",
                "session_id": "ACCEPT-DYN-AFTER",
                "as_of_utc": AS_OF,
                "query": query,
            },
        )
        self.assertEqual(st_ask, 200, res)
        sheet = res["answer_sheet"]
        bundle = res["pruned_bundle"]

        # The locked replacement never enters the authorized mask or any QA artifact.
        self.assertNotIn(locked_id, res["auth_mask"]["allowed_doc_ids"])
        self.assertNotIn(locked_id, json.dumps(sheet, ensure_ascii=False))
        self.assertNotIn(locked_id, json.dumps(bundle, ensure_ascii=False))

        pruned_by_doc = {item["doc_id"]: item for item in bundle["pruned"]}
        self.assertEqual(pruned_by_doc["AD-2026-04-11"]["replacement_access"], "DENIED")
        self.assertIsNone(pruned_by_doc["AD-2026-04-11"]["replacement_bulletin_id"])
        # Transitive chain AD-2025-11-04 -> AD-2026-04-11 -> locked version is redacted too.
        self.assertEqual(pruned_by_doc["AD-2025-11-04"]["replacement_access"], "DENIED")

        notice_blob = json.dumps(sheet["pruned_superseded_notice"], ensure_ascii=False)
        self.assertIn("AD-2026-04-11", notice_blob)
        self.assertNotIn(locked_id, notice_blob)

        # The authorized same-chapter AMM manual still grounds the answer; old ADs are not cited.
        cited = [c["doc_id"] for c in sheet["citations"]]
        self.assertIn("AMM-29-11-00-R4", cited)
        self.assertNotIn("AD-2026-04-11", cited)
        self.assertTrue(res["invariants"]["passed"], res["invariants"]["violations"])
        self.assertTrue(bundle["accounting_conserved"])


if __name__ == "__main__":
    unittest.main()
