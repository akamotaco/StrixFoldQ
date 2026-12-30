#!/usr/bin/env python3
"""Unit tests for dashboard_server log/metric parsers, Y2027 run discovery, and UsageStore summary caching."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import dashboard_server as ds
from usage_store import UsageStore


class DashboardServerParserTests(unittest.TestCase):
    def test_parse_rank_logs_done_re_variants(self) -> None:
        rank0 = [
            "[tensorfold] done req_001 prompt=1024 cached=512 thinking=False effort=none tokens=128 sha=95ba910f1e48 finish=length rounds=40 accepted=88/120",
            "[tensorfold] done req_002 prompt=2048 cached=0 thinking=True effort=high tokens=300 sha=abcdef123456 finish=stop loop=period:12 budget=soft rounds=90 accepted=210/270",
            "info: collectives: staged 1200, cable1 1100, cable2 100, host 0",
            "info: prompt cache: 4 states, 512 MiB and 512 MiB spare of 1024 MiB (hits 9, misses 1, evicted 0, refused 0, failed 0)",
        ]
        out = ds.parse_rank_logs(rank0, [])
        self.assertEqual(out["collectives"], {"staged": 1200, "cable1": 1100, "cable2": 100, "host": 0})
        self.assertEqual(out["prompt_cache"]["hit_pct"], 90.0)
        done = out["recent_done_chrono"]
        self.assertEqual(len(done), 2)
        self.assertEqual(done[0]["req_id"], "req_001")
        self.assertIsNone(done[0]["loop_period"])
        self.assertEqual(done[0]["budget_cut"], "")
        self.assertEqual(done[0]["acc_pct"], 73.3)
        self.assertEqual(done[1]["req_id"], "req_002")
        self.assertTrue(done[1]["thinking"])
        self.assertEqual(done[1]["loop_period"], 12)
        self.assertEqual(done[1]["budget_cut"], "soft")

    def test_sfdisk_event_and_failure_classification(self) -> None:
        rank0 = [
            "info: sf-disk: event=load result=hit tokens=16384 bytes=33554432 ms=42",
            "warn: sf-disk: event=save result=failed tokens=8192 bytes=0 ms=3",
        ]
        out = ds.parse_rank_logs(rank0, [])
        self.assertEqual(
            out["sfdisk_last"],
            {"event": "save", "result": "failed", "tokens": 8192, "bytes": 0, "ms": 3},
        )
        self.assertEqual(len(out["log_issues"]), 1)
        self.assertEqual(ds.classify_log_line("rank0", rank0[0]), "info")
        self.assertEqual(ds.classify_log_line("rank0", rank0[1]), "warn")
        self.assertEqual(
            ds.classify_log_line("rank0", "info: sf-disk: event=save result=failed tokens=8192 bytes=0 ms=3"),
            "err",
        )

    def test_collect_local_rank1_discovers_y2027_run_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            serve = Path(tmp) / "tfp" / "run" / "serve"
            old_dir = serve / "20261231T235959Z"
            new_dir = serve / "20270101T000001Z"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            (old_dir / "rank1.log").write_text("old-run\n", encoding="utf-8")
            (new_dir / "rank1.log").write_text("y2027-run\n", encoding="utf-8")
            os.utime(old_dir, (1_700_000_000, 1_700_000_000))
            os.utime(new_dir, (1_800_000_000, 1_800_000_000))
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                info = ds.collect_local_rank1(want_kernel=False)
            self.assertEqual(info["run_dir"], str(new_dir))
            self.assertEqual(info["rank1_log_tail"], ["y2027-run"])

    def test_usage_store_summary_cache_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = UsageStore(os.path.join(tmp, "usage.sqlite"), commit_interval_s=15.0)
            try:
                s1 = store.query_summary(max_age_s=10.0)
                s2 = store.query_summary(max_age_s=10.0)
                self.assertIs(s1, s2)
                store.record_tick(
                    ts=1_700_000_000.0,
                    dt_s=2.0,
                    run_id="/tmp/run-test",
                    requests=1,
                    prompt_tokens=100,
                    gen_tokens=20,
                    mtp_accepted=15,
                    mtp_drafted=20,
                    decode_seconds=0.4,
                    prefill_seconds=0.1,
                    live_decode_tps=50.0,
                    live_prefill_tps=1000.0,
                    total_power_w=120.0,
                )
                s3 = store.query_summary(max_age_s=10.0)
                self.assertIsNot(s3, s2)
                self.assertEqual(s3["all_time"]["requests"], 1)
                self.assertEqual(s3["all_time"]["gen_tokens"], 20)
            finally:
                store.close()

    def test_pcache_fail_hist_vs_active_alert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            col = ds.ClusterCollector("node0-lan", 2.0, "", db_path=os.path.join(tmp, "u.sqlite"))
            try:
                ok_node = {
                    "usb4": [{"ok40": True}, {"ok40": True}],
                    "rdma": [{"dev": "usb4_rdma0", "state": "ACTIVE"}],
                    "rdma_summary": {"lost_total": 0},
                    "sys": {"thermal": {"temp_c": 45.0}, "cma_free_gib": 0.0, "non_cma_avail_gib": 6.0, "h2h_applied": True},
                }
                llm = {"online": True, "proxy_active": True}

                # 1. Existing cumulative failed=1 on startup -> info (no warn)
                a1 = col._build_alerts(1000.0, ok_node, ok_node, "", llm, {"prompt_cache": {"failed": 1, "refused": 0}})
                self.assertEqual([(a["sev"], a["code"]) for a in a1], [("info", "PCACHE_FAIL_HIST")])

                # 2. Increment 1 -> 2 -> active warn for 60s
                a2 = col._build_alerts(1010.0, ok_node, ok_node, "", llm, {"prompt_cache": {"failed": 2, "refused": 0}})
                self.assertEqual([(a["sev"], a["code"]) for a in a2], [("warn", "PCACHE_FAIL_ACTIVE")])

                # 3. After >60s with no further increase -> relaxes back to info
                a3 = col._build_alerts(1075.0, ok_node, ok_node, "", llm, {"prompt_cache": {"failed": 2, "refused": 0}})
                self.assertEqual([(a["sev"], a["code"]) for a in a3], [("info", "PCACHE_FAIL_HIST")])

                # 4. Counter reset after LLM restart -> alert clears
                a4 = col._build_alerts(1080.0, ok_node, ok_node, "", llm, {"prompt_cache": {"failed": 0, "refused": 0}})
                self.assertEqual(a4, [])
            finally:
                col.usage.close()


if __name__ == "__main__":
    unittest.main()
