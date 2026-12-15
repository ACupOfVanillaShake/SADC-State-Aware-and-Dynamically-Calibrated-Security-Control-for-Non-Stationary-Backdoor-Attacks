"""Standalone verification on local synthetic tensors. Run with python -B verify.py."""
from copy import deepcopy
from decimal import Decimal as D, localcontext
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from sadc import UploadChannel, UploadBudget, verify_pair
from sadc import _budget_math as B
from sadc._codec import Codec
from sadc._transforms import dct, idct


def reference_rho(terms, clip, n, cr):
    # Independently recompute the theorem's charge from the released coordinate scale.
    b = min(D(clip), max(D("1e-12"), D(n) * D(cr).sqrt()))
    return (D("0.01") * b / D(terms["sigma"])) ** 2 / 2


class UploadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "local.sqlite"
        self.x = {"a": torch.tensor([1., .001]), "b": torch.arange(257).float()}
        self.action = dict(eps=5., clip_norm=1., cr=.4)

    def open(self, create=True, cap=9):
        return UploadChannel(self.path, session_id="verification", epsilon=cap, create=create)

    def test_bounds_and_renyi_conversion(self):
        with localcontext() as ctx:
            ctx.prec = 100
            unit, log_delta = D("1e-9"), D(100000).ln()
            for cap in (1, 9, 90):
                units = B.cap_units(cap)
                limit = units * unit
                self.assertLessEqual(limit + 2 * (limit * log_delta).sqrt(), cap)
                self.assertGreater(limit + unit + 2 * ((limit + unit) * log_delta).sqrt(), cap)
                boosted = set()
                for m in (1, 12, 102, 19760, 63232):
                    for eps in (1., 1.8643035562256278, 9.):
                        for clip, n, cr in ((.25, 0., .05), (1., .6, .4), (7., 7., 1.)):
                            t = B.calibrate(cap, eps, m, clip, n, cr)
                            charge = unit * t["charge_units"]
                            rho = reference_rho(t, clip, n, cr)
                            self.assertLessEqual(rho, charge)
                            self.assertLessEqual(100 * charge, limit)
                            self.assertGreaterEqual(t["sigma"], t["native_sigma"])
                            boosted.add(t["noise_multiplier"] > 1)
                            for order in (D("1.01"), D(2), D(128)):
                                self.assertLessEqual(order * rho, order * charge)
                self.assertEqual(boosted, {False, True})
        with self.assertRaises(ValueError):
            B.check_charge(1., 1., 1., .0001, 100)

    def test_nested_basis_and_dct(self):
        codec = Codec()
        full = codec.matrix(256, 256)
        self.assertTrue(torch.equal(codec.matrix(32, 256), full[:32]))
        torch.testing.assert_close(full @ full.T, torch.eye(256), atol=3e-6, rtol=0.)
        for n in (1, 2, 257, 512):
            x = torch.linspace(-1., 1., n)
            torch.testing.assert_close(idct(dct(x)), x, rtol=1e-5, atol=1e-6)
            y, length, shape = codec.compress_layer(x, 1.)
            torch.testing.assert_close(codec.decompress_layer(y, length, shape, 1.), x,
                                       rtol=1e-5, atol=5e-6)

    def test_local_relation_witness(self):
        x = {"a": torch.tensor([1., .001])}
        y = {"a": torch.tensor([1., -.001])}
        args = dict(**self.action, epsilon=9)
        result = verify_pair(x, y, **args)
        self.assertGreater(result["encoded_distance"], 0.)
        self.assertLessEqual(result["encoded_distance"], result["sensitivity"])
        self.assertLessEqual(result["rho_pair"], result["charge_units"] * 1e-9)
        self.assertEqual(verify_pair(y, x, **args), result)
        for other in ({"a": -x["a"]}, {"a": x["a"] * 2}, {"b": x["a"]}):
            with self.assertRaises(ValueError):
                verify_pair(x, other, **args)

    def test_100_releases_and_restart(self):
        x = {"a": torch.linspace(-.5, .5, 3072)}
        for cap in (1, 9, 90):
            self.path = self.path.with_name(f"cap-{cap}.sqlite")
            receipts, total = [], 0
            for first in (1, 51):
                with self.open(create=first == 1, cap=cap) as ch:
                    for r in range(first, first + 50):
                        p = ch.protect(0, x, round_id=r, eps=9., clip_norm=.25, cr=1.)
                        t = p["receipt"]
                        total += t["charge_units"]
                        self.assertEqual(t["total_units"], total)
                        self.assertEqual(t["charge_units"], B.cap_units(cap) // 100)
                        self.assertLessEqual(total, t["cap_units"])
                        self.assertLessEqual(t["metadata"]["clipped_norm"], .25)
                        self.assertLessEqual(reference_rho(t, .25, t["metadata"]["clipped_norm"], 1.),
                                             D(t["charge_units"]) * D("1e-9"))
                        receipts.append(t)  # discarding uploads never removes their charge
                    if first == 51:
                        with self.assertRaises(ValueError):
                            ch.protect(0, x, round_id=101, **self.action)
                        record = ch.budget.report(receipts=receipts)[0]
                        self.assertEqual((record["reservations"], record["releases"]), (100, 100))
                        self.assertEqual(record["units"], total)
                        self.assertLessEqual(record["epsilon_diagnostic"], cap)
                        bound = ch.budget.session_bound(2)
                        self.assertEqual(bound["rho_units"], total)
                        self.assertEqual(D(bound["rdp_upper"]), D(total) * D("2e-9"))
                        self.assertLessEqual(D(bound["epsilon_upper"]), D(cap))
                        with self.assertRaises(ValueError):
                            ch.budget.session_bound(1)

    def test_full_dimension_and_actual_sampler_scale(self):
        with self.open() as ch, patch.object(ch, "_noise", wraps=ch._noise) as sample:
            x = {"a": torch.zeros(63232)}
            packet = ch.protect(19, x, round_id=100, eps=9., clip_norm=7., cr=1.)
            sample.assert_called_once()
            vector, used_sigma = sample.call_args.args
            t = packet["receipt"]
            self.assertEqual(vector.numel(), 63232)
            self.assertEqual(t["elements"], 63232)
            self.assertEqual(t["sigma"], used_sigma)
            self.assertGreater(t["sigma"], t["native_sigma"])
            self.assertTrue(torch.isfinite(packet["upload"]).all())
            self.assertGreater(torch.count_nonzero(packet["upload"]).item(), 0)

    def test_changed_ledger_rejected_on_reopen(self):
        with self.open() as ch:
            ch.protect(0, self.x, round_id=1, **self.action)
        db = sqlite3.connect(self.path)
        try:
            db.execute("UPDATE charges SET units=units+1")
            db.commit()
        finally:
            db.close()
        with self.assertRaises(ValueError):
            self.open(create=False)

    def test_account_before_randomness_and_no_refund_on_failure(self):
        def fail(_):
            db = sqlite3.connect(self.path)
            try:
                rows = db.execute("SELECT issued,units FROM charges").fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], 0)
                self.assertGreater(rows[0][1], 0)
            finally:
                db.close()
            raise OSError("Synthetic entropy failure")

        with self.open() as ch, patch("secrets.token_bytes", side_effect=fail):
            with self.assertRaises(OSError):
                ch.protect(3, self.x, round_id=5, **self.action)
        with self.open(create=False) as ch:
            row = ch.budget.report()[3]
            self.assertEqual((row["reservations"], row["releases"]), (1, 0))
            self.assertGreater(row["units"], 0)
            with self.assertRaises(RuntimeError):
                ch.protect(3, self.x, round_id=6, **self.action)
            with self.assertRaises(ValueError):
                ch.budget.report(receipts=[])

    def test_identity_order_and_exclusive_session(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.open(create=False)
        with self.open() as first, self.open(create=False) as other:
            first.protect(0, self.x, round_id=7, **self.action)
            for r in (7, 6):
                with self.assertRaises(RuntimeError):
                    other.protect(0, self.x, round_id=r, **self.action)
            other.protect(1, self.x, round_id=7, **self.action)
            self.assertEqual([v["releases"] for v in first.budget.report().values()], [1, 1])
            with self.assertRaises(FileExistsError):
                self.open()
            with self.assertRaises(ValueError):
                self.open(create=False, cap=90)
            with self.assertRaises(ValueError):
                UploadBudget(self.path, session_id="different", epsilon=9)

    def test_fresh_private_draws_and_output_boundary(self):
        x = {"a": torch.zeros(257, requires_grad=True)}
        with self.open() as ch:
            packets = []
            for r in (1, 2):
                torch.manual_seed(42)
                p = ch.protect(0, x, round_id=r, **self.action)
                packets.append(p)
                self.assertEqual(set(p), {"receipt", "upload"})
                self.assertFalse(p["upload"].requires_grad)
                self.assertTrue(torch.isfinite(p["upload"]).all())
                self.assertEqual(p["receipt"]["envelope"], 1e-12)
                self.assertGreater(p["receipt"]["sigma"], 0.)
                self.assertEqual(ch.reconstruct(p)["a"].shape, (257,))
                json.dumps(p["receipt"], allow_nan=False)
            self.assertFalse(torch.equal(packets[0]["upload"], packets[1]["upload"]))

    def test_receipt_and_layout_checks(self):
        with self.open() as ch:
            p = ch.protect(0, self.x, round_id=1, **self.action)
            q = ch.protect(1, self.x, round_id=1, **self.action)
            a, b = p["receipt"], q["receipt"]
            self.assertEqual(a["elements"], 306)
            self.assertEqual(set(ch.reconstruct(p)), set(self.x))
            self.assertEqual(len(ch.budget.report(receipts=[b, a])), 2)
            bad = deepcopy(a)
            bad["sigma"] *= .5
            for rows in ([b], [b, a, a], [bad, b]):
                with self.assertRaises(ValueError):
                    ch.budget.report(receipts=rows)
            with self.assertRaises(ValueError):
                ch.reconstruct(dict(p, upload=p["upload"][:-1]))
            a["metadata"]["basis_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                ch.reconstruct(p)

    def test_invalid_inputs_withheld(self):
        with self.open() as ch:
            for name, value in (("eps", 0.), ("eps", math.nan), ("clip_norm", 8.),
                                ("cr", 0.), ("cr", 1.001), ("cr", math.inf)):
                with self.assertRaises(ValueError):
                    ch.protect(0, self.x, round_id=1, **dict(self.action, **{name: value}))
            for x in ({}, {"x": torch.empty(0)}, {"x": torch.tensor([math.nan])},
                      {"x": torch.zeros(63233)}, {"x": torch.ones(2).half()}):
                with self.assertRaises(ValueError):
                    ch.protect(0, x, round_id=1, eps=1., clip_norm=7., cr=1.)
            for cid in (True, -1, 20):
                with self.assertRaises(ValueError):
                    ch.protect(cid, self.x, round_id=1, **self.action)
            self.assertEqual(ch.budget.report(), {})


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
