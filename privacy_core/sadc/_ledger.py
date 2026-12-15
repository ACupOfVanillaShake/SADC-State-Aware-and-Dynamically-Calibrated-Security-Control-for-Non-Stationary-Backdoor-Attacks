"""A trusted local session ledger. A committed reservation can never be refunded."""
import json
import math
from decimal import Context, Decimal, ROUND_CEILING, localcontext
from pathlib import Path
import sqlite3

from . import _budget_math as B

SCHEMA = "sadc-upload-100-v2"


def canonical(record):
    return json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":"))


def identity(client_id, round_id):
    if type(client_id) is not int or not 0 <= client_id < 20:
        raise ValueError("Expected a registered client ID in 0..19")
    if type(round_id) is not int or not 1 <= round_id <= B.HORIZON:
        raise ValueError("Expected a release round in 1..100")


def validate_layout(layout, cr):
    B.bounded(cr, .05, 1, "Compression ratio")
    names = set()
    blocks = 0
    if not isinstance(layout, list) or not layout:
        raise ValueError("Missing ordered layout")
    for name, shape in layout:
        if type(name) is not str or not name or name in names:
            raise ValueError("Invalid layer name")
        if type(shape) is not list or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError("Invalid layer shape")
        names.add(name)
        blocks += (math.prod(shape) + 255) // 256
    return blocks * int(256 * cr)


def calibration(metadata, epsilon):
    expected_fields = {"eps", "clip_norm", "cr", "raw_norm", "clipped_norm",
                       "clip_ratio", "layout", "basis_sha256"}
    if set(metadata) != expected_fields:
        raise ValueError("Unexpected exposed metadata")
    m = validate_layout(metadata["layout"], metadata["cr"])
    raw = metadata["raw_norm"]
    if not math.isfinite(raw) or raw < 0:
        raise ValueError("Invalid raw norm")
    B.bounded(metadata["clip_ratio"], 0, 1, "Clip ratio")
    key = metadata["basis_sha256"]
    if type(key) is not str or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid projection identifier")
    scales = B.calibrate(epsilon, metadata["eps"], m, metadata["clip_norm"],
                         metadata["clipped_norm"], metadata["cr"])
    return dict(elements=m, **scales)


class UploadBudget:
    """Each file binds one session, one allowance and all its participating identities."""

    def __init__(self, path, *, session_id, epsilon, create=False):
        if type(session_id) is not str or not session_id.strip() or type(create) is not bool:
            raise ValueError("An explicit session ID and boolean create flag are required")
        self._session = session_id
        self._epsilon = epsilon
        self._cap = B.cap_units(epsilon)
        path = Path(path).resolve()
        if create:
            with path.open("xb"):
                pass
        # mode=rw prevents silent re-creation if an existing ledger disappears.
        self._db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True,
                                   isolation_level=None, timeout=10)
        try:
            self._db.execute("PRAGMA synchronous=FULL")
            if create:
                self._db.execute("CREATE TABLE session(version TEXT, id TEXT, epsilon INTEGER, cap INTEGER)")
                self._db.execute("INSERT INTO session VALUES(?,?,?,?)", self._config())
                self._db.execute("""CREATE TABLE charges(
                    client INTEGER, round_id INTEGER, units INTEGER NOT NULL CHECK(units>0),
                    receipt TEXT NOT NULL, issued INTEGER NOT NULL CHECK(issued IN (0,1)),
                    PRIMARY KEY(client,round_id))""")
            self._check_config()
            self.report()
        except BaseException:
            self.close()
            raise

    def _config(self):
        return SCHEMA, self._session, self._epsilon, self._cap

    def _check_config(self):
        if self._db.execute("SELECT * FROM session").fetchall() != [self._config()]:
            raise ValueError("Ledger version, session or budget mismatch")

    def session_bound(self, order):
        """All-path bound for the ideal mechanism, independent of the realized spend."""
        self._check_config()
        if type(order) not in (int, float) or not 1 < order <= 1e308:
            raise ValueError("A finite Renyi order above one is required")
        with localcontext(Context(prec=80, rounding=ROUND_CEILING)):
            alpha = Decimal(order)
            units = (self._cap // B.HORIZON) * B.HORIZON
            rho = units * B.UNIT
            log_upper = (1 / B.DELTA).ln().next_plus()
            converted = rho + 2 * (rho * log_upper).sqrt().next_plus()
            if converted > self._epsilon:
                raise ValueError("All-path ceiling exceeds the configured allowance")
            return dict(order=order, rdp_upper=str(alpha * rho), rho_units=units,
                        epsilon_upper=str(converted), epsilon_cap=self._epsilon,
                        delta=1e-5, ideal_gaussian_only=True)

    def _receipt(self, cid, r, meta, previous):
        identity(cid, r)
        amounts = calibration(meta, self._epsilon)
        total = previous + amounts["charge_units"]
        if total > self._cap:
            raise RuntimeError("Cumulative budget exhausted")
        return dict(schema=SCHEMA, session_id=self._session, client_id=cid, round_id=r,
                    epsilon_cap=self._epsilon, delta=1e-5, eta=.01, cap_units=self._cap,
                    total_units=total, metadata=meta, **amounts)

    def _reserve(self, cid, r, meta):
        identity(cid, r)
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._check_config()
            last, spent, pending = self._db.execute(
                "SELECT max(round_id),sum(units),sum(1-issued) FROM charges WHERE client=?",
                (cid,)).fetchone()
            if pending or (last is not None and r <= last):
                raise RuntimeError("Unresolved reservation or non-increasing release round")
            receipt = self._receipt(cid, r, meta, spent or 0)
            self._db.execute("INSERT INTO charges VALUES(?,?,?,?,0)",
                             (cid, r, receipt["charge_units"], canonical(receipt)))
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise
        return receipt

    def _issue(self, receipt):
        # A crash or failure before this commit leaves the full reservation charged.
        row = self._db.execute("""UPDATE charges SET issued=1
            WHERE client=? AND round_id=? AND issued=0 AND receipt=?""",
            (receipt["client_id"], receipt["round_id"], canonical(receipt)))
        if row.rowcount != 1:
            raise RuntimeError("A matching one-use reservation is required")

    def report(self, *, receipts=None):
        """Recompute all charges. Optionally match the complete set of issued receipts."""
        self._check_config()
        out, issued = {}, {}
        for cid, r, units, stored, done in self._db.execute(
                "SELECT * FROM charges ORDER BY client,round_id"):
            row = out.setdefault(cid, dict(reservations=0, releases=0, units=0))
            meta = json.loads(stored)["metadata"]
            expected = self._receipt(cid, r, meta, row["units"])
            if stored != canonical(expected) or units != expected["charge_units"] or done not in (0, 1):
                raise ValueError("Invalid reservation or calibration")
            if row["reservations"] != row["releases"]:
                raise ValueError("Charge after unresolved reservation")
            row["reservations"] += 1
            row["releases"] += done
            row["units"] += units
            if done:
                issued[cid, r] = stored
        if receipts is not None:
            for rec in receipts:
                if issued.pop((rec["client_id"], rec["round_id"]), None) != canonical(rec):
                    raise ValueError("Duplicate, unissued or inconsistent receipt")
            if issued or any(v["reservations"] != v["releases"] for v in out.values()):
                raise ValueError("Missing issued receipt or unresolved reservation")
        for row in out.values():
            units = row["units"]
            row.update(rho=units * 1e-9, epsilon_diagnostic=B.eps_diagnostic(units),
                       remaining_units=self._cap - units, epsilon_cap=self._epsilon, delta=1e-5)
        return out

    def close(self):
        self._db.close()
