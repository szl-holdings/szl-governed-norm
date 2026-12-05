# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""Portability chain over recorded governed-norm receipt runs (FA4/TK lane).

Doctrine (inherits the kernel's honesty box):
- FAIL-CLOSED. Every structural doubt is a typed ChainError with a stable
  code, or an honest kernel refusal recorded verbatim; nothing is waived.
- PARITY IS COMPUTED, NEVER ASSERTED. A record carries no report parameter:
  the recorded report is produced by RUNNING the governed-norm kernel
  itself (its ReceiptChain emit path through the public rms_norm /
  layer_norm / fused_add_rms_norm wrappers), and every verification re-runs
  the kernel and compares canonical bytes. Every outcome the kernel
  honestly produces is valid recorded evidence: a MEASURED run (any depth,
  including the honest empty run at depth 0, whose head is the kernel's own
  genesis) and every RUN_REFUSED refusal (the kernel's metadata guards
  fire on bad eps / dtype / rank / shape before any receipt is emitted)
  are first-class; reproducing the same outcome is a parity PASS. No
  manufactured green — a refusal is recorded as exactly that refusal,
  never upgraded to a run.
- NON-FINITE PROPAGATION IS EVIDENCE. This kernel deliberately does NOT
  sanitize NaN/Inf inputs: they propagate through the normalization and
  appear in the output, and _tensor_digest folds a per-element class byte
  so +Inf / -Inf / NaN / finite outputs stay distinguishable. The
  nonfinite_run fixture records that propagation verbatim through the
  kernel's own receipt digests. Nothing is cleaned, coerced, or hidden.
- PROBE-FREE VERIFICATION. verify_receipts re-renders the bundle and
  re-runs the kernel in-package. No network, no clock, no environment probes
  gate the verdict. The chain is sealed with an honest UNSIGNED_HONEST
  signature line (the kernel's own tier idiom: SHA3-256 integrity
  fingerprints, never signatures): this module never signs anything, and
  signature material other than UNSIGNED_HONEST fails closed.
- RUN-RELATIVE PATHS. Artifact paths are run-relative POSIX paths. Windows
  backslashes are normalized to "/", drive prefixes and absolute paths are
  refused, traversal components are refused. No Windows path ever enters
  canonical bytes.
- DETERMINISTIC PROJECTION. Receipts are recorded through the kernel's own
  digest body {seq, op, in_shape, in_dtype, eps, out_digest, prev, digest}.
  The un-hashed ts metadata (wall-clock, never authenticated time), the
  additive DSSE signature envelope, and the canonical szl-receipt evidence
  binding are all omitted: they are optional-tier / machine-local evidence
  that never enters the SHA3-256 chain body (the kernel's verify() is
  unaffected by them), so records replay identically offline with or
  without szl-receipt installed. Disclosed deliberate difference from the
  szl-invariants pattern (optional-crypto guard shapes records there):
  here the optional szl-receipt tier is import-guarded by the kernel itself
  and simply never enters the projection.
- TORCH-BOUND KERNEL, DISCLOSED. Unlike the szl-kernels portability chain
  (headless), this kernel's receipts SHA3-256 the materialized output
  tensor, so recording and verifying reports require torch + numpy — the
  kernel's own declared hard dependencies. Parity is a same-environment
  re-run comparison; cross-device numerical drift below the kernel's
  6-decimal rounding threshold is possible and is never adjudicated here.
- HONESTY BOUNDARY (inherited from the kernel): unanchored verification
  checks internal consistency, not complete history, authorship or
  execution; a parity-PASS receipt is NOT proof that any named kernel
  implementation executed, and NO receipt authorizes trust, admission, or
  promotion. production_admission stays NOT_EVALUATED by construction, and
  Λ (governance trust) stays Conjecture 1 — untouched by this module and by
  the kernel it replays. A recorded advisory gate pass is NEVER proven trust.
- wall_ms timings are REPORTED, never gating.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time

import torch

from . import fused_add_rms_norm as _gn_fused_add_rms_norm
from . import layer_norm as _gn_layer_norm
from . import rms_norm as _gn_rms_norm
from ._receipt import _GENESIS as GENESIS
from ._receipt import ReceiptChain

__all__ = [
    "CHAIN_KIND",
    "ChainError",
    "GENESIS",
    "LABELS_HONESTY",
    "LAMBDA_STATUS",
    "PRODUCTION_ADMISSION",
    "RUN_SCHEMA",
    "UNSIGNED_HONEST",
    "build_chain",
    "build_synth_rundir",
    "make_record",
    "normalize_relpath",
    "probe_engines",
    "probe_machine",
    "record_id",
    "replay_record",
    "run_report",
    "strict_load",
    "synth_fixture_set",
    "verify_receipts",
]

CHAIN_KIND = "szl-governed-norm/portability-chain/v1"
RUN_SCHEMA = "szl.norm-receipt-run/v1"
PRODUCTION_ADMISSION = "NOT_EVALUATED"
LAMBDA_STATUS = "Conjecture 1 (open) — untouched by this kernel"
UNSIGNED_HONEST = (
    "UNSIGNED_HONEST: SHA3-256 integrity fingerprints, never signatures; "
    "this module never signs"
)

SYNTH_SPEC_FLAGS = (
    "clean_run",
    "refused_run",
    "empty_run",
    "nonfinite_run",
    "multi_run",
)

LABELS_HONESTY = {
    "labels": {
        "recorded_report": "kernel-computed, embedded verbatim, never a parameter",
        "parity": "recomputed by re-running the kernel on every verify",
        "inputs": "sha256 over strict canonical record bytes, keyed by run-relative POSIX path",
        "self_hash": "sha256 over canonical chain bytes with self_hash blanked",
        "signature": "UNSIGNED_HONEST: this module never signs; anything else fails closed",
        "wall_ms": "reported, never gating",
        "production_admission": "NOT_EVALUATED; no receipt authorizes trust, admission, or promotion",
        "lambda_status": "Conjecture 1 (open) — untouched; no receipt proves or upgrades Λ",
    }
}

# The kernel's own digest-body field order: the exact fields its verify()
# re-walks, and exactly what a portability record projects from each receipt.
_RECEIPT_BODY_FIELDS = (
    "seq",
    "op",
    "in_shape",
    "in_dtype",
    "eps",
    "out_digest",
    "prev",
    "digest",
)

_SUPPORTED_OPS = ("rms_norm", "layer_norm", "fused_add_rms_norm")
_SUPPORTED_DTYPES = ("float16", "bfloat16", "float32", "float64")


class ChainError(Exception):
    """Fail-closed structural error with a stable code."""


def _sha256_hex(data) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    """The kernel's own canonical idiom: sorted keys, tight separators, utf-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _strict_canon(obj) -> bytes:
    """Canonical bytes refusing NaN/Infinity and non-JSON values."""
    try:
        json.dumps(obj, allow_nan=False)
    except ValueError as exc:
        raise ChainError("NONFINITE_REFUSED") from exc
    try:
        return canonical(obj)
    except TypeError as exc:
        raise ChainError("CANON_TYPE_REFUSED") from exc


def _bad_constant(name):
    raise ChainError("STRICT_LOAD_NONFINITE")


def strict_load(text):
    """JSON load refusing duplicate keys, NaN and Infinity. Fail-closed."""

    def _no_dupes(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise ChainError("STRICT_LOAD_DUPLICATE_KEY")
            seen.add(key)
        return dict(pairs)

    if not isinstance(text, str):
        raise ChainError("STRICT_LOAD_MALFORMED")
    try:
        return json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_bad_constant)
    except ChainError:
        raise
    except Exception as exc:
        raise ChainError("STRICT_LOAD_MALFORMED") from exc


def normalize_relpath(path) -> str:
    """Run-relative POSIX path; backslashes normalized, drives refused."""
    if not isinstance(path, str) or not path:
        raise ChainError("RELPATH_MALFORMED")
    if ":" in path:
        raise ChainError("RELPATH_DRIVE_PREFIX_REFUSED")
    if path.startswith("/") or path.startswith("\\"):
        raise ChainError("RELPATH_ABSOLUTE_REFUSED")
    norm = path.replace("\\", "/")
    if norm.startswith("/"):
        raise ChainError("RELPATH_ABSOLUTE_REFUSED")
    parts = norm.split("/")
    if ".." in parts:
        raise ChainError("RELPATH_TRAVERSAL_REFUSED")
    if any(part == "" for part in parts):
        raise ChainError("RELPATH_MALFORMED")
    return norm


def _validate_ops(value, where):
    if not isinstance(value, (list, tuple)):
        raise ChainError(where + ":OPS_MALFORMED")
    checked = []
    for entry in value:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ChainError(where + ":OPS_ENTRY_MALFORMED")
        op, attrs = entry
        if not isinstance(op, str) or op not in _SUPPORTED_OPS:
            raise ChainError(where + ":OPS_ENTRY_MALFORMED")
        if not isinstance(attrs, dict):
            raise ChainError(where + ":OPS_ATTRS_MALFORMED")
        checked.append([op, attrs])
    return checked


def _coerce_data(data, dtype, expected_len, where):
    if not isinstance(data, (list, tuple)):
        raise ChainError(where + ":OP_DATA_MALFORMED")
    values = []
    for item in data:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ChainError(where + ":OP_DATA_MALFORMED")
        values.append(float(item))
    if len(values) != expected_len:
        raise ChainError(where + ":OP_DATA_MALFORMED")
    return torch.tensor(values, dtype=dtype)


def _fixture_tensor(spec, where):
    """Build the kernel's input operand from a JSON-able spec.

    "data" is an explicit flat list (honest, literal); when absent the
    deterministic default is arange(n)/7 so records replay without any
    RNG. "nonfinite" is a class label ("nan" / "pinf" / "ninf") injected
    into element 0: the NaN/Inf lives in the TENSOR (and thus in the
    kernel's own class-byte digest), never in the canonical record bytes,
    which refuse non-finite JSON.
    """
    shape = spec.get("in_shape")
    if (
        not isinstance(shape, (list, tuple))
        or not shape
        or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape)
    ):
        raise ChainError(where + ":OP_SHAPE_MALFORMED")
    dtype_name = spec.get("in_dtype", "float32")
    if not isinstance(dtype_name, str) or dtype_name not in _SUPPORTED_DTYPES:
        # An unsupported dtype name is a malformed SPEC (fail-closed),
        # EXCEPT the one name the kernel itself guards: "int32" is built
        # and refused BY THE KERNEL (TypeError), never silently.
        if dtype_name != "int32":
            raise ChainError(where + ":OP_DTYPE_MALFORMED")
    dtype = getattr(torch, dtype_name)
    n = 1
    for d in shape:
        n *= d
    if "data" in spec:
        x = _coerce_data(spec["data"], dtype, n, where)
    else:
        x = torch.arange(n, dtype=torch.float32) / 7.0
        x = x.to(dtype)
    if n > 0:
        nonfinite = spec.get("nonfinite")
        if nonfinite == "nan":
            x[0] = float("nan")
        elif nonfinite == "pinf":
            x[0] = float("inf")
        elif nonfinite == "ninf":
            x[0] = float("-inf")
        elif nonfinite is not None:
            raise ChainError(where + ":OP_NONFINITE_MALFORMED")
    if len(shape) > 1:
        x = x.reshape(tuple(shape))
    else:
        x = x.reshape(shape)
    return x


def _build_operands(op, attrs, where):
    """Build (x, weight, bias, residual) for one governed call."""
    x = _fixture_tensor(attrs, where)
    last = attrs["in_shape"][-1]
    dtype = x.dtype
    weight = None
    bias = None
    residual = None
    if attrs.get("weight") is not None:
        weight = _coerce_data(attrs["weight"], dtype, last, where)
    if attrs.get("bias") is not None:
        bias = _coerce_data(attrs["bias"], dtype, last, where)
    if op == "fused_add_rms_norm":
        resid = attrs.get("residual")
        n = 1
        for d in attrs["in_shape"]:
            n *= d
        if resid is None:
            # Deterministic default peer, same shape as x.
            residual = (torch.arange(n, dtype=torch.float32) / 5.0).to(dtype).reshape(x.shape)
        else:
            residual = _coerce_data(resid, dtype, n, where).reshape(x.shape)
    return x, weight, bias, residual


def _emit_ops(chain, ops):
    """Run the governed kernel over validated ops, appending receipts.

    Raises whatever the kernel's guards raise (TypeError / ValueError):
    those are honest refusals and are handled by run_report.
    """
    for op, attrs in ops:
        x, weight, bias, residual = _build_operands(op, attrs, "RUN")
        if op == "rms_norm":
            _gn_rms_norm(
                x,
                weight=weight,
                eps=float(attrs.get("eps", 1e-6)),
                chain=chain,
            )
        elif op == "layer_norm":
            _gn_layer_norm(
                x,
                weight=weight,
                bias=bias,
                eps=float(attrs.get("eps", 1e-5)),
                chain=chain,
            )
        else:
            _gn_fused_add_rms_norm(
                x,
                residual,
                weight=weight,
                eps=float(attrs.get("eps", 1e-6)),
                chain=chain,
            )


def _project_receipt(rec):
    """Deterministic projection: the kernel's digest body, nothing else."""
    return {key: rec[key] for key in _RECEIPT_BODY_FIELDS}


def run_report(ops):
    """RUN the governed kernel over an op sequence and return its report.

    The report is whatever the kernel honestly produces: a MEASURED run
    (deterministic receipt projection, chain head/count, and the
    unanchored verify verdict) or a RUN_REFUSED refusal recorded verbatim
    (error type + message + the receipts emitted before the refusal).
    Nothing is coerced, summarized, or upgraded.
    """
    chain = ReceiptChain()
    receipts = []
    refusal = None
    ops = _validate_ops(ops, "RUN")
    try:
        _emit_ops(chain, ops)
    except (TypeError, ValueError) as exc:
        refusal = {"error": type(exc).__name__, "detail": str(exc)}
    for rec in chain.tail(chain.count()):
        receipts.append(_project_receipt(rec))
    ok, depth, first_break = chain.verify()
    report = {
        "schema": RUN_SCHEMA,
        "state": "RUN_REFUSED" if refusal is not None else "MEASURED",
        "receipts": receipts,
        "head": chain.head(),
        "count": chain.count(),
        "verify": {"ok": bool(ok), "depth": depth, "first_break": first_break},
    }
    if refusal is not None:
        report["error"] = refusal["error"]
        report["detail"] = refusal["detail"]
    return report


def _validate_record_shape(record, where):
    if not isinstance(record, dict):
        raise ChainError(where + ":RECORD_MALFORMED")
    for field in ("relpath", "ops", "recorded_report"):
        if field not in record:
            raise ChainError(where + ":RECORD_MISSING_FIELD:" + field)
    normalize_relpath(record["relpath"])
    _validate_ops(record["ops"], where)
    if not isinstance(record["recorded_report"], dict):
        raise ChainError(where + ":RECORD_REPORT_MALFORMED")


def make_record(relpath, ops):
    """Build a record by RUNNING the kernel. No report parameter."""
    rel = normalize_relpath(relpath)
    checked = _validate_ops(ops, "RECORD")
    return {
        "relpath": rel,
        "ops": checked,
        "recorded_report": run_report(checked),
    }


def record_id(record) -> str:
    """Deterministic record identity: sha256 over strict canonical bytes."""
    _validate_record_shape(record, "RECORD")
    return _sha256_hex(_strict_canon(record))


def replay_record(record):
    """Re-run the kernel in-package and COMPUTE parity. Never trusted."""
    _validate_record_shape(record, "REPLAY")
    replayed = run_report(record["ops"])
    parity = canonical(replayed) == canonical(record["recorded_report"])
    return {"relpath": record["relpath"], "parity": bool(parity), "replayed_report": replayed}


def _validate_spec(spec, where):
    if not isinstance(spec, dict):
        raise ChainError(where + ":SPEC_MALFORMED")
    for flag in SYNTH_SPEC_FLAGS:
        if flag not in spec:
            raise ChainError(where + ":SPEC_MISSING_FLAG:" + flag)
        if not isinstance(spec[flag], bool):
            raise ChainError(where + ":SPEC_FLAG_NOT_BOOL:" + flag)
    for key in spec:
        if key not in SYNTH_SPEC_FLAGS:
            raise ChainError(where + ":SPEC_UNKNOWN_FLAG:" + key)


def build_chain(records, spec, prev=GENESIS):
    """Seal records into an honest unsigned chain."""
    _validate_spec(spec, "BUILD")
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ChainError("BUILD:NO_RECORDS")
    if not isinstance(prev, str) or len(prev) != 64:
        raise ChainError("BUILD:PREV_MALFORMED")
    seen = set()
    inputs = {}
    checked = []
    for record in records:
        _validate_record_shape(record, "BUILD")
        rel = record["relpath"]
        if rel in seen:
            raise ChainError("BUILD:DUPLICATE_RELPATH:" + rel)
        seen.add(rel)
        checked.append(record)
        inputs[rel] = _sha256_hex(_strict_canon(record))
    chain = {
        "kind": CHAIN_KIND,
        "spec": spec,
        "inputs": inputs,
        "records": checked,
        "prev": prev,
        "signature": UNSIGNED_HONEST,
        "production_admission": PRODUCTION_ADMISSION,
        "lambda_status": LAMBDA_STATUS,
        "labels": LABELS_HONESTY["labels"],
        "self_hash": "",
    }
    chain["self_hash"] = _sha256_hex(_strict_canon(chain))
    return chain


def _hash_is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_receipts(chain):
    """Fail-closed, probe-free verification: re-render bundle, re-run kernel."""
    t0 = time.monotonic()
    fail_reasons = []

    def verdict(decision):
        return {
            "decision": decision,
            "fail_reasons": fail_reasons,
            "n_audited": n_audited,
            "parity_pass": parity_pass,
            "wall_ms": reported_ms,
            "production_admission": PRODUCTION_ADMISSION,
            "lambda_status": LAMBDA_STATUS,
        }

    n_audited = 0
    parity_pass = 0
    reported_ms = None

    if not isinstance(chain, dict):
        raise ChainError("VERIFY:CHAIN_MALFORMED")
    if chain.get("kind") != CHAIN_KIND:
        raise ChainError("VERIFY:KIND_MISMATCH")
    if chain.get("signature") != UNSIGNED_HONEST:
        fail_reasons.append("SIGNATURE_NOT_UNSIGNED_HONEST")

    spec = chain.get("spec")
    inputs = chain.get("inputs")
    records = chain.get("records")
    prev = chain.get("prev")
    self_hash = chain.get("self_hash")

    spec_ok = True
    try:
        _validate_spec(spec, "VERIFY")
    except ChainError as exc:
        spec_ok = False
        fail_reasons.append(str(exc))
    if not _hash_is_hex64(prev or ""):
        fail_reasons.append("PREV_MALFORMED")
    if not _hash_is_hex64(self_hash or ""):
        fail_reasons.append("SELF_HASH_MALFORMED")

    recomputed = dict(chain) if isinstance(chain, dict) else {}
    if recomputed:
        recomputed["self_hash"] = ""
        try:
            expect = _sha256_hex(_strict_canon(recomputed))
        except ChainError as exc:
            expect = None
            fail_reasons.append("CHAIN_NONFINITE:" + str(exc))
        if expect is not None and self_hash != expect:
            fail_reasons.append("SELF_HASH_MISMATCH")

    if not isinstance(inputs, dict):
        fail_reasons.append("INPUTS_MALFORMED")
    if not isinstance(records, list) or not records:
        fail_reasons.append("RECORDS_MALFORMED")
        records = []

    seen = set()
    for index, record in enumerate(records):
        where = "VERIFY:RECORD[%d]" % index
        try:
            _validate_record_shape(record, where)
        except ChainError as exc:
            fail_reasons.append(str(exc))
            continue
        rel = record["relpath"]
        if rel in seen:
            fail_reasons.append(where + ":DUPLICATE_RELPATH")
            continue
        seen.add(rel)
        n_audited += 1
        try:
            rendered = _sha256_hex(_strict_canon(record))
        except ChainError as exc:
            fail_reasons.append(where + ":NONFINITE:" + str(exc))
            continue
        if not isinstance(inputs, dict) or inputs.get(rel) != rendered:
            fail_reasons.append(where + ":INPUT_HASH_MISMATCH")
            continue
        try:
            outcome = replay_record(record)
        except ChainError as exc:
            fail_reasons.append(where + ":REPLAY:" + str(exc))
            continue
        if outcome["parity"]:
            parity_pass += 1
        else:
            fail_reasons.append(where + ":PARITY_FAIL")

    if spec_ok and isinstance(inputs, dict) and seen:
        for rel in inputs:
            if rel not in seen:
                fail_reasons.append("VERIFY:INPUT_ORPHAN:" + str(rel))

    reported_ms = round((time.monotonic() - t0) * 1000.0, 3)
    decision = "VERIFIED" if not fail_reasons else "REJECTED"
    return verdict(decision)


def _demo_ops():
    return [
        ["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 1e-06}],
        [
            "layer_norm",
            {
                "in_shape": [2, 8],
                "in_dtype": "float32",
                "eps": 1e-05,
                "weight": [1.25, 0.75, 1.0, 0.5, 1.5, 0.25, 1.0, 1.0],
            },
        ],
        [
            "fused_add_rms_norm",
            {
                "in_shape": [2, 8],
                "in_dtype": "float32",
                "eps": 1e-06,
                "residual": [0.5] * 16,
            },
        ],
    ]


def synth_fixture_set(spec):
    """Deterministic fixtures chosen by bool flags.

    Every fixture is fully offline and signature-free: the kernel's tier is
    SHA3-256 integrity fingerprints, never signatures, so reports replay
    identically in every environment (given torch + numpy, the kernel's own
    hard dependencies). Honest RUN_REFUSED refusals are valid recorded
    evidence — reproducing them is a parity PASS, never a manufactured
    green. The empty_run fixture records the kernel's honest zero-depth
    run (head GENESIS, count 0, verify ok) verbatim. The nonfinite_run
    fixture records the kernel's deliberate NaN propagation through the
    receipt digest verbatim — never sanitized, never hidden.
    """
    _validate_spec(spec, "SYNTH")
    fixtures = []
    if spec["clean_run"]:
        fixtures.append(("clean", _demo_ops()))
    if spec["refused_run"]:
        fixtures.append(
            ("refused", [["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 0.0}]])
        )
    if spec["empty_run"]:
        fixtures.append(("empty", []))
    if spec["nonfinite_run"]:
        fixtures.append(
            (
                "nonfinite",
                [["layer_norm", {"in_shape": [2, 4], "in_dtype": "float32", "nonfinite": "nan"}]],
            )
        )
    if spec["multi_run"]:
        fixtures.append(("clean-run2", _demo_ops()))
    if not fixtures:
        raise ChainError("SYNTH:NO_FIXTURES_SELECTED")
    return fixtures


def build_synth_rundir(root, spec):
    """Render fixture files under root/runs/<name>/ and return records.

    Returns (records, relpaths). Each fixture's op sequence is rendered as
    strict canonical bytes (the same bytes the record embeds), so replay
    never depends on the filesystem.
    """
    fixtures = synth_fixture_set(spec)
    if not isinstance(root, str) or not root:
        raise ChainError("SYNTH:ROOT_MALFORMED")
    records = []
    relpaths = []
    for name, ops in fixtures:
        rel_ops = "runs/%s/ops.json" % name
        path_ops = os.path.join(root, rel_ops.replace("/", os.sep))
        os.makedirs(os.path.dirname(path_ops), exist_ok=True)
        with open(path_ops, "wb") as handle:
            handle.write(_strict_canon(ops))
        relpaths.append(rel_ops)
        records.append(make_record("runs/%s/receipt.json" % name, ops))
    return records, relpaths


def probe_engines():
    """MEASURE the kernel's own deterministic controls c1-c10.

    Probes are measurements, not assertions of quality: each control
    reports ok honestly. Every probe is offline. c5 inspects the chain's
    in-process records directly (the kernel has no verify_json surface);
    that access is part of the measurement, disclosed here.
    """
    probes = []

    def measure(pid, fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - probe must never crash the bundle
            ok, detail = False, "EXC:" + type(exc).__name__
        probes.append({"probe": pid, "ok": bool(ok), "detail": str(detail)})

    def _fresh_chain():
        chain = ReceiptChain()
        _emit_ops(chain, _demo_ops())
        return chain

    def _c1():
        one = [r["digest"] for r in _fresh_chain().tail(3)]
        two = [r["digest"] for r in _fresh_chain().tail(3)]
        return one == two and len(one) == 3, "emit_determinism"

    def _c2():
        rec = _fresh_chain().tail(3)[0]
        body = {key: rec[key] for key in _RECEIPT_BODY_FIELDS if key != "digest"}
        expect = ReceiptChain._digest_body(body)
        return rec["digest"] == expect, "sha3_digest_idiom"

    def _c3():
        return _fresh_chain().tail(3)[0]["prev"] == GENESIS, "genesis_linked"

    def _c4():
        recs = _fresh_chain().tail(3)
        linked = all(recs[i]["prev"] == recs[i - 1]["digest"] for i in (1, 2))
        return linked, "prev_linking"

    def _c5():
        chain = _fresh_chain()
        chain._records[0]["eps"] = 9e-06  # in-process tamper probe, disclosed
        ok, depth, first_break = chain.verify()
        return ok is False and depth == 3 and first_break == 0, "tampered_receipt_fails_closed"

    def _c6():
        chain = _fresh_chain()
        proj = _project_receipt(chain.tail(3)[0])
        raw = chain.tail(3)[0]
        omitted = all(key not in proj for key in ("ts", "signature", "receipt"))
        exact = set(proj) == set(_RECEIPT_BODY_FIELDS)
        volatile = "ts" in raw  # the raw receipt carries wall-clock we must never project
        return exact and omitted and volatile, "projection_omits_volatile_fields"

    def _c7():
        chain = ReceiptChain()
        refused = []
        try:
            _emit_ops(chain, [["rms_norm", {"in_shape": [2, 8], "eps": 0.0}]])
        except ValueError:
            refused.append("eps")
        try:
            _emit_ops(chain, [["rms_norm", {"in_shape": [2, 8], "in_dtype": "int32"}]])
        except TypeError:
            refused.append("dtype")
        try:
            _emit_ops(chain, [["rms_norm", {"in_shape": [2, 0]}]])
        except ValueError:
            refused.append("zerodim")
        return refused == ["eps", "dtype", "zerodim"], "guards_refuse_bad_params"

    def _c8():
        one = _fresh_chain()
        two = _fresh_chain()
        same = one.head() == two.head() and one.count() == two.count() == 3
        _emit_ops(one, [["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 1e-06}]])
        independent = one.count() == 4 and two.count() == 3 and one.head() != two.head()
        return same and independent, "private_chains_independent"

    def _c9():
        from . import DOCTRINE_FOOTER  # kernel's own stamped doctrine

        advisory = "Conjecture 1" in DOCTRINE_FOOTER
        honest = "honesty" in DOCTRINE_FOOTER.lower()
        return advisory and honest, "doctrine_footer_honesty"

    def _c10():
        chain = ReceiptChain()
        ok0, depth0, brk0 = chain.verify()
        _emit_ops(chain, _demo_ops())
        ok1, depth1, brk1 = chain.verify()
        return (
            GENESIS == "0" * 64
            and ok0 is True
            and depth0 == 0
            and brk0 == -1
            and ok1 is True
            and depth1 == 3
            and brk1 == -1
            and re.fullmatch(r"[0-9a-f]{64}", chain.head()) is not None
        ), "kernel_surface_complete"

    measure("c1_emit_determinism", _c1)
    measure("c2_sha3_digest_idiom", _c2)
    measure("c3_genesis_linked", _c3)
    measure("c4_prev_linking", _c4)
    measure("c5_tampered_receipt_fails_closed", _c5)
    measure("c6_projection_omits_volatile_fields", _c6)
    measure("c7_guards_refuse_bad_params", _c7)
    measure("c8_private_chains_independent", _c8)
    measure("c9_doctrine_footer_honesty", _c9)
    measure("c10_kernel_surface_complete", _c10)

    return {
        "probes": probes,
        "n_total": len(probes),
        "n_ok": sum(1 for p in probes if p["ok"]),
        "all_ok": all(p["ok"] for p in probes),
    }


def probe_machine():
    """Machine facts, number-or-UNAVAILABLE. Reported, never gating."""
    cpu = os.cpu_count()
    if isinstance(cpu, int) and cpu > 0:
        cpu_report = cpu
    else:
        cpu_report = "UNAVAILABLE"
    ram_report = "UNAVAILABLE"  # no stdlib RAM probe; honest unavailable
    return {"cpu": cpu_report, "ram": ram_report}
