# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""Portability-chain tests for szl_governed_norm (FA4/TK lane).

Verifies the portability chain over recorded governed-norm receipt runs:
fail-closed structural guards, kernel-computed parity (re-run, never
asserted), honest refusals and the honest empty run as first-class
evidence, non-finite propagation recorded verbatim, tamper evidence, the
unsigned-honest seal, and the c1-c10 kernel controls.

CPU-only; runs with torch + numpy (the kernel's own hard dependencies).
"""
import sys
from pathlib import Path

import pytest
import torch

# Import the built universal kernel package directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build" / "torch-universal"))
import szl_governed_norm as gn  # noqa: E402
from szl_governed_norm import portability as sp  # noqa: E402

ALL_FLAGS = {
    "clean_run": True,
    "refused_run": True,
    "empty_run": True,
    "nonfinite_run": True,
    "multi_run": True,
}


def _demo():
    return sp._demo_ops()


# ---- module surface ----------------------------------------------------------


def test_chain_kind():
    assert sp.CHAIN_KIND == "szl-governed-norm/portability-chain/v1"


def test_run_schema_and_admission_labels():
    assert sp.RUN_SCHEMA == "szl.norm-receipt-run/v1"
    assert sp.PRODUCTION_ADMISSION == "NOT_EVALUATED"
    assert "Conjecture 1" in sp.LAMBDA_STATUS
    assert "never signs" in sp.UNSIGNED_HONEST


def test_all_exports_present():
    for name in sp.__all__:
        assert hasattr(sp, name), name


def test_genesis_is_kernel_genesis():
    from szl_governed_norm._receipt import _GENESIS

    assert sp.GENESIS == _GENESIS == "0" * 64


# ---- strict_load -------------------------------------------------------------


def test_strict_load_roundtrip():
    text = '{"a": 1, "b": [true, null]}'
    assert sp.strict_load(text) == {"a": 1, "b": [True, None]}


def test_strict_load_refuses_duplicate_keys():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": 1, "a": 2}')
    assert "STRICT_LOAD_DUPLICATE_KEY" in str(caught.value)


def test_strict_load_refuses_nan():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": NaN}')
    assert "STRICT_LOAD_NONFINITE" in str(caught.value)


def test_strict_load_refuses_infinity():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": Infinity}')
    assert "STRICT_LOAD_NONFINITE" in str(caught.value)


def test_strict_load_refuses_non_string():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load({"not": "text"})
    assert "STRICT_LOAD_MALFORMED" in str(caught.value)


def test_strict_load_refuses_malformed_json():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load("{not json")
    assert "STRICT_LOAD_MALFORMED" in str(caught.value)


def test_strict_load_nested_duplicate():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"outer": {"x": 1, "x": 2}}')
    assert "STRICT_LOAD_DUPLICATE_KEY" in str(caught.value)


# ---- normalize_relpath -------------------------------------------------------


def test_relpath_normalizes_backslashes():
    assert sp.normalize_relpath("runs\\clean\\receipt.json") == "runs/clean/receipt.json"


def test_relpath_refuses_drive_prefix():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("C:/runs/clean.json")
    assert "RELPATH_DRIVE_PREFIX_REFUSED" in str(caught.value)


def test_relpath_refuses_absolute():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("/runs/clean.json")
    assert "RELPATH_ABSOLUTE_REFUSED" in str(caught.value)


def test_relpath_refuses_traversal():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("runs/../escape.json")
    assert "RELPATH_TRAVERSAL_REFUSED" in str(caught.value)


def test_relpath_refuses_empty_and_blank_components():
    with pytest.raises(sp.ChainError):
        sp.normalize_relpath("")
    with pytest.raises(sp.ChainError):
        sp.normalize_relpath("runs//clean.json")


def test_relpath_refuses_non_string():
    with pytest.raises(sp.ChainError):
        sp.normalize_relpath(None)


# ---- run_report / make_record ------------------------------------------------


def test_clean_run_is_measured():
    report = sp.run_report(_demo())
    assert report["schema"] == sp.RUN_SCHEMA
    assert report["state"] == "MEASURED"
    assert report["count"] == 3
    assert len(report["receipts"]) == 3
    assert report["verify"]["ok"] is True
    assert report["verify"]["depth"] == 3
    assert report["verify"]["first_break"] == -1


def test_receipt_projection_is_digest_body_only():
    report = sp.run_report(_demo())
    for rec in report["receipts"]:
        assert set(rec) == {
            "seq",
            "op",
            "in_shape",
            "in_dtype",
            "eps",
            "out_digest",
            "prev",
            "digest",
        }
        assert "ts" not in rec and "signature" not in rec and "receipt" not in rec


def test_receipts_link_genesis_first():
    report = sp.run_report(_demo())
    assert report["receipts"][0]["prev"] == sp.GENESIS
    for i in (1, 2):
        assert report["receipts"][i]["prev"] == report["receipts"][i - 1]["digest"]


def test_receipt_records_call_shape():
    report = sp.run_report([["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 1e-06}]])
    rec = report["receipts"][0]
    assert rec["op"] == "rms_norm"
    assert rec["in_shape"] == [2, 8]
    assert rec["in_dtype"] == "float32"
    assert rec["eps"] == 1e-06
    assert rec["seq"] == 0


def test_default_fixture_data_is_deterministic():
    ops = [["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 1e-06}]]
    one = sp.run_report(ops)
    two = sp.run_report(ops)
    assert one["receipts"][0]["out_digest"] == two["receipts"][0]["out_digest"]


def test_explicit_data_changes_digest():
    base = {"in_shape": [2, 2], "in_dtype": "float32", "eps": 1e-06}
    one = sp.run_report([["rms_norm", dict(base, data=[1.0, 2.0, 3.0, 4.0])]])
    two = sp.run_report([["rms_norm", dict(base, data=[4.0, 3.0, 2.0, 1.0])]])
    assert one["state"] == two["state"] == "MEASURED"
    assert one["receipts"][0]["out_digest"] != two["receipts"][0]["out_digest"]


def test_weight_changes_digest():
    base = {"in_shape": [2, 4], "in_dtype": "float32", "eps": 1e-06}
    unweighted = sp.run_report([["rms_norm", dict(base)]])
    weighted = sp.run_report([["rms_norm", dict(base, weight=[2.0, 2.0, 2.0, 2.0])]])
    assert (
        unweighted["receipts"][0]["out_digest"] != weighted["receipts"][0]["out_digest"]
    )


def test_bad_eps_is_honest_refusal():
    report = sp.run_report([["rms_norm", {"in_shape": [2, 8], "eps": 0.0}]])
    assert report["state"] == "RUN_REFUSED"
    assert report["error"] == "ValueError"
    assert "eps" in report["detail"]
    assert report["count"] == 0
    assert report["head"] == sp.GENESIS


def test_bad_dtype_is_honest_refusal():
    report = sp.run_report([["rms_norm", {"in_shape": [2, 8], "in_dtype": "int32"}]])
    assert report["state"] == "RUN_REFUSED"
    assert report["error"] == "TypeError"


def test_zero_last_dim_is_honest_refusal():
    report = sp.run_report([["rms_norm", {"in_shape": [2, 0]}]])
    assert report["state"] == "RUN_REFUSED"
    assert report["error"] == "ValueError"
    assert report["count"] == 0


def test_refusal_after_receipts_keeps_them_verbatim():
    ops = [
        ["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 1e-06}],
        ["rms_norm", {"in_shape": [2, 8], "eps": -1.0}],
    ]
    report = sp.run_report(ops)
    assert report["state"] == "RUN_REFUSED"
    assert report["count"] == 1
    assert report["receipts"][0]["op"] == "rms_norm"
    assert report["verify"]["ok"] is True


def test_empty_run_is_measured_zero_depth():
    report = sp.run_report([])
    assert report["state"] == "MEASURED"
    assert report["receipts"] == []
    assert report["count"] == 0
    assert report["head"] == sp.GENESIS
    assert report["verify"] == {"ok": True, "depth": 0, "first_break": -1}


def test_nonfinite_nan_propagates_into_digest():
    ops = [["layer_norm", {"in_shape": [2, 4], "in_dtype": "float32", "nonfinite": "nan"}]]
    report = sp.run_report(ops)
    assert report["state"] == "MEASURED"
    assert report["count"] == 1
    again = sp.run_report(ops)
    assert report["receipts"][0]["out_digest"] == again["receipts"][0]["out_digest"]


def test_nonfinite_classes_collapse_honestly_in_normalized_outputs():
    # MEASURED on the governed kernel (device run, disclosed iteration):
    # normalization arithmetic swallows the injected class before the
    # output digest is taken, so out_digest is an honest function of the
    # OUTPUT, not of the input class. The kernel's class-byte digest
    # (_tensor_digest) keeps distinct outputs distinguishable; it cannot
    # recover a class the arithmetic erased.
    def digest_for(op, kind):
        ops = [[op, {"in_shape": [2, 4], "in_dtype": "float32", "nonfinite": kind}]]
        return sp.run_report(ops)["receipts"][0]["out_digest"]

    # layer_norm: (x - mean) / sqrt(var + eps) per row; any non-finite
    # in a row drives mean/var non-finite, so every element becomes NaN
    # and all three classes share ONE all-NaN out_digest.
    ln = {digest_for("layer_norm", k) for k in ("nan", "pinf", "ninf")}
    assert len(ln) == 1

    # rms_norm: x / sqrt(mean(x^2) + eps); +Inf and -Inf both yield
    # [NaN, 0, 0, 0] (same digest), a NaN input yields all-NaN (distinct).
    assert digest_for("rms_norm", "pinf") == digest_for("rms_norm", "ninf")
    assert digest_for("rms_norm", "nan") != digest_for("rms_norm", "pinf")


def test_unknown_nonfinite_label_fails_closed():
    with pytest.raises(sp.ChainError) as caught:
        sp.run_report([["layer_norm", {"in_shape": [2, 4], "nonfinite": "bogus"}]])
    assert "OP_NONFINITE_MALFORMED" in str(caught.value)


def test_data_length_mismatch_fails_closed():
    with pytest.raises(sp.ChainError) as caught:
        sp.run_report([["rms_norm", {"in_shape": [2, 2], "data": [1.0, 2.0]}]])
    assert "OP_DATA_MALFORMED" in str(caught.value)


def test_unknown_op_fails_closed():
    with pytest.raises(sp.ChainError) as caught:
        sp.run_report([["gelu", {}]])
    assert "OPS_ENTRY_MALFORMED" in str(caught.value)


def test_attrs_not_dict_fails_closed():
    with pytest.raises(sp.ChainError) as caught:
        sp.run_report([["rms_norm", "attrs-not-a-dict"]])
    assert "OPS_ATTRS_MALFORMED" in str(caught.value)


def test_make_record_shape_and_report():
    record = sp.make_record("runs/clean/receipt.json", _demo())
    assert record["relpath"] == "runs/clean/receipt.json"
    assert record["ops"] == _demo()
    assert record["recorded_report"]["state"] == "MEASURED"
    assert record["recorded_report"]["count"] == 3


def test_make_record_normalizes_relpath():
    record = sp.make_record("runs\\clean\\receipt.json", [])
    assert record["relpath"] == "runs/clean/receipt.json"


def test_make_record_refuses_drive_path():
    with pytest.raises(sp.ChainError):
        sp.make_record("C:/runs/clean.json", [])


# ---- record identity / replay -------------------------------------------------


def test_record_id_deterministic():
    record = sp.make_record("runs/clean/receipt.json", _demo())
    assert sp.record_id(record) == sp.record_id(record)


def test_record_id_changes_with_ops():
    one = sp.make_record("runs/a/receipt.json", [["rms_norm", {"in_shape": [2, 8]}]])
    two = sp.make_record("runs/a/receipt.json", [["layer_norm", {"in_shape": [2, 8]}]])
    assert sp.record_id(one) != sp.record_id(two)


def test_record_id_validates_shape():
    with pytest.raises(sp.ChainError) as caught:
        sp.record_id({"relpath": "a.json", "ops": []})
    assert "RECORD_MISSING_FIELD" in str(caught.value)


def test_replay_parity_true_for_honest_record():
    record = sp.make_record("runs/clean/receipt.json", _demo())
    outcome = sp.replay_record(record)
    assert outcome["parity"] is True
    assert outcome["relpath"] == record["relpath"]
    assert outcome["replayed_report"]["state"] == "MEASURED"


def test_replay_parity_false_when_report_tampered():
    record = sp.make_record("runs/clean/receipt.json", _demo())
    record["recorded_report"]["receipts"][0]["out_digest"] = "f" * 64
    outcome = sp.replay_record(record)
    assert outcome["parity"] is False


def test_replay_parity_true_for_refusal():
    record = sp.make_record("runs/refused/receipt.json", [["rms_norm", {"in_shape": [2, 8], "eps": 0.0}]])
    assert sp.replay_record(record)["parity"] is True


def test_replay_validates_shape():
    with pytest.raises(sp.ChainError):
        sp.replay_record({"relpath": "a.json", "ops": [], "recorded_report": []})


# ---- build_chain --------------------------------------------------------------


def test_build_chain_seals_honest_bundle():
    records = [sp.make_record("runs/clean/receipt.json", _demo())]
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    assert chain["kind"] == sp.CHAIN_KIND
    assert chain["signature"] == sp.UNSIGNED_HONEST
    assert chain["production_admission"] == "NOT_EVALUATED"
    assert chain["prev"] == sp.GENESIS
    assert chain["labels"]["parity"].startswith("recomputed")


def test_self_hash_is_hex64_and_recomputable():
    records = [sp.make_record("runs/clean/receipt.json", _demo())]
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    assert len(chain["self_hash"]) == 64
    import hashlib
    import json as _json

    blanked = dict(chain)
    blanked["self_hash"] = ""
    expect = hashlib.sha256(
        _json.dumps(blanked, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert chain["self_hash"] == expect


def test_build_chain_inputs_keyed_by_relpath():
    records = [
        sp.make_record("runs/clean/receipt.json", _demo()),
        sp.make_record("runs/empty/receipt.json", []),
    ]
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    assert set(chain["inputs"]) == {"runs/clean/receipt.json", "runs/empty/receipt.json"}


def test_build_chain_duplicate_relpath_refused():
    records = [
        sp.make_record("runs/clean/receipt.json", []),
        sp.make_record("runs\\clean\\receipt.json", []),
    ]
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain(records, dict(ALL_FLAGS))
    assert "BUILD:DUPLICATE_RELPATH" in str(caught.value)


def test_build_chain_no_records_refused():
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([], dict(ALL_FLAGS))
    assert "BUILD:NO_RECORDS" in str(caught.value)


def test_build_chain_prev_malformed():
    records = [sp.make_record("runs/clean/receipt.json", [])]
    with pytest.raises(sp.ChainError):
        sp.build_chain(records, dict(ALL_FLAGS), prev="not-a-hash")


def test_build_chain_custom_prev_hex():
    records = [sp.make_record("runs/clean/receipt.json", [])]
    chain = sp.build_chain(records, dict(ALL_FLAGS), prev="a" * 64)
    assert chain["prev"] == "a" * 64


def test_build_chain_unknown_spec_flag():
    records = [sp.make_record("runs/clean/receipt.json", [])]
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain(records, dict(ALL_FLAGS, oops=True))
    assert "SPEC_UNKNOWN_FLAG" in str(caught.value)


def test_build_chain_missing_spec_flag():
    spec = dict(ALL_FLAGS)
    del spec["empty_run"]
    records = [sp.make_record("runs/clean/receipt.json", [])]
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain(records, spec)
    assert "SPEC_MISSING_FLAG:empty_run" in str(caught.value)


def test_build_chain_non_bool_flag():
    records = [sp.make_record("runs/clean/receipt.json", [])]
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain(records, dict(ALL_FLAGS, clean_run=1))
    assert "SPEC_FLAG_NOT_BOOL:clean_run" in str(caught.value)


def test_build_chain_spec_not_dict():
    records = [sp.make_record("runs/clean/receipt.json", [])]
    with pytest.raises(sp.ChainError):
        sp.build_chain(records, ["clean_run"])


# ---- verify_receipts -----------------------------------------------------------


def test_verify_honest_bundle_verifies(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["fail_reasons"] == []
    assert verdict["n_audited"] == len(records)
    assert verdict["parity_pass"] == len(records)


def test_verify_kind_mismatch_raises():
    records = [sp.make_record("runs/clean/receipt.json", [])]
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["kind"] = "someone/else/v1"
    with pytest.raises(sp.ChainError) as caught:
        sp.verify_receipts(chain)
    assert "VERIFY:KIND_MISMATCH" in str(caught.value)


def test_verify_non_dict_raises():
    with pytest.raises(sp.ChainError):
        sp.verify_receipts(["not", "a", "chain"])


def test_verify_tampered_record_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    records[0]["recorded_report"]["receipts"][0]["out_digest"] = "0" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    # The seal catches the tamper: rendered record bytes no longer match inputs.
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_parity_fail_rejected(tmp_path):
    # With the seal's input hash RE-COMPUTED over the tampered record (so the
    # tamper reaches the parity stage honestly), the re-run kernel must still
    # refuse to confirm a forged report.
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    records[0]["recorded_report"]["receipts"][0]["out_digest"] = "f" * 64
    chain["inputs"][records[0]["relpath"]] = sp._sha256_hex(sp._strict_canon(records[0]))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("PARITY_FAIL" in r for r in verdict["fail_reasons"])


def test_verify_input_hash_mismatch_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    rel = records[0]["relpath"]
    chain["inputs"][rel] = "0" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_orphan_input_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["inputs"]["runs/ghost/receipt.json"] = "0" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_ORPHAN" in r for r in verdict["fail_reasons"])


def test_verify_self_hash_mismatch_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["self_hash"] = "b" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "SELF_HASH_MISMATCH" in verdict["fail_reasons"]


def test_verify_signature_must_be_unsigned_honest(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["signature"] = "SIGNED-BY-SOMEONE"
    verdict = sp.verify_receipts(chain)
    assert "SIGNATURE_NOT_UNSIGNED_HONEST" in verdict["fail_reasons"]


def test_verify_prev_malformed_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["prev"] = "zzz"
    verdict = sp.verify_receipts(chain)
    assert "PREV_MALFORMED" in verdict["fail_reasons"]


def test_verify_records_missing_rejected():
    chain = {
        "kind": sp.CHAIN_KIND,
        "spec": dict(ALL_FLAGS),
        "inputs": {},
        "records": [],
        "prev": sp.GENESIS,
        "signature": sp.UNSIGNED_HONEST,
        "production_admission": sp.PRODUCTION_ADMISSION,
        "lambda_status": sp.LAMBDA_STATUS,
        "labels": sp.LABELS_HONESTY["labels"],
        "self_hash": "0" * 64,
    }
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "RECORDS_MALFORMED" in verdict["fail_reasons"]


def test_verify_spec_malformed_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["spec"] = {"clean_run": "yes"}
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("SPEC" in r for r in verdict["fail_reasons"])


def test_verify_duplicate_relpath_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["records"].append(dict(chain["records"][0]))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("DUPLICATE_RELPATH" in r for r in verdict["fail_reasons"])


def test_verify_malformed_record_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    chain["records"][1] = {"relpath": "runs/broken/receipt.json"}
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("RECORD" in r for r in verdict["fail_reasons"])


def test_verify_nonfinite_record_rejected(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    # Inject a non-finite op AFTER sealing: strict canonicalization must
    # refuse it fail-closed instead of serializing it.
    chain["records"][0]["ops"] = [["rms_norm", {"in_shape": [1, 1], "eps": float("inf")}]]
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("NONFINITE" in r for r in verdict["fail_reasons"])


def test_verify_does_not_mutate_chain(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    before = sp.canonical(chain)
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert sp.canonical(chain) == before


def test_verdict_reports_but_never_gates(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    verdict = sp.verify_receipts(chain)
    assert isinstance(verdict["wall_ms"], (int, float))
    assert verdict["production_admission"] == "NOT_EVALUATED"
    assert "Conjecture 1" in verdict["lambda_status"]


def test_verify_json_roundtrip_still_verifies(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    loaded = sp.strict_load(sp.canonical(chain).decode("utf-8"))
    assert loaded == chain
    assert sp.verify_receipts(loaded)["decision"] == "VERIFIED"


# ---- synth fixtures -------------------------------------------------------------


def test_synth_fixture_set_all_flags():
    fixtures = sp.synth_fixture_set(dict(ALL_FLAGS))
    names = [name for name, _ in fixtures]
    assert names == ["clean", "refused", "empty", "nonfinite", "clean-run2"]


def test_synth_no_flags_selected():
    spec = {flag: False for flag in sp.SYNTH_SPEC_FLAGS}
    with pytest.raises(sp.ChainError) as caught:
        sp.synth_fixture_set(spec)
    assert "SYNTH:NO_FIXTURES_SELECTED" in str(caught.value)


def test_synth_refused_fixture_is_honest_refusal():
    fixtures = dict(sp.synth_fixture_set(dict(ALL_FLAGS)))
    report = sp.run_report(fixtures["refused"])
    assert report["state"] == "RUN_REFUSED"
    assert sp.replay_record(sp.make_record("runs/refused/receipt.json", fixtures["refused"]))["parity"] is True


def test_synth_empty_fixture_is_genesis_head():
    fixtures = dict(sp.synth_fixture_set(dict(ALL_FLAGS)))
    report = sp.run_report(fixtures["empty"])
    assert report["state"] == "MEASURED"
    assert report["head"] == sp.GENESIS
    assert report["count"] == 0


def test_synth_nonfinite_fixture_replays(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), {"clean_run": False, "refused_run": False, "empty_run": False, "nonfinite_run": True, "multi_run": False})
    assert len(records) == 1
    assert sp.replay_record(records[0])["parity"] is True


def test_synth_multi_run_same_ops_as_clean():
    fixtures = dict(sp.synth_fixture_set(dict(ALL_FLAGS)))
    assert fixtures["clean-run2"] == fixtures["clean"]


def test_build_synth_rundir_writes_files(tmp_path):
    records, relpaths = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    assert len(records) == 5 and len(relpaths) == 5
    for rel in relpaths:
        assert (tmp_path / rel).is_file()
    assert (tmp_path / "runs" / "clean" / "ops.json").is_file()


def test_build_synth_rundir_records_verify(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    assert sp.verify_receipts(chain)["decision"] == "VERIFIED"


def test_build_synth_rundir_root_malformed():
    with pytest.raises(sp.ChainError):
        sp.build_synth_rundir("", dict(ALL_FLAGS))


# ---- probes ----------------------------------------------------------------------


def test_probe_engines_all_ok():
    result = sp.probe_engines()
    assert result["n_total"] == 10
    assert result["all_ok"] is True
    assert result["n_ok"] == 10


def test_probe_engines_names():
    result = sp.probe_engines()
    names = [p["probe"] for p in result["probes"]]
    assert names[0] == "c1_emit_determinism"
    assert names[-1] == "c10_kernel_surface_complete"


def test_probe_fields_honest():
    result = sp.probe_engines()
    for probe in result["probes"]:
        assert set(probe) == {"probe", "ok", "detail"}
        assert isinstance(probe["ok"], bool)


def test_tamper_probe_measures_fail_closed():
    result = sp.probe_engines()
    by_name = {p["probe"]: p for p in result["probes"]}
    assert by_name["c5_tampered_receipt_fails_closed"]["ok"] is True


def test_doctrine_probe_measures_footer():
    result = sp.probe_engines()
    by_name = {p["probe"]: p for p in result["probes"]}
    assert by_name["c9_doctrine_footer_honesty"]["ok"] is True


def test_probe_machine_reports_or_unavailable():
    machine = sp.probe_machine()
    cpu = machine["cpu"]
    assert (isinstance(cpu, int) and cpu > 0) or cpu == "UNAVAILABLE"
    assert machine["ram"] == "UNAVAILABLE"


# ---- integration with the kernel's own surface -------------------------------------


def test_kernel_reports_still_work_alongside():
    # The port must not perturb the kernel's own governance surface.
    before = gn.receipt_count()
    chain = gn.ReceiptChain()
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 7.0
    gn.rms_norm(x, eps=1e-6, chain=chain)
    ok, depth, first_break = chain.verify()
    assert ok is True and depth == 1 and first_break == -1
    assert gn.receipt_count() == before  # private chain never touched the default


def test_port_report_matches_kernel_chain_state():
    ops = [["rms_norm", {"in_shape": [2, 8], "in_dtype": "float32", "eps": 1e-06}]]
    report = sp.run_report(ops)
    chain = gn.ReceiptChain()
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 7.0
    gn.rms_norm(x, eps=1e-6, chain=chain)
    kernel_rec = chain.tail(1)[0]
    assert report["receipts"][0]["out_digest"] == kernel_rec["out_digest"]
    assert report["head"] == chain.head()


def test_full_bundle_end_to_end(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), dict(ALL_FLAGS))
    chain = sp.build_chain(records, dict(ALL_FLAGS))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["n_audited"] == 5
    assert verdict["parity_pass"] == 5
