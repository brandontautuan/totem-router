"""Check the released benchmark and its stored reference scores, without loading a model.

usage: python eval/verify_reference.py                             the released files next to this script
       python eval/verify_reference.py --fixture GATE REFERENCE    other files; makes no claim about the release

Python 3.10+ standard library only. Release mode requires the exact released bytes (SHA-256), then valid structure, then
the expected counts. It recomputes decisions from stored scores. It does not run the router, so it cannot show that the
published weights produced those scores, or that the answer key is right.

Some rules apply to evidence files only, and are stricter than the router API:
- Candidate ids "NONE" and "?" are refused, because the answer key and the score list use them to mean "no agent fits".
- The two rows of a pair must hold identical candidates. A null sharedContext sorts like an omitted one, as in the router,
  but one row may not say null where the other omits the field.

Prints a JSON report. Exit status: 0 passed, 2 usage error or unreadable file, 3 not the released bytes, 4 invalid
evidence, 5 valid release bytes but not the expected counts. Counts are printed only with exit status 0 or 5.
"""
import argparse, collections, hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE_SHA256 = {
    "gate": "fc716f54e45caa15593d39ae113959b86294f55ae25c22c7eb71ac1944f38725",
    "reference": "1a3ce42bacb0a115db8913bd32afcdfc380fee52957c7a4afc1e187d5f3ec82a",
}
EXPECTED = {"rows": 466, "pairs": 233, "distinctInputs": 233, "correct": 464, "wrong": 0, "missed": 2, "flips": 0,
             "pairsWithDifferentScores": 0, "wrongKeys": [], "missedKeys": ["U029/fwd", "U029/rev"]}
KINDS = ("orchestrator", "specialist")
MAX_CANDIDATES = 64
NONE = "NONE"
RESERVED_IDS = (NONE, "?")
MAX_DEPTH = 32
MAX_LISTED = 20  # problems printed in full; problemCounts always covers all of them


# --- Reading: strict JSON Lines ---

class Refused(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def unique_members(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise Refused("JSON_DUPLICATE_MEMBER", "an object repeats a member")
    return out


def finite(token):
    if not math.isfinite(float(token)):
        raise Refused("NUMBER_NOT_FINITE", "a number is NaN, infinite or too large")
    return float(token)


def shallow(value, levels=MAX_DEPTH):
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return levels > 0 and all(shallow(child, levels - 1) for child in children)


def parse(line):
    try:
        row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_members, parse_constant=finite, parse_float=finite)
    except Refused:
        raise
    except (ValueError, RecursionError):
        raise Refused("JSON_MALFORMED", "the line is not one valid JSON value") from None
    if not shallow(row):
        raise Refused("JSON_MALFORMED", "the line is nested too deeply")
    if not isinstance(row, dict):
        raise Refused("JSON_NOT_OBJECT", "the line is not a JSON object")
    return row


def read(data, file, problem):
    """Rows by key, plus whether every line gave one. Without that, coverage cannot be judged."""
    rows, complete = {}, True
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    if not lines:
        problem("FILE_EMPTY", "the file has no rows", file)
        complete = False
    for number, line in enumerate(lines, 1):
        try:
            row = parse(line)
        except Refused as e:
            problem(e.code, str(e), file, number)
            complete = False
            continue
        key = row.get("key")
        if not isinstance(key, str) or key[-4:] not in ("/fwd", "/rev") or len(key) == 4:
            problem(f"{file.upper()}_KEY", 'the key must be "<id>/fwd" or "<id>/rev"', file, number)
            complete = False
        elif key in rows:
            problem(f"{file.upper()}_KEY_DUPLICATE", "the key appears twice", file, number, key)
        else:
            rows[key] = row
    return rows, complete


# --- Structure: each check yields (code, message) ---

def strings(value):
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def is_score(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an integer beyond the float range
        return False


def valid_candidate(c):
    return (isinstance(c, dict) and isinstance(c.get("id"), str) and c["id"] != "" and isinstance(c.get("name"), str)
            and strings(c.get("capabilities")) and isinstance(c.get("sharedContext"), (str, type(None))))


def check_gate(row):
    if row.get("kind") not in KINDS:
        yield "GATE_KIND", "kind must be orchestrator or specialist"
    if not isinstance(row.get("task"), str) or not row["task"].strip():
        yield "GATE_TASK", "task must be a non-empty string"
    if not all(isinstance(row.get(name, ""), str) for name in ("set", "cat")):
        yield "GATE_METADATA", "set and cat must be strings when present"
    cands = row.get("candidates")
    if not isinstance(cands, list) or not 1 <= len(cands) <= MAX_CANDIDATES:
        yield "GATE_ROSTER_SIZE", f"candidates must be a list of 1 to {MAX_CANDIDATES} agents"
        return
    if not all(map(valid_candidate, cands)):
        yield "GATE_CANDIDATE", "a candidate has a missing or mistyped field"
        return
    ids = [c["id"] for c in cands]
    if len(set(ids)) != len(ids):
        yield "GATE_ID_DUPLICATE", "candidate ids repeat"
    if set(ids) & set(RESERVED_IDS):
        yield "GATE_ID_RESERVED", 'an evidence file cannot use the candidate ids "NONE" or "?"'
    ok = row.get("ok")
    if not strings(ok) or not ok or len(set(ok)) != len(ok) or (ok != [NONE] and not set(ok) <= set(ids) - {NONE}):
        yield "GATE_ANSWER", 'ok must list distinct ids from the roster, or be exactly ["NONE"]'


def canonical(cands):
    """The router's order (totem_router/encoding.py): sorted capabilities, shared context, name, id."""
    return sorted(cands, key=lambda c: (sorted(c["capabilities"]), c.get("sharedContext") or "", c["name"], c["id"]))


def check_reference(row, cands):
    ids = [c["id"] for c in canonical(cands)]
    order, scores = row.get("order"), row.get("scores")
    if not strings(order) or sorted(order) != sorted(ids):
        yield "REF_ORDER", "order must list every candidate id exactly once"
    elif order != ids:
        yield "REF_ORDER_NOT_CANONICAL", "order is not the router's canonical order"
    if not isinstance(scores, list) or len(scores) != 1 + len(ids):
        yield "REF_SCORE_SHAPE", 'scores must hold one value for "?" and one per candidate'
    if isinstance(scores, list) and not all(map(is_score, scores)):
        yield "REF_SCORE_VALUE", "every score must be a finite number"


def text(value):
    """Comparable form that, unlike ==, keeps 1, 1.0 and true apart."""
    return json.dumps(value, sort_keys=True)


def check_pair(fwd, rev):
    rest = [text({k: v for k, v in row.items() if k not in ("key", "candidates", "ok")}) for row in (fwd, rev)]
    if rest[0] != rest[1]:
        yield "PAIR_FIELD", "a field other than the roster differs from the /fwd row"
    if set(fwd["ok"]) != set(rev["ok"]):
        yield "PAIR_ANSWER", "ok differs from the /fwd row"
    a, b = ([text(c) for c in row["candidates"]] for row in (fwd, rev))
    if sorted(a) != sorted(b):
        yield "PAIR_CANDIDATE", "the candidates differ from the /fwd row"
    elif a != b[::-1]:
        yield "PAIR_NOT_REVERSED", "the roster is not the /fwd roster reversed"


def check(gate, gate_complete, ref, ref_complete, problem):
    sound = set()
    for key, row in gate.items():
        found = list(check_gate(row))
        for code, message in found:
            problem(code, message, "gate", key=key)
        if not found:
            sound.add(key)
        if key not in ref and ref_complete:
            problem("REF_MISSING", "the gate row has no reference scores", "reference", key=key)
    for key, row in ref.items():
        if key not in gate and gate_complete:
            problem("REF_EXTRA", "the reference scores have no gate row", "reference", key=key)
        for code, message in check_reference(row, gate[key]["candidates"]) if key in sound else ():
            problem(code, message, "reference", key=key)
    for key in gate:
        mate = key[:-4] + ("/rev" if key.endswith("/fwd") else "/fwd")
        if mate not in gate and gate_complete:
            problem("PAIR_INCOMPLETE", f"{mate} is missing", "gate", key=key)
        elif key.endswith("/rev") and {key, mate} <= sound:
            for code, message in check_pair(gate[mate], gate[key]):
                problem(code, message, "gate", key=key)


# --- Scoring, with the released margin of 0 ---

def choose(scores, order):
    """Highest score wins, the first in canonical order on a tie. An agent must score strictly above "?"."""
    best = max(range(1, len(scores)), key=lambda i: scores[i])
    return order[best - 1] if scores[best] > scores[0] else NONE


def encoded(row):
    """What the router encodes for this row. Equal values mean the model is given the same input."""
    return text([row["kind"], row["task"], [[c["name"], c["capabilities"], c.get("sharedContext") or ""]
                                            for c in canonical(row["candidates"])]])


def score(gate, ref):
    choice = {key: choose(ref[key]["scores"], ref[key]["order"]) for key in gate}
    unacceptable = sorted(key for key, row in gate.items() if choice[key] not in row["ok"])
    missed = [key for key in unacceptable if choice[key] == NONE]
    wrong = [key for key in unacceptable if choice[key] != NONE]
    pairs = [(key, key[:-4] + "/rev") for key in gate if key.endswith("/fwd")]
    return {"rows": len(gate), "pairs": len(pairs), "distinctInputs": len(set(map(encoded, gate.values()))),
            "correct": len(gate) - len(unacceptable), "wrong": len(wrong), "missed": len(missed),
            "flips": sum(choice[f] != choice[r] for f, r in pairs),
            "pairsWithDifferentScores": sum(ref[f]["scores"] != ref[r]["scores"] for f, r in pairs),
            "wrongKeys": wrong, "missedKeys": missed}


# --- Report ---

def verify(gate_bytes, reference_bytes, release):
    """Returns (exit status, report)."""
    problems = []

    def problem(code, message, file, line=None, key=None):
        problems.append({"code": code, "file": file, "line": line, "key": key, "message": message})

    data = {"gate": gate_bytes, "reference": reference_bytes}
    sha256 = {name: hashlib.sha256(b).hexdigest() for name, b in data.items()}
    if release:
        for name in data:
            if sha256[name] != RELEASE_SHA256[name]:
                problem("INPUT_NOT_PINNED", "not the released bytes (converting line endings also causes this)", name)
    pinned = not problems
    gate, gate_complete = read(gate_bytes, "gate", problem)
    ref, ref_complete = read(reference_bytes, "reference", problem)
    check(gate, gate_complete, ref, ref_complete, problem)
    valid = all(p["code"] == "INPUT_NOT_PINNED" for p in problems)
    results = None if problems else score(gate, ref)
    if not pinned:
        code, status = 3, "REFUSED: not the released files"
    elif not valid:
        code, status = 4, "REFUSED: invalid evidence"
    elif release and results != EXPECTED:
        code, status = 5, "MISMATCH: not the expected counts"
    else:
        code, status = 0, "PASS: released reference scores give the expected counts" if release else "PASS: fixture is valid"
    return code, {
        "mode": "release" if release else "fixture", "status": status,
        "releasedBytes": ("match" if pinned else "mismatch") if release else "not checked",
        "structure": "valid" if valid else "invalid", "sha256": sha256, "results": results,
        "matchesExpectedCounts": None if results is None else results == EXPECTED,
        "problemCounts": dict(sorted(collections.Counter(p["code"] for p in problems).items())), "problems": problems[:MAX_LISTED]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", nargs=2, metavar=("GATE", "REFERENCE"), help="check these files instead of the release")
    a = ap.parse_args(argv)
    paths = a.fixture or [os.path.join(HERE, name) for name in ("gate.jsonl", "reference_scores.jsonl")]
    data = []
    for path in paths:
        try:
            with open(path, "rb") as f:
                data.append(f.read())
        except OSError as e:
            print(f"cannot read {path!a}: {e.strerror}", file=sys.stderr)
            return 2
    code, report = verify(*data, release=not a.fixture)
    print(json.dumps(report, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
