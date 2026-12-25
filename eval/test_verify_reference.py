"""Tests for verify_reference.py. Standard library only: python eval/test_verify_reference.py"""
import collections, importlib.util, json, os, random, shutil, subprocess, sys, tempfile, unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_reference as vr  # noqa: E402

RELEASED = []
for name in ("gate.jsonl", "reference_scores.jsonl"):
    with open(os.path.join(HERE, name), "rb") as f:
        RELEASED.append(f.read())


def load_encoding():
    """The router's own encoding.py, with torch stubbed: sorting, prompts and decide() need no model."""
    spec = importlib.util.spec_from_file_location("encoding", os.path.join(HERE, "..", "totem_router", "encoding.py"))
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, torch=mock.Mock()):
        spec.loader.exec_module(module)
    return module


def fixture():
    """One valid pair. Canonical order is x, y (by capabilities); x is right and scores highest."""
    x = {"id": "x", "name": "X", "capabilities": ["read logs"], "sharedContext": "EU"}
    y = {"id": "y", "name": "Y", "capabilities": ["refunds"]}
    row = {"set": "s", "cat": "c", "kind": "specialist", "task": "Find the error", "ok": ["x"]}
    gate = [{"key": "T1/fwd", **row, "candidates": [y, x]}, {"key": "T1/rev", **row, "candidates": [x, y]}]
    ref = [{"key": g["key"], "scores": [1.0, 3.0, 2.0], "order": ["x", "y"]} for g in gate]
    return json.loads(json.dumps([gate, ref]))  # a copy, so that a change to one row stays there


def lines(rows):
    return b"".join((r if isinstance(r, bytes) else json.dumps(r).encode()) + b"\n" for r in rows)


def check(gate, ref, release=False):
    code, report = vr.verify(*(x if isinstance(x, bytes) else lines(x) for x in (gate, ref)), release=release)
    return code, report, set(report["problemCounts"])


def first_x(row):
    return next(c for c in row["candidates"] if c["id"] == "x")


class Release(unittest.TestCase):
    def test_released_files_give_the_expected_counts(self):
        code, report, _ = check(*RELEASED, release=True)
        self.assertEqual((code, report["releasedBytes"], report["structure"]), (0, "match", "valid"))
        self.assertEqual(report["results"], {
            "rows": 466, "pairs": 233, "distinctInputs": 233, "correct": 464, "wrong": 0, "missed": 2, "flips": 0,
            "pairsWithDifferentScores": 0, "wrongKeys": [], "missedKeys": ["U029/fwd", "U029/rev"]})

    def test_changed_release_files_are_refused_even_when_valid(self):
        gate, ref = RELEASED
        reordered = b"".join(reversed(ref.splitlines(keepends=True)))
        for name, files in {"score, in both rows of a pair": (gate, ref.replace(b"25.375", b"25.5", 2)), "row order": (gate, reordered),
                            "space": (gate.replace(b"}\n", b"} \n", 1), ref)}.items():
            with self.subTest(name):
                code, report, codes = check(*files, release=True)
                self.assertEqual((code, codes, report["structure"], report["results"]), (3, {"INPUT_NOT_PINNED"}, "valid", None))
                code, report, _ = check(*files)
                self.assertEqual((code, report["releasedBytes"], report["matchesExpectedCounts"]), (0, "not checked", True))

    def test_unexpected_counts_fail(self):
        with mock.patch.dict(vr.EXPECTED, correct=466):
            self.assertEqual(check(*RELEASED, release=True)[0], 5)

    def test_command_line(self):
        """In a copied eval/ folder with no repository around it, and with model libraries and sockets blocked."""
        guard = ("import runpy, sys\nfor m in ('torch', 'transformers', 'peft', 'huggingface_hub', 'socket'): sys.modules[m] = None\n"
                 "sys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name='__main__')")
        with tempfile.TemporaryDirectory() as d:
            script, gate, ref = (shutil.copy(os.path.join(HERE, n), d) for n in ("verify_reference.py", "gate.jsonl", "reference_scores.jsonl"))

            def run(*args):
                done = subprocess.run([sys.executable, "-c", guard, script, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return done.returncode, done.stdout
            first = run()
            self.assertEqual(first[0], 0)
            self.assertEqual(first, run())
            self.assertEqual(json.loads(run("--fixture", gate, ref)[1])["mode"], "fixture")
            self.assertEqual(run("--fixture", gate, os.path.join(d, "absent")), (2, b""))
            self.assertEqual(run("--fixture", gate), (2, b""))
            self.assertEqual(run("--fixture", ref, gate)[0], 4)
            with open(ref, "ab") as f:
                f.write(b"{}\n")
            self.assertEqual(run()[0], 3)


class InvalidEvidence(unittest.TestCase):
    """Each case makes one change to a valid pair and must be refused for exactly that reason."""

    def refuse(self, expected, name, change):
        with self.subTest(name, code=expected):
            gate, ref = fixture()
            change(gate, ref)
            code, report, codes = check(gate, ref)
            self.assertEqual((code, codes, report["results"], report["matchesExpectedCounts"]), (4, {expected}, None, None))

    def test_json(self):
        def raw(old, new):
            def change(gate, ref):
                ref[0] = json.dumps(ref[0]).encode().replace(old, new, 1)
            return change
        for code, name, change in [
            ("JSON_MALFORMED", "truncated", raw(b"]}", b"]")), ("JSON_MALFORMED", "two values", raw(b"]}", b"]} {}")),
            ("JSON_MALFORMED", "bad UTF-8", raw(b"T1", b"\xff")), ("JSON_MALFORMED", "blank line", lambda g, r: r.insert(1, b"")),
            ("JSON_MALFORMED", "deep nesting", raw(b"]}", b'], "a": ' + b"[" * 99999 + b"]" * 99999 + b"}")),
            ("JSON_MALFORMED", "nesting the parser allows", raw(b"]}", b'], "a": ' + b"[" * 40 + b"]" * 40 + b"}")),
            ("JSON_NOT_OBJECT", "array", lambda g, r: r.append(b"[]")), ("FILE_EMPTY", "empty file", lambda g, r: r.clear()),
            ("JSON_DUPLICATE_MEMBER", "repeated member", raw(b"{", b'{"key": "T1/fwd", ')),
            ("JSON_DUPLICATE_MEMBER", "repeated member, escaped", raw(b"{", b'{"\\u006bey": "T1/fwd", ')),
            ("NUMBER_NOT_FINITE", "NaN", raw(b"3.0", b"NaN")), ("NUMBER_NOT_FINITE", "Infinity", raw(b"3.0", b"-Infinity")),
            ("NUMBER_NOT_FINITE", "1e999", raw(b"3.0", b"1e999")),
        ]:
            self.refuse(code, name, change)

    def test_coverage(self):
        for code, name, change in [
            ("REF_MISSING", "missing reference row", lambda g, r: r.pop()),
            ("REF_EXTRA", "extra reference row", lambda g, r: r.append(dict(r[0], key="T2/fwd"))),
            ("REFERENCE_KEY_DUPLICATE", "repeated reference row", lambda g, r: r.append(dict(r[0], scores=[9.0, 1.0, 1.0]))),
            ("GATE_KEY_DUPLICATE", "repeated gate row", lambda g, r: g.append(g[0])),
            ("PAIR_INCOMPLETE", "no reverse row", lambda g, r: (g.pop(), r.pop())),
            ("PAIR_INCOMPLETE", "no forward row", lambda g, r: (g.pop(0), r.pop(0))),
            ("GATE_KEY", "key without a direction", lambda g, r: g.append(dict(g[0], key="T1"))),
        ]:
            self.refuse(code, name, change)

    def test_gate_fields(self):
        def both(**fields):
            return lambda g, r: [row.update(fields) for row in g]

        def cand(**fields):
            return lambda g, r: [first_x(row).update(fields) for row in g]
        many = [{"id": str(i), "name": "", "capabilities": []} for i in range(65)]
        for code, change in [
            ("GATE_KIND", both(kind="manager")), ("GATE_TASK", both(task=" \n")), ("GATE_TASK", both(task=5)), ("GATE_METADATA", both(cat=5)),
            ("GATE_ROSTER_SIZE", both(candidates=[])), ("GATE_ROSTER_SIZE", both(candidates=many)), ("GATE_ROSTER_SIZE", both(candidates={})),
            ("GATE_CANDIDATE", both(candidates=["x"])), ("GATE_CANDIDATE", cand(id="")), ("GATE_CANDIDATE", cand(id=1)),
            ("GATE_CANDIDATE", cand(name=None)), ("GATE_CANDIDATE", cand(capabilities="a")), ("GATE_CANDIDATE", cand(capabilities=[1])),
            ("GATE_CANDIDATE", cand(sharedContext=0)), ("GATE_CANDIDATE", cand(sharedContext=False)), ("GATE_CANDIDATE", cand(sharedContext=[])),
            ("GATE_ID_DUPLICATE", cand(id="y")), ("GATE_ID_RESERVED", cand(id="NONE")), ("GATE_ID_RESERVED", cand(id="?")),
            ("GATE_ANSWER", both(ok=[])), ("GATE_ANSWER", both(ok="x")), ("GATE_ANSWER", both(ok=["z"])), ("GATE_ANSWER", both(ok=["x", "x"])),
            ("GATE_ANSWER", both(ok=["x", "NONE"])),
        ]:
            if code.startswith("GATE_ID"):  # the answer key must stay valid for the id to be the only problem
                change = lambda g, r, change=change: (change(g, r), [row.update(ok=["y"]) for row in g])
            self.refuse(code, "gate", change)

    def test_reference_fields(self):
        for code, name, fields in [
            ("REF_ORDER", "repeats", {"order": ["x", "y", "y"]}), ("REF_ORDER", "omits", {"order": ["x"]}),
            ("REF_ORDER", "adds", {"order": ["x", "y", "z"]}),
            ("REF_ORDER", "missing", {"order": None}), ("REF_ORDER_NOT_CANONICAL", "swapped", {"order": ["y", "x"]}),
            ("REF_SCORE_SHAPE", "short", {"scores": [1.0, 3.0]}), ("REF_SCORE_SHAPE", "long", {"scores": [1.0, 3.0, 2.0, 0.0]}),
            ("REF_SCORE_VALUE", "boolean", {"scores": [1.0, True, 2.0]}), ("REF_SCORE_VALUE", "string", {"scores": [1.0, "3", 2.0]}),
            ("REF_SCORE_VALUE", "null", {"scores": [1.0, None, 2.0]}), ("REF_SCORE_VALUE", "huge integer", {"scores": [1.0, 10 ** 400, 2.0]}),
        ]:
            self.refuse(code, name, lambda g, r, fields=fields: r[0].update(fields))

    def test_pairs(self):
        for code, name, change in [
            ("PAIR_FIELD", "task", lambda g, r: g[1].update(task="Other")), ("PAIR_FIELD", "extra field", lambda g, r: g[1].update(note=1)),
            ("PAIR_FIELD", "1 and true", lambda g, r: (g[0].update(note=1), g[1].update(note=True))),
            ("PAIR_ANSWER", "ok", lambda g, r: g[1].update(ok=["y"])), ("PAIR_CANDIDATE", "name", lambda g, r: first_x(g[1]).update(name="Z")),
            ("PAIR_NOT_REVERSED", "same order", lambda g, r: g[1]["candidates"].reverse()),
        ]:
            self.refuse(code, name, change)


class Decisions(unittest.TestCase):
    def outcome(self, fwd, rev=None, ok=("x",)):
        gate, ref = fixture()
        for row, scores in zip(ref, (fwd, rev or fwd)):
            row["scores"] = scores
        for row in gate:
            row["ok"] = list(ok)
        code, report, _ = check(gate, ref)
        self.assertEqual((code, report["matchesExpectedCounts"]), (0, False))
        return [report["results"][k] for k in ("correct", "wrong", "missed", "flips", "pairsWithDifferentScores")]

    def test_scoring(self):
        tiny = 5e-324  # the smallest positive float
        for name, args, expected in [
            ("selects", ([1.0, 3.0, 2.0],), [2, 0, 0, 0, 0]), ("wrong agent", ([1.0, 2.0, 3.0],), [0, 2, 0, 0, 0]),
            ("missed", ([4.0, 3.0, 2.0],), [0, 0, 2, 0, 0]), ("abstains correctly", ([4.0, 3.0, 2.0], None, ["NONE"]), [2, 0, 0, 0, 0]),
            ("should have abstained", ([1.0, 3.0, 2.0], None, ["NONE"]), [0, 2, 0, 0, 0]),
            ("equal scores abstain", ([3, 3.0, 2.0], None, ["NONE"]), [2, 0, 0, 0, 0]),
            ("signed zeros abstain", ([-0.0, 0.0, -1.0], None, ["NONE"]), [2, 0, 0, 0, 0]),
            ("smallest margin selects", ([0.0, tiny, 0.0],), [2, 0, 0, 0, 0]), ("extreme scores", ([-1e308, 1e308, 0],), [2, 0, 0, 0, 0]),
            ("tie goes to the first", ([1.0, 3.0, 3.0],), [2, 0, 0, 0, 0]), ("tie, first is wrong", ([1.0, 3.0, 3.0], None, ["y"]), [0, 2, 0, 0, 0]),
            ("flip", ([1.0, 3.0, 2.0], [1.0, 2.0, 3.0]), [1, 1, 0, 1, 1]),
            ("flip between right answers", ([1.0, 3.0, 2.0], [1.0, 2.0, 3.0], ["x", "y"]), [2, 0, 0, 1, 1]),
            ("scores differ, choice does not", ([1.0, 3.0, 2.0], [1.0, 3.5, 2.0]), [2, 0, 0, 0, 1]),
        ]:
            with self.subTest(name):
                self.assertEqual(self.outcome(*args), expected)

    def test_single_candidate(self):
        gate, ref = fixture()
        for row in gate:
            row["candidates"] = [first_x(row)]
        for row in ref:
            row.update(order=["x"], scores=[1.0, 2.0])
        self.assertEqual(check(gate, ref)[1]["results"]["correct"], 2)


class NullContext(unittest.TestCase):
    """The router treats a null sharedContext as omitted. Sorting follows it; a pair must still spell it one way."""

    def contexts(self, fwd, rev, order):
        gate, ref = fixture()
        for row, context in zip(gate, (fwd, rev)):
            for c in row["candidates"]:
                c.update(name="N", capabilities=["same"])  # leaves shared context, then id, to decide the order
            next(c for c in row["candidates"] if c["id"] == "y").update(context)
        for row in ref:
            row["order"] = order
            row["scores"] = [1.0] + [3.0 if i == "x" else 2.0 for i in order]
        code, report, codes = check(gate, ref)
        return code, codes

    def test_null_sorts_like_omitted_and_empty(self):
        for context in ({}, {"sharedContext": None}, {"sharedContext": ""}):
            with self.subTest(context):
                self.assertEqual(self.contexts(context, context, ["y", "x"]), (0, set()))
                self.assertEqual(self.contexts(context, context, ["x", "y"]), (4, {"REF_ORDER_NOT_CANONICAL"}))

    def test_a_pair_must_spell_it_one_way(self):
        for fwd, rev in (({}, {"sharedContext": None}), ({"sharedContext": None}, {"sharedContext": ""})):
            self.assertEqual(self.contexts(fwd, rev, ["y", "x"]), (4, {"PAIR_CANDIDATE"}))


class MatchesTheRouter(unittest.TestCase):
    """Fails if totem_router/encoding.py and this verifier drift apart."""

    @classmethod
    def setUpClass(cls):
        cls.router = load_encoding()
        cls.tok = mock.Mock()
        cls.tok.encode.return_value = [1]
        cls.encoder = cls.router.Encoder(cls.tok)

    def compare(self, row, scores):
        ids = [row["candidates"][i]["id"] for i in self.router.canonical(row["candidates"])]
        self.assertEqual([c["id"] for c in vr.canonical(row["candidates"])], ids)
        pick = self.router.decide(scores)
        self.assertEqual(vr.choose(scores, ids), ids[pick - 1] if pick else "NONE")
        self.encoder.encode(row)
        return self.tok.apply_chat_template.call_args.args[0][1]["content"]

    def test_released_rows(self):
        prompts = collections.defaultdict(set)
        for gate, ref in zip(*(map(json.loads, data.splitlines()) for data in RELEASED)):
            prompts[gate["key"][:-4]].add(self.compare(gate, ref["scores"]))
        self.assertEqual({len(p) for p in prompts.values()}, {1})  # both rows of a pair give the model one prompt
        self.assertEqual(len(set.union(*prompts.values())), 233)

    def test_random_rosters(self):
        rng, words = random.Random(1), ["", "a", "A", "b", "\u00e9", "\U0001f600"]
        for _ in range(1000):
            cands = [{"id": f"c{i}", "name": rng.choice(words), "capabilities": rng.choices(words, k=rng.randint(0, 3)),
                      **rng.choice([{}, {"sharedContext": None}, {"sharedContext": rng.choice(words)}])}
                     for i in rng.sample(range(99), rng.randint(1, 64))]
            row = {"kind": rng.choice(vr.KINDS), "task": f"task {rng.random()}", "candidates": cands}
            prompt = self.compare(row, [rng.choice([-1, 0, 0.0, 0.5, 1]) for _ in range(len(cands) + 1)])
            rows = [[name, caps, context] for _, name, caps, context in json.loads(prompt)[2]]
            self.assertEqual(json.loads(vr.encoded(row)), [row["kind"], row["task"], rows])


if __name__ == "__main__":
    unittest.main()
