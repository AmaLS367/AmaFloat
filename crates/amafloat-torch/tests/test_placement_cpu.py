"""CPU-only tests for the initial decoded-weight placement heuristic."""

import ast
from pathlib import Path
import random
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "python" / "amafloat" / "_model.py"
METHODS = {"_slot_bytes", "_slot_bytes_from_stats", "_pin_large"}
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CompressedModel")
klass.body = [node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
tree.body = [klass]
ns = {}
exec(compile(tree, str(SOURCE), "exec"), ns)
CompressedModel = ns["CompressedModel"]


class Entry:
    def __init__(self, size, compressed, exc=0, pin=False, keep=False):
        self.size, self.compressed, self.exc = size, compressed, exc
        self.pin, self.keep = pin, keep
        self.dense = object() if keep else None
        self.calls = [0, 0, 0]
        self.blob = SimpleNamespace(numel=self.numel)

    def nbytes(self):
        self.calls[0] += 1
        return self.size

    def numel(self):
        self.calls[1] += 1
        return self.compressed

    def exc_bytes(self):
        self.calls[2] += 1
        return self.exc


def original_slots(unit_elems, sizes):
    return min(max(2 * unit_elems, max(sizes)), max(max(sizes), sum(sizes) // 8)) if sizes else 0


def original_selected(entries, unit_elems, slots):
    """Literal prior prefix/suffix cost calculation, independent of the implementation."""
    ordered = sorted(entries, key=lambda e: -e.size)
    costs = []
    for k in range(len(ordered) + 1):
        pinned, streamed = ordered[:k], ordered[k:]
        costs.append(sum(e.size for e in pinned) + sum(e.compressed + e.exc for e in streamed)
                     + slots * original_slots(unit_elems, [e.size for e in streamed]))
    return ordered[:costs.index(min(costs))]


class PlacementTests(unittest.TestCase):
    def check_placement(self, entries, unit_elems=100, slots=2):
        model = CompressedModel()
        model.entries = entries
        model.unit_elems, model.nslots = unit_elems, slots
        selected = original_selected(entries, unit_elems, slots)
        prior_flags = [(e.pin, e.keep) for e in entries]
        prior_dense = [e.dense for e in entries]
        model._pin_large()
        self.assertEqual([(e.pin, e.keep) for e in entries],
                         [(p or e in selected, k or e in selected) for e, (p, k) in zip(entries, prior_flags)])
        self.assertEqual([e.dense for e in entries], prior_dense)
        return model

    def test_empty_all_pinned_and_equal_cost(self):
        self.check_placement([])
        single = Entry(100, 101)
        self.check_placement([single])
        self.assertTrue(single.pin)
        # All-streamed and all-pinned both cost 24; strict first minimum wins.
        tied_costs = [Entry(8, comp) for comp in (3, 3, 2)]
        self.check_placement(tied_costs, 1)
        self.assertFalse(any(e.pin for e in tied_costs))

    def test_stable_equal_sizes_and_preexisting_flags(self):
        entries = [Entry(100, 101), Entry(100, 1), Entry(100, 1, keep=True), Entry(100, 1, pin=True)]
        self.check_placement(entries)
        self.assertEqual([(e.pin, e.keep) for e in entries], [(True, True), (False, False), (False, True), (True, False)])

    def test_randomized_equivalence(self):
        rng = random.Random(4883)
        for _ in range(200):
            entries = [Entry(size, rng.randint(0, size + 1000), rng.randint(0, 1000),
                             pin=bool(rng.randrange(2)), keep=bool(rng.randrange(2)))
                       for size in (rng.randint(0, 32768) for _ in range(rng.randrange(49)))]
            unit_elems, slots = rng.randint(0, 40000), rng.randint(2, 8)
            model = self.check_placement(entries, unit_elems, slots)
            sizes = [e.size for e in entries]
            self.assertEqual(model._slot_bytes(sizes), original_slots(unit_elems, sizes))

    def test_each_weight_size_read_once(self):
        entries = [Entry((i + 1) * 512, (i + 1) * 350, i % 23) for i in range(512)]
        self.check_placement(entries, 1024, 2)
        self.assertEqual([sum(e.calls[i] for e in entries) for i in range(3)], [512, 512, 512])


if __name__ == "__main__":
    unittest.main()
