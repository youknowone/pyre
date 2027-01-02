# CPython-suite gap: test_set does not exercise every pair of PyPy's internal
# set strategies (Empty, 0-length non-empty, Int, Bytes, Ascii, Identity,
# Object) across |= and update(), nor verify strategy preservation for
# 0-length non-Empty RHS operands and reentrant __eq__ clear() during update.
# parity-tests reason: SetStrategy.update dispatches on strategy pairs,
# skips switching on 0-length non-Empty operands, and walks captured tables;
# observable results and reentrant callback safety must match CPython and PyPy.
"""Parity checks for SetStrategy.update / |= / __ior__."""


class ObjKey:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return self.v

    def __eq__(self, other):
        if isinstance(other, ObjKey):
            return self.v == other.v
        return self.v == other


class IdentKey:
    pass


class ClearSelfOnEq:
    def __init__(self, v, target):
        self.v = v
        self.target = target

    def __hash__(self):
        return self.v

    def __eq__(self, other):
        if self.target is not None:
            t = self.target
            self.target = None
            t.clear()
        return self.v == other


def emptied(s):
    s -= s
    return s


def make_sets():
    ident_a = IdentKey()
    ident_b = IdentKey()
    return [
        set(),
        frozenset(),
        emptied({1, 2}),
        emptied({b"a", b"b"}),
        emptied({"a", "b"}),
        {1, 2},
        frozenset({1, 3}),
        {b"a", b"b"},
        {"a", "b"},
        {ident_a, ident_b},
        {ObjKey(1), ObjKey(2)},
        {1, "a"},
    ]


# 1. Pairwise |= and update() across all strategy combinations and frozenset RHS.
for a in make_sets():
    for b in make_sets():
        expected = set(a)
        for x in b:
            expected.add(x)
        s1 = set(a)
        s1 |= b
        assert s1 == expected
        s2 = set(a)
        s2.update(b)
        assert s2 == expected
    s_self = set(a)
    expected_self = set(a)
    s_self |= s_self
    assert s_self == expected_self
    s_self2 = set(a)
    s_self2.update(s_self2)
    assert s_self2 == expected_self

# 2. 0-length non-Empty RHS leaves receiver unchanged.
for rhs in (emptied({1}), emptied({b"x"}), emptied({"x"}), set(), frozenset()):
    s = {1, 2}
    s |= rhs
    assert s == {1, 2}
    s.update(rhs)
    assert s == {1, 2}

# 3. Reentrant clear() during obj |= obj and obj |= int.
s_obj = set()
s_obj.add(ClearSelfOnEq(1, s_obj))
s_obj |= {ObjKey(1), ObjKey(2)}
# CPython inserts into the live set ({ObjKey(2)}); PyPy keeps the live Empty strategy (set()).
assert isinstance(s_obj, set) and s_obj <= {ObjKey(2)}

s_mix = set()
s_mix.add(ClearSelfOnEq(1, s_mix))
s_mix |= {1, 2}
# CPython inserts into the live set ({2}); PyPy keeps the live Empty strategy (set()).
assert isinstance(s_mix, set) and s_mix <= {2}

print("OK")
