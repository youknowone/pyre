# CPython-suite gap: no test reads Pickler.memo after a list of strings or changes such a list from file.write
# parity-tests reason: lists of str or bytes are written from their stored strings, without one object per item
# pyre-check: pypy-diverges[TypeError]: PyPy Pickler.memo.copy is {index: obj}, not {id(obj): (index, obj)}
import io, pickle, pickletools
def rt(obj, proto):
    return pickle.loads(pickle.dumps(obj, proto))
def ops(data):
    return [(op.name, arg) for op, arg, pos in pickletools.genops(data)]
for proto in range(1, 6):
    assert rt(["x", "y", "x", b"q"], proto) == ["x", "y", "x", b"q"]
    assert rt(["a%d" % i for i in range(1001)], proto) == ["a%d" % i for i in range(1001)]
    assert rt([b"a", b"b", b"a"], proto) == [b"a", b"b", b"a"]
    assert rt(["only"], proto) == ["only"]
    assert rt([""], proto) == [""]
    assert rt(["\u00e9", "a"], proto) == ["\u00e9", "a"]
    assert rt(["x" * 65537], proto) == ["x" * 65537]
    assert rt([["k"], ["k"]], proto) == [["k"], ["k"]]
assert ("BINGET", 1) in ops(pickle.dumps(["x", "y", "x"], 4))
def memo_of(obj):
    buf = io.BytesIO(); p = pickle.Pickler(buf, 4); p.dump(obj); return p.memo.copy()
for obj in (["x", "y", b"q"], ["x", "y"]):
    m = memo_of(obj)
    assert sorted(v[0] for v in m.values()) == list(range(len(m)))
    for k, (i, o) in m.items():
        assert id(o) == k
    assert all(s in (v[1] for v in m.values()) for s in obj if type(s) is str)
buf = io.BytesIO(); p = pickle.Pickler(buf, 4); p.memo = memo_of(["x", "y"]); p.dump(["y"])
assert ("BINGET", 2) in ops(buf.getvalue())
seen = []
class P(pickle.Pickler):
    def persistent_id(self, obj):
        seen.append(obj); return None
P(io.BytesIO(), 4).dump(["a", "b", "a"])
assert [x for x in seen if type(x) is str] == ["a", "b", "a"]
class W:
    def __init__(self, fn):
        self.b, self.fn = io.BytesIO(), fn
    def write(self, d):
        self.fn(); return self.b.write(d)
for mutate in (lambda: L.append("z"), lambda: L.clear()):
    for item in ("%0100d", b"%0100d"):
        L = [item % i for i in range(3000)]
        try:
            pickle.Pickler(W(mutate), 4).dump(L)
        except RuntimeError as e:
            assert str(e) == "list changed size during iteration"
        else:
            raise AssertionError("a changed list was pickled")
assert rt(["ok"], 4) == ["ok"]
print("OK")
