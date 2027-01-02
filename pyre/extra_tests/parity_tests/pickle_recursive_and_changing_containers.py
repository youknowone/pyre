# CPython-suite gap: no test nests a recursive frozenset in another container or changes a set, list or buffer while it is pickled
# parity-tests reason: POP_MARK, the per-batch size tests and the buffer read after buffer_callback are only visible in these cases
# pyre-check: pypy-diverges[AttributeError]: PyPy writes one POP for a recursive frozenset
import io, pickle, pickletools, sys
class O: pass
o = O(); f = frozenset([o, 1, 2]); o.x = f
for proto in (2, 4, 5):
    for wrap in (lambda x: x, lambda x: [0, x, 9], lambda x: {"a": x, "b": 2}, lambda x: (0, x, 9, 10)):
        loaded = pickle.loads(pickle.dumps(wrap(f), proto))
        fs, n = (loaded["a"], 2) if isinstance(loaded, dict) else (loaded[1], len(wrap(f))) if isinstance(loaded, (list, tuple)) else (loaded, 3)
        assert len(loaded) == n and len(fs) == 3
        assert next(x for x in fs if isinstance(x, O)).x is fs
hook = [None]
class Hook(pickle.Pickler):
    def persistent_id(self, obj):
        if obj == 7: hook[0]()
def rt(obj, proto, h):
    hook[0] = h; buf = io.BytesIO(); Hook(buf, proto).dump(obj); return pickle.loads(buf.getvalue())
def raises(fn, msg):
    try: fn(); assert False
    except RuntimeError as e: assert str(e) == msg
s = {7}; raises(lambda: rt(s, 4, lambda: s.add(0)), "set changed size during iteration")
s = {7, 8, 9}; raises(lambda: rt(s, 4, lambda: s.clear()), "set changed size during iteration")
for proto in (1, 4):
    L = [7, 1]; raises(lambda: rt(L, proto, lambda: L.append(5)), "list changed size during iteration")
    L = [1, 7]; raises(lambda: rt(L, proto, lambda: L.clear()), "list changed size during iteration")
L = [7]; assert rt(L, 4, lambda: L.append(5)) == [7]
class Sub(list): pass
L = Sub([7, 1]); assert rt(L, 4, lambda: L.append(5)) == [7, 1, 5]
L = [7, 1]; assert rt(L, 0, lambda: L.append(5)) == [7, 1, 5]
def marks(n):
    return [op.name for op, arg, pos in pickletools.genops(pickle.dumps(set(range(n)), 4)) if op.name in ("MARK", "ADDITEMS")]
assert marks(1001) == marks(2000) == ["MARK", "ADDITEMS"] * 2
b = bytearray(b"abcd")
assert pickle.loads(pickle.dumps(pickle.PickleBuffer(b), 5, buffer_callback=lambda obj: (b.__setitem__(slice(None), b"efgh"), True)[1])) == bytearray(b"efgh")
b = bytearray(b"ijkl"); pb = pickle.PickleBuffer(b)
assert pickle.loads(pickle.dumps(pb, 5, buffer_callback=lambda obj: (obj.release(), True)[1])) == bytearray(b"ijkl")
b = bytearray(b"abcd"); mv = memoryview(b); pb = pickle.PickleBuffer(mv)
def cb(obj):
    obj.release()
    try: mv.release(); assert False
    except BufferError: pass
    try: b.append(0); assert False
    except BufferError: pass
    try: obj.raw(); assert False
    except ValueError: pass
    return True
assert pickle.loads(pickle.dumps(pb, 5, buffer_callback=cb)) == bytearray(b"abcd")
mv.release(); b.append(0)
b = bytearray(b"abcd"); pb = pickle.PickleBuffer(b)
try: pickle.dumps(pb, 5, buffer_callback=lambda obj: (obj.release(), 1/0)[1]); assert False
except ZeroDivisionError: pass
b.append(0)
class E:
    def __init__(self): self.b = bytearray(b"abcd")
    def __buffer__(self, flags): return memoryview(self.b)
try: data = pickle.dumps(pickle.PickleBuffer(E()), 5, buffer_callback=lambda obj: (obj.release(), True)[1])
except TypeError: data = None  # an exporter that only has __buffer__ may be refused
assert data is None or pickle.loads(data) == b"abcd"
class F(E):
    def __release_buffer__(self, view): raise ZeroDivisionError
errors = []; old = sys.unraisablehook; sys.unraisablehook = lambda u: errors.append(u.exc_type)
assert pickle.PickleBuffer(F()).release() is None
sys.unraisablehook = old; assert errors == [ZeroDivisionError]
class R:
    def __reduce__(self): return list, (self.c,)
r = R(); fs = frozenset([r]); r.c = fs
p = pickle.Pickler(io.BytesIO(), 4); p.fast = 1
try:
    p.dump(fs); assert False
except ValueError as e:
    assert str(e).startswith("fast mode: can't pickle cyclic objects including object type frozenset")
x = 0
for _ in range(80): x = frozenset([x])
buf = io.BytesIO(); p = pickle.Pickler(buf, 4); p.fast = 1; p.dump(x)
y = pickle.loads(buf.getvalue())
for _ in range(80):
    assert len(y) == 1; y = next(iter(y))
assert y == 0
print("OK")
