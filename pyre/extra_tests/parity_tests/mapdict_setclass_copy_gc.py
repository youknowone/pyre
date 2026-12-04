# CPython-suite gap: __class__ assignment does not force a collection while
# rebuilding empty mapdict copy storage or a shared unboxed attribute bank.
# parity-tests reason: mapdict.py PlainAttribute.set_terminator builds Object
# carriers whose map and storage are GC fields, including when storage is empty.
# parity-env: PYPY_GC_NURSERY=4096
# parity-env: MAJIT_GC_NURSERY_POISON=1

# PlainAttribute.set_terminator rebuilds a transient Object. Its map must
# survive collection even while storage is empty, then stay current when
# extending a shared unboxed bank or converting attributes back to boxed.
try:
    import pypyjit

    pypyjit.set_param("threshold=1000000,function_threshold=1000000")
except ImportError:
    pass


def check_transient_copy(i):
    class A:
        pass

    class B:
        pass

    x = A()
    x.n = 1000 + i
    x.f = 1.25
    x.boxed = [i]
    j = 0
    while j < 4:
        x.__class__ = B if x.__class__ is A else A
        assert x.n == 1000 + i
        assert x.f == 1.25
        assert x.boxed == [i]
        j += 1
    x.n = "boxed"
    x.__class__ = B
    assert x.n == "boxed"
    assert x.f == 1.25
    del x.boxed
    assert x.n == "boxed"


i = 0
while i < 200:
    check_transient_copy(i)
    i += 1

print("OK")
