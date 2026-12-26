# CPython-suite gap: no suite test reads these attribute shapes often enough to
# compile them, and each one leaves the traced body on a rare iteration.
# parity-tests reason: this is a JIT attribute-protocol regression.

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

from collections import namedtuple

N = 6000


class Missing:
    pass


class Data:
    def __get__(self, obj, owner=None):
        return obj.inner.x

    def __set__(self, obj, value):
        obj.inner.x = value


class NonData:
    def __get__(self, obj, owner=None):
        return obj.inner.x


class Base:
    data = Data()
    nondata = NonData()

    def __init__(self, v=0, *, w=5):
        self.v = v
        self.w = w
        self.inner = Missing()

    @property
    def branch(self):
        if self.v % 3 == 0:
            raise AttributeError("branch")
        return self.v

    @property
    def nested(self):
        return self.inner.x

    @staticmethod
    def static(a, b=2):
        return a * b


class Hooked(Base):
    def __getattr__(self, name):
        return "hook:" + name


def read(obj, kind):
    if kind == 0:
        return obj.branch
    if kind == 1:
        return obj.nested
    if kind == 2:
        return obj.data
    if kind == 3:
        return obj.nondata
    return getattr(obj, "nested")


NAMES = ("branch", "nested", "data", "nondata", "nested")


# An AttributeError out of the getter reaches `__getattr__`, and only then.
def getters(cls, kind):
    obj = cls()
    for i in range(N):
        obj.v = i
        if i % 3:
            obj.inner.x = i
            want = i
        else:
            obj.inner = Missing()
            want = "hook:" + NAMES[kind] if cls is Hooked else None
        try:
            got = read(obj, kind)
        except AttributeError:
            got = None
        assert got == want, (cls, kind, i, got, want)


for cls in (Base, Hooked):
    for kind in range(len(NAMES)):
        getters(cls, kind)


# `getattr` with a default, `hasattr` and `setattr` through a name that is
# sometimes absent.
def by_name(cls):
    obj = cls()
    hooked = cls is Hooked
    for i in range(N):
        if i % 3:
            setattr(obj, "extra", i)
        else:
            obj.__dict__.pop("extra", None)
        marker = [i]
        got = getattr(obj, "extra", marker)
        want = i if i % 3 else ("hook:extra" if hooked else marker)
        assert got is want or got == want, (cls, i, got)
        assert hasattr(obj, "extra") == (hooked or i % 3 != 0), (cls, i)
        assert hasattr(obj, "nested") == hooked


by_name(Base)
by_name(Hooked)


# The omitted parameters of `__init__` come from the live function.
def construct():
    total = 0
    for i in range(N):
        if i == N // 2:
            Base.__init__.__defaults__ = (7,)
        elif i == 3 * N // 4:
            Base.__init__.__kwdefaults__ = {"w": 11}
        obj = Base()
        total += obj.v * 100 + obj.w
    return total


assert construct() == N * 5 + N // 2 * 700 + N // 4 * 6
assert sum(Base().static(i) for i in range(N)) == N * (N - 1)


class Key:
    def __init__(self, n):
        self.n = n

    def __hash__(self):
        return -1 if self.n % 5 == 0 else self.n


def hashes():
    key = Key(0)
    for i in range(N):
        key.n = i
        assert hash(key) == (-2 if i % 5 == 0 else i)


hashes()


class Point(namedtuple("Point", "x y")):
    __slots__ = ()

    @property
    def total(self):
        return self.x + self.y


class Meta(type):
    def __instancecheck__(cls, obj):
        return obj == 4


class Four(metaclass=Meta):
    pass


def classes():
    values = (Point(1, 2), 4, "s", 2.5)
    seen = [0, 0, 0, 0]
    for i in range(N):
        value = values[i % 4]
        if isinstance(value, (Point, Four, str)):
            seen[i % 4] += 1
        if i % 4 == 0:
            assert value.x == 1 and value.total == 3
            assert getattr(value, "z", None) is None
    assert seen == [N // 4, N // 4, N // 4, 0], seen


classes()
for args in ((3, 4), ("s", int)):
    for name in ("__instancecheck__", "__subclasscheck__"):
        try:
            getattr(type, name)(*args)
        except TypeError as e:
            assert "'type' object" in str(e), e
        else:
            raise AssertionError(name)

print("OK")
