# pyre-check: pypy-diverges[ValueError]: `setobject.py _update_from_iterable` and
# `descr_union` hash every key of a dict operand again, so a `__hash__` that
# has started to raise ends them. 3.15 hands the stored hashes to the set
# (set_update_dict_lock_held).
#
# CPython-suite gap: test_set never counts `__hash__` calls on a dict operand.
# parity-tests reason: the calls are visible to a key that counts or raises.


class Key:
    calls = 0
    broken = False

    def __init__(self, number):
        self.number = number

    def __hash__(self):
        Key.calls += 1
        if Key.broken:
            raise ValueError("hashed again")
        return self.number

    def __eq__(self, other):
        return self.number == other.number


def updated(source):
    target = set()
    target.update(source)
    return target


def initialised(source):
    target = {0}
    target.__init__(source)
    return target


BUILDS = {
    "set": set,
    "frozenset": frozenset,
    "update": updated,
    "__init__": initialised,
    "union": set().union,
    "display": lambda source: {*source},
    "display after a constant": lambda source: {-1, *source},
}

source = {Key(number): None for number in range(4)}
for name, build in BUILDS.items():
    Key.calls, Key.broken = 0, False
    print(name, len(build(source)), Key.calls)
    Key.broken = True
    print(name, len(build(source)))

# The other methods look each key up and hash it.
for name in ("isdisjoint", "issuperset", "difference_update"):
    try:
        print(name, getattr({7}, name)(source))
    except ValueError as error:
        print(name, error)


def hot(rounds):
    total = 0
    for _ in range(rounds):
        total += len(updated(source)) + len({*source})
    return total


Key.calls = 0
print(hot(3000), Key.calls)
print("OK")
