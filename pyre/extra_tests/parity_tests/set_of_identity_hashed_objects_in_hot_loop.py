# A set of objects with the default __hash__ and __eq__ finds an element that
# is already in it when the insertion or the test is compiled.


class A:
    pass


def comprehension(items):
    return len({x for x in items})


def add(items):
    s = set()
    for x in items:
        s.add(x)
    return len(s)


def contains(s, items):
    n = 0
    for x in items:
        if x in s:
            n += 1
    return n


def discard(items):
    s = set(items)
    for x in items:
        s.discard(x)
    return len(s)


one = [A()] * 4000
three = [A(), A(), A()] * 1400
classes = [A, int, str] * 1400
for items in (one, three, classes):
    for _ in range(4):
        print(
            comprehension(items),
            add(items),
            contains(set(items), items),
            contains({A()}, items),
            discard(items),
        )
