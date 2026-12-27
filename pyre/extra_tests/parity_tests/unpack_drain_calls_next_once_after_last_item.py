# A drained iterator sees exactly one __next__ after its last item; PYRE_JD1=1 runs the same drains through the compiled loop.

class Counted:
    def __init__(self, n):
        self.n = n
        self.i = 0
        self.calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.calls += 1
        if self.i >= self.n:
            raise StopIteration
        self.i += 1
        return self.i


class Restarting(Counted):
    """Yields again when asked after StopIteration."""

    def __next__(self):
        self.calls += 1
        if self.i >= self.n:
            self.i = 0
            raise StopIteration
        self.i += 1
        return self.i


def star(*args):
    return len(args), sum(args)


def rest(it):
    first, *others = it
    return first, len(others), sum(others)


def keys(it):
    d = dict.fromkeys(it)
    return len(d), sum(d)


for cls in (Counted, Restarting):
    for consume in (star, rest, keys):
        for n in (1, 150, 3000, 3000, 7):
            it = cls(n)
            result = star(*it) if consume is star else consume(it)
            print(cls.__name__, consume.__name__, n, result, it.calls - n)


class Failing(Counted):
    def __next__(self):
        self.calls += 1
        if self.i == self.n:
            raise ValueError(self.n)
        self.i += 1
        return self.i


for consume in (star, rest, keys):
    for n in (1, 150, 3000, 7):
        it = Failing(n)
        try:
            star(*it) if consume is star else consume(it)
        except ValueError as e:
            print("raised", consume.__name__, e.args, it.calls - n)


# A fresh iterator type per length: some of these drains end in the very
# iteration that starts the trace.
def total(n):
    s = 0
    for i in range(n):
        s += i
    return s


for n in range(95, 106):
    for consume in (star, rest, keys):
        cls = type("Fresh", (Counted,), {})
        it = cls(n)
        result = star(*it) if consume is star else consume(it)
        print("fresh", consume.__name__, n, result, it.calls - n, total(3000))

