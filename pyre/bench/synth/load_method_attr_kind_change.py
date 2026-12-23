# Regression oracle: the method form of LOAD_ATTR pushes the attribute and
# then decides the receiver slot.  The class guard of that decision runs with
# the attribute already on the operand stack, so a failing guard goes on from
# the decision and never from the start of the opcode, where the attribute
# would be read as the receiver.
#
# `seek` is a bound method on two of the receivers and a builtin function on
# the third.  The first groups compile a loop and a bridge that both expect a
# bound method; the mixed groups then hand the bridge the builtin function.
#
# decay=0 because a minor-collection `JitCounter` decay inside a guard window
# makes guard_failures follow the nursery size.
try:
    import pypyjit

    pypyjit.set_param("decay=0")
except ImportError:
    pass

import io


class Plain:
    def seek(self, pos):
        return pos


class Shared:
    def __init__(self, target):
        self.target = target
        self.pos = 3

    def read(self):
        return self.target.seek(self.pos)


def run(targets, n):
    total = 0
    for i in range(n):
        total += Shared(targets[i % len(targets)]).read()
    return total


a = io.BytesIO(b"x" * 9)
b = io.StringIO("x" * 9)
c = Plain()
total = 0
for _ in range(40):
    for group in ([a], [b], [c], [a, b, c], [a, b], [b, c]):
        total += run(group, 197)
print(total)
