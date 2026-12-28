# CPython-suite gap: test_argparse reaches this path only through its many parser cases; this is the loop alone.
# parity-tests reason: a Python `__init__` of a TextIOWrapper subclass is looked inside; the generated adapter of a String-returning helper must return STR.

from io import BytesIO, TextIOWrapper


class Buffer(TextIOWrapper):
    def __init__(self, initial_value='', newline='\n'):
        super().__init__(BytesIO(initial_value.encode('utf-8')),
                         encoding='utf-8', newline=newline)


def build(n):
    total = 0
    for _ in range(n):
        b = Buffer('ab')
        b.write('x')
        total += len(b.encoding)
    return total


for _ in range(3):
    assert build(3000) == 15000
print("OK")
