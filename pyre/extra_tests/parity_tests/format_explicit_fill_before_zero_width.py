# CPython-suite gap: format tests never pin a space fill before a leading
# zero in the width, so `format(65, " >05")` is never asserted.
# parity-tests reason: a `0` before the width sets fill and alignment only
# when the spec has no explicit fill.

CASES = [
    (65, " >05c"),
    (65, " <05c"),
    (65, "05c"),
    (65, " >05"),
    (65, " =05"),
    (65, "x>05"),
    (65, ">05"),
    (65, "05"),
    (65, " 05"),
    (6.5, " >08.2f"),
    (6.5, " ^09"),
    (6.5, "08.2f"),
    (65, " >05x"),
    (65, " >#07x"),
    ("a", " >05"),
    ("a", "x>05"),
    ("a", " <05"),
    ("a", "x^06.1s"),
    ("\udc80", "x>05"),
    ("a", "05"),
    (1 + 2j, " >020"),
    (1 + 2j, "020"),
]

for value, spec in CASES:
    try:
        print(repr(spec), repr(format(value, spec)))
    except ValueError as e:
        print(type(e).__name__, e)
