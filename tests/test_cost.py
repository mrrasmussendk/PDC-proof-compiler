"""@cost: a proved upper bound on the work, counted in loop rounds and copied, reserved or compared bytes."""

import ast
import random

import pytest

from pdc.build import compile_tree
from pdc.module import parse
from pdc.prover import prove_module

HEAD = "from pdc import cost, decreases, ensures, invariant, requires, u8, u16, u32, u64, verify\n"


def failures(source, timeout_ms=10_000):
    module = parse((HEAD + source).encode(), "x")
    assert not module.errors, module.errors
    return [f"{r.name} {f.rule} {f.message}" for r in prove_module(module, timeout_ms) for f in r.failures]


LOOP = "def f(data: bytes) -> u8:\n    x: u8 = 0\n    for i in range(len(data)):\n        x = x ^ data[i]\n    return x\n"
WHILE = ("def f(n: u64) -> u8:\n    c: u8 = 0\n    while n > 0 and c < 64:\n        invariant(c <= 64)\n        decreases(64 - c)\n"
         "        n = n >> 1\n        c = c + 1\n    return c\n")
NESTED = "def f(n: u16, m: u16) -> u8:\n    x: u8 = 0\n    for i in range(n):\n        for j in range(m):\n            x = x ^ 1\n    return x\n"
EARLY = ("def f(data: bytes) -> u8:\n    for i in range(len(data)):\n        invariant(i <= 99)\n"
         "        if i >= 99 or data[i] == 7:\n            return 1\n    return 0\n")
COPY = "def f(data: bytes) -> bytes:\n    out = bytearray(len(data) if len(data) < 9 else 9)\n    return bytes(out)\n"
ALWAYS_EARLY = "@requires(lambda data: len(data) >= 100)\n" + EARLY
ONE_ROUND = "def f(n: u8) -> u8:\n    while n > 0:\n        decreases(n)\n        return 1\n    return 0\n"
CALL = "@cost(lambda data: len(data))\n" + LOOP + ("%sdef g(data: bytes) -> u8:\n    if f(data) == 3:\n        return 0\n    return f(data[len(data) >> 1:])\n")
STEP = "def f(a: u16, b: u16) -> u8:\n    x: u8 = 0\n    for i in range(a, b):\n        x = x ^ 1\n    return x\n"


@pytest.mark.parametrize("limit, source, ok", [
    ("data: len(data)", LOOP, True),
    ("data: len(data) - 1 if len(data) > 0 else 0", LOOP, False),
    ("data: 1000", LOOP, False),
    ("n: 65", WHILE, True),  # 64 rounds, and one more that the measure allows
    ("n: 63", WHILE, False),
    ("n, m: n * (m + 1)", NESTED, True),
    ("n, m: n * m", NESTED, False),
    ("n, m: n + m", NESTED, False),
    ("data: 100", EARLY, True),
    ("data: 98", EARLY, False),
    ("data: 50", ALWAYS_EARLY, False),
    ("data: 100", ALWAYS_EARLY, True),
    ("n: 1", ONE_ROUND, True),
    ("n: 0", ONE_ROUND, False),
    ("data: 18", COPY, True),
    ("data: 17", COPY, False),
    ("a, b: b - a if b > a else 0", STEP, True),
    ("a, b: b", STEP, True),
    ("a, b: a", STEP, False),
    ("a, b: b - a", STEP, False),  # negative when b < a
    ("a: a == a", "def f(a: u8) -> bool:\n    return a > 1\n", False),  # not a number
    ("a: 10 // a", "def f(a: u8) -> bool:\n    return a > 1\n", False),
    ("a: 0", "def f(a: u8) -> bool:\n    return a > 1\n", True),
])
def test_limits(limit, source, ok):
    assert (not failures(f"@cost(lambda {limit})\n{source}")) is ok


@pytest.mark.parametrize("expression, limit, ok", [
    ("len(data[1:]) if len(data) > 0 else 0", 1, False),
    ("1 if data[0:2] == b'ab' else 0", 4, True),
    ("1 if data[0:2] == b'ab' else 0", 3, False),
    ("1 if len(bytes(data)) > 0 else 0", 1, False),
    ("0 if n == 0 or data[0:2] == b'ab' else 1", 4, True),
    ("0 if n == 0 and data[0:2] == b'ab' else 1", 3, False),
])
def test_copies_and_comparisons_are_work(expression, limit, ok):
    source = f"@requires(lambda data: len(data) >= 2)\n@cost(lambda: {limit})\ndef f(data: bytes, n: u8) -> u64:\n    return {expression}\n"
    assert (not failures(source)) is ok


def test_calls_cost_what_they_promise():
    assert not failures(CALL % "@cost(lambda data: 3 * len(data) + 2)\n")
    assert failures(CALL % "@cost(lambda data: 2 * len(data))\n")
    assert "needs a @cost of its own" in str(failures(CALL.replace("@cost(lambda data: len(data))\n", "", 1) % "@cost(lambda data: 9 * len(data))\n"))


SPEC = """from pdc import case, cost, requirement, u8
@requirement("X-1", "First.", lambda result, data: result == (data[0] if len(data) > 0 else 0))
@cost(lambda data: %s)
@case(b"a", result=97)
@case(b"", result=0)
def first(data: bytes) -> u8: ...
"""
SLOW = """from pdc import invariant, u8, u64
def first(data: bytes) -> u8:
    found: u8 = 0
    for i in range(len(data)):
        invariant(found == (data[0] if i > 0 else 0))
        if i == 0:
            found = data[0]
    return found
"""


@pytest.mark.parametrize("limit, code, ok", [("0", "def first(data: bytes) -> int:\n", None), ("0", SLOW, False), ("len(data)", SLOW, True), ("0 - 1", SLOW, False)])
def test_specification_sets_the_limit(tmp_path, limit, code, ok):
    (tmp_path / "spec").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "spec/m.py").write_text(SPEC % limit)
    if ok is None:
        code, ok = "from pdc import u8\ndef first(data: bytes) -> u8:\n    return data[0] if len(data) > 0 else 0\n", True
    (tmp_path / "src/m.py").write_text(code)
    result = compile_tree(tmp_path / "src", spec_path=tmp_path / "spec", cross_check=True)
    assert result.ok is ok, result.diagnostics


def test_a_raised_limit_is_a_weaker_contract():
    from pdc.protection import weaknesses

    def problems(old, new):
        a, b = (parse(f"{HEAD}{c}{LOOP}".encode(), "x") for c in (old, new))
        return weaknesses(a, a.functions["f"], b, b.functions["f"], 10_000)
    one, two = "@cost(lambda data: len(data))\n", "@cost(lambda data: 2 * len(data))\n"
    assert not problems(one, one) and not problems(two, one) and not problems("", one)
    assert problems(one, two) and problems(one, "@ensures(lambda result: result >= 0)\n")


class _Count(ast.NodeTransformer):
    """Count while running, as the documentation says."""

    def loop(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.parse("_spend(1)").body[0])
        return node

    visit_For = visit_While = loop

    def wrap(self, name, node):
        return ast.Call(ast.Name(name, ast.Load()), [node], [])

    def visit_Subscript(self, node):
        self.generic_visit(node)
        return self.wrap("_size", node) if isinstance(node.slice, ast.Slice) else node

    def visit_Call(self, node):
        self.generic_visit(node)
        if node.func.id == "helper":
            return ast.BinOp(node, ast.Add(), ast.parse("_spend(1)").body[0].value)
        return self.wrap("_size", node) if node.func.id in ("bytes", "bytearray") else node

    def visit_Expr(self, node):
        return ast.Pass()  # invariant and decreases


def _program(rng):
    counter = iter(range(100))

    def block(depth, indent, inside):
        pad, out = "    " * indent, []
        for _ in range(rng.randint(1, 2)):
            kind = rng.choice(["for", "for", "while", "if", "slice", "copy", "return", "call"])
            i = f"k{next(counter)}"
            if kind == "for" and depth:
                out.append(f"{pad}for {i} in range({rng.choice(['n', 'len(data)', '3', 'n, 9', '2, n', *inside])}):")
                out += block(depth - 1, indent + 1, [*inside, i])
            elif kind == "while" and depth:
                w = f"w{next(counter)}"
                out += [f"{pad}{w}: u16 = {rng.choice(['n', '5'])}", f"{pad}while {w} > {rng.choice(['0', '2'])}:", f"{pad}    decreases({w})",
                        f"{pad}    {w} = {rng.choice([f'{w} - 1', f'{w} >> 1'])}", *block(depth - 1, indent + 1, inside)]
            elif kind == "if":
                out += [f"{pad}if {rng.choice(['n > 3', 'x == 1', 'len(data) > n', *(f'{j} == 1' for j in inside)])}:",
                        *block(max(depth - 1, 0), indent + 1, inside)]
            elif kind == "slice":
                out.append(f"{pad}x = x ^ (1 if len(data[{rng.choice(['0:0', ':', 'len(data) >> 1:'])}]) > 2 else 2)")
            elif kind == "copy":
                out.append(f"{pad}x = x ^ (1 if n > 2 and len(bytearray({rng.choice(['n', '4'])})) > 2 else 2)")
            elif kind == "call":
                out.append(f"{pad}x = x ^ helper(data, {rng.choice(['n', '2', *inside])} & 7)")
            elif kind == "return" and inside:
                out += [f"{pad}if x > {rng.randint(0, 3)}:", f"{pad}    return 1"]
        return out or [f"{pad}x = x ^ 1"]

    limit = rng.choice(["{a}", "{b} * n + {a}", "{b} * len(data) + {a}", "{b} * (len(data) + n) + {a}", "{b} * n * (n + {b}) + {a}"])
    limit = limit.format(a=rng.choice([0, 3, 9, 20, 60, 200]), b=rng.choice([1, 2, 3, 8]))
    helper = "@cost(lambda n: n + 1)\ndef helper(data: bytes, n: u8) -> u8:\n    x: u8 = 0\n    for i in range(n):\n        x = x ^ 1\n    return x\n"
    return (f"{helper}@requires(lambda n: n < 12)\n@cost(lambda data, n: {limit})\n"
            "def f(data: bytes, n: u8) -> u8:\n    x: u8 = 0\n" + "\n".join(block(2, 1, [])) + "\n    return x\n"), limit


def run_random(seeds, timeout_ms=400):
    accepted, broken = 0, []
    for seed in seeds:
        source, limit = _program(random.Random(seed))
        if failures(source, timeout_ms):
            continue
        accepted += 1
        tree = ast.parse(source)
        for f in tree.body:
            f.decorator_list = []
        spent = [0]

        def size(b, spent=spent):
            spent[0] += len(b)
            return b

        names = {"u8": int, "u16": int, "_size": size, "helper": None, "_spend": lambda n, spent=spent: spent.__setitem__(0, spent[0] + n) or 0}
        exec(compile(ast.fix_missing_locations(_Count().visit(tree)), "x", "exec"), names)
        for n in range(12):
            for data in (b"", b"a", b"abcd", b"x" * 13):
                spent[0] = 0
                names["f"](data, n)
                if spent[0] > eval(limit, {"n": n, "data": data}):
                    broken.append((seed, n, len(data), spent[0], source))
    return accepted, broken


def test_accepted_random_programs_stay_within_their_limit():
    accepted, broken = run_random(range(60))
    assert accepted >= 8
    assert not broken, broken[0]


@pytest.mark.parametrize("requires", ["len(data) == 0 or data[1:] == data[1:]", "data == data", "all(data[i] >= 0 for i in range(len(data)))",
                                      "len(bytes(data)) >= 0"])
def test_entry_checks_cannot_hide_work(requires):
    source = f"@requires(lambda data: {requires})\n%sdef f(data: bytes) -> u8:\n    return 0\n"
    assert not failures(source % "")
    assert failures(source % "@cost(lambda data: 0)\n")
    helper = source % "" + "@requires(lambda data: len(data) == 0)\n@cost(lambda data: 5)\ndef g(data: bytes) -> u8:\n    return f(data)\n"
    assert "@cost of its own" in str(failures(helper))


@pytest.mark.parametrize("body, extra", [
    ("1 if (A if n > 3 else C) == A else 0", ""),
    ("1 if b'aa' == b'ab' else 0", ""),
    ("1 if _k() == _k() else 0", "@verify\ndef _k() -> bytes:\n    return A\n"),
    ("1 if len(_k()) > 0 else 0", "@verify\ndef _k() -> bytes:\n    return A\n"),
])
def test_helpers_cannot_hide_comparisons(body, extra):
    source = f"A = b'aaaaaaaa'\nC = b'aaaaaaab'\n{extra}def _h(n: u8) -> u8:\n    return {body}\n@cost(lambda n: 0)\ndef f(n: u8) -> u8:\n    return _h(n) & 1\n"
    assert "@cost of its own" in str(failures(source))


def test_calls_are_work():
    chain = "def _a(n: u8) -> u8:\n    return n\n" + "".join(
        f"def _{y}(n: u8) -> u8:\n    return _{x}(n) & _{x}(n)\n" for x, y in ("ab", "bc", "cd"))
    source = chain + "@cost(lambda n: %d)\ndef f(n: u8) -> u8:\n    return _d(n)\n"
    assert not failures(source % 15) and failures(source % 14)


def test_deep_nesting_is_refused_quickly():
    lines = [f"{'    ' * (i + 1)}for k{i} in range(1):" for i in range(17)]
    source = "@cost(lambda n: 100)\ndef f(n: u8) -> u8:\n" + "\n".join(lines) + "\n" + "    " * 18 + "pass\n    return 0\n"
    assert "too much to follow" in str(failures(source))
