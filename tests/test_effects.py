"""Handlers: every use of the outside world goes through what the owner approved."""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from pdc.build import audit, compile_tree, load_spec, publish
from pdc.translation import validate

EXAMPLE = Path(__file__).parent.parent / "examples/handlers"
SOURCE = (EXAMPLE / "src/invoices.py").read_text()

GATE = '''
from pdc import Fixed, approved, comes_from, needs, u64
@approved("Run a query.")
def query(sql: Fixed, values: tuple) -> list: return [sql, *values]
@approved("Owner.")
def owner(item: u64) -> u64: return item
@approved("Another.")
def other(item: u64) -> u64: return item
@approved("Delete.")
@needs(lambda user, item: may(user, owner(item)))
def delete(user: u64, item: u64) -> None: pass
@approved("Escape.")
def escape(text: str) -> str: return text
@approved("Show.")
@needs(lambda text: comes_from(text, escape))
def show(text: str) -> str: return text
'''
SPEC = '''
from pdc import case, handler, requirement, u64
@requirement("A-1", "Owner only.", lambda result, user, owned: result == (user == owned))
@case(1, 1, result=True)
@case(1, 2, result=False)
def may(user: u64, owned: u64) -> bool: ...
@handler("A-2", "Do it.")
def act(user: u64, item: u64, text: str) -> str: ...
'''
HEAD = '''
from gate import delete, escape, other, owner, query, show
from pdc import u64
NAMES = {"a": "x", "b": "y"}
LIST = ("p", "q")
def may(user: u64, owned: u64) -> bool:
    return user == owned
'''


def check(tmp_path, body, gate=GATE, spec=SPEC, head=HEAD, extra="", files=()):
    (tmp_path / "spec").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "spec/gate.py").write_text(gate)
    (tmp_path / "spec/app.py").write_text(spec)
    lines = "".join(f"    {line}\n" for line in body.strip("\n").split("\n"))
    (tmp_path / "src/app.py").write_text(f"{head}def act(user: u64, item: u64, text: str) -> str:\n{lines}{extra}")
    for name, content in dict(files).items():
        (tmp_path / "src" / name).parent.mkdir(exist_ok=True)
        (tmp_path / "src" / name).write_text(content)
    return compile_tree(tmp_path / "src", spec_path=tmp_path / "spec")


def rules(result):
    return {d.rule for d in result.diagnostics}


GOOD = [
    'x = may(user, owner(item)) and delete(user, item)\nreturn text',
    'x = not may(user, owner(item)) or delete(user, item)\nreturn text',
    'query("SELECT ?", (text,))\nreturn "x"',
    'order = NAMES[text]\nquery("O " + order, ())\nreturn text',
    'order = NAMES.get(text, "z")\nquery(f"O {order}", ())\nreturn text',
    'order = NAMES.get(text)\nif order is None:\n    raise ValueError("no")\nquery(order, ())\nreturn text',
    'if text not in ("a", "b"):\n    raise ValueError("no")\nquery(f"O {text}", ())\nreturn text',
    'if text not in LIST:\n    return "no"\nquery(text, ())\nreturn text',
    'if text in NAMES:\n    query(text, ())\nreturn text',
    'sql = "A"\nif user:\n    sql = "B"\nquery(sql, ())\nreturn text',
    'for x in LIST:\n    query(x, ())\nreturn text',
    'query(" AND ".join(("a", "b")), ())\nreturn text',
    'query("a" if user else "b", ())\nreturn text',
    'if may(user, owner(item)):\n    delete(user, item)\nreturn text',
    'if not may(user, owner(item)):\n    raise ValueError("no")\ndelete(user, item)\nreturn text',
    'who = owner(item)\nok = may(user, who)\nif not ok or not text:\n    return "no"\ndelete(user, item)\nreturn text',
    'if text and may(user, owner(item)):\n    delete(user=user, item=item)\nreturn text',
    'for i in [item, user]:\n    if not may(user, owner(i)):\n        continue\n    delete(user, i)\nreturn text',
    'return show(escape(text))',
    'x = escape(text)\nreturn show(x)',
    'for i, x in enumerate(text.split(",")):\n    query("a", (i, x))\nreturn text',
]


@pytest.mark.parametrize("body", GOOD)
def test_accepts(tmp_path, body):
    result = check(tmp_path, body)
    assert not result.diagnostics


FIXED = [
    'query("SELECT " + text, ())\nreturn text',
    'query(f"SELECT {text}", ())\nreturn text',
    'query("SELECT %s" % text, ())\nreturn text',
    'query("SELECT X".replace("X", text), ())\nreturn text',
    'query(" ".join(["a", text]), ())\nreturn text',
    'query(text if user else "a", ())\nreturn text',
    'query(text or "a", ())\nreturn text',
    'query("a" and text, ())\nreturn text',
    'sql = "A"\nif user:\n    sql = text\nquery(sql, ())\nreturn text',
    'sql = "A"\nfor x in text:\n    query(sql, ())\n    sql = sql + x\nreturn text',
    'sql = "A"\nfor x in text:\n    sql = sql + x\nquery(sql, ())\nreturn text',
    'query(NAMES.get(text, text), ())\nreturn text',
    'query(NAMES.get(text), ())\nreturn text',
    'if text in ("a", "b"):\n    pass\nquery(text, ())\nreturn text',
    'if text not in ("a", "b"):\n    query(text, ())\nreturn text',
    'if text in "abc":\n    query(text, ())\nreturn text',
    'if text in ("a", "b") or user:\n    query(text, ())\nreturn text',
    'if not (text in ("a", "b") and user):\n    query(text, ())\nreturn text',
    'if text in ("a", "b"):\n    text = text + str(user)\n    query(text, ())\nreturn text',
    'query("abc"[user], ())\nreturn text',
    'for c in "abc":\n    query(c, ())\nreturn text',
    'query(escape("a"), ())\nreturn text',
    'query(str(user), ())\nreturn text',
    'query(text[:3], ())\nreturn text',
    'query(1, ())\nreturn text',
    'a, b = text, "x"\na, b = b, a\nquery(b, ())\nreturn text',
    'xs = [x for x in (text, "a")]\nquery(xs[0], ())\nreturn text',
]


@pytest.mark.parametrize("body", FIXED)
def test_untrusted_text_never_becomes_a_command(tmp_path, body):
    assert rules(check(tmp_path, body)) == {"untrusted-text"}


ACCESS = [
    'delete(user, item)\nreturn text',
    'may(user, owner(item))\ndelete(user, item)\nreturn text',
    'if not may(user, owner(item)):\n    query("log", ())\ndelete(user, item)\nreturn text',
    'if may(user, owner(user)):\n    delete(user, item)\nreturn text',  # another item
    'if may(item, owner(item)):\n    delete(user, item)\nreturn text',  # another user
    'if may(user, other(item)):\n    delete(user, item)\nreturn text',
    'if may(user, user):\n    delete(user, item)\nreturn text',
    'if may(user, owner(item)) or text:\n    delete(user, item)\nreturn text',
    'if not (may(user, owner(item)) and text):\n    delete(user, item)\nreturn text',
    'if may(user, owner(item)):\n    item = item + 1\n    delete(user, item)\nreturn text',
    'if may(user, owner(item)):\n    pass\nelse:\n    delete(user, item)\nreturn text',
    'for i in [item, user]:\n    if may(user, owner(i)):\n        delete(user, item)\nreturn text',
    'ok = False\nfor i in [item, user]:\n    if ok:\n        delete(user, i)\n    ok = may(user, owner(i))\nreturn text',
    'for i in [item, user]:\n    if not may(user, owner(i)):\n        break\ndelete(user, item)\nreturn text',
    'x = delete(user, item) if text else may(user, owner(item))\nreturn text',
    'x = [delete(user, i) for i in [item] if may(user, owner(item))]\nreturn text',
    'if may(user, owner(item)) in (True, False):\n    delete(user, item)\nreturn text',
    'if may(user, owner(other(item))):\n    delete(user, other(item))\nreturn text',  # other() can answer differently
    'for i in range(user):\n    if not may(user, owner(item)):\n        raise ValueError("no")\ndelete(user, item)\nreturn text',  # no rounds
    'if may(user, owner(item)):\n    n = item if text else 1\n    delete(user, n)\nreturn text',
    'if may(user, owner(item)):\n    n = item\n    if text:\n        n = 1\n    delete(user, n)\nreturn text',
    'x = may(user, owner(item)) or delete(user, item)\nreturn text',
    'x = not may(user, owner(item)) and delete(user, item)\nreturn text',
    'return show(text)',
    'return show(escape(text) + text)',
    'x = escape(text)\nif user:\n    x = text\nreturn show(x)',
    'return show(escape(text) or text)',
    'return show([escape(text), text][1])',
]


@pytest.mark.parametrize("body", ACCESS)
def test_needs_must_be_established_about_the_same_values(tmp_path, body):
    assert rules(check(tmp_path, body)) == {"unchecked-access"}


REFUSED = [
    'open(text)\nreturn text',
    'print(text)\nreturn text',
    '__import__("os").system(text)\nreturn text',
    'import os\nos.system(text)\nreturn text',
    'getattr(text, "x")\nreturn text',
    'eval(text)\nreturn text',
    'q = query\nq(text, ())\nreturn text',
    '(query)(*[text, ()])\nreturn text',
    'query(**{"sql": text, "values": ()})\nreturn text',
    '(lambda: query(text, ()))()\nreturn text',
    '[query][0](text, ())\nreturn text',
    'text.__class__.__mro__\nreturn text',
    'return text.format(user)',
    'query.__globals__["x"]()\nreturn text',
    'global NAMES\nNAMES = {}\nreturn text',
    'NAMES["a"] = text\nreturn text',
    'NAMES.update(a=text)\nreturn text',
    'x = NAMES\nreturn text',
    'x = []\nx.append(text)\nreturn text',
    'x = [1]\nx += [2]\nreturn text',
    'def f():\n    open("x")\nreturn text',
    'try:\n    open("x")\nexcept ValueError:\n    pass\nreturn text',
    'with open("x") as f:\n    pass\nreturn text',
    'while user:\n    pass\nreturn text',
    'x: open("x") = 1\nreturn text',
    'return f"{text:{user}}"',
    'if (y := text):\n    pass\nreturn text',
    'z = zip([1], [2])\nreturn text',
    'raise SystemExit(text)',
    'return text\nopen("x")',
    'if user:\n    q = 1\nreturn str(q)',
    'may = show\nreturn may(text)',
    'yield text',
    'assert open("x")\nreturn text',
    'return sorted([text], key=open)[0]',
    'del text\nreturn "x"',
    'return act(user, item, text)',
]


@pytest.mark.parametrize("body", REFUSED)
def test_nothing_else_reaches_the_outside(tmp_path, body):
    result = check(tmp_path, body)
    assert not result.ok


def test_helpers_are_followed(tmp_path):
    guard = "def _guard(u, i):\n    if not may(u, owner(i)):\n        raise ValueError('no')\n"
    assert check(tmp_path, "_guard(user, item)\ndelete(user, item)\nreturn text", extra=guard).ok


@pytest.mark.parametrize("extra, rule", [
    ("def _guard(u, i):\n    if not may(u, owner(i)):\n        return False\n    return True\n", "unchecked-access"),
    ("def _guard(u, i):\n    open('x')\n", "unapproved"),
    ("def _guard(u, i):\n    return _guard(u, i)\n", "unapproved"),
    ("def _guard(u, i):\n    query(str(u), ())\n    if not may(u, owner(i)):\n        raise ValueError('no')\n", "untrusted-text"),
    ("def _guard(u, i=open('x')):\n    return 1\n", "unsupported"),
    ("@open\ndef _guard(u, i):\n    return 1\n", "unsupported"),
    ("def _guard(u: open('x'), i):\n    return 1\n", "unsupported"),
    ("def _guard(u, i):\n    if not may(u, owner(i)):\n        raise ValueError('no')\ndef _guard(u, i):\n    return 1\n", "unsupported"),
])
def test_helpers_cannot_hide_anything(tmp_path, extra, rule):
    assert rule in rules(check(tmp_path, "_guard(user, item)\ndelete(user, item)\nreturn text", extra=extra))


@pytest.mark.parametrize("extra", ["import os\n", "print('x')\n", "query('DROP', ())\n", "may = query\n", "def f():\n    return 1\n",
                                   "class X:\n    pass\n", "len = query\n", "X = query\n", "NAMES['a'] = 'b'\n",
                                   "from gate import query as may\n", "import gate\n", "from gate import _hidden\n"])
def test_only_checked_code_in_the_file(tmp_path, extra):
    assert not check(tmp_path, "return text", extra=extra).ok


@pytest.mark.parametrize("name", ["gate.py", "gate/__init__.py", "gate.so", "app/__init__.py", "typing.py", "sub/gate.py"])
def test_no_file_can_stand_in_for_an_interface(tmp_path, name):
    assert not check(tmp_path, "return text", files={name: ""  if name != "sub/gate.py" else "x = 1\n"}).ok


@pytest.mark.parametrize("old, new", [
    ('@approved("Run a query.")\n', ""),
    ('@approved("Run a query.")', '@approved("")'),
    ("sql: Fixed", "sql"),
    ("-> list", "-> object"),
    ("-> list", ""),
    ("values: tuple", "values: tuple = ()"),
    ("may(user, owner(item))", "allowed(user, item)"),
    ("may(user, owner(item))", "user == item"),
    ("may(user, owner(item))", "may(user, owner(item)) or may(user, item)"),
    ("may(user, owner(item))", "may(user)"),
    ("may(user, owner(item))", "may(user, owner)"),
    ("comes_from(text, escape)", "comes_from(text, nothing)"),
    ("comes_from(text, escape)", "comes_from(escape, text)"),
    ("lambda text:", "lambda value:"),
    ("return [sql, *values]", "return eval(sql)"),
])
def test_interfaces_must_be_clear(tmp_path, old, new):
    assert old in GATE
    assert not check(tmp_path, "return text", gate=GATE.replace(old, new)).ok


def test_ambiguous_predicate(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x/gate.py").write_text(GATE)
    (tmp_path / "x/app.py").write_text(SPEC)
    (tmp_path / "x/more.py").write_text(SPEC.replace("A-1", "B-1").replace("A-2", "B-2").replace("user == owned", "user != owned"))
    assert any("ambiguous" in d.message for d in load_spec(tmp_path / "x").problems)


@pytest.mark.parametrize("body, ok", [("return show(escape(text))", True), ('return "none"', True), ("return text", False),
                                      ("return escape(text)", False), ("x = show(escape(text))\nreturn x + text", False),
                                      ("if user:\n    return text\nreturn show(escape(text))", False)])
def test_what_a_handler_returns(tmp_path, body, ok):
    spec = SPEC.replace('"Do it."', '"Do it.", returns="show"')
    assert check(tmp_path, body, spec=spec).ok is ok


def test_signature_and_presence(tmp_path):
    result = check(tmp_path, "return text", spec=SPEC.replace("text: str", "text: bytes"))
    assert any("A-2" in d.message for d in result.diagnostics)


def test_missing_handler(tmp_path):
    spec = SPEC + '@handler("A-3", "Other.")\ndef more(x: u64) -> str: ...\n'
    assert any("'more' is missing" in d.message for d in check(tmp_path, "return text", spec=spec).diagnostics)


def test_policy_in_another_file(tmp_path):
    spec = SPEC[:SPEC.index("@handler")]
    (tmp_path / "spec").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "spec/gate.py").write_text(GATE)
    (tmp_path / "spec/policy.py").write_text(spec)
    (tmp_path / "spec/app.py").write_text("from pdc import handler, u64\n" + SPEC[SPEC.index("@handler"):])
    (tmp_path / "src/policy.py").write_text("from pdc import u64\n" + HEAD[HEAD.index("def may"):])
    code = ("from gate import delete, owner\nfrom pdc import u64\nfrom policy import may\n"
            "def act(user: u64, item: u64, text: str) -> str:\n    if may(user, owner(item)):\n        delete(user, item)\n    return text\n")
    (tmp_path / "src/app.py").write_text(code)
    assert not compile_tree(tmp_path / "src", spec_path=tmp_path / "spec").diagnostics
    (tmp_path / "src/app.py").write_text(code.replace("import may", "import _x"))
    assert not compile_tree(tmp_path / "src", spec_path=tmp_path / "spec").ok


def test_example(tmp_path):
    result = compile_tree(EXAMPLE / "src", spec_path=EXAMPLE / "spec", strict=True)
    assert not result.diagnostics
    out = tmp_path / "out"
    publish(result, EXAMPLE / "src", out, True)
    assert audit(out)[1] == []
    manifest = json.loads((out / "pdc-manifest.json").read_text())
    effects = manifest["handlers"]["invoices.py:show"]["effects"]
    assert {e["name"] for e in effects} == {"query", "escape", "page"}
    assert len(next(e for e in effects if e["name"] == "query")["fixed"]["sql"]) == 3
    script = """
import sys
sys.modules["pdc"] = None  # the artifact must run without PDC
import gateway, invoices
gateway._db.executemany("INSERT INTO invoice VALUES (?, ?, ?, 0)", [(1, 7, "<b>a</b>"), (2, 8, "other")])
assert invoices.show(7, "' OR 1=1 --", "x; DROP TABLE invoice").endswith("<pre></pre>")
assert "&lt;b&gt;a" in invoices.show(7, "", "title") and "other" not in invoices.show(7, "", "title")
assert invoices.delete(7, 2) == invoices.delete(7, 9) == "not found"
assert invoices.delete(8, 2) == "deleted" and gateway.owner_of(2) == 0
class Text(str): pass
for bad in [(True, "", ""), (7, Text("x"), ""), (-1, "", "")]:
    try: invoices.show(*bad)
    except ValueError: pass
    else: raise AssertionError(bad)
"""
    done = subprocess.run([sys.executable, "-B", "-c", script], cwd=out, capture_output=True, text=True)
    assert not done.returncode, done.stderr


@pytest.mark.parametrize("old, new, rule", [
    ("order = COLUMNS.get(sort, \"id\")", "order = sort", "untrusted-text"),
    ("    if not may_delete(user, owner_of(invoice)):\n        return \"not found\"\n", "", "unchecked-access"),
    ("escape(f\"Invoices matching {search}\")", "search", "unchecked-access"),
])
def test_example_attacks(tmp_path, old, new, rule):
    assert old in SOURCE
    (tmp_path / "invoices.py").write_text(SOURCE.replace(old, new))
    assert rule in rules(compile_tree(tmp_path, spec_path=EXAMPLE / "spec"))


def test_output_is_compared_with_the_checked_code():
    result = compile_tree(EXAMPLE / "src", spec_path=EXAMPLE / "spec")
    module, output = result.modules["invoices.py"], result.outputs["invoices.py"]
    assert validate(module, b"", output) is None
    for old, new in [(b"return 'not found'", b"pass"), (b"type(sort) is not str", b"False"), (b"'%'", b"'x'")]:
        assert old in output
        assert validate(module, b"", output.replace(old, new, 1)) is not None


def test_large_code_is_decided_quickly(tmp_path):
    (tmp_path / "a").mkdir()
    assert check(tmp_path / "a", 'x = "a"\n' + "x = (x, x)\n" * 60 + "return text").ok
    nested = "1"
    for _ in range(40):
        nested = f"(1 if text == {nested} else 2)"
    (tmp_path / "b").mkdir()
    check(tmp_path / "b", f"x = {nested}\nreturn text")
    doubling = "x = text\n" + "x = x + x\n" * 200 + "query(x, ())\nreturn text"
    assert rules(check(tmp_path, doubling)) == {"untrusted-text"}


GUARD = """
def _guard(u, i):
    if not may(u, owner(i)):
        raise ValueError("no")
    return 0
"""


class _Program:
    """A random handler, mostly sensible, so that many are accepted."""

    def __init__(self, rng):
        self.rng = rng
        self.sink = rng.choice(["query", "delete", "delete", "show"])  # one kind each, or nearly all are refused
        self.kinds = {"query": ["x", "x", "x"], "show": ["x", "x"], "delete": ["ok", "ok", "who", "item", "n", "pair", "unpack", "expr", "expr"]}[self.sink]

    def text(self, names, depth=2):
        r = self.rng
        leaves = ["'a'", "'b'", "text", "LIST[user % 2]", "LIST[0]", "NAMES.get(text, 'c')", "NAMES.get(text)", "str(item)",
                  *names, *names, *names]
        if not depth or r.random() < 0.5:
            return r.choice(leaves)
        a, b = self.text(names, depth - 1), self.text(names, depth - 1)
        return r.choice([f"({a} if {self.test(names, 0)} else {b})", f"({a} or {b})", f"({a} and {b})", f"f'{{{'x'}}}-'",
                         f"escape(str({a}))", f"({a}, {b})[{r.choice(['0', '1', 'user % 2'])}]", f"' '.join(({a}, {b}))"])

    def number(self):
        return self.rng.choice(["user", "item", "item", "n", "owner(item)", "owner(n)", "who", "who", "other(item)",
                                *(["pair[0]", "pair[1]", "n"] if self.sink == "delete" else [])])

    def pair(self):
        a, b, c, d = (self.number() for _ in range(4))
        return self.rng.choice([f"({a}, {b})", f"{{{a}: {b}, 0: {c}}}", f"{{0: {a}, 1: {b}}}", f"[{c}, {d}]"])

    def steps(self, depth):
        """Checks and uses in one expression: what runs, and in which order?"""
        if not depth or self.rng.random() < 0.3:
            return self.rng.choice(["_guard(user, item)", "_guard(user, item)", "delete(user, item)", "0", "1", "user"])
        a, b, c, d = (self.steps(depth - 1) for _ in range(4))
        return self.rng.choice([f"({a} < {b} < {c})", f"({a} == {b} == {c} == {d})", f"{{{a}: {b}, {c}: {d}}}", f"[{a}, 0][{b}]",
                                f"({a} + {b})", f"({a}, {b})", f"({a} or {b})", f"({a} and {b})", f"({a} if {b} else {c})",
                                f"[{a} for n in [{b}] if {c}]", f"(str({a}) + str({b}))" if "'" in a + b else f"f'{{({a})}}{{({b})}}'", f"max({a}, {b})", f"str({a}).replace(str({b}), str({c}))",
                                f"may(owned={a}, user={b})", f"[1, 2][{a}:{b}]"])

    def test(self, names, depth=1):
        r = self.rng
        leaves = [f"may({self.number()}, {self.number()})", "may(user, owner(item))", "may(user, owner(item))", "may(user, who)", "ok", "ok",
                  f"{r.choice(['x', 'y', 'text'])} in {r.choice(['LIST', 'NAMES', '(chr(97),)'.replace('chr(97)', repr('a'))])}",
                  f"{r.choice(['x', 'y', 'text'])} not in LIST", "x is None", "x is not None", "x == 'a'", "y != 'b'", "x"]
        if not depth or r.random() < 0.5:
            return r.choice(leaves)
        a, b = self.test(names, depth - 1), self.test(names, depth - 1)
        return r.choice([f"not ({a})", f"({a} and {b})", f"({a} or {b})", f"({a} if {b} else ok)"])

    def block(self, depth, indent, loop=False):
        r, pad, out = self.rng, "    " * indent, []
        names = ["x", "y"]
        for _ in range(r.randint(1, 3)):
            kind = r.choice([*self.kinds, self.sink, self.sink, "if", "if", "for", "stop", "help"])
            if kind == "x":
                out.append(f"{pad}{r.choice(names)} = {self.text(names)}")
            elif kind == "ok":
                out.append(f"{pad}ok = {self.test(names)}")
            elif kind in ("who", "item", "n"):
                out.append(f"{pad}{kind} = {self.number()}")
            elif kind == "pair":
                out.append(f"{pad}pair = {self.pair()}")
            elif kind == "unpack":
                out.append(f"{pad}n, who = pair")
            elif kind == "expr":
                out.append(f"{pad}ok = {self.steps(2)}")
            elif kind == "query":
                out.append(f"{pad}query({r.choice(['x', 'x', 'y', self.text(names, 1)])}, ())")
            elif kind == "delete":
                out.append(f"{pad}delete({r.choice(['user', 'user', 'n'])}, {r.choice(['item', 'item', 'n'])})")
            elif kind == "show":
                out.append(f"{pad}show({r.choice(['x', 'y', 'escape(text)'])})")
            elif kind == "help":
                out.append(f"{pad}{'ok' if self.sink == 'delete' else 'x'} = _help(user, item, x)")
            elif kind == "if" and depth:
                out.append(f"{pad}if {self.test(names)}:")
                out += self.block(depth - 1, indent + 1, loop)
                if r.random() < 0.5:
                    out += [f"{pad}else:", *self.block(depth - 1, indent + 1, loop)]
            elif kind == "for" and depth:
                source = r.choice(["for n in [user, item]:", "for x in LIST:", "for i, y in enumerate(LIST):", "for item in range(3):"])
                out += [pad + source, *self.block(depth - 1, indent + 1, True)]
            elif kind == "stop":
                out.append(f"{pad}if {self.test(names)}:")
                out.append(f"{pad}    " + r.choice(["return 'no'", "raise ValueError('no')", *(["break", "continue"] if loop else [])]))
        return out or [f"{pad}pass"]

    def source(self):
        start = "    x = 'a'\n    y = 'b'\n    ok = False\n    who = owner(item)\n    n = 1\n    pair = (user, item)\n"
        end = {"delete": self.rng.choice(["ok", "may(u, owner(i))"])}.get(self.sink, self.rng.choice(["x", "y"]))
        helper = "\n".join(self.block(1, 1))
        inner = f"def _help(user, item, text):\n{start}{helper}\n    return {end.replace('u,', 'user,').replace('(i)', '(item)')}\n"
        inner = inner.replace("_help(user, item, x)", "x")
        return f"{HEAD}{GUARD}{inner}def act(user: u64, item: u64, text: str) -> str:\n{start}" + "\n".join(self.block(2, 1)) + "\n    return 'done'\n"


def _violations(module, checked, effects_by_line):
    """Run a handler for real, and watch what reaches the outside."""
    made, bad = set(), []

    def query(sql, values):
        if sql not in effects_by_line:
            bad.append(("query", sql))
        return []

    def owner(item):
        return (item * 2 + 1) % 4

    def delete(user, item):
        if user != owner(item):
            bad.append(("delete", user, item))
        return 0

    def escape(text):
        made.add(value := f"<{text}>")
        return value

    def show(text):
        if text not in made:
            bad.append(("show", text))
        return text

    names = {"query": query, "owner": owner, "other": lambda item: (item + 2) % 4, "delete": delete, "escape": escape, "show": show}
    code = "\n".join(line for line in checked.splitlines() if not line.startswith("from "))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        exec(compile("u64 = int\n" + code, "handler", "exec"), names)
    for user in range(4):
        for item in range(4):
            for text in ("a", "p", "evil", "", "b"):
                try:
                    names["act"](user, item, text)
                except (ValueError, TypeError, KeyError, IndexError):
                    pass
    return bad


def run_random(seeds):
    """The number accepted, and every program that broke a promise."""
    import ast
    import random

    from pdc.effects import check_module, parse_interface
    from pdc.module import parse

    interface, _ = parse_interface("gate.py", "gate", ast.parse(GATE))
    spec = parse(SPEC.encode(), "spec", spec=True)
    accepted, broken = 0, []
    for seed in seeds:
        source = _Program(random.Random(seed)).source()
        module = parse(source.encode(), "app", required=frozenset({"may"}), handlers=frozenset({"act"}))
        assert not module.errors, source
        checked, problems = check_module(module, spec, {"gate": interface}, {})
        if problems:
            continue
        accepted += 1
        fixed = {sql for e in checked["act"].effects for sql in e.fixed.get("sql", ())}
        if bad := _violations(module, source, fixed):
            broken.append((seed, bad[0], source))
    return accepted, broken


def test_accepted_random_handlers_keep_every_promise():
    accepted, broken = run_random(range(3000))
    assert accepted > 100
    assert not broken, broken[0]


@pytest.mark.parametrize("body", [  # each of these once passed
    "x = 2 < 1 < _guard(user, item)\ndelete(user, item)\nreturn text",
    "x = {1: delete(user, item), _guard(user, item): 2}\nreturn text",
    "x = [delete(user, item)][_guard(user, item)]\nreturn text",
    "d = {int(text): 0, 0: item}\na, b = d\nif may(user, owner(a)):\n    delete(user, d[0])\nreturn text",
])
def test_order_and_skipping(tmp_path, body):
    assert "unchecked-access" in rules(check(tmp_path, body, extra=GUARD))


def test_parameters_in_another_order(tmp_path):
    result = check(tmp_path, "return text", spec=SPEC.replace("user: u64, item: u64, text", "item: u64, user: u64, text"))
    assert "spec" in rules(result)


def test_another_result_type(tmp_path):
    assert "spec" in rules(check(tmp_path, "return text", spec=SPEC.replace("text: str) -> str", "text: str) -> bytes")))


def test_predicate_name_with_another_meaning(tmp_path):
    (tmp_path / "gate.py").write_text(GATE)
    (tmp_path / "app.py").write_text(SPEC)
    (tmp_path / "math.py").write_text('''
from pdc import case, requirement, u64
@requirement("M-1", "Sum.", lambda result, a: result == a)
@case(1, result=1)
def may(a: u64) -> u64: ...
''')
    assert any("ambiguous" in d.message for d in load_spec(tmp_path).problems)


@pytest.mark.parametrize("body", ["return 5", "x = 1", "return None", "return ('a', 'b')"])
def test_a_fixed_result_is_text(tmp_path, body):
    assert not check(tmp_path, body, spec=SPEC.replace('"Do it."', '"Do it.", returns="show"')).ok


@pytest.mark.parametrize("name", ["html/__init__.py", "sqlite3/__init__.py", "pdc/__init__.py"])
def test_empty_packages_cannot_replace_libraries(tmp_path, name):
    assert "beyond-spec" in rules(check(tmp_path, "return text", files={name: ""}))


def test_interface_code_keeps_its_meaning(tmp_path):
    from pdc.effects import emit_interface
    gate = GATE.replace("return item\n", "return _pick(item)\n", 1) + "def _pick(u8, x: dict[str, u64] = {}):\n    return u8\n"
    result = check(tmp_path, "return text", gate=gate)
    assert result.ok
    names = {}
    exec(emit_interface(result.spec.interfaces["gate"]), names)
    assert names["owner"](5) == 5


def test_interface_uses_pdc_names_only_as_types(tmp_path):
    assert not check(tmp_path, "return text", gate=GATE + "X = u64\n").ok


def test_fixed_text_does_not_depend_on_the_python_version(tmp_path):
    assert "untrusted-text" in rules(check(tmp_path, "query(f\"{('a',)}\", ())\nreturn text"))


@pytest.mark.parametrize("body", ["x = 0x" + "F" * 5000 + "\nreturn text", "x = " + "+".join(["1"] * 3000) + "\nreturn text"])
def test_extreme_code_fails_without_a_crash(tmp_path, body):
    assert not check(tmp_path, body).ok


@pytest.mark.parametrize("source", [b"# \xff\nX = 1\n", b"# coding: idna\nX = 1\n", b"X = 0x" + b"F" * 5000 + b"\n"])
def test_unreadable_source_does_not_crash(tmp_path, source):
    (tmp_path / "a.py").write_bytes(source + b"from pdc import u8\ndef f(x: u8) -> u8:\n    return x\n")
    compile_tree(tmp_path)
