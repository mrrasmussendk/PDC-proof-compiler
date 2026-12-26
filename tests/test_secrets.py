"""Secrets: two runs that differ only in a secret must look the same from outside, unless the owner accepted it."""

import ast
import logging
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pdc.build import compile_tree, load_spec, publish
from pdc.effects import check_module, parse_interface
from pdc.module import parse

EXAMPLE = Path(__file__).parent.parent / "examples/handlers"
GATE = '''
from pdc import Fixed, approved, secret, u64
@approved("Log.")
def log(line: str) -> None: pass
@approved("Command.")
def run(command: Fixed, value: u64) -> u64: return value
@approved("Store.")
@secret("value")
def store(key: str, value: str) -> None: pass
@approved("Stored secret.")
@secret("result")
def token(user: u64) -> str: return "t"
@approved("Send.")
@secret("body", "result")
def send(body: str) -> str: return "r"
'''
SPEC = '''
from pdc import case, handler, requirement, secret, u8, u64
@requirement("S-1", "Same.", lambda result, a, b: result == (a == b))
@secret("a", reveals="whether it is b")
@case(1, 1, result=True)
@case(1, 2, result=False)
def same(a: u64, b: u64) -> bool: ...
@requirement("S-2", "Twice b.", lambda result, b: result == (b & 127) * 2)
@secret("a")
@case(1, 1, result=2)
def twice(a: u64, b: u64) -> u8: ...
@requirement("S-3", "Low bits.", lambda result, a: result == a & 7)
@case(9, result=1)
def low(a: u64) -> u8: ...
@handler("S-4", "Do it.")
@secret("pw", "pin", "raw")
def act(user: u64, text: str, pw: str, pin: u64, raw: bytes) -> str: ...
'''
HEAD = '''
from gate import log, run, send, store, token
from pdc import u8, u64
NAMES = {"a": "x", "b": "y"}
BIG = -%s
def same(a: u64, b: u64) -> bool:
    return a == b
def twice(a: u64, b: u64) -> u8:
    return (b & 127) * 2
def low(a: u64) -> u8:
    return a & 7
''' % ("9" * 4300)
START = "def act(user: u64, text: str, pw: str, pin: u64, raw: bytes) -> str:\n"


def check(body, spec=SPEC, extra=""):
    interface, wrong = parse_interface("gate.py", "gate", ast.parse(GATE))
    wanted = parse(spec.encode(), "spec", spec=True)
    assert not wrong and not wanted.errors
    lines = "".join(f"    {line}\n" for line in body.split("\n"))
    module = parse((HEAD + extra + START + lines).encode(), "app", required=frozenset({"same", "twice", "low"}), handlers=frozenset({"act"}))
    assert not module.errors, module.errors
    return check_module(module, wanted, {"gate": interface}, {})[1]


GOOD = [
    'return text',
    'store(text, pw)\nreturn "ok"',
    'store(text, f"{pw}{pin}")\nreturn "ok"',
    'store(text, pw + ":" + text)\nreturn "ok"',
    'store(text, pw.strip().lower()[1:])\nreturn "ok"',
    'store(text, token(user))\nreturn "ok"',
    'x = send(pw)\nstore(text, x)\nreturn "ok"',
    'if same(pin, user):\n    log("right")\n    return "yes"\nreturn "no"',
    'if not same(pin, user):\n    raise ValueError("no")\nreturn text',
    'log(str(twice(pin, user)))\nreturn "ok"',
    'if pw:\n    x = pw\nelse:\n    x = "none"\nstore(text, x)\nlog("done")\nreturn "ok"',
    'x = pw if pin == 3 else "no"\nstore(text, x)\nreturn text',
    'x = pw\nx = text\nlog(x)\nreturn x',
    'for part in text.split(","):\n    store(part, pw)\n    log(part)\nreturn text',
    'x = "a"\nfor i in range(3):\n    store(x, pw)\n    x = text\nreturn x',
    'x = _pick(pw, text)\nstore(text, x)\nlog("done")\nreturn "ok"',
    'x = [pw, text]\nstore(text, str(x))\nreturn "ok"',
]


@pytest.mark.parametrize("body", GOOD)
def test_accepts(body):
    assert not check(body, extra="def _pick(a, b):\n    if a == b:\n        return a\n    return b\n")


BAD = [
    'return pw',
    'return f"hello {pw}"',
    'return str(len(pw))',
    'return "ok" if pw == text else "ok"',
    'log(pw)\nreturn "ok"',
    'log(token(user))\nreturn "ok"',
    'log(send(text))\nreturn "ok"',
    'store(pw, pw)\nreturn "ok"',
    'raise ValueError(pw)',
    'raise ValueError(f"bad {token(user)}")',
    'if pw == text:\n    log("right")\nreturn "ok"',
    'if pw == text:\n    return "a"\nreturn "b"',
    'if pw == text:\n    raise ValueError("no")\nreturn "ok"',
    'x = "a"\nif pw == text:\n    x = "b"\nlog(x)\nreturn "ok"',
    'x = "a"\nif pw == text:\n    x = "b"\nrun(x, 1)\nreturn "ok"',
    'if pw == text:\n    if user:\n        return "a"\nlog("x")\nreturn "ok"',
    'if user:\n    if pw == text:\n        return "a"\nlog("x")\nreturn "ok"',
    'x = pw == text and log("x")\nreturn "ok"',
    'x = pw or log("x")\nreturn "ok"',
    'x = log("x") if pw else 1\nreturn "ok"',
    'x = [log("x") for i in range(3) if pw == text]\nreturn "ok"',
    'x = 1 < pin < run("x", 1)\nreturn "ok"',
    'for c in pw:\n    log("x")\nreturn "ok"',
    'for i in range(pin):\n    log("x")\nreturn "ok"',
    'for i, c in enumerate(pw):\n    log("x")\nreturn "ok"',
    'x = [log("x") for c in pw]\nreturn "ok"',
    'for i in range(3):\n    if pw == text:\n        break\n    log("x")\nreturn "ok"',
    'for i in range(3):\n    if pw == text:\n        continue\n    log("x")\nreturn "ok"',
    'x = "a"\nfor i in range(3):\n    log(x)\n    x = pw\nreturn "ok"',
    'x = y = "a"\nreturn x' if False else 'x = "a"\ny = "a"\nfor i in range(3):\n    log(y)\n    y = x\n    x = pw\nreturn "ok"',
    'x = "a"\nfor i in range(3):\n    for j in range(3):\n        log(x)\n    x = pw\nreturn "ok"',
    'x = text\nfor i in range(3):\n    x = pw\nreturn x',
    'x = int(pw)\nreturn "ok"',  # ValueError: invalid literal for int(): 'hunter2'
    'x = NAMES[pw]\nreturn "ok"',  # KeyError: 'hunter2'
    'x = pw.encode()\nreturn "ok"',
    'x = pw[3]\nreturn "ok"',
    'x = 10 // pin\nreturn "ok"',
    'x = 1 << pin\nreturn "ok"',
    'a, b = pw\nreturn "ok"',
    'x = f"{pw:d}"\nreturn "ok"',
    'x = text + (pw and 5)\nreturn "ok"',
    'x = "%d" % pw\nreturn "ok"',
    'x = {pw: 1}\nreturn "ok"',
    'if pw == text:\n    x = int(text)\nreturn "ok"',
    'x = same(pin + 1, user)\nreturn "ok"',  # refused when it is above the u64 range
    'log(str(low(pin)))\nreturn "ok"',
    'if same(user, pin):\n    log("x")\nreturn "ok"',  # only its first parameter may be secret
    'x = _pick(pw, text)\nlog(x)\nreturn "ok"',
    'if _is(pw, text):\n    log("x")\nreturn "ok"',
    '_say(pw, text)\nreturn "ok"',
    'x = str(raw, "ascii")\nreturn "ok"',
    'x = str(b"abc", pw)\nreturn "ok"',
    'if pw == text:\n    x = text.lower("a")\nreturn "ok"',
    'if pw == text:\n    x = text.replace("a")\nreturn "ok"',
    'if pw == text:\n    x = bool(1, 2)\nreturn "ok"',
    'if pw == text:\n    x = len()\nreturn "ok"',
    'if pw == text:\n    x = int()\nreturn "ok"',
    'if pw == text:\n    x = str(text, reverse=True)\nreturn "ok"',
    'y = text.encode().strip()\nif pw == text:\n    z = y + "a"\nreturn "ok"',
    'x = str(int(text) + pin)\nreturn "ok"',
    'x = f"{int(text) + pin}"\nreturn "ok"',
    'x = str(BIG - pin)\nreturn "ok"',
    'x = [1]\nfor i in range(200000):\n    if pw == text:\n        x = [x]\ny = str(x)\nreturn "ok"',
    'x = [1]\ny = [1]\nfor i in range(200000):\n    if pw == text:\n        x = [x]\n        y = [y]\nz = x == y\nreturn "ok"',
    'x = _early(pw, text)\nreturn "ok"',
    'x = _nested(pw, text)\nreturn "ok"',
    'if pw == text:\n    x = _plain(text)\nreturn "ok"',
    'if pw == text:\n    x = _fixed()\nreturn "ok"',
    'for i in range(3):\n    log("x")\n    if pw == text:\n        break\nreturn "ok"',
    'store(text, pw) if pin else 1\nreturn "ok"' if False else 'x = store(text, pw) if pin else 1\nreturn "ok"',
]
HELPERS = '''
def _pick(a, b):
    if a == b:
        return "same"
    return "other"
def _is(a, b):
    return a == b
def _say(a, b):
    if a == b:
        log("same")
def _early(a, b):
    if a == b:
        return 1
    log("different")
    return 1
def _nested(a, b):
    if b:
        if a == b:
            return 1
    log("different")
    return 1
def _fixed():
    log('x')
def _plain(a):
    log(a)
'''


@pytest.mark.parametrize("body", BAD)
def test_leaks(body):
    problems = check(body, extra=HELPERS)
    assert {p.rule for p in problems} == {"secret-leak"}, problems


def test_a_secret_result_is_allowed_when_the_owner_says_so():
    spec = SPEC.replace('@secret("pw", "pin", "raw")', '@secret("pw", "pin", "raw", "result")')
    assert not check("return pw", spec=spec)
    assert not check('if pw == text:\n    return "a"\nreturn text', spec=spec)
    assert check('if pw == text:\n    return "a"\nlog("x")\nreturn text', spec=spec)


def one_function(tmp_path, text):
    (tmp_path / "m.py").write_text("from pdc import case, open_result, requirement, requires, secret, u8\n" + text)
    return [d.message for d in load_spec(tmp_path).problems]


@pytest.mark.parametrize("secret, formula, needle", [
    ('"a"', "result == a + b", "may tell something"),
    ('"a", reveals="the sum"', "result == a + b", None),
    ('"a"', "result == b", None),
    ('"a", reveals="x"', "result == b", "remove reveals"),
    ('"a"', "result == (a ^ b) ^ a", None),
    ('"a"', "result == (1 if a == 77 and b == 3 else 0)", "may tell something"),
    ('"a", "b"', "result == 3", None),
    ('"a", reveals=""', "result == a", "non-empty"),
    ('"a", tells="x"', "result == a", "secret takes names"),
])
def test_what_a_proved_result_tells(tmp_path, secret, formula, needle):
    problems = one_function(tmp_path, f'@requirement("R-1", "x", lambda result, a, b: {formula})\n@secret({secret})\n@requires(lambda a, b: a < 100 and b < 100)\n'
                            f"@case(1, 2, result={eval(formula.replace('result == ', '', 1), {'a': 1, 'b': 2})})\ndef f(a: u8, b: u8) -> u8: ...\n")
    assert (not problems) if needle is None else any(needle in p for p in problems), problems


def test_length_counts(tmp_path):
    text = '@requirement("R-1", "x", lambda result, a: result == (len(a) == 0))\n@secret("a")\n@case(b"", result=True)\ndef f(a: bytes) -> bool: ...\n'
    assert any("may tell something" in p for p in one_function(tmp_path, text))


@pytest.mark.parametrize("old, new", [
    ('log(f"sign-in of user {user}:', 'log(f"sign-in of user {user} with {password}:'),
    ("    if not ok:", "    if password == 'letmein':\n        return 'welcome'\n    if not ok:"),
    ("    ok = same(", "    if len(password) < 8:\n        raise ValueError('too short')\n    ok = same("),
    ("hash_password(user, password))", "hash_password(user, password)) or password == 'x'"),
    ("    return difference == 0", "    return expected == given"),
])
def test_example_attacks(tmp_path, old, new):
    for name in ("login.py", "invoices.py"):
        (tmp_path / name).write_text((EXAMPLE / "src" / name).read_text())
    assert compile_tree(tmp_path, spec_path=EXAMPLE / "spec").ok
    source = (tmp_path / "login.py").read_text()
    assert old in source
    (tmp_path / "login.py").write_text(source.replace(old, new))
    assert {d.rule for d in compile_tree(tmp_path, spec_path=EXAMPLE / "spec").diagnostics} & {"secret-leak", "secret"}


def test_example_runs(tmp_path):
    result = compile_tree(EXAMPLE / "src", spec_path=EXAMPLE / "spec")
    publish(result, EXAMPLE / "src", tmp_path / "out", False)
    script = """
import sys, logging
sys.modules["pdc"] = None
logging.basicConfig(level="INFO", stream=sys.stdout, format="%(message)s")
import gateway, login
gateway._db.execute("INSERT INTO account VALUES (7, ?, x'00')", (b"salt",))
gateway._db.execute("UPDATE account SET hash = ?", (gateway.hash_password(7, "hunter2"),))
print([login.login(7, "hunter2"), login.login(7, "hunter3"), login.login(8, "hunter2")])
"""
    done = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path / "out", capture_output=True, text=True)
    assert done.stdout.splitlines() == ["sign-in of user 7: accepted", "sign-in of user 7: refused", "sign-in of user 8: refused",
                                        "['welcome', 'wrong user or password', 'wrong user or password']"], done.stderr


class _Program:
    def __init__(self, rng):
        self.rng, self.locals = rng, ["x", "y", "z"]

    def value(self, depth=2):
        r = self.rng
        leaves = ["text", "pw", "raw", "text.encode()", "'a'", "pin", "user", "3", "token(user)", *self.locals, *self.locals]
        if not depth or r.random() < 0.45:
            return r.choice(leaves)
        a, b, c = (self.value(depth - 1) for _ in range(3))
        return r.choice([f"f'{{{a}}}-{{{b}}}'" if "'" not in a + b else f"str({a})", f"str({a})", f"({a} if {self.test(0)} else {b})",
                         f"({a} or {b})", f"({a} and {b})", f"({a}, {b})", f"str({a})[1:]", f"len(str({a}))", f"str({a}).upper()", f"str({a}, 'ascii')", f"({a}).strip({b})", f"({a}).lower()", f"({a} + {b})", f"[{a}, {b}]", f"(str({a}) + str({b}))",
                         f"(user + {a})", f"({a}, {b})[{c}]", f"int({a})", f"NAMES.get({a})", f"twice(pin, {b})", f"same(pin, {b})", f"low({a})",
                         f"send(str({a}))", f"_help({a}, {b})", f"({a} == {b} == {c})", f"[{a} for i in range(2) if {self.test(0)}]", f"run('a', {a})"])

    def test(self, depth=1):
        r = self.rng
        a, b = r.choice(["pw", "text", "pin", "user", "x", "y"]), r.choice(["'a'", "3", "text", "user", "z"])
        base = r.choice([f"{a} == {b}", f"{a} != {b}", a, "same(pin, user)", f"{a} in ('a', {b})", f"{a} is None"])
        return base if not depth or r.random() < 0.6 else r.choice([f"not ({base})", f"({base} and {self.test(depth - 1)})", f"({base} or {self.test(depth - 1)})"])

    def block(self, depth, indent, loop=False):
        r, pad, out = self.rng, "    " * indent, []
        for _ in range(r.randint(1, 3)):
            kind = r.choice(["set", "set", "set", "log", "store", "if", "if", "for", "end"])
            if kind == "set":
                out.append(f"{pad}{r.choice(self.locals)} = {self.value()}")
            elif kind == "log":
                out.append(f"{pad}log(str({r.choice([*self.locals, 'text', self.value(1)])}))")
            elif kind == "store":
                out.append(f"{pad}store(str({r.choice(['text', 'x'])}), str({self.value(1)}))")
            elif kind == "if" and depth:
                out += [f"{pad}if {self.test()}:", *self.block(depth - 1, indent + 1, loop)]
                if r.random() < 0.4:
                    out += [f"{pad}else:", *self.block(depth - 1, indent + 1, loop)]
            elif kind == "for" and depth:
                out += [f"{pad}for i in {r.choice(['range(2)', 'range(user)', '[1, 2, 3]', 'text', 'pw'])}:", *self.block(depth - 1, indent + 1, True)]
            elif kind == "end" and r.random() < 0.5:
                out += [f"{pad}if {self.test()}:", f"{pad}    " + r.choice(["return 'no'", "raise ValueError('no')", *(["break", "continue"] if loop else [])])]
        return out or [f"{pad}x = 1"]

    def source(self):
        start = "    x = 'a'\n    y = text\n    z = 1\n"
        helper = "\n".join(self.block(1, 1)).replace("_help(", "str((").replace("str((", "str((") if False else "\n".join(self.block(1, 1))
        while "_help" in helper:
            helper = "\n".join(self.block(1, 1))
        helper = f"def _help(text, pw):\n    raw = pw\n    pin = 1\n    user = 2\n{start}{helper}\n    return {self.rng.choice(self.locals)}\n"
        return HEAD + helper + START + start + "\n".join(self.block(2, 1)) + f"\n    return str({self.rng.choice(self.locals)})\n"


def _events(code, user, text, pw, pin, world):
    out = []

    def event(*what, result=None):
        out.append(repr(what))
        return result

    def same(a, b):
        for x in (a, b):
            if type(x) is not int or x < 0:
                raise ValueError("no")
        out.append(("accepted", a == b))
        return a == b

    def number(f):
        def g(*xs):
            if any(type(x) is not int or x < 0 for x in xs):
                raise ValueError("no")
            return f(*xs)
        return g

    names = {"NAMES": {"a": "x", "b": "y"}, "same": same, "twice": number(lambda a, b: (b & 127) * 2), "low": number(lambda a: a & 7),
             "log": lambda line: event("log", line), "store": lambda key, value: event("store", key), "token": lambda user: event("token", user, result=world),
             "send": lambda body: event("send", result=world + "r"), "run": lambda command, value: event("run", command, value, result=1), "u64": int, "BIG": 1}
    exec(code, names)
    try:
        out.append(repr(("returned", names["act"](user, text, pw, pin, pw.encode() + b"\xfe" * pin))))
    except Exception as e:
        out.append(repr(("raised", type(e).__name__, str(e))))
    return out


def run_random(seeds):
    import warnings

    accepted, broken = 0, []
    interface, _ = parse_interface("gate.py", "gate", ast.parse(GATE))
    wanted = parse(SPEC.encode(), "spec", spec=True)
    for seed in seeds:
        source = _Program(random.Random(seed)).source()
        module = parse(source.encode(), "app", required=frozenset({"same", "twice", "low"}), handlers=frozenset({"act"}))
        assert not module.errors, source
        if check_module(module, wanted, {"gate": interface}, {})[1]:
            continue
        accepted += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
            tree.body = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name in ("_help", "act")]
            code = compile(tree, "app", "exec")
        for user in (0, 1, 3):
            for text in ("a", "3", ""):
                runs = [_events(code, user, text, *secrets) for secrets in (("a", 3, "a"), ("", 0, ""), ("pw", 1, "3"), ("3", 9, "t"))]
                for run in runs[1:]:
                    if [x for x in run if type(x) is str] == [x for x in runs[0] if type(x) is str]:
                        continue  # what is visible is the same
                    first = next((pair for pair in zip(runs[0], run) if pair[0] != pair[1]), ("", ""))
                    if not any(type(x) is tuple for x in first):  # not explained by what the owner accepted
                        broken.append((seed, first, source))
    return accepted, broken


def test_accepted_random_handlers_look_the_same_for_every_secret():
    logging.disable()
    accepted, broken = run_random(range(6000))
    logging.disable(0)
    assert accepted > 100
    assert not broken, broken[0]


@pytest.mark.parametrize("old, new, ok", [
    ("", "", True),
    ('@secret("body", "result")', '@secret("body")', False),  # then its result would count as public
    ('@secret("body", "result")', '@secret("body", reveals="that it was sent")', True),
])
def test_interfaces_say_what_happens_to_a_secret(old, new, ok):
    assert (not parse_interface("gate.py", "gate", ast.parse(GATE.replace(old, new) if old else GATE))[1]) is ok
