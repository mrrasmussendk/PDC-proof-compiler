"""Buffers: every read, write, slice and allocation stays in bounds, for any length."""

import random
from pathlib import Path

import pytest

from pdc.build import compile_tree
from pdc.module import parse
from pdc.prover import prove_module
from pdc.replay import proof_file, replay

AGENT = Path(__file__).parent.parent / "examples/agent"
IMPORT = ("from pdc import (case, decreases, ensures, invariant, requires, verify, "
          "i8, i32, i64, u8, u16, u32, u64)\n")


def failures(code: str) -> list:
    module = parse((IMPORT.replace("u16, ", "") + code).encode(), "m.py")
    assert not module.errors, module.errors
    return [f for r in prove_module(module) for f in r.failures]


F = "@verify\ndef f(data: bytes, i: u32) -> u8:\n"
COPY = """@requires(lambda data, n: {need})
@ensures(lambda result, data, n: len(result) == n and all(result[k] == data[k] for k in range(n)))
def f(data: bytes, n: u8) -> bytes:
    out = bytearray({size})
    for i in range({stop}):
        invariant(all(out[k] == data[k] for k in range(i)))
        out[i] = data[{index}]
    return bytes(out)
"""


@pytest.mark.parametrize("rule, code", [
    ("bounds", F + "    return data[i]\n"),
    ("bounds", F + "    return data[i] if i <= len(data) else 0\n"),                  # off by one
    ("bounds", F + "    return data[i - 1] if i < len(data) else 0\n"),               # data[-1] is legal Python
    ("bounds", F + "    return data[-1] if len(data) > 0 else 0\n"),
    ("bounds", F + "    return data[i] if i < len(data) and len(data[1:]) > 0 or i == 9 else 0\n"),
    ("bounds", F + "    x = data[2:i]\n    return 0\n"),                              # Python truncates silently
    ("bounds", F + "    x = data[:4]\n    return x[3]\n"),
    ("bounds", F + "    return data[1:][i] if 0 < len(data) and i < len(data) else 0\n"),
    ("bounds", F + "    t: u8 = 0\n    for k in range(len(data)):\n        t = data[k + 1]\n    return t\n"),
    ("bounds", F + "    out = bytearray(4)\n    out[i] = 1\n    return 0\n"),
    ("bounds", F + "    out = bytearray(4)\n    out[4] = 1\n    return 0\n"),
    ("bounds", F + "    out = bytearray(4)\n    out[i] ^= 1\n    return 0\n"),
    ("overflow", F + "    out = bytearray(4)\n    out[0] = i\n    return 0\n"),
    ("overflow", F + "    out = bytearray(4)\n    out[0] += 256\n    return 0\n"),
    ("allocation", F + "    out = bytearray(i)\n    return 0\n"),
    ("allocation", F + "    out = bytes(-1)\n    return 0\n"),
    ("bounds", COPY.format(need="True", size="n", stop="n", index="i")),
    ("bounds", COPY.format(need="n <= len(data)", size="n", stop="n + 1", index="i")),
    ("bounds", COPY.format(need="n <= len(data)", size="n // 2", stop="n", index="i")),
    ("invariant", COPY.format(need="n <= len(data)", size="n", stop="n", index="0")),
    ("postcondition", COPY.format(need="0 < n <= len(data)", size="n", stop="n - 1", index="i")),
    ("postcondition", COPY.format(need="n <= len(data)", size="n + 1", stop="n", index="i")),
    # What a loop writes must not be assumed unchanged.
    ("assert", F + "    out = bytearray(4)\n    for k in range(4):\n        out[k] = 7\n"
                   "    assert out[0] == 0\n    return 0\n"),
    # Ways to get two names for one buffer.
    ("unsupported", F + "    a = bytearray(4)\n    b = a\n    b[0] = 1\n    return a[0]\n"),
    ("unsupported", F + "    a = bytearray(4)\n    b = a if i == 0 else bytearray(4)\n    return 0\n"),
    ("unsupported", F + "    a = bytearray(4)\n    b, c = a, a\n    return 0\n"),
    ("unsupported", "@verify\ndef g(x: bytes) -> bytes:\n    return x\n" + F + "    a = bytearray(4)\n"
                    "    b = g(a)\n    return 0\n"),
    ("unsupported", "@verify\ndef f(x: bytes) -> bytes:\n    x[0] = 1\n    return x\n"),
    ("unsupported", "@verify\ndef f(x: bytes) -> bytes:\n    return bytearray(4)\n"),
    ("unsupported", F + "    return data[::2][0]\n"),
])
def test_rejected(rule, code):
    found = failures(code)
    assert rule in {f.rule for f in found}, found


@pytest.mark.parametrize("code", [
    F + "    return data[i] if i < len(data) else 0\n",
    F + "    return data[len(data) - 1] if data else 0\n",
    F + "    if len(data) < 8 or i > 3:\n        return 0\n    x = data[2:6]\n    assert x[i] == data[i + 2]\n    return x[i]\n",
    F + "    a = bytearray(b'ab')\n    b = bytearray(a)\n    b[0] = 7\n    assert a[0] == 97 and b[0] == 7\n    return 0\n",
    COPY.format(need="n <= len(data)", size="n", stop="n", index="i"),
    "@requires(lambda data, n: n <= len(data))\n"
    "@ensures(lambda result, data, n: result == data[:n])\ndef f(data: bytes, n: u8) -> bytes:\n    return data[:n]\n",
    "MAGIC = b'PDC'\n@ensures(lambda result, x: result == (len(x) >= 3 and x[0] == 80 and x[1] == 68 and x[2] == 67))\n"
    "def f(x: bytes) -> bool:\n    return len(x) >= 3 and x[:3] == MAGIC\n",
])
def test_accepted(code):
    assert not failures(code)


def test_bytearray_parameter_is_refused():
    module = parse((IMPORT.replace("u16, ", "") + "@verify\ndef f(x: bytearray) -> u8:\n    return 0\n").encode(), "m.py")
    assert "use bytes" in module.errors[0].message


def number(rng, depth=1):
    leaf = rng.choice(["a", "b", str(rng.randint(-2, 9)), "len(x)", "len(y)"])
    return leaf if depth == 0 or rng.random() < 0.4 else f"({number(rng, 0)} {rng.choice('+-&|')} {number(rng, 0)})"


def strict(buf, *at):
    """What PDC demands: Python's result, but only when nothing is out of bounds."""
    if len(at) == 1:
        if not 0 <= at[0] < len(buf):
            raise IndexError
        return buf[at[0]]
    if not 0 <= at[0] <= at[1] <= len(buf):
        raise IndexError
    return buf[at[0]:at[1]]


@pytest.mark.parametrize("seed", range(150))
def test_buffers_agree_with_cpython(seed):
    rng = random.Random(seed)
    n = [number(rng) for _ in range(9)]
    pdc = (f"    s = x[{n[0]}:{n[1]}] if {n[2]} < 3 else y\n    out = bytearray({n[3]})\n"
           f"    if {n[4]} < len(out):\n        out[{n[4]}] = {n[5]}\n        out[0] ^= 5\n"
           f"    z = bytes(out)\n    return (int(z == s) << 16) + (len(s) << 8) + z[{n[6]}] + s[{n[7]}]\n")
    python = (f"    s = strict(x, {n[0]}, {n[1]}) if {n[2]} < 3 else y\n    out = bytearray({n[3]})\n"
              f"    if {n[4]} < len(out):\n        strict(out, {n[4]})\n        out[{n[4]}] = {n[5]}\n"
              f"        out[0] ^= 5\n    z = bytes(out)\n"
              f"    return (int(z == s) << 16) + (len(s) << 8) + strict(z, {n[6]}) + strict(s, {n[7]})\n")
    x, y = (bytes(rng.choice([0, 1, 5, 255]) for _ in range(rng.randint(0, 5))) for _ in "xy")
    a, b = rng.randint(0, 4), rng.randint(-1, 5)
    scope: dict = {"strict": strict}
    exec(f"def f(x, y, a, b):\n{python}", scope)
    try:
        answer = scope["f"](x, y, a, b)
    except (IndexError, ValueError):
        answer = None

    def report(want):
        module = parse((f"from pdc import requires, ensures, u8, i8, i64\n"
                        f"@requires(lambda x, y, a, b: x == {x!r} and y == {y!r} and a == {a} and b == {b})\n"
                        f"@ensures(lambda result: result == {want})\n"
                        f"def f(x: bytes, y: bytes, a: u8, b: i8) -> i64:\n{pdc}").encode(), "f.py")
        found = prove_module(module)[0]
        assert not {f.rule for f in found.failures} & {"unsupported", "vacuous", "solver"}, found.failures
        return module.functions["f"], found

    fn, found = report(0 if answer is None else answer)
    assert (not found.failures) == (answer is not None), (found.failures, answer)
    if answer is not None:
        assert replay(proof_file("f.py", fn, found), found.proved, True, 10_000) == []
        assert report(answer + 1)[1].failures


@pytest.mark.parametrize("before, after", [
    ('    if size > len(request):\n        return b""\n', ""),                      # Heartbleed itself
    ("size > len(request)", "size > len(request) + 1"),
    ("size > len(request)", "size >= len(request)"),
    ("reply = bytearray(size)", "reply = bytearray(size - 1)"),
    ("<< 8 |", "<< 7 |"),
    ("reply[i] = request[i]", "reply[i] = request[i - 1]"),
    ("return bytes(reply)", "return bytes(reply[1:])"),
])
def test_heartbeat_bugs_are_caught(tmp_path, before, after):
    for file in (AGENT / "src").glob("*.py"):
        (tmp_path / file.name).write_text(file.read_text())
    code = (AGENT / "src/heartbeat.py").read_text()
    assert before in code
    (tmp_path / "heartbeat.py").write_text(code.replace(before, after))
    result = compile_tree(tmp_path, spec_path=AGENT / "spec")
    assert result.diagnostics and all("heartbeat.py" in d.path for d in result.diagnostics)


@pytest.mark.parametrize("body, text", [
    ("    return a == b\n", "first difference"),
    ("    return a[:4] == b[:4] if len(a) > 4 and len(b) > 4 else False\n", "first difference"),
    ("    return b[a[0]] == 0 if len(a) > 0 and len(b) > 255 else False\n", "which memory"),
    ("    if len(a) != len(b):\n        return False\n    d: u8 = 0\n    for i in range(len(a)):\n"
     "        d |= a[i] ^ b[i]\n    return d == 0\n", ""),
])
def test_secret_buffers(tmp_path, body, text):
    (tmp_path / "src").mkdir()
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec/m.py").write_text(
        "from pdc import case, open_result, requirement, secret\n"
        "@requirement('R-1', 'x', lambda result: result or not result)\n@open_result('test')\n@secret('a', reveals='test')\n"
        "@case(b'', b'', result=False)\ndef same(a: bytes, b: bytes) -> bool: ...\n")
    body = body.replace("d == 0", "len(a) > 0 and d == 0")
    (tmp_path / "src/m.py").write_text(f"from pdc import u8\ndef same(a: bytes, b: bytes) -> bool:\n{body}")
    found = [d for d in compile_tree(tmp_path / "src", spec_path=tmp_path / "spec").diagnostics if d.rule != "case"]
    assert (text in " ".join(map(str, found))) if text else not found, found
