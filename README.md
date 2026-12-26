# PDC proof compiler

A Python compiler that works as a CI/CD gate. It **proves** contracts on your functions with the
Z3 solver, scans all code for dangerous patterns, runs your verification cases, and only then writes
a compiled artifact. If anything fails or cannot be decided, nothing is written and the job fails.

```python
from pdc import case, ensures, requires, u8, u32

@requires(lambda n: n < 32)
@ensures(lambda result, x, n: result == ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF)
@case(0x80000001, 1, result=3)
def rotl32(x: u32, n: u8) -> u32:
    if n == 0:
        return x
    return ((x << n) & 0xFFFFFFFF) | (x >> (32 - n))
```

This holds for all 2³² × 32 allowed inputs, not just the tested ones. When a proof fails you get the input:

```
bugs.py:10: [overflow] midpoint_sum: return value may not fit in u32; counterexample: a=4228907007, b=4228907007
bugs.py:25: [shift] low_bits: shift amount may be negative; counterexample: x=0, n=48
```

## Prove that an agent built what the spec requires

The spec and the code are separate. People own the spec; it has numbered requirements, in words and as formulas:

```python
# spec/access.py
@requirement("ACCESS-1", "Never grant a right that the role does not have.",
             lambda result, role: result & ~role == 0)
...
@case(0b1000_0011, 0b1000_0001, False, result=0b0000_0001)
def grant(role: u8, requested: u8, confirmed: bool) -> u8: ...
```

The agent writes ordinary typed Python in a file with the same name, without contracts (loops may need an
`invariant`). Then:

```sh
pdc spec spec                                      # 1. is the spec itself complete? people review and merge it
pdc check src --spec spec --base origin/main       # 2. does the agent's code do exactly that?
```

| The gate fails when | Because |
| --- | --- |
| The spec allows two results for any input | That gap is where a mistake or a backdoor fits. Accept one with `@open_result("reason")` |
| A `@case` disagrees with a formula | The formula does not say what the person meant |
| A requirement does not hold for even one input | It is proved for all inputs, and a failing one is shown |
| The code rejects an input the spec allows | Requirements cannot be dodged with an exception |
| There is code that no requirement needs, or that cannot be proved | Extra behaviour is unreviewed behaviour |
| A read, write or slice can leave its buffer | That is Heartbleed; see `examples/agent/spec/heartbeat.py` |
| The result tells more about a `@secret` than the spec says it `reveals` | See below |
| A function does more work than its `@cost` | See below |
| A `@secret` decides a branch, loop, buffer index, shift amount or division | Which operations run would reveal it |
| The change also edits the spec (with `--base`) | An implementer cannot move the goalposts |

### Databases, files, commands and network

Code that touches the outside world cannot be proved like arithmetic. PDC proves something narrower: that the agent's
code reaches the outside **only through functions that people approved, and only in the approved way**. People write
those functions, with the real library calls inside, in a file of the spec:

```python
# spec/gateway.py
@approved("Read rows. Values go in `values`, never in the text of the query.")
def query(sql: Fixed, values: tuple) -> list:
    return _db.execute(sql, values).fetchall()

@approved("Delete one invoice.")
@needs(lambda user, invoice: may_delete(user, owner_of(invoice)))
def delete_invoice(user: u64, invoice: u64) -> None: ...
```

and name the functions that may use them, called handlers:

```python
# spec/invoices.py
@handler("INV-3", "Show the user's invoices, sorted as asked.", returns="page")
def show(user: u64, search: str, sort: str) -> str: ...
```

| In the interface | What is checked for every way through a handler | Stops |
| --- | --- | --- |
| nothing else | No other function, method or import touches the outside | Hidden network calls, file access, commands |
| `sql: Fixed` | The text is one of at most 64 that the code spells out; input can only choose between them | SQL, command and template injection, path traversal |
| `@needs(... may_delete(user, owner_of(invoice)))` | That check returned true before the call, about the same user and the same invoice | Missing access checks |
| `@needs(... comes_from(text, escape))` | The value is exactly what `escape` returned | Cross-site scripting |
| `returns="page"` | The handler returns what `page` made, or a fixed text | Unescaped output |

```
invoices.py:15: [unchecked-access] delete: delete_invoice() needs may_delete(user, owner_of(invoice)), and that is not established on every way here
invoices.py:21: [untrusted-text] show: 'sql' of query() must be one of a few texts written in the code, but depends on 'sort'
```

A check such as `may_delete` is itself specified and proved like any other function. A pass prints everything each handler
can do, including every query text, and the manifest records it. See `examples/handlers`.

The limits:

- **What a handler returns or decides is not proved**, only how it uses the outside. It has no required tests either:
  test handlers with ordinary tests.
- **The interface files are trusted.** PDC scans them for dangerous patterns, but people must review them. They should
  return plain data and must not change their arguments. A fixed query can still be the wrong query.
- A check can be out of date by the time of the call. If that matters, let the approved function do both in one transaction.
- Handlers use a small part of Python: no `try`, `with`, `while`, classes or changes to objects. Put those in the interface.

### Secrets and work limits

Mark what is secret, in the spec and in the interface files:

```python
@secret("password")                 # a handler: this input may not leak
@secret("result")                   # an approved function: what it returns is secret
@secret("password", "result")       # an approved function: it may be given a secret here, and returns one
@secret("expected", "given", reveals="whether the password was right")   # a proved function
@secret("body", reveals="that it was sent")   # an approved function whose result is public
```

- **In a handler**, two runs that differ only in secrets must look the same from outside: the same result, the same error,
  the same approved functions called with the same values. That rules out a password in a log line or an error message,
  but also `if password == ...: log(...)`, and `int(password)`, whose error message would quote it.
- **In a proved function**, the solver checks that the result does not depend on the secret. If it should, as in a password
  check, the spec must say what it `reveals`. Handlers may use such a result freely: it is the only way out.

```
login.py:20: [secret-leak] login: 'line' of log() may not be secret, but tells something about 'password'
login.py:22: [secret-leak] login: whether log() is called tells something about 'password'
```

`@cost` sets the most work that a proved function may do, for every input: loop rounds, calls of other proved
functions, and bytes copied, reserved or compared. Input that makes a function run for hours no longer fits in the spec.

```python
@cost(lambda expected, given: len(given))
@cost(lambda request: 3 * len(request))
```

It counts work, not seconds. A bound that multiplies two sizes of a buffer is often too hard for the solver, and then the
gate fails. A helper that loops needs its own `@cost` in the code. Raising a limit counts as a weaker contract with `--base`.
See `login` in `examples/handlers`.

### Only the tests the code needs

With `--spec` the gate also works out which unit tests the code requires. `pdc tests` shows them, with or without a spec:

```
$ pdc tests src --spec spec -o tests/test_required.py
access.py:tag_matches: 2 test(s), 0 of them made by PDC; planted bugs: 5 caught, 0 proved harmless, 0 missed
  1. tag_matches(7, 7) == True
     'expected ^ given == 0' is true; catches: 'expected ^ given == 0' became 'expected ^ given != 0'; ...
  2. tag_matches(7, 5) == False
     'expected ^ given == 0' is false; catches: always returns True
double coverage score 0.00: 0 of 0 test(s) outside the specification can go; 0 planted bug(s) missed
```

A test is required only if it is the only one that checks something: a condition being true or false; an ordering
comparison just below, at, or just above its boundary; a loop running zero times, once, or more often; or a planted
bug. PDC takes tests from the examples, makes the missing ones, and runs all of them on the compiled code. `-o`
writes exactly those tests as a pytest file.

- **Each function is tested on its own.** Helpers are represented by their proved contracts, so tests add up along a
  call chain instead of multiplying.
- **Double coverage score**: the share of tests outside the spec that could be deleted without losing anything they
  check. 0 means that each one is needed. Read it together with the number of missed bugs: deleting good tests
  lowers the first and raises the second.
- **What fails with a spec**: a `@case` in the code that other tests make redundant (`unneeded-test`), a condition that
  no input can make true or false (`dead-code`), and one for which no input was found (`untested`; add a `@case`).
  Examples in the spec belong to people: they always stay and are not scored. Without a spec, redundant cases are
  only reported.

The score covers `@case` examples of proved functions, not other test files. "Redundant" means relative to the checks
above. This is safe because the proof already covers every input. Do not prune tests of unproved code this way: there,
let C-Lean's mutation testing decide.

Together, for a spec without `@open_result`, this means the code returns exactly the specified result for every
allowed input: no input exists on which it does something else. The manifest lists each requirement with its
formula, the function, the proof file and the hash of the spec. See `examples/agent`.

What stays with people is whether the formulas say what you want. No tool can prove that; the plain text, the
formulas and the examples are printed together by `pdc spec` so that a person can judge it.

## PDC and C-Lean

PDC answers "is it proved secure and exactly what was asked?". Code quality, such as size, complexity, duplication,
architecture and naming, is the job of [C-Lean](https://github.com/mrrasmussendk/C-lean). Run both as separate
required checks; PDC has no style rules on purpose.

## Use

```sh
pip install -e .
pdc check examples/good            # run the gate
pdc build examples/good -o dist    # run the gate, then write the artifact
pdc audit dist                     # check the artifact against its manifest
```

Exit codes: `0` passed, `1` failed, `2` PDC could not run. `--strict` also fails on any code that
is not verified, inside functions or not. `--timeout` sets the solver seconds per obligation.

As a GitHub Action (findings appear as annotations on the diff):

```yaml
- uses: actions/setup-python@v5
  with: { python-version: "3.13" }
- uses: mrrasmussendk/PDC-proof-compiler@main   # pin a commit SHA in real use
  with:
    source: src
    output: dist
    spec: spec          # optional
    base: origin/main   # needs actions/checkout with fetch-depth: 0
```

To make it block merges, mark the job as a required status check on the branch.

## What the gate checks

1. **Proofs**, for top-level functions with a contract or a `u8`…`i64` type in the signature:
   every `ensures` and `assert`; every declared width (no overflow); no division by zero or negative
   shift; every buffer read, write and slice inside the buffer; every `bytearray(n)` at most 16 MiB; every callee's precondition; every loop invariant; and termination.
2. **Security patterns**, for all code: `eval`/`exec` (S101), shells (S102), pickle and similar (S103),
   unsafe YAML (S104), MD5/SHA-1 (S105), disabled TLS checks (S106), hidden Unicode (S107), compiled
   binaries (S108), native calls through ctypes or cffi (S109), files Python runs at startup such as `.pth` (S110),
   and `globals()`, `setattr` and similar next to proved code (S111). Allow one with `# pdc: allow[S105] reason`; it is recorded in the manifest.
3. **Cases**: each `@case` runs against the *compiled* code, only after steps 1 and 2 pass.
4. **Translation check**: the compiled file is parsed again and compared with the proved source by a checker
   that shares no code with the code generator. Only removed contracts and added guards may differ.
5. **Bit-for-bit output**: the same source and tool versions give identical bytes. `pdc-manifest.json`
   records SHA-256 hashes, tool versions, and what was and was not proved.

### The proof ships with the code

`dist/pdc-proof/` holds every obligation in SMT-LIB 2, a standard format that other solvers read, with the
theorem in plain words at the top of each file. `unsat` means no input can violate that obligation.

```sh
pdc build src -o dist --cross-check         # z3 and cvc5 must both agree (pip install cvc5)
pdc audit dist --replay --cross-check       # a third party can solve all of it again
```

With `--spec`, `<function>.spec.smt2` also holds the proof that the requirements allow one result per input and that
the code accepts everything the specification accepts.

Replaying shows that the shipped obligations are true. To confirm that they belong to the shipped code,
rebuild from source with the same tool versions and compare the manifest hash.

The artifact is plain Python with contracts removed and entry guards added, so unverified callers cannot
pass arguments the proof did not cover. It does not need PDC or Z3 at run time.

## Is the contract itself any good?

A proof is only as good as its contract, and whoever writes the code, person or AI agent, can write a weak one.
Two checks cover that.

**`pdc mutate src`** breaks proved code on purpose, one operator or constant at a time, and proves it again:

```
bits.py:37: [weak-contract] popcount: 'x >> i' became 'x << i' and it still proves: for x=0 the contract allows both 32 and 31
```

It fails when a bug gets through. Bugs that change nothing are *proved* harmless and need no attention. No code
is executed. It cannot find every weak contract; it notes the ones that allow more than one result.

**`pdc check src --base origin/main`** (also on `build`) compares with the commit where your branch started.
It proves that each contract still accepts every input it accepted and promises everything it promised. It fails
when a contract got weaker, a `@case` was dropped, a verified function disappeared, or a new `allow` comment
appeared. Stronger contracts and rewrites that mean the same pass.

If a weaker contract is intended, a person adds the printed fingerprint and a reason to `.pdc-approvals` in the
repository root, **on the base branch**: `3f2a9c0d1e4b5a67 limit raised for bulk import`. It is read from there, so
a change cannot approve itself, provided that people and not agents can push to the base branch.

## Writing verified code

- Integers are exact, as in Python. `a + b` never wraps; it must *fit* where you store or return it.
  For wrapping arithmetic, mask it: `(a + b) & 0xFFFFFFFF`.
- Buffers: `bytes` parameters of any length, and local `bytearray(n)`. Use `len(b)`, `b[i]`, `b[i:j]`, `out[i] = x`,
  `bytes(out)`. A negative index or a slice past the end is an error here, although Python accepts both silently.
  In contracts and invariants, `all(out[k] == data[k] for k in range(i))` speaks about whole buffers.
- Supported: `bool` and fixed-width integers, `if`, `while`, `for i in range(...)`, assignment, `assert`,
  `return`, integer and bit operators, `abs`/`min`/`max`/`int`/`len`, module constants, and calls to other
  verified functions in the same module. Anything else in a verified function fails the gate.
- Variables changed in a loop need a declared type: `total: u32 = 0`.
- Put `invariant(...)` first in a loop body. It must hold before every iteration and at exit, where a `for`
  variable equals the stop value. `while` also needs `decreases(measure)`.

## What a pass does not mean

- Termination is proved, but not how much work it takes, unless there is a `@cost`. Handlers have no work limit.
- `@secret` in handlers does not cover how long things take, running out of memory, or what approved functions log or put in their own errors.
  Nor does it limit how often someone may try: a password check answers one question per call.
- Data that nobody marked as secret is treated as public.
- Without `--spec`, files that are not Python are copied unchecked, except for S108 and S110. The summary lists them. With `--spec`, any file the specification does not name fails.
- Handlers are checked by following the code, not by the solver, so there is no SMT-LIB proof file for them.
- Unverified functions are only pattern-scanned. The summary and manifest list them.
- "Secure" is not one theorem. PDC proves the properties listed above and what your contracts say, nothing else.
- A proof is only as good as its contract, and it trusts PDC's model of Python, the solver(s) and CPython.
- PDC is not a sandbox: code that patches a verified module from outside at run time is not detected, and
  `@case` imports your module. Do not give the job secrets when it runs on untrusted pull requests.
- `@secret` proves that secrets do not choose which Python operations run. It does not make each operation take
  the same time: CPython integers are not constant-time. For hostile timing conditions use a vetted native library.
- The manifest detects changes only if you trust the manifest. Sign it, or attest it in your release job.

## Develop

`pip install -e ".[dev]"`, then `pytest -n auto` and `mypy`. `tests/test_fuzz.py` compares the prover with CPython
on random programs; extend it whenever you add an operator. `tests/test_attacks.py` holds every program that once
fooled the gate; add to it before fixing such a bug.
