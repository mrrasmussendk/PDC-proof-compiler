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

## Use

```sh
pip install -e .
pdc check examples/good            # run the gate
pdc build examples/good -o dist    # run the gate, then write the artifact
pdc audit dist                     # check the artifact against its manifest
```

Exit codes: `0` passed, `1` failed, `2` PDC could not run. `--strict` also fails on any function that
is not verified. `--timeout` sets the solver seconds per obligation.

As a GitHub Action (findings appear as annotations on the diff):

```yaml
- uses: actions/setup-python@v5
  with: { python-version: "3.13" }
- uses: mrrasmussendk/PDC-proof-compiler@main   # pin a commit SHA in real use
  with:
    source: src
    output: dist
    base: origin/main   # needs actions/checkout with fetch-depth: 0
```

To make it block merges, mark the job as a required status check on the branch.

## What the gate checks

1. **Proofs**, for top-level functions with a contract or a `u8`…`i64` type in the signature:
   every `ensures` and `assert`; every declared width (no overflow); no division by zero or negative
   shift; every callee's precondition; every loop invariant; and termination.
2. **Security patterns**, for all code: `eval`/`exec` (S101), shells (S102), pickle and similar (S103),
   unsafe YAML (S104), MD5/SHA-1 (S105), disabled TLS checks (S106), hidden Unicode (S107), compiled
   binaries (S108). Allow one with `# pdc: allow[S105] reason`; it is recorded in the manifest.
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
- Supported: `bool` and fixed-width integers, `if`, `while`, `for i in range(...)`, assignment, `assert`,
  `return`, integer and bit operators, `abs`/`min`/`max`/`int`, module constants, and calls to other
  verified functions in the same module. Anything else in a verified function fails the gate.
- Variables changed in a loop need a declared type: `total: u32 = 0`.
- Put `invariant(...)` first in a loop body. It must hold before every iteration and at exit, where a `for`
  variable equals the stop value. `while` also needs `decreases(measure)`.

## What a pass does not mean

- Unverified functions are only pattern-scanned. The summary and manifest list them.
- "Secure" is not one theorem. PDC proves the properties listed above and what your contracts say, nothing else.
- A proof is only as good as its contract, and it trusts PDC's model of Python, the solver(s) and CPython.
- PDC is not a sandbox: other code that patches a verified module at run time is not detected, and
  `@case` imports your module. Do not give the job secrets when it runs on untrusted pull requests.
- Timing side channels are not checked; CPython integers are not constant-time.
- The manifest detects changes only if you trust the manifest. Sign it, or attest it in your release job.

## Develop

`pip install -e ".[dev]"`, then `pytest -n auto` and `mypy`. `tests/test_fuzz.py` compares the prover with CPython
on random programs; extend it whenever you add an operator.
