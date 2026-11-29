"""Runs a chapter's script the way the book prints it, and records what each listing prints.

A chapter script (chapters/chNN.py) runs top to bottom like any Python file. Regions marked

    # @listing name
    ...
    # @end

are the listings the book prints. This tool executes the file one region at a time in a single
namespace, capturing the standard output of each listing, and compares the result with
expected/chNN.json, which is what the book's build prints under each listing.

    python tools/run.py                 check every chapter against expected/
    python tools/run.py ch01            check one
    python tools/run.py ch01 --update   rewrite expected/ch01.json from this machine's output
    python tools/run.py ch01 --show     print each listing's output

Numbers are compared to a tolerance (floating-point results differ in the last digit between
platforms); every other character must match. Run it from the code/ directory.
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = re.compile(r"^# @listing\s+([\w-]+)\s*$")
END = re.compile(r"^# @end\s*$")
# "1." is a number too: a sum that is exactly 1 on one processor prints as tensor(1.) there
# and as tensor(1.0000) on another, where it came out a rounding step below.
NUMBER = re.compile(r"-?\d+\.\d*(?:e[+-]?\d+)?|-?\d+e[+-]?\d+")


def chunks(text, file):
    """Split a script into (name or None, first line number, source) pieces, in order."""
    out, buf, name, start = [], [], None, 1
    for i, line in enumerate(text.split("\n"), 1):
        m, e = MARK.match(line), END.match(line)
        if m or e:
            if m and name is not None:
                raise SystemExit(f"{file}:{i}: @listing {m[1]} starts inside @listing {name}")
            if e and name is None:
                raise SystemExit(f"{file}:{i}: @end without a @listing")
            out.append((name, start, "\n".join(buf)))
            buf, name, start = [], (m[1] if m else None), i + 1
        elif re.match(r"^\s+# @(listing|end)\b", line):
            raise SystemExit(f"{file}:{i}: listing markers go at the left margin, between statements")
        else:
            buf.append(line)
    if name is not None:
        raise SystemExit(f"{file}: @listing {name} has no @end")
    out.append((None, start, "\n".join(buf)))
    return out


def run(stem):
    """Execute chapters/<stem>.py and return {listing name: what it printed}."""
    file = ROOT / "chapters" / f"{stem}.py"
    env = {"__name__": "__main__", "__file__": str(file)}
    if str(file.parent) not in sys.path:  # as `python chapters/chNN.py` does, so `from cnn import Net` works
        sys.path.insert(0, str(file.parent))
    outputs = {}
    # Each chapter starts as a fresh Python session would: one chapter's global settings
    # (gradient recording off, print options) must not leak into the next.
    import torch
    torch.set_grad_enabled(True)
    torch.set_printoptions(profile="default")
    for name, start, src in chunks(file.read_text(), file.name):
        if not src.strip():
            if name is not None:
                outputs[name] = ""
            continue
        code = compile("\n" * (start - 1) + src, str(file), "exec")
        if name is None:
            exec(code, env)
            continue
        if name in outputs:
            raise SystemExit(f"{file.name}: two listings are named {name}")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(code, env)
        # torchvision announces a first download on stdout; it is not part of the book.
        lines = [l for l in buf.getvalue().split("\n") if not l.startswith('Downloading: "')]
        outputs[name] = "\n".join(lines).rstrip("\n")
    return outputs


# A chapter script can loosen the comparison for one listing with a line
# `# @tolerance <listing> <tol>`. No chapter needs it at present.
TOLERANCE = re.compile(r"^# @tolerance\s+([\w-]+)\s+([\d.e-]+)\s*$", re.M)


def tolerances(stem):
    return {name: float(tol) for name, tol in TOLERANCE.findall((ROOT / "chapters" / f"{stem}.py").read_text())}


def same(a, b, tol=2e-4):
    """Equal text, with each decimal number allowed to differ by tol (relative above 1), or by
    one unit in its last printed place if that is more: 0.78 and 0.79 are the same value
    rounded on two processors."""
    if NUMBER.sub("#", a) != NUMBER.sub("#", b):
        return False

    def close(x, y):
        mantissa = y.lower().split("e")[0]
        last_place = 10.0 ** -len(mantissa.partition(".")[2]) if "e" not in y.lower() else 0.0
        return abs(float(x) - float(y)) <= max(tol * max(1.0, abs(float(y))), 1.01 * last_place)

    return all(close(x, y) for x, y in zip(NUMBER.findall(a), NUMBER.findall(b)))


def check(stem, update=False, show=False):
    got = run(stem)
    path = ROOT / "expected" / f"{stem}.json"
    if show:
        for name, text in got.items():
            print(f"--- {name}\n{text}")
    if update:
        path.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n")
        return []
    if not path.exists():
        return [f"{stem}: no expected/{stem}.json (run tools/run.py {stem} --update)"]
    want = json.loads(path.read_text())
    problems = [f"{stem}: listing {n} is in expected/ but not in the script" for n in want if n not in got]
    loose = tolerances(stem)
    for name, text in got.items():
        if name not in want:
            problems.append(f"{stem}: listing {name} is not in expected/{stem}.json")
        elif not same(text, want[name], loose.get(name, 2e-4)):
            problems.append(f"{stem}: listing {name} printed\n{text}\nbut the book prints\n{want[name]}")
    return problems


def stems():
    return sorted(p.stem for p in (ROOT / "chapters").glob("ch[0-9][0-9].py"))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    problems = []
    for stem in args or stems():
        problems += check(stem, update="--update" in flags, show="--show" in flags)
    for p in problems:
        print(p, file=sys.stderr)
    if not problems and "--update" not in flags:
        n = len(args or stems())
        print(f"{n} chapter{'s' if n != 1 else ''} checked: every listing prints what the book prints")
    sys.exit(1 if problems else 0)
