#!/usr/bin/env python3
"""Merge per-module postrun outputs into one postrun_analyses.json, and refuse to lie about it.

The postrun can be fanned out as one process per module (--only), so the
results arrive as separate files that must be reassembled into the single JSON the figtable
stages.

Every supplementary number passes through this step, and the failure it exists to
prevent has already happened once: a previous postrun reported "complete": true while I1, I6
and I7 held nothing but a traceback, and a table was built on it. So the merger:

  - requires every expected module to be present, and names the missing ones;
  - requires no module to carry an "error" key, and names the ones that do;
  - requires each part to be complete, so a mid-run checkpoint cannot be merged as final;
  - requires every part to agree on embedding and seed, so parts from different configs
    cannot be silently mixed;
  - records the repeat count the run was produced at, read from the fusion_results.json the
    modules themselves resolved it from, because the 5-versus-20 protocol split is exactly
    the confusion this whole re-run exists to close.

It writes nothing unless all of that holds. --force overrides, and stamps the result
incomplete so a partial merge can never be mistaken for a finished one.
"""
import json, os, pathlib, sys

OUTD = pathlib.Path(os.environ.get(
    "CPTSF_OUT", str(pathlib.Path(__file__).resolve().parents[2] / "Output")))
PARTS = OUTD / "parts"
DEST = OUTD / "postrun_analyses.json"
EXPECTED = ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I10", "I11", "GATE", "PU6"]

force = "--force" in sys.argv
results, meta_src, problems, provenance = {}, None, [], {}

for p in sorted(PARTS.glob("*.json")):
    try:
        d = json.loads(p.read_text())
    except Exception as e:
        problems.append("%s is unreadable: %s" % (p.name, e)); continue
    m = d.get("meta", {})
    if not d.get("results"):
        problems.append("%s holds no results" % p.name); continue
    # A checkpoint is not a finished module. seed_I1_I2.json is the preserved partial from
    # the sequential run and is complete=False by construction, so it is exempted by name.
    if not m.get("complete") and p.name != "seed_I1_I2.json":
        problems.append("%s is a mid-run checkpoint (complete=false)" % p.name)
    if meta_src is None:
        meta_src = m
    else:
        for k in ("emb", "seed"):
            if m.get(k) != meta_src.get(k):
                problems.append("%s disagrees on %s: %r vs %r" % (p.name, k, m.get(k), meta_src.get(k)))
    for key, val in d["results"].items():
        if key in results:
            problems.append("%s duplicates module %s" % (p.name, key))
        results[key] = val
        provenance[key] = p.name

missing = [k for k in EXPECTED if k not in results]
errored = [k for k, v in results.items() if isinstance(v, dict) and "error" in v]
extra = [k for k in results if k not in EXPECTED]

try:
    n_rep = json.loads((OUTD / "fusion_results.json").read_text())["meta"]["n_repeats"]
except Exception:
    n_rep = None
    problems.append("could not read n_repeats from fusion_results.json")

print("== merging postrun parts ==")
for k in EXPECTED:
    print("  %-6s %s" % (k, provenance.get(k, "MISSING")))
if extra:
    print("  unexpected modules:", ", ".join(extra))
print("  repeat count of this run:", n_rep)
if missing:
    problems.append("missing modules: %s" % ", ".join(missing))
if errored:
    problems.append("modules holding an error: %s" % ", ".join(errored))

if problems:
    print("\nPROBLEMS:")
    for x in problems:
        print("  -", x)
if problems and not force:
    print("\nRefusing to write %s. A merged file that looks complete and is not" % DEST.name)
    print("is the exact defect this check exists to prevent. Use --force only deliberately.")
    sys.exit(1)

payload = {"meta": dict(meta_src or {}), "results": results}
payload["meta"]["complete"] = not problems
payload["meta"]["n_repeats"] = n_rep
payload["meta"]["merged_from"] = provenance
payload["meta"]["merge_note"] = (
    "Assembled by merge_parts.py from per-module runs fanned out as one process per module. "
    "Every module was produced at n_repeats=%s, resolved by each process from this "
    "directory's fusion_results.json." % n_rep)
if problems:
    payload["meta"]["merge_problems"] = problems

tmp = str(DEST) + ".tmp"
pathlib.Path(tmp).write_text(json.dumps(payload, indent=2, default=str))
os.replace(tmp, DEST)
print("\nwrote %s (%d modules, complete=%s)" % (DEST, len(results), payload["meta"]["complete"]))
sys.exit(1 if problems else 0)
