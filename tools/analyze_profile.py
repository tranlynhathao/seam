# Panorama stitcher, CSC14120 Parallel Programming final project.
# Turns profiler output into a report: how the versions compare, and what
# limits the latest one.
#
# Authors: Bui Huy Giap, Tran Ly Nhat Hao
# Sources and references:
#   - G. Amdahl. Validity of the single processor approach to achieving large scale computing
#     capabilities. AFIPS 1967. (ceiling of each optimization)

"""python3 tools/analyze_profile.py <results_dir>

Reads, for every size and site found in results_dir:
  v0_<size>_<site>.txt                        profile_v0's output
  v<N>_<size>_<site>_{summary,stages,ops}.csv profile_gpu --version N --csv
  nsys_v<N>_<size>.sqlite                     optional, nsys export --type sqlite
Writes summary.md, speedups.csv, costs.csv and scenarios.csv next to them.
Standard library only.
"""

import csv
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

SIZES = ["small", "medium", "large"]
V0_ROW = re.compile(r"^\| (\S+) (.+?)( \*)? \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)% \|$")
V0_TOTAL = re.compile(r"^stitch_v0 end to end: ([\d.]+) ms")
PIPELINE = ["1", "2", "3", "4", "5", "6a", "6b"]

# Copies and the sort's steps, under the name they get in the report.
COPY_GROUPS = {
    "input_image": "Copy: input images to GPU",
    "blurred_level": "Copy: data for the CPU stages",
    "keypoints": "Copy: data for the CPU stages",
    "matches": "Copy: data for the CPU stages",
    "match_count": "Copy: data for the CPU stages",
    "panorama": "Copy: panorama to CPU",
}
FEATURE_COPY = "Copy: data for the CPU stages"
SORT_STEPS = {"sort_bit_flags", "sort_scan", "sort_scatter", "sort_pack", "sort_pass", "sort_clear"}
SORT = "Kernel: top-K radix sort"
ALLOCATION = "Device allocation and release"
OVERHEAD = "Launch overhead and waiting (GPU stages)"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_v0(path):
    stages, total = {}, None
    for line in Path(path).read_text().splitlines():
        if m := V0_ROW.match(line):
            stages[m[1]] = float(m[4])
        elif m := V0_TOTAL.match(line):
            total = float(m[1])
    if set(stages) != set(PIPELINE) or total is None:
        raise ValueError(f"{path}: not a complete profile_v0 report")
    return stages, total


def kernel_ms(op, event_overhead_us):
    """Time of a kernel's launches without what the events around them add."""
    return max(0.0, float(op["total_ms"]) - int(op["calls"]) * event_overhead_us / 1000)


def sort_steps(ops):
    """Names of the sort's kernels. Where it has its own scans (up to V3), nearly all scan clears are for them."""
    return SORT_STEPS | ({"scan_clear"} if any(o["name"] == "sort_scan" for o in ops) else set())


def costs_of(stages, ops, event_overhead_us):
    """Splits one run's wall time into parts that do not overlap: {name: ms}."""
    costs = defaultdict(float)
    steps = sort_steps(ops)
    inside = defaultdict(float)  # per stage
    for op in ops:
        name = op["name"]
        if op["kind"] == "kernel":
            ms = kernel_ms(op, event_overhead_us)
            costs[SORT if name in steps else f"Kernel: {name}"] += ms
        else:
            ms = float(op["total_ms"])
            costs[COPY_GROUPS.get(name, "Copy: small (tables, counts)") if op["kind"] == "copy" else ALLOCATION] += ms
        inside[op["stage"]] += ms
    for s in stages:
        rest = float(s["wall_avg_ms"]) - inside[s["stage"]]
        costs[OVERHEAD if s["on_gpu"] == "1" else f"CPU: {s['stage']} {s['name']}"] += rest
    return dict(costs)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def mean_dicts(dicts):
    keys = {k for d in dicts for k in d}
    return {k: mean(d.get(k, 0.0) for d in dicts) for k in keys}


def load_version(results, version, size):
    """Site means of one GPU version at one size, or None if it wasn't profiled."""
    runs = []
    for path in sorted(results.glob(f"v{version}_{size}_*_summary.csv")):
        prefix = str(path)[: -len("_summary.csv")]
        summary = read_csv(path)[0]
        stages, ops = read_csv(prefix + "_stages.csv"), read_csv(prefix + "_ops.csv")
        overhead = float(summary["event_overhead_us"])
        runs.append({
            "site": Path(prefix).name[len(f"v{version}_{size}_"):],
            "summary": summary,
            "stages": {s["stage"]: float(s["wall_avg_ms"]) for s in stages},
            "names": {s["stage"]: s["name"] for s in stages},
            "costs": costs_of(stages, ops, overhead),
            "kernel_ms": sum(kernel_ms(o, overhead) for o in ops if o["kind"] == "kernel"),
            "sort_launches": sum(int(o["calls"]) for o in ops if o["name"] in sort_steps(ops)),
        })
    if not runs:
        return None
    number = lambda key: mean(float(r["summary"][key]) for r in runs)
    return {
        "sites": [r["site"] for r in runs],
        "gpu": runs[0]["summary"]["gpu"],
        "names": runs[0]["names"],
        "stages": mean_dicts([r["stages"] for r in runs]),
        "total": number("end_to_end_avg_ms"),
        "total_min": number("end_to_end_min_ms"),
        "stages_total": number("stages_ms"),
        "costs": mean_dicts([r["costs"] for r in runs]),
        "kernel_ms": mean(r["kernel_ms"] for r in runs),
        "raw_kernel_ms": number("kernel_ms"),
        "copy_ms": number("copy_ms"),
        "copied_mb": number("copied_bytes") / 1e6,
        "launches": number("launches"),
        "sort_launches": mean(r["sort_launches"] for r in runs),
        "peak_mb": number("peak_bytes") / 1e6,
        "event_overhead_us": number("event_overhead_us"),
    }


def load(results):
    """{version: {size: site means}}; version 0 has only stages and totals."""
    versions = sorted({int(m[1]) for p in results.glob("v*_summary.csv") if (m := re.match(r"v(\d+)_", p.name))})
    data = {}
    for v in versions:
        data[v] = {size: d for size in SIZES if (d := load_version(results, v, size))}
    if not data:
        return {}
    data[0] = {}
    for size, d in data[versions[-1]].items():
        runs = [read_v0(results / f"v0_{size}_{site}.txt") for site in d["sites"]]
        data[0][size] = {"stages": mean_dicts([r[0] for r in runs]), "total": mean(r[1] for r in runs)}
    for v in versions:
        for size, d in data[versions[-1]].items():
            if size not in data[v] or data[v][size]["sites"] != d["sites"]:
                raise ValueError(f"V{v} and V{versions[-1]} were not profiled on the same pairs ({size})")
    return dict(sorted(data.items()))


def scenarios_of(d):
    """What could be attacked together: {idea: ms it could remove at most}."""
    c = d["costs"]
    kernels = lambda *names: sum(c.get(f"Kernel: {n}", 0.0) for n in names)
    overhead = max(c.get(OVERHEAD, 0.0), 0.0)
    ideas = {
        "Cheaper top-K sort (its kernels and their share of launch overhead)":
            c.get(SORT, 0.0) + overhead * d["sort_launches"] / d["launches"],
        "Launch overhead of everything else": overhead * (1 - d["sort_launches"] / d["launches"]),
        "Faster detection kernels (stage 2 without the sort)": kernels(
            "fast_corners", "harris_scores", "local_maxima", "candidate_scan", "gather_candidates", "take_strongest",
            "scan_clear", "stats_clear"),
        "Faster preprocessing kernels": kernels("to_gray", "downscale", "blur_horizontal", "blur_vertical"),
        "Faster description and matching kernels": kernels(
            "orientation_bins", "describe", "nearest_neighbors", "match_flags", "match_scan", "gather_matches"),
        "Faster warp + blend kernel": kernels("warp_blend", "canvas_clear"),
        "Reuse device memory instead of allocating it every run": c.get(ALLOCATION, 0.0),
        "Faster or overlapped input and panorama copies (pinned memory, streams)":
            c.get("Copy: input images to GPU", 0.0) + c.get("Copy: panorama to CPU", 0.0),
    }
    on_cpu = [s for s in "345" if any(n.startswith(f"CPU: {s} ") for n in c)]
    if on_cpu:
        ideas[f"Move stage{'s' if len(on_cpu) > 1 else ''} {', '.join(on_cpu)} to the GPU (and drop the copies for them)"] = (
            sum(ms for n, ms in c.items() if n[:6] in {f"CPU: {s}" for s in on_cpu}) + c.get(FEATURE_COPY, 0.0))
    return ideas


def ceiling(cost, total):
    """Amdahl: speedup of the whole run if this cost vanished."""
    cost = max(cost, 0.0)
    return total / (total - cost) if cost < total else float("inf")


# ---- nsys ---------------------------------------------------------------------


def union_length(intervals):
    length, reached = 0.0, float("-inf")
    for begin, end in sorted(intervals):
        length += max(0.0, end - max(begin, reached))
        reached = max(reached, end)
    return length


def totals_by_name(rows):
    out = defaultdict(lambda: [0, 0.0])
    for begin, end, name in rows:
        out[name][0] += 1
        out[name][1] += (end - begin) / 1e6
    return {k: tuple(v) for k, v in sorted(out.items(), key=lambda kv: -kv[1][1])}


def analyze_nsys(path):
    """GPU busy and idle time, kernels and CUDA calls inside the "run" range."""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing")
    with closing(sqlite3.connect(path)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        runs = db.execute("SELECT e.start, e.end FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId "
                          "WHERE COALESCE(e.text, s.value) = 'run'").fetchall()
        if len(runs) != 1:
            raise ValueError(f"{path.name}: expected one 'run' range, found {len(runs)}")
        begin, end = runs[0]

        def rows(table, name):
            if table not in tables:  # nsys leaves out tables without events
                return []
            return db.execute(f"SELECT t.start, t.end, {name} FROM {table} t WHERE t.start >= ? AND t.end <= ?",
                              (begin, end)).fetchall()

        string = lambda column: f"(SELECT value FROM StringIds WHERE id = t.{column})"
        kernels = rows("CUPTI_ACTIVITY_KIND_KERNEL", string("shortName"))
        others = rows("CUPTI_ACTIVITY_KIND_MEMCPY", "'copy'") + rows("CUPTI_ACTIVITY_KIND_MEMSET", "'memset'")
        calls = rows("CUPTI_ACTIVITY_KIND_RUNTIME", string("nameId"))
    if not kernels:
        raise ValueError(f"{path.name}: no kernels inside the 'run' range")
    run = (end - begin) / 1e6
    busy = union_length([(b, e) for b, e, _ in kernels + others]) / 1e6
    return {"run_ms": run, "busy_ms": busy, "idle_ms": run - busy,
            "gpu": totals_by_name(kernels + others),
            "api": totals_by_name([(b, e, re.sub(r"_v\d+$", "", n)) for b, e, n in calls])}


# ---- Report ---------------------------------------------------------------------


def table(header, rows):
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in [header, align, *rows]) + "\n"


def speedup(before, after):
    return f"{before / after:.1f}x" if after > 0 else "-"


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def write_report(results):
    results = Path(results)
    data = load(results)
    if not data:
        raise SystemExit(f"no v<N>_*_summary.csv files in {results}")
    versions = list(data)
    latest = versions[-1]
    now = data[latest]
    sizes = list(now)
    last = sizes[-1]
    names = now[last]["names"]
    md = [f"# Profile of V{latest}\n",
          f"GPU: {now[last]['gpu']}. Means over {', '.join(now[last]['sites'])}. "
          "All versions were measured in the same session.\n"]

    md.append("## End to end\n")
    rows = []
    for size in sizes:
        for v in versions:
            t = data[v][size]["total"]
            rows.append([f"{size}, V{v}", f"{t:.2f}", speedup(data[0][size]["total"], t) if v else "-",
                         speedup(data[v - 1][size]["total"], t) if v - 1 in data else "-"])
    header = ["Version", "Time (ms)", "Speedup over V0", "Speedup over previous"]
    md.append(table(header, rows))
    write_csv(results / "speedups.csv", [header, *rows])

    for size in sizes:
        md.append(f"## Stages, {size}\n")
        rows = []
        for stage in names:
            row = [f"{stage} {names[stage]}"] + [f"{data[v][size]['stages'][stage]:.2f}" if stage in data[v][size]["stages"]
                                                 else "-" for v in versions]
            first = data[0][size]["stages"].get(stage)
            rows.append(row + [speedup(first, now[size]["stages"][stage]) if first else "-"])
        md.append(table(["Stage"] + [f"V{v} (ms)" for v in versions] + [f"V0 / V{latest}"], rows))

    total = {s: now[s]["stages_total"] for s in sizes}
    md.append(f"## Where V{latest}'s time goes\n")
    md.append("Parts don't overlap and add up to the stages' wall time. The ceiling is the end-to-end speedup over "
              f"V{latest} if that part took no time at all. Kernel times exclude the overhead of timing them "
              f"({now[last]['event_overhead_us']:.1f} us per launch), which is then counted as launch overhead.\n")
    costs = {s: now[s]["costs"] for s in sizes}
    header = ["Part"] + [h for s in sizes for h in (f"{s} (ms)", f"{s} share", f"{s} ceiling")]

    def ranked(parts):
        rows = []
        for n in sorted({n for s in sizes for n in parts[s]}, key=lambda n: -parts[last].get(n, 0.0)):
            row = [n]
            for s in sizes:
                ms = parts[s].get(n, 0.0)
                row += [f"{ms:.3f}", f"{100 * ms / total[s]:.1f}%", f"{ceiling(ms, total[s]):.2f}x"]
            rows.append(row)
        return rows

    rows = ranked(costs)
    md.append(table(header, rows))
    write_csv(results / "costs.csv", [header, *rows])

    md.append("## Candidates for the next version\n")
    md.append(f"Ranked at {last}. These are upper bounds: no optimization removes all of its cost.\n")
    scenarios = {s: scenarios_of(now[s]) for s in sizes}
    rows = ranked(scenarios)
    md.append(table(["Idea"] + header[1:], rows))
    write_csv(results / "scenarios.csv", [["Idea"] + header[1:], *rows])

    md.append(f"## Totals of V{latest}\n")
    line = lambda label, key, digits=2: [label] + [f"{now[s][key]:.{digits}f}" for s in sizes]
    md.append(table(["Per run"] + sizes, [
        line("Kernel time, from events (ms)", "raw_kernel_ms"),
        line("Kernel time without event overhead (ms)", "kernel_ms"),
        line("Copy time (ms)", "copy_ms"),
        line("Data copied (MB)", "copied_mb", 1),
        line("Launches", "launches", 0),
        line("of which the sort's", "sort_launches", 0),
        line("Peak device memory (MB)", "peak_mb", 1),
        ["Stages with probes / end to end without"] + [f"{total[s] / now[s]['total']:.2f}" for s in sizes],
    ]))
    md.append("The last row is the cost of measuring: near 1, the stage times can be trusted. From V4 on, part of it is "
              "the upload of image B, which normally overlaps preprocessing but not when stages are timed apart.\n")

    nsys, missing = {}, []
    for v in versions[1:]:
        for s in sizes:
            try:
                nsys[v, s] = analyze_nsys(results / f"nsys_v{v}_{s}.sqlite")
            except (OSError, ValueError, sqlite3.Error) as e:
                missing.append(f"- V{v}, {s}: no nsys analysis ({type(e).__name__}: {e})")
    md.append("## GPU utilization (nsys, one run of one site)\n")
    if missing:
        md.append("\n".join(missing) + "\n")
    if nsys:
        md.append(table(["Run", "Total (ms)", "GPU busy (ms)", "GPU idle (ms)", "Idle"], [
            [f"V{v}, {s}", f"{n['run_ms']:.2f}", f"{n['busy_ms']:.2f}", f"{n['idle_ms']:.2f}",
             f"{100 * n['idle_ms'] / n['run_ms']:.1f}%"] for (v, s), n in nsys.items()]))
        for s in sizes:
            if (latest, s) not in nsys:
                continue
            for title, key in (("GPU operations by total time", "gpu"), ("CUDA calls by host time", "api")):
                md.append(f"{title}, V{latest}, {s}:\n")
                md.append(table(["Name", "Count", "Total (ms)", "Each (us)"], [
                    [k, n, f"{ms:.3f}", f"{1000 * ms / n:.1f}"] for k, (n, ms) in list(nsys[latest, s][key].items())[:8]]))
        md.append("nsys slows every call down a little: use these for proportions, not as timings.\n")

    (results / "summary.md").write_text("\n".join(md))
    return data, scenarios, nsys


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 tools/analyze_profile.py <results_dir>")
    write_report(sys.argv[1])
    print((Path(sys.argv[1]) / "summary.md").read_text())
