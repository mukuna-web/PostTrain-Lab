from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

_SPREADSHEET_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def _csv_cell(value: object) -> object:
    if isinstance(value, str) and value.startswith(_SPREADSHEET_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def _metric(run: dict[str, Any], name: str) -> float:
    value = run.get("metrics", {}).get(name, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _load_runs(run_root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for manifest_path in sorted(run_root.glob("*/run.json")):
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") == "posttrain-lab.run.v1"
            and payload.get("status") == "completed"
        ):
            runs.append(payload)
    if not runs:
        raise ValueError(f"no completed PostTrain Lab runs found in {run_root}")
    return sorted(
        runs,
        key=lambda run: (_metric(run, "exact_match"), _metric(run, "token_f1")),
        reverse=True,
    )


def _html_report(runs: list[dict[str, Any]]) -> str:
    cards: list[str] = []
    rows: list[str] = []
    for rank, run in enumerate(runs, start=1):
        exact_match = _metric(run, "exact_match")
        token_score = _metric(run, "token_f1")
        loss = _metric(run, "train_loss")
        run_id = html.escape(str(run.get("run_id", "unknown")))
        algorithm = html.escape(str(run.get("algorithm", "unknown")).upper())
        model = html.escape(str(run.get("model", "unknown")))
        backend = html.escape(str(run.get("backend", "unknown")))
        sample_count = int(run.get("dataset", {}).get("sample_count", 0))
        rows.append(
            "<tr>"
            f"<td>{rank}</td><td><code>{run_id}</code></td><td>{algorithm}</td>"
            f"<td>{model}</td><td>{backend}</td><td>{sample_count}</td>"
            f"<td>{exact_match:.3f}</td><td>{token_score:.3f}</td><td>{loss:.4f}</td>"
            "</tr>"
        )
        cards.append(
            '<article class="score-card">'
            f'<span class="rank">#{rank}</span><strong>{run_id}</strong>'
            f'<div class="bar"><i style="width:{exact_match * 100:.1f}%"></i></div>'
            f"<small>Exact match {exact_match:.1%}</small></article>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PostTrain Lab — experiment comparison</title>
  <style>
    :root {{ color-scheme: dark; --bg:#0a0d12; --panel:#121721; --line:#283142; --ink:#f5f7fb; --muted:#9aa8bd; --accent:#82f6c8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:radial-gradient(circle at 15% 0%,#173229 0,transparent 30%),var(--bg); color:var(--ink); font:15px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }}
    main {{ width:min(1120px,calc(100% - 32px)); margin:56px auto; }}
    header {{ display:flex; justify-content:space-between; gap:24px; align-items:end; margin-bottom:32px; }}
    h1 {{ margin:0; font:700 clamp(34px,6vw,72px)/.95 system-ui,sans-serif; letter-spacing:-.055em; }}
    .eyebrow,.meta,small {{ color:var(--muted); }}
    .scores {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:28px; }}
    .score-card {{ padding:18px; border:1px solid var(--line); background:color-mix(in srgb,var(--panel) 92%,transparent); border-radius:14px; }}
    .rank {{ color:var(--accent); margin-right:12px; }}
    .bar {{ height:7px; margin:18px 0 10px; background:#252c39; border-radius:999px; overflow:hidden; }}
    .bar i {{ display:block; height:100%; background:linear-gradient(90deg,#38d99c,var(--accent)); }}
    .table-wrap {{ overflow:auto; border:1px solid var(--line); border-radius:14px; background:var(--panel); }}
    table {{ width:100%; border-collapse:collapse; white-space:nowrap; }}
    th,td {{ padding:14px 16px; text-align:left; border-bottom:1px solid var(--line); }}
    th {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.08em; }}
    tr:last-child td {{ border-bottom:0; }}
    code {{ color:var(--accent); }}
    summary {{ cursor:pointer; color:var(--accent); margin:12px 0; }}
    @media print {{ :root {{ color-scheme:light; }} body {{ background:white; }} main {{ margin:0; width:100%; }} }}
    @media (max-width:700px) {{ header {{ display:block; }} .meta {{ margin-top:14px; }} }}
  </style>
</head>
<body>
<main>
  <header>
    <div><div class="eyebrow">REPRODUCIBLE POST-TRAINING BENCHMARK</div><h1>PostTrain<br>Lab</h1></div>
    <div class="meta">{len(runs)} completed experiment(s)<br>ranked by exact match</div>
  </header>
  <section class="scores">{"".join(cards)}</section>
  <details open><summary>Experiment evidence</summary><div class="table-wrap">
    <table>
      <thead><tr><th>Rank</th><th>Run</th><th>Method</th><th>Model</th><th>Backend</th><th>N</th><th>Exact</th><th>F1</th><th>Loss</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div></details>
</main>
</body>
</html>
"""


def build_report(run_root: str | Path, output_path: str | Path) -> list[dict[str, Any]]:
    root = Path(run_root).expanduser().resolve()
    report_path = Path(output_path).expanduser().resolve()
    runs = _load_runs(root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_html_report(runs), encoding="utf-8")
    report_path.with_suffix(".json").write_text(
        json.dumps(runs, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with report_path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "rank",
                "run_id",
                "algorithm",
                "model",
                "backend",
                "sample_count",
                "exact_match",
                "token_f1",
                "train_loss",
            )
        )
        writer.writerows(
            tuple(
                _csv_cell(value)
                for value in (
                    rank,
                    run.get("run_id", "unknown"),
                    run.get("algorithm", "unknown"),
                    run.get("model", "unknown"),
                    run.get("backend", "unknown"),
                    run.get("dataset", {}).get("sample_count", 0),
                    _metric(run, "exact_match"),
                    _metric(run, "token_f1"),
                    _metric(run, "train_loss"),
                )
            )
            for rank, run in enumerate(runs, start=1)
        )
    return runs
