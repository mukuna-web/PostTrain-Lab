# Deployment runbook

Run `uv run --extra dev make verify`. For real training, use an isolated environment and pinned artifact/model revisions; record hardware and package versions. Verify JSON/CSV/HTML generation, dashboard expansion, Print/PDF, model/dataset cards, and a signed-off human promotion decision. Keep hub and tracker integrations disabled unless explicitly reviewed.

Retain the previous approved checkpoint and report. Roll back on evaluation regression, dataset drift, corrupted artifacts, or missing provenance. If sensitive data or credentials enter artifacts, stop training/publication, restrict access, rotate credentials, identify copies, and follow the data owner's incident process.
