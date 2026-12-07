"""Agent-facing tasks (tasks.jsonl) and verifier-only labels (labels.jsonl).

The agent harness only ever reads tasks.jsonl; reward.py only reads labels.jsonl. The system
prompt is identical for every task and carries no class hints.
"""
import base64
import json
from pathlib import Path

from .tools import SCHEMA_DOC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS, LABELS = HERE / "tasks_v2.jsonl", HERE / "labels_v2.jsonl"  # v1: tasks.jsonl / labels.jsonl

SYSTEM = f"""You are an astronomer vetting Gaia DR4 non-single-star candidates with tools.
Tools: run_sql (read-only DuckDB over the frozen DR4 mirror), run_python (sandboxed Python with numpy/scipy/astropy and
gaia_local), submit_verdict (final). Budget: at most 8 tool calls; do not repeat a query; put a whole analysis in one
run_python call. Call submit_verdict exactly once.

{SCHEMA_DOC}"""


def _read(path):
    return [json.loads(line) for line in open(path)]


def load_tasks(split=None):
    return [t for t in _read(TASKS) if split in (None, "all") or t["split"] == split]


def load_labels():
    return {r["task_id"]: r for r in _read(LABELS)}


def messages(task, vision=True):
    """Chat messages for one task; the diagnostic PNG is attached as an image part when vision=True."""
    text = task["prompt"]
    img = ROOT / task["image_path"]
    if vision and img.exists():
        url = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
        content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]
    else:
        content = text + ("" if img.exists() else "\n(Diagnostic image unavailable for this task.)")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
