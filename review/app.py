from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

import config


CORRECTIONS_PATH = config.ROOT / "results" / "corrections.jsonl"
RESULTS_DIR = config.ROOT / "results" / "manifest"
CONFIDENCE_DIR = config.ROOT / "results" / "confidence"

@st.cache_data
def load_manifest() -> list[dict]:
    rows = []
    with config.SYNTHETIC_MANIFEST.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@st.cache_data
def load_extraction(doc_id: str) -> dict | None:
    path = RESULTS_DIR / f"{doc_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


@st.cache_data
def load_confidence(doc_id: str) -> dict | None:
    path = CONFIDENCE_DIR / f"{doc_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def build_queue() -> list[dict]:
    """All docs, sorted by flag density then by minimum field confidence."""
    manifest = load_manifest()
    queue = []
    for row in manifest:
        conf = load_confidence(row["doc_id"])
        if conf is None:
            continue
        n_flagged = sum(1 for f in conf["fields"] if f["needs_review"])
        confs = [f["confidence"] for f in conf["fields"] if f["confidence"] is not None]
        min_conf = min(confs) if confs else 1.0
        queue.append({
            **row,
            "n_flagged": n_flagged,
            "min_conf": min_conf,
        })
    # Most-flagged first; on tie, lowest min confidence first.
    queue.sort(key=lambda r: (-r["n_flagged"], r["min_conf"]))
    return queue


def append_correction(record: dict) -> None:
    """Append one correction row to the JSONL log. Creates the file if needed."""
    CORRECTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CORRECTIONS_PATH.open("a") as fh:
        fh.write(json.dumps(record) + "\n")


def already_reviewed(doc_id: str) -> bool:
    if not CORRECTIONS_PATH.exists():
        return False
    with CORRECTIONS_PATH.open() as fh:
        for line in fh:
            try:
                if json.loads(line).get("doc_id") == doc_id and json.loads(line).get("action") == "submit":
                    return True
            except json.JSONDecodeError:
                continue
    return False

def render_field(fc: dict, prefix: str = "") -> tuple[str, str]:
    """Render one editable field. Returns (field_name, corrected_value)."""
    name = fc["field"]
    value = fc["value"] if fc["value"] is not None else ""
    confidence = fc["confidence"]
    needs_review = fc["needs_review"]

    # Color-code by confidence: red for low, amber for mid, green for high.
    if confidence is None:
        badge = "⚪ n/a"
    elif confidence < 0.4:
        badge = f"🔴 {confidence:.2f}"
    elif confidence < 0.7:
        badge = f"🟡 {confidence:.2f}"
    else:
        badge = f"🟢 {confidence:.2f}"

    flag = "  ⚠️ REVIEW" if needs_review else ""
    label = f"{name}  ·  {badge}{flag}"
    corrected = st.text_input(
        label, value=str(value), key=f"{prefix}_{name}",
    )
    return name, corrected


def main() -> None:
    st.set_page_config(
        page_title="Receipt review queue",
        page_icon="📄",
        layout="wide",
    )

    queue = build_queue()
    if not queue:
        st.error("No documents in queue. Have you run scripts/score_confidence.py?")
        return

    # ---- session state: which doc are we on ----
    if "queue_idx" not in st.session_state:
        st.session_state.queue_idx = 0
    idx = st.session_state.queue_idx
    idx = max(0, min(idx, len(queue) - 1))
    row = queue[idx]

    # ---- header + navigation ----
    st.title("📄 Receipt review queue")
    n_done = sum(1 for r in queue if already_reviewed(r["doc_id"]))
    st.caption(
        f"Reviewing **{idx + 1} of {len(queue)}**  ·  "
        f"submitted so far: {n_done}  ·  "
        f"queue sorted by flag density"
    )

    conf = load_confidence(row["doc_id"])
    extraction = load_extraction(row["doc_id"])

    # ---- three-column layout ----
    col_img, col_fields, col_meta = st.columns([2, 3, 2])

    with col_img:
        st.subheader("Document")
        img_path = config.ROOT / row["image_path"]
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        else:
            st.warning(f"Image missing: {img_path}")

    with col_fields:
        st.subheader("Extracted fields")
        st.caption(
            "🔴 low confidence  ·  🟡 medium  ·  🟢 high  ·  "
            "⚪ no signal fired"
        )
        corrections = {}
        # Order: header fields first, then totals, then items.
        priority = [
            "store_name", "store_address", "store_phone",
            "date", "time", "currency", "payment_method",
            "subtotal", "tax", "service_charge", "discount", "total",
        ]
        fc_by_name = {f["field"]: f for f in conf["fields"]}
        for name in priority:
            if name in fc_by_name:
                field_name, corrected = render_field(
                    fc_by_name[name], prefix=row["doc_id"]
                )
                corrections[field_name] = corrected
        # Item fields come after — they appear in field name order (items[0], items[1], ...)
        item_fields = sorted(
            [f for f in conf["fields"] if f["field"].startswith("items[")],
            key=lambda f: f["field"],
        )
        if item_fields:
            st.markdown("**Line items**")
            for fc in item_fields:
                field_name, corrected = render_field(fc, prefix=row["doc_id"])
                corrections[field_name] = corrected

    with col_meta:
        st.subheader("Metadata")
        st.write(f"**doc_id**: `{row['doc_id']}`")
        st.write(f"**source**: {row['source']}")
        st.write(f"**locale**: {row['locale']}")
        if row.get("difficulty") is not None:
            st.write(f"**difficulty**: d{row['difficulty']}")
        st.write(f"**flagged fields**: {row['n_flagged']}")
        st.write(f"**min confidence**: {row['min_conf']:.2f}")
        st.write(f"**arith check ok**: {conf['doc_arith_ok']}")
        st.write(f"**arith coverage**: {conf['doc_coverage']:.0%}")
        if extraction and extraction.get("attempts", 0):
            st.write(f"**retries used**: {extraction['attempts']}")

        st.markdown("---")

        # ---- action buttons ----
        submit_col, skip_col = st.columns(2)
        with submit_col:
            if st.button("✅ Submit", type="primary", use_container_width=True):
                # Log a submit event once for the doc.
                ts = datetime.now(timezone.utc).isoformat()
                for fc in conf["fields"]:
                    original = fc["value"]
                    corrected = corrections.get(fc["field"], original)
                    if str(corrected) != str(original if original is not None else ""):
                        append_correction({
                            "doc_id": row["doc_id"],
                            "source": row["source"],
                            "field": fc["field"],
                            "original_value": original,
                            "corrected_value": corrected,
                            "original_confidence": fc["confidence"],
                            "was_flagged": fc["needs_review"],
                            "reviewer_timestamp": ts,
                            "action": "correction",
                        })
                append_correction({
                    "doc_id": row["doc_id"], "action": "submit",
                    "reviewer_timestamp": ts,
                })
                st.session_state.queue_idx = min(idx + 1, len(queue) - 1)
                st.rerun()

        with skip_col:
            if st.button("⏭️ Skip", use_container_width=True):
                st.session_state.queue_idx = min(idx + 1, len(queue) - 1)
                st.rerun()

        nav_col1, nav_col2 = st.columns(2)
        with nav_col1:
            if st.button("← Previous", disabled=idx == 0, use_container_width=True):
                st.session_state.queue_idx = max(idx - 1, 0)
                st.rerun()
        with nav_col2:
            if st.button("Next →", disabled=idx == len(queue) - 1, use_container_width=True):
                st.session_state.queue_idx = min(idx + 1, len(queue) - 1)
                st.rerun()

        # ---- jump-to selector ----
        st.markdown("---")
        options = [f"{i + 1}. {r['doc_id']} ({r['n_flagged']} flags)" for i, r in enumerate(queue)]
        picked = st.selectbox("Jump to", options, index=idx)
        picked_idx = options.index(picked)
        if picked_idx != idx:
            st.session_state.queue_idx = picked_idx
            st.rerun()


if __name__ == "__main__":
    main()