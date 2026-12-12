import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from ui import theme as th

DOCS = Path(__file__).resolve().parents[2] / "docs"
CALLOUTS = {"NOTE": st.info, "TIP": st.success, "IMPORTANT": st.info, "WARNING": st.warning, "CAUTION": st.error}


def chapters():
    files = sorted(p for p in DOCS.glob("*.md") if p.name != "README.md")
    out = {}
    for p in files:
        first = next((ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("# ")), p.stem)
        out[p.name] = first.lstrip("# ").strip()
    return out


def mermaid(code: str, height: int = 420):
    html = f"""
    <div class="mermaid">{code}</div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'base', themeVariables: {{
        primaryColor: '#EDF1F7', primaryBorderColor: '#2B59C3', primaryTextColor: '#14213D',
        lineColor: '#4A5672', fontFamily: 'Instrument Sans, sans-serif' }} }});
    </script>"""
    components.html(html, height=height, scrolling=True)


def render(md: str):
    # links to other chapters -> in-app links
    md = re.sub(r"\]\((\d\d-[\w-]+\.md)(#[\w-]+)?\)", lambda m: f"](/docs?page={m.group(1)})", md)
    lines = md.splitlines()
    buf: list[str] = []

    def flush():
        if buf:
            st.markdown("\n".join(buf))
            buf.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        img = re.match(r"^!\[(.*?)\]\((.+?)\)\s*$", ln.strip())
        if img:
            flush()
            path = (DOCS / img.group(2)).resolve()
            if path.exists():
                st.image(str(path), caption=img.group(1) or None, width="stretch")
            i += 1
            continue
        if ln.strip().startswith("```mermaid"):
            flush()
            j = i + 1
            code = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                code.append(lines[j])
                j += 1
            mermaid("\n".join(code), height=max(260, 34 * len(code)))
            i = j + 1
            continue
        if ln.strip() == "$$":
            flush()
            j = i + 1
            eq = []
            while j < len(lines) and lines[j].strip() != "$$":
                eq.append(lines[j])
                j += 1
            st.latex("\n".join(eq))
            i = j + 1
            continue
        call = re.match(r"^>\s*\[!(\w+)\]\s*$", ln)
        if call:
            flush()
            kind = call.group(1).upper()
            j = i + 1
            body = []
            while j < len(lines) and lines[j].startswith(">"):
                body.append(lines[j][1:].lstrip())
                j += 1
            CALLOUTS.get(kind, st.info)("\n".join(body))
            i = j
            continue
        buf.append(ln)
        i += 1
    flush()


chap = chapters()
names = list(chap)
qp = st.query_params.get("page")
if qp in chap:
    st.session_state["p_doc"] = qp
    st.query_params.clear()
if st.session_state.get("p_doc") not in chap:
    st.session_state["p_doc"] = names[0] if names else None

with st.sidebar:
    st.markdown("### Chapters")
    term = st.text_input("Search the docs", key="doc_search", placeholder="e.g. group delay")
    shown = names
    if term:
        shown = [n for n in names if term.lower() in (DOCS / n).read_text(encoding="utf-8").lower()]
        st.caption(f"{len(shown)} chapter(s) mention “{term}”")
    if shown and st.session_state["p_doc"] not in shown:
        st.session_state["p_doc"] = shown[0]
    if shown:
        st.radio("Chapter", shown, key="p_doc", format_func=chap.get, label_visibility="collapsed")

if not names:
    th.header("Docs", "No chapters found in the docs/ folder.")
    st.stop()

cur = st.session_state["p_doc"]
text = (DOCS / cur).read_text(encoding="utf-8")
render(text)

idx = names.index(cur)
st.divider()
c1, c2 = st.columns(2)


def _go(name):
    st.session_state["p_doc"] = name


if idx > 0:
    c1.button(f"Previous: {chap[names[idx - 1]]}", width="stretch", on_click=_go, args=(names[idx - 1],))
if idx < len(names) - 1:
    c2.button(f"Next: {chap[names[idx + 1]]}", width="stretch", on_click=_go, args=(names[idx + 1],))
