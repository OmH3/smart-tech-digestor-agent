"""
Streamlit frontend for the Smart Tech Digest Generator.

Communicates with the FastAPI backend to provide a rich, interactive UI
for the full pipeline: search → curate → generate → evaluate.

Run: streamlit run streamlit_app.py
"""

import requests
import streamlit as st

# ── Configuration ──────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Tech Digest Generator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        color: #6b7280;
        font-size: 1.1rem;
        margin-top: -10px;
        margin-bottom: 30px;
    }

    .article-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid #3a3a5a;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
        transition: border-color 0.2s ease;
    }

    .article-card:hover {
        border-color: #667eea;
    }

    .article-title {
        color: #e2e8f0;
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 6px;
    }

    .article-source {
        color: #667eea;
        font-size: 0.85rem;
        font-weight: 500;
    }

    .article-snippet {
        color: #94a3b8;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    .score-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        border: 1px solid #2a2a4a;
    }

    .score-value {
        font-size: 2rem;
        font-weight: 700;
    }

    .score-label {
        color: #94a3b8;
        font-size: 0.85rem;
        margin-top: 4px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 2rem;
        transition: all 0.2s ease;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a, #1a1a2e);
    }

    .digest-container {
        background: #0f0f1a;
        border: 1px solid #2a2a4a;
        border-radius: 16px;
        padding: 30px;
        margin-top: 20px;
    }

    .mode-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .mode-search { background: #1e3a5f; color: #60a5fa; }
    .mode-direct { background: #3b1f4a; color: #c084fc; }
</style>
""", unsafe_allow_html=True)

# ── State Init ─────────────────────────────────────────────────────────────
if "articles" not in st.session_state:
    st.session_state.articles = []
if "digest" not in st.session_state:
    st.session_state.digest = ""
if "eval_result" not in st.session_state:
    st.session_state.eval_result = None
if "search_done" not in st.session_state:
    st.session_state.search_done = False


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    mode = st.radio(
        "Pipeline Mode",
        ["🔍 Search Mode", "📄 Direct Content"],
        help="Search Mode finds articles on the web. Direct Content uses your own text.",
    )

    st.divider()
    st.markdown("### 🧪 Evaluation")
    eval_enabled = st.toggle("Enable LLM-as-a-Judge", value=False)
    judge_model = None
    if eval_enabled:
        judge_model = st.text_input(
            "Judge Model (optional)",
            placeholder="e.g. gemma3:12b",
            help="Leave blank to use the same model as the pipeline.",
        )
        if not judge_model:
            judge_model = None

    st.divider()
    st.markdown("### 📡 API Status")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        st.success(f"✅ Connected")
        st.caption(f"Model: `{health['model']}`")
        st.caption(f"Ollama: `{health['ollama_url']}`")
    except Exception:
        st.error("❌ API offline — start with `uvicorn api:app`")

    st.divider()
    st.caption("Built with LangGraph + Ollama + FastAPI")


# ── Header ─────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🧠 Smart Tech Digest Generator</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-powered multi-agent newsletter generator with human-in-the-loop curation</p>', unsafe_allow_html=True)


# ── Topic Input ────────────────────────────────────────────────────────────
topic = st.text_input(
    "Research Topic",
    placeholder="e.g. Latest advancements in solid state batteries",
    label_visibility="collapsed",
)

if not topic:
    st.info("👆 Enter a tech topic above to get started.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════
# SEARCH MODE
# ═══════════════════════════════════════════════════════════════════════════

if mode == "🔍 Search Mode":
    st.markdown('<span class="mode-badge mode-search">Search Mode</span>', unsafe_allow_html=True)

    # ── Step 1: Search ──
    col_search, col_clear = st.columns([1, 4])
    with col_search:
        search_clicked = st.button("🔍 Search Articles", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=False):
            st.session_state.articles = []
            st.session_state.digest = ""
            st.session_state.eval_result = None
            st.session_state.search_done = False
            st.rerun()

    if search_clicked:
        with st.spinner("🔎 Searching the web for articles..."):
            try:
                resp = requests.post(f"{API_BASE}/search", json={"topic": topic}, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                st.session_state.articles = data["articles"]
                st.session_state.search_done = True
                st.session_state.digest = ""
                st.session_state.eval_result = None
            except Exception as e:
                st.error(f"Search failed: {e}")

    # ── Step 2: Article Selection ──
    if st.session_state.search_done and st.session_state.articles:
        st.markdown("---")
        st.markdown(f"### 📰 Found {len(st.session_state.articles)} Articles")
        st.caption("Select the articles you want to include in your digest:")

        selected = []
        select_all = st.checkbox("Select All", value=True)

        for idx, art in enumerate(st.session_state.articles):
            checked = st.checkbox(
                f"**{art['title']}**",
                value=select_all,
                key=f"article_{idx}",
                help=art["snippet"][:200],
            )
            if checked:
                selected.append(art)

            with st.expander(f"Details — {art['title'][:60]}...", expanded=False):
                st.markdown(f"**Source:** {art['source']}")
                st.markdown(f"**URL:** [{art['url']}]({art['url']})")
                st.markdown(f"**Snippet:** {art['snippet'][:500]}")

        # ── Step 3: Generate ──
        if selected:
            st.markdown("---")
            if st.button(f"✨ Generate Digest ({len(selected)} articles)", type="primary", use_container_width=True):
                with st.spinner("✍️ Content Writer is crafting your newsletter..."):
                    try:
                        resp = requests.post(
                            f"{API_BASE}/generate",
                            json={"topic": topic, "approved_articles": selected},
                            timeout=120,
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        st.session_state.digest = data["digest_markdown"]
                    except Exception as e:
                        st.error(f"Generation failed: {e}")

    elif st.session_state.search_done:
        st.warning("No articles found. Try a different topic.")


# ═══════════════════════════════════════════════════════════════════════════
# DIRECT CONTENT MODE
# ═══════════════════════════════════════════════════════════════════════════

elif mode == "📄 Direct Content":
    st.markdown('<span class="mode-badge mode-direct">Direct Content Mode</span>', unsafe_allow_html=True)

    content_method = st.radio(
        "Provide content via:",
        ["📝 Text Area", "📁 File Upload"],
        horizontal=True,
        label_visibility="collapsed",
    )

    user_text = ""
    if content_method == "📝 Text Area":
        user_text = st.text_area(
            "Paste your content below",
            height=250,
            placeholder="Paste your notes, article summaries, or raw text here...",
        )
    else:
        uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
        if uploaded_file:
            user_text = uploaded_file.getvalue().decode("utf-8")
            st.text_area("File Contents Preview", value=user_text[:1000], height=150, disabled=True)

    if user_text:
        if st.button("✨ Generate Digest from Content", type="primary", use_container_width=True):
            with st.spinner("✍️ Generating your digest from provided content..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/generate-direct",
                        json={"topic": topic, "content": user_text},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.digest = data["digest_markdown"]
                    st.session_state.eval_result = None
                except Exception as e:
                    st.error(f"Generation failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# DIGEST DISPLAY
# ═══════════════════════════════════════════════════════════════════════════

if st.session_state.digest:
    st.markdown("---")
    st.markdown("### 📋 Generated Digest")

    with st.container():
        st.markdown(st.session_state.digest)

    # Download button
    col_dl, col_eval = st.columns(2)
    with col_dl:
        st.download_button(
            "⬇️ Download as Markdown",
            data=st.session_state.digest,
            file_name=f"{topic.lower().replace(' ', '_')}_digest.md",
            mime="text/markdown",
            use_container_width=True,
        )

    # ── Evaluation ──
    with col_eval:
        if eval_enabled:
            if st.button("🧪 Run Evaluation", use_container_width=True):
                with st.spinner("🔬 LLM Judge is evaluating the digest..."):
                    try:
                        eval_payload = {
                            "topic": topic,
                            "approved_articles": st.session_state.articles or [{
                                "title": f"User Notes: {topic}",
                                "url": "user-provided",
                                "snippet": "User-provided content",
                                "source": "user",
                            }],
                            "digest_markdown": st.session_state.digest,
                            "judge_model": judge_model,
                        }
                        resp = requests.post(
                            f"{API_BASE}/evaluate",
                            json=eval_payload,
                            timeout=120,
                        )
                        resp.raise_for_status()
                        st.session_state.eval_result = resp.json()
                    except Exception as e:
                        st.error(f"Evaluation failed: {e}")

    # ── Evaluation Results ──
    if st.session_state.eval_result:
        st.markdown("---")
        st.markdown("### 🧪 Evaluation Results")

        result = st.session_state.eval_result
        criteria = ["relevance", "completeness", "writing_quality", "factual_grounding", "overall"]

        cols = st.columns(5)
        for i, criterion in enumerate(criteria):
            score = result.get(criterion, 0)
            color = "#22c55e" if score >= 7 else "#eab308" if score >= 4 else "#ef4444"
            label = criterion.replace("_", " ").title()
            with cols[i]:
                st.markdown(
                    f"""
                    <div class="score-card">
                        <div class="score-value" style="color: {color}">{score}/10</div>
                        <div class="score-label">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if result.get("feedback"):
            st.info(f"**Judge Feedback:** {result['feedback']}")

        st.caption(f"Judge model: `{result.get('judge_model', 'unknown')}`")
