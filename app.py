import asyncio
import io
import json
import os
import tempfile
import time
import edge_tts
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

st.set_page_config(page_title="VivaVoice — AI Oral Defense", page_icon="🟢", layout="wide")

CUSTOM_CSS = """
<style>
@import url('https://googleapis.com');
html, body, [class*="css"] {font-family: 'Inter', sans-serif; background-color: #F4F6F5; color: #111827;}
#MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
.block-container {padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1120px;}
section[data-testid="stSidebar"] {background-color: #FFFFFF; border-right: 1px solid #E5E7EB;}
.vv-header {background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 18px; padding: 0.9rem 1.5rem; display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem;}
.vv-logo {display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.2rem;}
.vv-dot {width: 11px; height: 11px; border-radius: 50%; background: #00A859; box-shadow: 0 0 0 4px rgba(0,168,89,0.16);}
.vv-nav-pills {display: flex; gap: 8px; align-items: center;}
.vv-pill {background: #F3F4F6; color: #374151; font-size: 0.78rem; font-weight: 600; padding: 5px 12px; border-radius: 999px;}
.vv-pill-green {background: #E8F8F0; color: #008A48;}
.vv-hero {background: linear-gradient(135deg, #FFFFFF 0%, #F0FDF6 100%); border: 1px solid #DCFCE7; border-radius: 22px; padding: 1.8rem 2rem; margin-bottom: 1.4rem;}
.vv-hero h1 {font-size: 1.95rem; font-weight: 700; margin: 0 0 0.4rem 0;}
.vv-hero p {font-size: 0.98rem; color: #4B5563; margin: 0; max-width: 680px;}
.vv-card {background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 20px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;}
.vv-card-title {font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #6B7280; margin-bottom: 0.8rem;}
div.stButton > button[kind="primary"] {background: #00A859; color: #FFF; border: none; border-radius: 14px; padding: 0.7rem 1.5rem; font-weight: 600;}
div.stButton > button[kind="primary"]:hover {background: #00914D;}
div.stButton > button[kind="secondary"] {background: #FFF; color: #111827; border: 1px solid #D1D5DB; border-radius: 12px;}
.msg-bot {background: #FFFFFF; border: 1px solid #E5E7EB; border-left: 4px solid #00A859; border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 0.9rem;}
.msg-user {background: #F0FDF6; border: 1px solid #BBF7D0; border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 0.9rem;}
.score-badge {background: #00A859; color: #FFF; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; float: right;}
.kpi-box {background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;}
.vv-footer {margin-top: 2.5rem; padding: 1.2rem 1.5rem; background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 16px; display: flex; justify-content: space-between; font-size: 0.82rem; color: #6B7280;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PREFERRED_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3-flash-preview", "gemini-4-hydrogen"]

# Format: (list_of_3_edge_voices, gtts_lang_code, prompt_language_name)
LANGUAGES = {
    "English": (["en-US-AndrewNeural", "en-US-AriaNeural", "en-GB-RyanNeural"], "en", "English"),
    "中文 (Chinese)": (["zh-TW-YunJheNeural", "zh-TW-HsiaoChenNeural", "zh-CN-YunxiNeural"], "zh-TW", "Traditional Chinese"),
    "Қазақша (Kazakh)": (["kk-KZ-DauletNeural", "kk-KZ-AigulNeural", "ru-RU-DmitryNeural"], "kk", "Kazakh"),
    "Deutsch (German)": (["de-DE-ConradNeural", "de-DE-KatjaNeural", "de-AT-JonasNeural"], "de", "German"),
}

PERSONAS = {
    "Friendly Mentor": "You are a warm academic mentor. Ask clear conceptual questions and gently guide the student.",
    "Strict Professor": "You are a rigorous university professor conducting an official oral defense (Viva). Probe deep understanding and ask 'why' and 'how'.",
    "Tech Interviewer": "You are a demanding senior engineer. Check edge cases, logic flaws, and depth.",
}

MODES = {
    "Oral Exam (Notes / Essay)": "Test genuine conceptual understanding of the study material rather than rote memorization.",
    "Code Defense (Code Review)": "Review the student's code: ask why they chose specific structures/algorithms, complexity, and edge cases.",
    "Admissions / Grant Interview": "Conduct an admissions/grant interview based on the student's essay or project summary.",
}

SAMPLE_TEXT = (
    "Cristiano Ronaldo's longevity at the highest level of football is largely attributed to his tactical evolution and strict physical conditioning. "
    "Early in his career at Manchester United, he played as a traditional explosive winger, relying on dribbling, step-overs, and high-speed sprints along the touchline. "
    "After moving to Real Madrid and later Juventus, Al-Nassr, and continuing with the Portugal national team, he gradually transformed into a clinical penalty-box striker. "
    "By reducing unnecessary lateral runs and focusing on off-the-ball movement, spatial awareness, and aerial ability, he conserved energy while maximizing goal output."
)

def get_working_models(client: genai.Client) -> list:
    if "cached_models" in st.session_state and st.session_state.cached_models:
        return st.session_state.cached_models
    available = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if "gemini" in name and not any(x in name for x in ["tts", "embedding", "image", "live", "veo", "imagen"]):
                available.append(name)
    except Exception:
        available = PREFERRED_MODELS

    ordered = [m for m in PREFERRED_MODELS if m in available]
    for m in available:
        if m not in ordered:
            ordered.append(m)
    st.session_state.cached_models = ordered[:6] if ordered else PREFERRED_MODELS
    return st.session_state.cached_models

def call_gemini_with_fallback(client: genai.Client, contents, config=None):
    models_to_try = get_working_models(client)
    last_err = None
    for attempt in range(3):
        for model_name in models_to_try:
            try:
                res = client.models.generate_content(model=model_name, contents=contents, config=config)
                if model_name in st.session_state.cached_models:
                    st.session_state.cached_models.remove(model_name)
                    st.session_state.cached_models.insert(0, model_name)
                return res
            except Exception as e:
                last_err = e
                if any(code in str(e) for code in ["503", "UNAVAILABLE", "429", "404", "NOT_FOUND", "400"]):
                    continue
                raise e
        time.sleep(1.5)
    raise last_err

async def _edge_tts_try(text: str, voices: list):
    for voice in voices:
        path = None
        try:
            comm = edge_tts.Communicate(text, voice, max_retries=2, retry_delay=1.0)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                path = tmp.name
            await comm.save(path)
            with open(path, "rb") as f:
                data = f.read()
            if path and os.path.exists(path):
                os.remove(path)
            if data and len(data) > 100:
                return data
        except Exception:
            if path and os.path.exists(path):
                os.remove(path)
            continue
    return None

def text_to_speech(text: str, lang_key: str):
    voices, gtts_code, _ = LANGUAGES[lang_key]
    # Reserve 1: 3 Edge-TTS voices
    try:
        audio_data = asyncio.run(_edge_tts_try(text, voices))
        if audio_data:
            return audio_data
    except Exception:
        pass

    # Reserve 2: gTTS fallback
    if HAS_GTTS:
        try:
            buf = io.BytesIO()
            tts = gTTS(text=text, lang=gtts_code)
            tts.write_to_fp(buf)
            buf.seek(0)
            return buf.read()
        except Exception:
            pass

    # Reserve 3: Silent graceful fallback (no crash)
    return None

def extract_pdf(file) -> str:
    reader = PdfReader(file)
    return "\n".join(p.extract_text() or "" for p in reader.pages).strip()

def ask_first_question(client: genai.Client, material: str, mode: str, persona: str, lang_key: str) -> str:
    target_lang = LANGUAGES[lang_key][2]
    prompt = (
        f"{PERSONAS[persona]} Mode: {MODES[mode]}\nMaterial:\n{material[:15000]}\n\n"
        f"Greet the student in 1 short sentence and ask Question #1 based on the material. "
        f"Keep total reply under 45 words. You MUST speak strictly in {target_lang}."
    )
    return call_gemini_with_fallback(client, prompt).text.strip()

def evaluate_audio(client, audio_bytes, mime_type, material, mode, persona, history, q_num, total_q, lang_key: str) -> dict:
    target_lang = LANGUAGES[lang_key][2]
    ctx = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in history)
    step = (
        f"Thank the student in 1 sentence and conclude the exam in {target_lang}."
        if q_num >= total_q
        else f"Give 1 brief reaction sentence, then ask Question #{q_num + 1} probing deeper in {target_lang}. Under 55 words."
    )
    prompt = (
        f"{PERSONAS[persona]} Mode: {MODES[mode]}\nMaterial:\n{material[:15000]}\n\nHistory:\n{ctx}\n\n"
        f"Listen to the student's audio answer. Transcribe it, score 0-100, give 1-2 sentences feedback in {target_lang}, and {step}\n"
        'Return ONLY valid JSON: {"student_transcript": "...", "turn_score": 85, "turn_feedback": "...", "examiner_reply": "..."}'
    )
    res = call_gemini_with_fallback(
        client,
        [types.Part.from_bytes(data=audio_bytes, mime_type=mime_type), prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(res.text)

def evaluate_text(client, student_text, material, mode, persona, history, q_num, total_q, lang_key: str) -> dict:
    target_lang = LANGUAGES[lang_key][2]
    ctx = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in history)
    step = (
        f"Thank the student in 1 sentence and conclude the exam in {target_lang}."
        if q_num >= total_q
        else f"Give 1 brief reaction sentence, then ask Question #{q_num + 1} probing deeper in {target_lang}. Under 55 words."
    )
    prompt = (
        f"{PERSONAS[persona]} Mode: {MODES[mode]}\nMaterial:\n{material[:15000]}\n\nHistory:\n{ctx}\n\n"
        f'Student answer: "{student_text}"\n'
        f"Score it 0-100, give 1-2 sentences feedback in {target_lang}, and {step}\n"
        'Return ONLY valid JSON: {"student_transcript": "...", "turn_score": 85, "turn_feedback": "...", "examiner_reply": "..."}'
    )
    res = call_gemini_with_fallback(client, prompt, config=types.GenerateContentConfig(response_mime_type="application/json"))
    return json.loads(res.text)

def build_report(client, material, mode, history, scores, lang_key: str) -> dict:
    target_lang = LANGUAGES[lang_key][2]
    ctx = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in history)
    prompt = (
        f"Evaluate this oral exam. Mode: {MODES[mode]}. Turn scores: {scores}.\nMaterial:\n{material[:12000]}\n\nTranscript:\n{ctx}\n\n"
        f"Write all text fields in {target_lang} (keep letter_grade like A, B+, C). Return ONLY valid JSON: "
        '{"overall_score": 85, "letter_grade": "B+", "verdict_headline": "...", '
        '"understanding_vs_memorization": "2 sentences analysis", "strengths": ["s1", "s2"], '
        '"weaknesses_and_gaps": ["g1", "g2"], "communication_tips": ["t1", "t2"]}'
    )
    res = call_gemini_with_fallback(client, prompt, config=types.GenerateContentConfig(response_mime_type="application/json"))
    return json.loads(res.text)

def generate_demo_student_answer(client, material: str, history: list, lang_key: str) -> str:
    target_lang = LANGUAGES[lang_key][2]
    last_question = history[-1]["text"] if history else ""
    prompt = (
        f"You are a well-prepared student taking an oral exam.\n"
        f"Source Material:\n{material[:12000]}\n\n"
        f"Examiner's Question: \"{last_question}\"\n\n"
        f"Give a natural, accurate, spoken-style answer (2-3 sentences) strictly in {target_lang}. "
        f"Return ONLY the answer text without quotes."
    )
    return call_gemini_with_fallback(client, prompt).text.strip()


defaults = {
    "started": False, "finished": False, "history": [], "scores": [],
    "q_num": 1, "audio": None, "report": None, "last_audio_id": None,
    "material": "", "draft_text": ""
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def reset():
    for k, v in defaults.items():
        st.session_state[k] = v

with st.sidebar:
    st.markdown("### 🟢 Settings")
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password", placeholder="AIzaSy...")

    lang = st.selectbox("Exam Language", list(LANGUAGES.keys()))
    mode = st.selectbox("Defense Mode", list(MODES.keys()))
    persona = st.selectbox("Examiner Style", list(PERSONAS.keys()))
    total_q = st.slider("Questions Count", 2, 6, 3)
    if st.session_state.started:
        st.divider()
        if st.button("← Reset Session", type="secondary", use_container_width=True):
            reset()
            st.rerun()

status_pill = f"Question {st.session_state.q_num}/{total_q}" if st.session_state.started and not st.session_state.finished else ("Completed" if st.session_state.finished else "Ready")
st.markdown(
    f"""
    <div class="vv-header">
        <div class="vv-logo"><span class="vv-dot"></span>VivaVoice</div>
        <div class="vv-nav-pills">
            <span class="vv-pill">{lang.split('(')[0].strip()}</span>
            <span class="vv-pill">{mode.split('(')[0].strip()}</span>
            <span class="vv-pill vv-pill-green">● {status_pill}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.started:
    st.markdown(
        """
        <div class="vv-hero">
            <h1>Defend what you know, out loud.</h1>
            <p>AI can write any essay or code snippet in seconds — real mastery is proven verbally. Upload your material and face a live multilingual voice examiner.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.65, 1], gap="large")
    with c1:
        st.markdown('<div class="vv-card"><div class="vv-card-title">01 • Study Notes, Essay or Code</div>', unsafe_allow_html=True)
        if st.button("Insert Sample Topic (Ronaldo Tactics)", type="secondary"):
            st.session_state.draft_text = SAMPLE_TEXT
        text_input = st.text_area("Material", value=st.session_state.draft_text, height=210, placeholder="Paste lecture notes, essay, or Python/C++ code here...", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="vv-card"><div class="vv-card-title">02 • Upload Document</div>', unsafe_allow_html=True)
        st.caption("Upload a PDF lecture or TXT file instead of pasting text.")
        up_file = st.file_uploader("Upload PDF/TXT", type=["pdf", "txt"], label_visibility="collapsed")
        if up_file:
            text_input = extract_pdf(up_file) if up_file.type == "application/pdf" else up_file.read().decode("utf-8", errors="ignore")
            st.success(f"Loaded {len(text_input):,} chars")
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        start_btn = st.button("Start Voice Exam →", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if start_btn:
        if not api_key:
            st.error("Please enter your Gemini API Key in the sidebar or .streamlit/secrets.toml.")
        elif len(text_input.strip()) < 30:
            st.error("Please add at least 30 characters or click 'Insert Sample Topic'.")
        else:
            with st.spinner("Examiner is preparing Question 1..."):
                client = genai.Client(api_key=api_key)
                st.session_state.material = text_input.strip()
                q1 = ask_first_question(client, st.session_state.material, mode, persona, lang)
                st.session_state.history.append({"role": "examiner", "text": q1})
                st.session_state.audio = text_to_speech(q1, lang)
                st.session_state.started = True
                st.rerun()

else:
    prog = 1.0 if st.session_state.finished else (st.session_state.q_num - 1) / total_q
    st.progress(prog)

    if st.session_state.audio:
        st.audio(st.session_state.audio, format="audio/mp3", autoplay=True)
        st.session_state.audio = None

    for m in st.session_state.history:
        if m["role"] == "examiner":
            st.markdown(f'<div class="msg-bot"><div class="vv-card-title" style="color:#00A859;margin-bottom:4px;">● Examiner</div>{m["text"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="msg-user"><span class="score-badge">{m["score"]}/100</span>'
                f'<div class="vv-card-title" style="color:#065F46;margin-bottom:4px;">Your Response</div>{m["text"]}'
                f'<div style="margin-top:8px;padding-top:8px;border-top:1px solid #BBF7D0;font-size:0.85rem;color:#374151;">{m["feedback"]}</div></div>',
                unsafe_allow_html=True,
            )

    if not st.session_state.finished:
        st.markdown(f'<div class="vv-card"><div class="vv-card-title">Your Response • Question {st.session_state.q_num}</div>', unsafe_allow_html=True)
        tab_mic, tab_txt, tab_file = st.tabs(["🎤 Voice (Microphone)", "⌨️ Text Fallback", "📁 Upload Audio"])

        def handle_turn_result(client, res, user_fallback_text=None):
            transcript = res.get("student_transcript") or user_fallback_text or ""
            st.session_state.history.append({"role": "student", "text": transcript, "score": res["turn_score"], "feedback": res["turn_feedback"]})
            st.session_state.scores.append(res["turn_score"])
            st.session_state.history.append({"role": "examiner", "text": res["examiner_reply"]})
            st.session_state.audio = text_to_speech(res["examiner_reply"], lang)
            if st.session_state.q_num >= total_q:
                st.session_state.finished = True
                st.session_state.report = build_report(client, st.session_state.material, mode, st.session_state.history, st.session_state.scores, lang)
            else:
                st.session_state.q_num += 1
            st.rerun()

        with tab_mic:
            rec = st.audio_input("Record", sample_rate=16000, key=f"mic_{st.session_state.q_num}", label_visibility="collapsed")
            if rec:
                raw = rec.getvalue()
                if hash(raw) != st.session_state.last_audio_id:
                    st.session_state.last_audio_id = hash(raw)
                    with st.spinner("Listening and evaluating..."):
                        client = genai.Client(api_key=api_key)
                        res = evaluate_audio(client, raw, "audio/wav", st.session_state.material, mode, persona, st.session_state.history, st.session_state.q_num, total_q, lang)
                        handle_turn_result(client, res)

              with tab_txt:
            ans_text = st.text_input("Type your answer:", key=f"txt_ans_{st.session_state.q_num}", placeholder="Type your response here...")
            b1, b2 = st.columns([1, 1.2])
            with b1:
                submit_manual = st.button("Submit Answer →", type="primary", key=f"btn_txt_{st.session_state.q_num}", use_container_width=True)
            with b2:
                submit_auto = st.button("✨ Auto-Answer (AI Demo)", type="secondary", key=f"btn_auto_{st.session_state.q_num}", use_container_width=True)

            if submit_manual:
                if len(ans_text.strip()) < 3:
                    st.warning("Please write a slightly longer answer.")
                else:
                    with st.spinner("Evaluating your answer..."):
                        client = genai.Client(api_key=api_key)
                        res = evaluate_text(client, ans_text.strip(), st.session_state.material, mode, persona, st.session_state.history, st.session_state.q_num, total_q, lang)
                        handle_turn_result(client, res, ans_text.strip())

            if submit_auto:
                with st.spinner("Simulating student answer & evaluating..."):
                    client = genai.Client(api_key=api_key)
                    ai_student_ans = generate_demo_student_answer(client, st.session_state.material, st.session_state.history, lang)
                    res = evaluate_text(client, ai_student_ans, st.session_state.material, mode, persona, st.session_state.history, st.session_state.q_num, total_q, lang)
                    handle_turn_result(client, res, ai_student_ans)

                if len(ans_text.strip()) < 3:
                    st.warning("Please write a slightly longer answer.")
                else:
                    with st.spinner("Evaluating your answer..."):
                        client = genai.Client(api_key=api_key)
                        res = evaluate_text(client, ans_text.strip(), st.session_state.material, mode, persona, st.session_state.history, st.session_state.q_num, total_q, lang)
                        handle_turn_result(client, res, ans_text.strip())

        with tab_file:
            audio_up = st.file_uploader("Upload WAV/MP3/M4A voice recording", type=["wav", "mp3", "m4a", "ogg"], key=f"up_aud_{st.session_state.q_num}")
            if audio_up and st.button("Submit Recording →", type="primary", key=f"btn_aud_{st.session_state.q_num}"):
                with st.spinner("Analyzing uploaded audio..."):
                    client = genai.Client(api_key=api_key)
                    mime = audio_up.type or "audio/mp3"
                    res = evaluate_audio(client, audio_up.read(), mime, st.session_state.material, mode, persona, st.session_state.history, st.session_state.q_num, total_q, lang)
                    handle_turn_result(client, res)

        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.finished and st.session_state.report:
        rep = st.session_state.report
        st.markdown('<div class="vv-card-title" style="margin-top:1rem;">Final Assessment Scorecard</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="kpi-box"><small style="color:#6B7280;">Overall Score</small><h2 style="color:#00A859;margin:4px 0 0 0;">{rep["overall_score"]}/100</h2></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="kpi-box"><small style="color:#6B7280;">Academic Grade</small><h2 style="margin:4px 0 0 0;">{rep["letter_grade"]}</h2></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="kpi-box"><small style="color:#6B7280;">Verdict</small><h4 style="margin:8px 0 0 0;">{rep["verdict_headline"]}</h4></div>', unsafe_allow_html=True)

        st.markdown(f'<div class="vv-card"><div class="vv-card-title">Comprehension Analysis</div>{rep["understanding_vs_memorization"]}</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="vv-card"><div class="vv-card-title" style="color:#00A859;">Strengths</div>' + "".join(f"<p style='margin:4px 0;font-size:0.9rem;'>• {s}</p>" for s in rep["strengths"]) + "</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="vv-card"><div class="vv-card-title" style="color:#D97706;">Knowledge Gaps</div>' + "".join(f"<p style='margin:4px 0;font-size:0.9rem;'>• {g}</p>" for g in rep["weaknesses_and_gaps"]) + "</div>", unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="vv-card"><div class="vv-card-title" style="color:#2563EB;">Delivery Tips</div>' + "".join(f"<p style='margin:4px 0;font-size:0.9rem;'>• {t}</p>" for t in rep["communication_tips"]) + "</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="vv-footer">
        <div><b>VivaVoice AI</b> • Built for Arbiter Hacks V1 (2026)</div>
        <div>Powered by Multi-Model Gemini Engine & Triple-Fallback TTS</div>
    </div>
    """,
    unsafe_allow_html=True,
)


