# 🟢 VivaVoice AI — Multilingual Oral Defense & Exam Simulator

**Built for Arbiter Hacks V1 (General Track)**

> *In an era where generative AI can write any essay or code snippet in seconds, true mastery is proven out loud.*

## 🎯 What It Does
**VivaVoice AI** is an interactive, voice-first AI examiner that helps students, developers, and applicants prepare for real-world oral defenses, viva exams, and technical interviews across **4 languages** (*English, Traditional Chinese 中文, Kazakh Қазақша, and German Deutsch*).

- **Any Study Material:** Paste lecture notes, essays, source code, or upload PDF/TXT files.
- **Adaptive Spoken Questions:** Acts as a *Friendly Mentor*, *Strict Professor*, or *Tech Interviewer* and speaks questions aloud.
- **Multi-Modal Input & Resilience:** Respond via **live microphone**, **audio file upload**, or **text fallback**. Powered by a dynamic Gemini model auto-discovery router and a triple-fallback neural TTS pipeline (`Edge-TTS` → `gTTS` → text mode).
- **Assessment Scorecard:** Evaluates *conceptual understanding vs. rote memorization*, highlights knowledge gaps, and gives delivery tips.

## 🛠️ Tech Stack
- **Frontend:** Python, Streamlit (Minimalist Fintech UI)
- **AI Engine:** Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-3-flash-preview` with auto-fallback)
- **Voice Synthesis:** `Edge-TTS` & `gTTS`
- **Document Parsing:** `pypdf`

## 🚀 Run Locally
```bash
git clone https://github.com
cd vivavoice-ai
pip install -r requirements.txt
```
Add your API key to `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "your_google_ai_studio_key"
```
Start the app:
```bash
streamlit run app.py
```
