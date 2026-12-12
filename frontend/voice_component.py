"""
Streamlit Voice Audio Advisory Component.
Provides interactive native Web Speech audio synthesis in English, Hindi, and Telugu,
along with speech playback controls for smallholder farmers.
"""

import html
import streamlit.components.v1 as components

try:
    from backend.services.audio_service import get_audio_service
except Exception:
    get_audio_service = None


def _fallback_generate_script(crop, fertilizer, dosage, profit, sus_score, location, lang):
    """Fallback voice script generator if backend audio_service is not found."""
    crop_str = str(crop).capitalize()
    fert_str = str(fertilizer)
    if lang == "hi":
        return f"नमस्ते किसान भाई। {location} में आपके खेत के लिए हम {crop_str} लगाने की सलाह देते हैं। {fert_str} खाद डालें। अनुमानित लाभ {profit:,.0f} रुपये है।"
    elif lang == "te":
        return f"నమస్కారం రైతు సోదరులారా. {location} లో మీ పొలం కోసం మేము {crop_str} పంటను సిఫార్సు చేస్తున్నాము. {fert_str} ఎరువు వేయండి. అంచనా లాభం {profit:,.0f} రూపాయలు."
    else:
        return f"Hello Farmer. Based on your soil and climate in {location}, we recommend planting {crop_str}. Apply {fert_str} fertilizer. Your projected net profit is {profit:,.0f} rupees."


def render_voice_advisory_player(
    crop_name: str = "Rice",
    fertilizer_name: str = "Urea",
    dosage: str = "45 kg/acre",
    expected_profit: float = 50000.0,
    sustainability_score: float = 85.0,
    current_lang: str = "en",
    location: str = "your farm"
):
    """
    Renders an interactive audio voice player in the Streamlit interface.
    Enables farmers to listen to their personalized agronomic advisory.
    """
    if get_audio_service is not None:
        try:
            svc = get_audio_service()
            script_en = svc.generate_voice_script(crop_name, fertilizer_name, 45.0, expected_profit, sustainability_score, location, "en")
            script_hi = svc.generate_voice_script(crop_name, fertilizer_name, 45.0, expected_profit, sustainability_score, location, "hi")
            script_te = svc.generate_voice_script(crop_name, fertilizer_name, 45.0, expected_profit, sustainability_score, location, "te")
        except Exception:
            script_en = _fallback_generate_script(crop_name, fertilizer_name, dosage, expected_profit, sustainability_score, location, "en")
            script_hi = _fallback_generate_script(crop_name, fertilizer_name, dosage, expected_profit, sustainability_score, location, "hi")
            script_te = _fallback_generate_script(crop_name, fertilizer_name, dosage, expected_profit, sustainability_score, location, "te")
    else:
        script_en = _fallback_generate_script(crop_name, fertilizer_name, dosage, expected_profit, sustainability_score, location, "en")
        script_hi = _fallback_generate_script(crop_name, fertilizer_name, dosage, expected_profit, sustainability_score, location, "hi")
        script_te = _fallback_generate_script(crop_name, fertilizer_name, dosage, expected_profit, sustainability_score, location, "te")

    # Safe escaping for JavaScript string injection
    clean_en = html.escape(script_en).replace("'", "\\'").replace('"', '\\"').replace("\n", " ")
    clean_hi = html.escape(script_hi).replace("'", "\\'").replace('"', '\\"').replace("\n", " ")
    clean_te = html.escape(script_te).replace("'", "\\'").replace('"', '\\"').replace("\n", " ")

    template = """
    <div style="
        background: linear-gradient(135deg, #1b262c 0%, #0f4c5c 100%);
        border: 1px solid #1fa2ff;
        border-radius: 12px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #ffffff;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    ">
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 20px;">🎙️</span>
                <span style="font-weight: 700; font-size: 14px; letter-spacing: 0.5px;">
                    Multilingual Voice Advisory (ఆడియో వినండి / ऑडियो सुनें)
                </span>
            </div>
            <span id="voice-status" style="font-size: 11px; color: #a8dadc; background: rgba(0,0,0,0.3); padding: 3px 8px; border-radius: 6px;">
                Ready to speak
            </span>
        </div>

        <div style="display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px;">
            <button onclick="playVoice(SCRIPT_EN, 'en-IN')" style="
                background: #12cbc4;
                color: #000;
                font-weight: 600;
                border: none;
                padding: 7px 12px;
                border-radius: 6px;
                cursor: pointer;
                font-size: 12px;
            ">🔊 English</button>

            <button onclick="playVoice(SCRIPT_HI, 'hi-IN')" style="
                background: #ff9f43;
                color: #000;
                font-weight: 600;
                border: none;
                padding: 7px 12px;
                border-radius: 6px;
                cursor: pointer;
                font-size: 12px;
            ">🔊 हिंदी (Hindi)</button>

            <button onclick="playVoice(SCRIPT_TE, 'te-IN')" style="
                background: #10ac84;
                color: #ffffff;
                font-weight: 600;
                border: none;
                padding: 7px 12px;
                border-radius: 6px;
                cursor: pointer;
                font-size: 12px;
            ">🔊 తెలుగు (Telugu)</button>

            <button onclick="stopVoice()" style="
                background: #ee5253;
                color: #ffffff;
                font-weight: 600;
                border: none;
                padding: 7px 12px;
                border-radius: 6px;
                cursor: pointer;
                font-size: 12px;
            ">⏹️ Stop</button>
        </div>

        <div id="transcript-box" style="
            background: rgba(0,0,0,0.35);
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 12px;
            line-height: 1.4;
            color: #f1f2f6;
            min-height: 32px;
            border-left: 3px solid #12cbc4;
        ">
            <em>Click a button above to listen to your personalized agronomic advisory in your regional language.</em>
        </div>
    </div>

    <script>
        const SCRIPT_EN = '__SCRIPT_EN__';
        const SCRIPT_HI = '__SCRIPT_HI__';
        const SCRIPT_TE = '__SCRIPT_TE__';
        let currentUtterance = null;

        function playVoice(text, langCode) {
            if (!('speechSynthesis' in window)) {
                alert("Speech synthesis is not supported in this browser. Please use Chrome, Brave, Safari, or Edge.");
                return;
            }

            window.speechSynthesis.cancel();

            const status = document.getElementById('voice-status');
            const box = document.getElementById('transcript-box');

            status.textContent = "Speaking (" + langCode + ")...";
            status.style.color = "#ffeaa7";
            box.textContent = text;

            currentUtterance = new SpeechSynthesisUtterance(text);
            currentUtterance.lang = langCode;
            currentUtterance.rate = 0.95;
            currentUtterance.pitch = 1.0;

            const voices = window.speechSynthesis.getVoices();
            for (let i = 0; i < voices.length; i++) {
                if (voices[i].lang.startsWith(langCode.substring(0, 2))) {
                    currentUtterance.voice = voices[i];
                    break;
                }
            }

            currentUtterance.onend = function() {
                status.textContent = "Finished speaking";
                status.style.color = "#a8dadc";
            };

            currentUtterance.onerror = function() {
                status.textContent = "Playback completed";
                status.style.color = "#a8dadc";
            };

            window.speechSynthesis.speak(currentUtterance);
        }

        function stopVoice() {
            if ('speechSynthesis' in window) {
                window.speechSynthesis.cancel();
                const status = document.getElementById('voice-status');
                status.textContent = "Stopped";
                status.style.color = "#ff7675";
            }
        }
    </script>
    """

    final_html = template.replace("__SCRIPT_EN__", clean_en).replace("__SCRIPT_HI__", clean_hi).replace("__SCRIPT_TE__", clean_te)
    components.html(final_html, height=170)