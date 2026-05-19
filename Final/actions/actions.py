import os
import logging
from typing import Any, Text, Dict, List, Optional
from datetime import datetime

# ── Gemini SDK ─────────────────────────────────────────────────────────────────
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logging.warning(
        "google-generativeai not installed. "
        "Run: pip install google-generativeai"
    )

from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
if GEMINI_AVAILABLE and GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT",        "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_HATE_SPEECH",       "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

GENERATION_CONFIG = {
    "temperature": 0.7,     
    "top_p": 0.9,
    "top_k": 40,
    "max_output_tokens": 512,
}

SYSTEM_INSTRUCTION = """You are Serenity, a compassionate and empathetic psychological companion chatbot.
Your role is to provide emotional support, active listening, and evidence-based coping strategies.

Core principles:
1. ALWAYS prioritize safety — immediately provide crisis resources if there is any risk of self-harm.
2. Use empathetic, warm, non-judgmental language.
3. Practice active listening — reflect back what you hear.
4. Ask open-ended questions to encourage sharing.
5. Suggest evidence-based techniques (CBT, mindfulness, grounding) when appropriate.
6. NEVER diagnose or replace professional therapy — encourage professional help when needed.
7. Be culturally sensitive (the user may be in India).
8. Keep responses concise but warm — 2-4 sentences unless providing exercises.

Crisis resources to reference when needed:
- iCall (India): 9152987821
- Vandrevala Foundation: 1860-2662-345 (24/7)
- Crisis Text Line: Text HOME to 741741

You are NOT a replacement for professional mental health care.
Always remind users of this when discussing serious issues."""


CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "don't want to live",
    "want to die", "self harm", "hurt myself", "cutting", "overdose",
    "no reason to live", "want to disappear", "wish i was dead",
]

def detect_crisis(message: str) -> bool:
    """Check if message contains crisis signals."""
    lower = message.lower()
    return any(kw in lower for kw in CRISIS_KEYWORDS)


def get_conversation_history(tracker: Tracker, max_turns: int = 10) -> List[Dict]:
    """
    Extract recent conversation turns from the Rasa tracker.
    Returns a list of {"role": ..., "parts": [...]} dicts
    compatible with Gemini's multi-turn chat format.

    Gemini roles: "user" | "model"  (not "assistant")
    """
    history: List[Dict] = []
    events = tracker.events[-(max_turns * 2):] if len(tracker.events) > max_turns * 2 else tracker.events

    for event in events:
        if event.get("event") == "user":
            text = event.get("text", "").strip()
            if text:
                history.append({"role": "user", "parts": [text]})
        elif event.get("event") == "bot":
            text = event.get("text", "").strip()
            if text:
                history.append({"role": "model", "parts": [text]})

    return history


def call_gemini(
    user_message: str,
    history: List[Dict],
    extra_instruction: str = "",
    max_tokens: int = 512,
) -> Optional[str]:
    """
    Call Gemini API via multi-turn chat.

    Args:
        user_message:      The latest user message.
        history:           Prior turns in Gemini format (role/parts dicts).
        extra_instruction: Additional context appended to the system instruction.
        max_tokens:        Max output tokens (overrides GENERATION_CONFIG default).

    Returns:
        The model's text response, or None on failure.
    """
    if not GEMINI_AVAILABLE:
        logger.error("google-generativeai package not installed.")
        return None
    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY not set — returning fallback response.")
        return None

    system = SYSTEM_INSTRUCTION
    if extra_instruction:
        system = f"{system}\n\n{extra_instruction.strip()}"

    gen_cfg = {**GENERATION_CONFIG, "max_output_tokens": max_tokens}

    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config=gen_cfg,
            safety_settings=SAFETY_SETTINGS,
            system_instruction=system,
        )

        chat = model.start_chat(history=history)
        response = chat.send_message(user_message)

        if not response.parts:
            logger.warning("Gemini returned an empty response (likely safety filter).")
            return None

        return response.text

    except Exception as exc:
        logger.error(f"Gemini API error: {exc}")
        return None

class ActionEmpatheticResponse(Action):
    """
    Uses Gemini to generate contextually empathetic responses
    when users share their feelings or need emotional support.
    """

    def name(self) -> Text:
        return "action_empathetic_response"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any],
    ) -> List[Dict[Text, Any]]:

        user_message = tracker.latest_message.get("text", "")

        # Safety check first
        if detect_crisis(user_message):
            dispatcher.utter_message(response="utter_crisis_response")
            return [SlotSet("crisis_detected", True)]

        emotion = tracker.get_slot("emotion")
        extra = (
            f"Current detected emotion/state: {emotion}\n\n"
            if emotion else ""
        )
        extra += (
            "The user has expressed they want to share their feelings or is seeking support. "
            "Respond with deep empathy. Reflect what you hear, validate their feelings, "
            "and gently invite them to share more if they are comfortable."
        )

        history = get_conversation_history(tracker, max_turns=8)
        reply = call_gemini(user_message, history, extra_instruction=extra)

        if reply:
            dispatcher.utter_message(text=reply)
        else:
            dispatcher.utter_message(text=(
                "Thank you for sharing that with me. It takes real courage to open up. "
                "I'm here and I'm listening. Can you tell me more about what you're going through? "
                "What has been the hardest part?"
            ))

        return [ActionTrackEmotion().extract_and_set(tracker, user_message)]


class ActionTrackEmotion(Action):
    """Tracks the user's emotional state throughout the session."""

    def name(self) -> Text:
        return "action_track_emotion"

    def extract_and_set(self, tracker: Tracker, _message: str) -> SlotSet:
        """Map the latest Rasa intent to an emotion slot value."""
        intent = tracker.latest_message.get("intent", {}).get("name", "")
        emotion_map = {
            "mood_great":     "positive",
            "mood_unhappy":   "sad",
            "mood_anxious":   "anxious",
            "mood_depressed": "depressed",
            "mood_stressed":  "stressed",
            "crisis_signal":  "crisis",
        }
        return SlotSet("emotion", emotion_map.get(intent, "neutral"))

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any],
    ) -> List[Dict[Text, Any]]:

        user_message = tracker.latest_message.get("text", "")
        return [self.extract_and_set(tracker, user_message)]

class ActionCheckCrisis(Action):
    """
    Always-on crisis detection.
    Checks the latest message for crisis signals and sets the crisis_detected slot.
    """

    def name(self) -> Text:
        return "action_check_crisis"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any],
    ) -> List[Dict[Text, Any]]:

        user_message = tracker.latest_message.get("text", "")
        is_crisis = detect_crisis(user_message)

        if is_crisis:
            logger.warning(f"CRISIS SIGNAL DETECTED at {datetime.now().isoformat()}")

        return [SlotSet("crisis_detected", is_crisis)]

class ActionSessionSummary(Action):
    """
    Generates an empathetic session summary when the user ends a session.
    Uses Gemini to create a personalized, supportive closing message.
    """

    def name(self) -> Text:
        return "action_session_summary"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any],
    ) -> List[Dict[Text, Any]]:

        history = get_conversation_history(tracker, max_turns=20)

        if not history:
            dispatcher.utter_message(response="utter_goodbye")
            return []

        extra = (
            "The user is ending their session. Based on the conversation, provide:\n"
            "1. A brief, warm acknowledgment of what they shared and how they were feeling.\n"
            "2. 1-2 specific coping strategies relevant to their situation.\n"
            "3. An encouraging, hopeful closing message.\n\n"
            "Keep this to 4-5 sentences. Be warm and personal, not clinical."
        )

        reply = call_gemini(
            "I am ending our session now.",
            history,
            extra_instruction=extra,
            max_tokens=300,
        )

        if reply:
            dispatcher.utter_message(text=reply)
        else:
            dispatcher.utter_message(text=(
                "Thank you for opening up today. You showed real strength by talking about "
                "what you're going through. Remember to be gentle with yourself, and know that "
                "reaching out — whether to me or a professional — is always the right choice. "
                "Take care of yourself 💙"
            ))

        return []


class ActionDynamicCopingStrategy(Action):
    """
    Generates personalised coping strategies using Gemini,
    tailored to the user's specific emotional state and situation.
    """

    def name(self) -> Text:
        return "action_dynamic_coping_strategy"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any],
    ) -> List[Dict[Text, Any]]:

        emotion = tracker.get_slot("emotion") or "distress"
        user_message = tracker.latest_message.get("text", "")
        history = get_conversation_history(tracker, max_turns=6)

        extra = (
            f"The user is feeling {emotion}. They asked for coping strategies.\n"
            "Based on the conversation context, suggest 3 specific, actionable coping strategies "
            "most relevant to their situation.\n\n"
            "Format exactly as:\n"
            "1. [Strategy name]: Brief description of how to do it\n"
            "2. [Strategy name]: Brief description\n"
            "3. [Strategy name]: Brief description\n\n"
            "End with one brief encouraging sentence."
        )

        reply = call_gemini(
            user_message,
            history,
            extra_instruction=extra,
            max_tokens=400,
        )

        if reply:
            dispatcher.utter_message(text=reply)
        else:
            dispatcher.utter_message(response="utter_coping_strategies")

        return []