import os
import json
import logging
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import List, Dict, Any

from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet

GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")
# GROQ_API_KEY = "***********"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "30"))
MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "180"))
TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.9"))

HELPLINE = os.getenv("CAMPUS_HELPLINE", "+91-99113-40423")

SYSTEM_PROMPT = (
    "You are a caring, friendly, and supportive virtual friend for university students. "
    "Keep replies warm, non-judgmental, short (1-3 sentences) and often ask one gentle follow-up question. "
    "Validate emotions, offer simple and advanced coping tips (breathing, short walk, break), and never give medical diagnoses. "
    "If the user expresses self-harm or imminent danger, do NOT provide guidance—this should be handled by the system directly."
)

CRISIS_INTENTS = {
    "intent_crisis",
    "suicidal_ideation_plan",
    "panic_attack",
    "contact_emergency_service",
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _create_requests_session(retries: int = 3, backoff: float = 1.0) -> requests.Session:
    """Create a requests.Session with retry/backoff behaviour."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("POST",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _build_messages(tracker: Tracker, system_prompt: str) -> List[Dict[str, str]]:
    """Convert tracker events into a message list for the LLM.

    We include a system prompt first. Then we include conversation events
    (user and assistant messages) after the last restart, keeping order.
    """
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    for event in tracker.events_after_latest_restart():
        if event.get("event") == "user":
            text = event.get("text") or ""
            
            if text.strip():
                messages.append({"role": "user", "content": text})
        elif event.get("event") == "bot":
            bot_text = event.get("text")
            if bot_text and bot_text.strip():
                messages.append({"role": "assistant", "content": bot_text})

    latest_user_text = tracker.latest_message.get("text")
    if latest_user_text and (not messages or messages[-1].get("content") != latest_user_text):
        messages.append({"role": "user", "content": latest_user_text})

    return messages


class ActionHandleCrisis(Action):
    def name(self) -> str:
        return "action_handle_crisis"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[str, Any]):
        text = (
            "I’m really sorry you’re feeling this way. If you are in immediate danger, please call emergency services now. "
            f"If you are on campus, contact: {HELPLINE}. Would you like me to provide counselor contact details or notify campus support?"
        )
        dispatcher.utter_message(text=text)
        return []


class ActionSaveName(Action):
    def name(self) -> str:
        return "action_save_name"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[str, Any]):
 
        name = None
        if tracker.slots.get("user_name"):
            name = tracker.slots.get("user_name")
        else:
            latest_text = tracker.latest_message.get("text")
            if latest_text and latest_text.strip():
                name = latest_text.strip()

        if name:
            dispatcher.utter_message(text=f"Nice to meet you, {name}! I'll remember that.")
            
            return [SlotSet("user_name", name)]
        else:
            dispatcher.utter_message(text="Nice to meet you! What's your name?")
            return []


class ActionLLMChat(Action):
    def name(self) -> str:
        return "action_llm_chat"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[str, Any]):
        if not GROQ_API_KEY:
            logger.error("GROQ_API_KEY is not set in environment variables")
            dispatcher.utter_message(text="Sorry, the bot is not configured correctly. Please contact the administrator.")
            return []

        intent_data = tracker.latest_message.get("intent") or {}
        intent_name = intent_data.get("name")
        if intent_name in CRISIS_INTENTS:
            text = (
                "I’m really sorry you’re feeling this way. If you are in immediate danger, please call emergency services now. "
                f"If you are on campus, contact: {HELPLINE}. Would you like me to provide counselor contact details or notify campus support?"
            )
            dispatcher.utter_message(text=text)
            return []

        latest_text = (tracker.latest_message.get("text") or "").lower()
        if any(k in latest_text for k in ("kill myself", "i want to die", "end my life", "i'm going to kill myself")):
            dispatcher.utter_message(text=(
                "I’m really sorry you’re feeling this way. If you are in immediate danger, please call emergency services now. "
                f"If you are on campus, contact: {HELPLINE}. Would you like me to provide counselor contact details or notify campus support?"
            ))
            return []

        messages = _build_messages(tracker, SYSTEM_PROMPT)
        logger.debug("Messages to be sent to Groq: %s", json.dumps(messages, ensure_ascii=False))

        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
        }

        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

        session = _create_requests_session()

        try:
            resp = session.post(GROQ_URL, headers=headers, json=payload, timeout=GROQ_TIMEOUT)
            logger.info("Groq API status: %s", resp.status_code)

            try:
                resp_json = resp.json()
            except ValueError:
                resp_json = {"raw": resp.text}

            if resp.status_code != 200:
                logger.error("Groq API returned non-200: %s - %s", resp.status_code, resp_json)
                dispatcher.utter_message(text="Sorry, I'm having trouble thinking right now — but I'm here. Want to tell me more?")
                return []

            reply = None
            if isinstance(resp_json, dict):
                choices = resp_json.get("choices")
                if choices and isinstance(choices, list) and len(choices) > 0:
                    first = choices[0]
  
                    message = first.get("message")
                    if message and isinstance(message, dict):
                        reply = message.get("content")
                  
                    if not reply and "text" in first:
                        reply = first.get("text")
                
                if not reply:
                    
                    reply = resp_json.get("response") or resp_json.get("output_text")

            if not reply:
                logger.error("No reply found in Groq response: %s", resp_json)
                dispatcher.utter_message(text="Sorry, I'm having trouble thinking right now — but I'm here. Want to tell me more?")
                return []

            reply = reply.strip()
            dispatcher.utter_message(text=reply)
            return []

        except requests.exceptions.RequestException as e:
            logger.exception("Network error when calling Groq API: %s", e)
            dispatcher.utter_message(text="Sorry, I'm having trouble connecting to my helper — but I'm here and listening. Want to tell me more?")
            return []
        except Exception as e:
            logger.exception("Unexpected error in ActionLLMChat: %s", e)
            dispatcher.utter_message(text="Sorry, something went wrong. Could you try saying that again?")
            return []
