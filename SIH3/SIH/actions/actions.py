# actions.py
import os
import requests
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet

GEMINI_KEY = "******************" 
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={GEMINI_KEY}"

HELPLINE = "+91-99113-40423"

SYSTEM_PROMPT = (
    "You are a caring, friendly, and supportive virtual friend for university students. "
    "Keep replies warm, non-judgmental, short (1-3 sentences) and often ask one gentle follow-up question. "
    "Validate emotions, offer simple coping tips (breathing, short walk, break), and never give medical diagnoses. "
    "If the user expresses self-harm or imminent danger, do NOT provide guidance—this should be handled by the system directly."
)


class ActionLLMChat(Action):
    def name(self) -> str:
        return "action_llm_chat"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: dict):

        user_msg = tracker.latest_message.get("text")
        if not user_msg:
            dispatcher.utter_message(text="Sorry, I missed that — could you repeat?")
            return []

        lower = user_msg.lower()
        crisis_triggers = ["kill myself", "i want to die", "end my life", "i can't go on", "hurt myself"]
        if any(trigger in lower for trigger in crisis_triggers):
            dispatcher.utter_message(text=f"It sounds urgent. Please contact: {HELPLINE} or emergency services.")
            return []

        if not GEMINI_KEY:
            dispatcher.utter_message(text="(Demo) I'm here — tell me more about how you're feeling.")
            return []

        payload = {
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "generationConfig": {"temperature": 0.9, "maxOutputTokens": 180}
        }

        try:
            resp = requests.post(GEMINI_URL, json=payload, headers={"Content-Type": "application/json"}, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            reply = "I'm not sure how to respond, but I'm here to listen. Could you tell me more?"
            if "candidates" in data:
                for candidate in data["candidates"]:
                    parts = candidate.get("content", {}).get("parts", [])
                    if parts:
                        reply = " ".join(p.get("text", "") for p in parts).strip()
                        break

        except requests.exceptions.RequestException as e:
            print("Gemini API request failed:", e)
            reply = "Sorry, I'm having trouble thinking right now — but I'm here. Want to tell me more?"

        dispatcher.utter_message(text=reply)
        return []


class ActionSaveName(Action):
    def name(self) -> str:
        return "action_save_name"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: dict):
  
        name = next(tracker.get_latest_entity_values("name"), None)

        if name:
            dispatcher.utter_message(text=f"Nice to meet you, {name}! I'll remember that.")
            return [SlotSet("user_name", name)]
        else:
            dispatcher.utter_message(text="I'm sorry, I didn't quite catch your name.")
            return []    