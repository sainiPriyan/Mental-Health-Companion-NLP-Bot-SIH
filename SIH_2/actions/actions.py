# actions/actions.py
from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
import requests
import os

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.2")

SYSTEM_PROMPT = (
    "You are a compassionate, non-judgmental mental health companion. "
    "Keep answers supportive, brief (2-4 sentences), avoid clinical diagnosis, "
    "and always encourage professional help for serious issues. Do not provide instructions for self-harm."
)

class ActionLlmReply(Action):
    def name(self) -> Text:
        return "action_llm_reply"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        user_msg = tracker.latest_message.get('text')
        if not user_msg:
            dispatcher.utter_message(text="Sorry, I didn't catch that. Can you rephrase?")
            return []

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg}
            ],
            "stream": False
        }

        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
 
            if isinstance(data, dict) and "choices" in data:
                text = data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text")
            else:
                
                text = data.get("response") or data.get("output") or str(data)
        except Exception as e:
            text = "Sorry — I'm having trouble right now. Try again in a moment."
            print("OLLAMA ERROR:", e)

        dispatcher.utter_message(text=text)
        return []
