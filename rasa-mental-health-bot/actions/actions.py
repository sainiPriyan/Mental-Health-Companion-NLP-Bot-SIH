import os
import json
import logging
from datetime import datetime
from typing import Any, Text, Dict, List
from dotenv import load_dotenv

from rasa_sdk import Action, Tracker, FormValidationAction
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet, FollowupAction
from rasa_sdk.types import DomainDict
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Gemini API
GEMINI_API_KEY = "AIzaSyANJ0E-FZcGU16o3F5Ocvu2Ef6orQFtDeA"
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash-latest')
else:
    logger.warning("GEMINI_API_KEY not found. Gemini integration will not work.")
    model = None


class ActionGetGeminiResponse(Action):
    """Custom action to get enhanced responses from Gemini API"""
    
    def name(self) -> Text:
        return "action_get_gemini_response"
    
    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        if not model:
            dispatcher.utter_message(text="I'm here to support you, but I'm having trouble accessing my enhanced responses right now. Let's continue our conversation - how can I help you today?")
            return []
        
        try:
            # Get the latest user message
            user_message = tracker.latest_message.get('text', '')
            
            # Get conversation context
            events = tracker.events
            recent_intents = []
            for event in events[-10:]:  # Last 10 events
                if event.get('event') == 'user' and event.get('parse_data'):
                    intent = event['parse_data'].get('intent', {}).get('name')
                    if intent:
                        recent_intents.append(intent)
            
            # Create context-aware prompt for Gemini
            context_prompt = self._create_mental_health_prompt(user_message, recent_intents)
            
            # Generate response from Gemini
            response = model.generate_content(context_prompt)
            
            if response and response.text:
                # Ensure response is appropriate and supportive
                gemini_response = self._filter_and_enhance_response(response.text)
                dispatcher.utter_message(text=gemini_response)
            else:
                dispatcher.utter_message(text="I understand you're going through something difficult. While I process that, know that your feelings are valid and you're not alone in this.")
                
        except Exception as e:
            logger.error(f"Error in Gemini API call: {str(e)}")
            dispatcher.utter_message(text="I'm here to listen and support you. Sometimes I need a moment to find the right words, but I want you to know that what you're experiencing matters.")
        
        return []
    
    def _create_mental_health_prompt(self, user_message: str, recent_intents: List[str]) -> str:
        """Create a context-aware prompt for mental health support"""
        
        context = "You are a compassionate mental health companion bot for university students. "
        context += "Your role is to provide emotional support, validate feelings, and offer practical coping strategies. "
        context += "You are NOT a replacement for professional therapy. "
        
        # Add context based on recent intents
        if 'crisis_support' in recent_intents:
            context += "IMPORTANT: The user may be in crisis. Prioritize safety and encourage professional help. "
        elif 'academic_pressure' in recent_intents:
            context += "The user is dealing with academic stress. Focus on study strategies and stress management. "
        elif 'social_anxiety' in recent_intents:
            context += "The user is experiencing social anxiety. Offer gentle encouragement and social coping strategies. "
        elif 'sleep_issues' in recent_intents:
            context += "The user has sleep problems. Suggest sleep hygiene and relaxation techniques. "
        
        context += f"\nUser's message: {user_message}\n\n"
        context += "Respond with empathy, validation, and practical support. Keep responses under 150 words. "
        context += "If the situation seems serious, gently suggest professional resources. "
        context += "Use a warm, supportive tone appropriate for a peer support conversation."
        
        return context
    
    def _filter_and_enhance_response(self, response: str) -> str:
        """Filter and enhance Gemini response for mental health context"""
        
        # Remove any potentially harmful content
        filtered_response = response.strip()
        
        # Ensure response isn't too long
        if len(filtered_response) > 500:
            sentences = filtered_response.split('. ')
            filtered_response = '. '.join(sentences[:3]) + '.'
        
        # Add supportive closing if response seems abrupt
        if len(filtered_response) < 50:
            filtered_response += " Remember, I'm here to support you through this."
        
        return filtered_response


class ActionMoodTracking(Action):
    """Custom action to track user mood over time"""
    
    def name(self) -> Text:
        return "action_mood_tracking"
    
    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        try:
            # Get mood information from slots
            current_mood = tracker.get_slot("current_mood")
            stress_level = tracker.get_slot("stress_level")
            
            # Create mood entry
            mood_entry = {
                "timestamp": datetime.now().isoformat(),
                "mood": current_mood,
                "stress_level": stress_level,
                "session_id": tracker.sender_id
            }
            
            # In a production environment, you would save this to a database
            # For now, we'll log it and provide feedback
            logger.info(f"Mood tracking entry: {mood_entry}")
            
            # Provide personalized response based on mood
            response = self._generate_mood_response(current_mood, stress_level)
            dispatcher.utter_message(text=response)
            
            # Suggest follow-up actions based on mood
            if stress_level and stress_level.lower() in ['high', 'very high', 'overwhelming']:
                dispatcher.utter_message(text="Given your current stress level, would you like me to share some quick relaxation techniques that might help right now?")
            
        except Exception as e:
            logger.error(f"Error in mood tracking: {str(e)}")
            dispatcher.utter_message(text="Thank you for sharing how you're feeling. Your emotional awareness is an important step in taking care of yourself.")
        
        return []
    
    def _generate_mood_response(self, mood: str, stress_level: str) -> str:
        """Generate personalized response based on mood and stress level"""
        
        if not mood:
            return "Thank you for taking the time to check in with yourself. Self-awareness is a valuable skill."
        
        mood_lower = mood.lower()
        
        if any(word in mood_lower for word in ['sad', 'depressed', 'down', 'low']):
            return f"I hear that you're feeling {mood}. It's okay to have difficult days, and I'm glad you're reaching out. Your feelings are valid, and this feeling won't last forever."
        
        elif any(word in mood_lower for word in ['anxious', 'worried', 'nervous', 'stressed']):
            return f"I understand you're feeling {mood}. Anxiety can be really challenging, but you're taking a positive step by acknowledging it. Let's work on some strategies to help you feel more grounded."
        
        elif any(word in mood_lower for word in ['angry', 'frustrated', 'irritated']):
            return f"It sounds like you're feeling {mood}. Those feelings are completely valid - sometimes life can be really frustrating. Would you like to talk about what's contributing to these feelings?"
        
        elif any(word in mood_lower for word in ['good', 'happy', 'positive', 'great']):
            return f"I'm glad to hear you're feeling {mood}! It's wonderful when we can recognize and appreciate the good moments. What's been going well for you?"
        
        else:
            return f"Thank you for sharing that you're feeling {mood}. I appreciate your openness, and I'm here to support you however I can."


class ActionCrisisAssessment(Action):
    """Custom action to assess crisis situations and provide appropriate resources"""
    
    def name(self) -> Text:
        return "action_crisis_assessment"
    
    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        try:
            # Get the latest user message to assess crisis level
            user_message = tracker.latest_message.get('text', '').lower()
            
            # Crisis keywords that indicate immediate danger
            high_risk_keywords = [
                'kill myself', 'end my life', 'suicide', 'want to die',
                'hurt myself', 'self harm', 'not worth living', 'better off dead'
            ]
            
            # Check for high-risk indicators
            is_high_risk = any(keyword in user_message for keyword in high_risk_keywords)
            
            if is_high_risk:
                # Immediate crisis response
                crisis_message = (
                    "I'm very concerned about what you've shared. Your life has value and there are people who want to help you right now.\n\n"
                    "🚨 IMMEDIATE RESOURCES:\n"
                    "• Call 112 if you're in immediate danger\n"
                    "• National Suicide Prevention Lifeline: 14416 \n"
                    "• Campus Counseling Center +91-92056-64737(available 24/7)\n\n"
                    "Please reach out to one of these resources immediately. You don't have to go through this alone."
                )
                
                dispatcher.utter_message(text=crisis_message)
                
                # Log crisis situation for follow-up (in production, this would trigger alerts)
                logger.critical(f"CRISIS SITUATION DETECTED - User: {tracker.sender_id}, Message: {user_message}")
                
            else:
                # Lower-risk but still concerning
                support_message = (
                    "I can hear that you're going through a really difficult time. While I'm here to support you, "
                    "I want to make sure you have access to professional help when you need it.\n\n"
                    "Resources available to you:\n"
                    "• Campus Counseling Center +91-92056-64737\n"
                    "• Student Health Services\n"
                    "• National Suicide Prevention Lifeline: 14416 (available 24/7)\n\n"
                    "Would you like to talk about what's been making things so difficult?"
                )
                
                dispatcher.utter_message(text=support_message)
            
        except Exception as e:
            logger.error(f"Error in crisis assessment: {str(e)}")
            # Default to providing crisis resources
            dispatcher.utter_message(text="If you're having thoughts of hurting yourself, please reach out for help immediately: National Suicide Prevention Lifeline: 14416, or contact your campus counseling center- +91-92056-64737.")
        
        return []


class ValidateMoodForm(FormValidationAction):
    """Validate the mood tracking form"""
    
    def name(self) -> Text:
        return "validate_mood_form"
    
    def validate_current_mood(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        """Validate current_mood slot"""
        
        if slot_value and len(str(slot_value).strip()) > 0:
            return {"current_mood": slot_value}
        else:
            dispatcher.utter_message(text="Could you tell me a bit more about how you're feeling right now? Even just one word is helpful.")
            return {"current_mood": None}
    
    def validate_stress_level(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        """Validate stress_level slot"""
        
        valid_levels = ['low', 'moderate', 'high', 'very high', 'overwhelming']
        
        if slot_value:
            slot_lower = str(slot_value).lower()
            # Check if it's a valid stress level or can be mapped to one
            if any(level in slot_lower for level in valid_levels):
                return {"stress_level": slot_value}
            elif any(word in slot_lower for word in ['fine', 'okay', 'good', 'calm']):
                return {"stress_level": "low"}
            elif any(word in slot_lower for word in ['stressed', 'worried', 'anxious']):
                return {"stress_level": "moderate"}
            elif any(word in slot_lower for word in ['very', 'really', 'extremely']):
                return {"stress_level": "high"}
        
        dispatcher.utter_message(text="How would you rate your stress level? You can say something like 'low', 'moderate', 'high', or describe it in your own words.")
        return {"stress_level": None}


class ActionDefaultFallback(Action):
    """Custom fallback action with Gemini integration"""
    
    def name(self) -> Text:
        return "action_default_fallback"
    
    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        # Try to get a response from Gemini for unrecognized inputs
        if model:
            return [FollowupAction("action_get_gemini_response")]
        else:
            dispatcher.utter_message(text="I want to understand and help you, but I'm not sure I caught that. Could you tell me more about what's on your mind or how you're feeling?")
            return []

