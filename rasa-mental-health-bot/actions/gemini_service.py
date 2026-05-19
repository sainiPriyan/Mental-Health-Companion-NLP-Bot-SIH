# Enhanced Gemini API Service for Mental Health Bot
import os
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

class GeminiMentalHealthService:
    """Enhanced service for Gemini API integration with mental health focus"""
    
    def __init__(self):
        self.api_key = "AIzaSyANJ0E-FZcGU16o3F5Ocvu2Ef6orQFtDeA"
        self.model = None
        self.safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_MEDIUM_AND_ABOVE"
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH", 
                "threshold": "BLOCK_MEDIUM_AND_ABOVE"
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_MEDIUM_AND_ABOVE"
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_MEDIUM_AND_ABOVE"
            }
        ]
        
        if self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(
                    'gemini-1.5-flash-latest',
                    safety_settings=self.safety_settings
                )
                logger.info("Gemini API initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini API: {str(e)}")
        else:
            logger.warning("GEMINI_API_KEY not found")
    
    def generate_response(self, user_message: str, context: Dict) -> Optional[str]:
        """Generate contextual response using Gemini API"""
        
        if not self.model:
            return None
            
        try:
            prompt = self._build_context_prompt(user_message, context)
            response = self.model.generate_content(prompt)
            
            if response and response.text:
                return self._post_process_response(response.text, context)
            
        except Exception as e:
            logger.error(f"Error generating Gemini response: {str(e)}")
            
        return None
    
    def _build_context_prompt(self, user_message: str, context: Dict) -> str:
        """Build context-aware prompt for mental health scenarios"""
        
        # Get the appropriate prompt template
        scenario = self._identify_scenario(context.get('recent_intents', []))
        base_prompt = self._get_prompt_template(scenario)
        
        # Add user context
        mood = context.get('current_mood', 'unknown')
        stress_level = context.get('stress_level', 'unknown')
        
        # Build comprehensive prompt
        prompt = f"{base_prompt}\n\n"
        prompt += f"Current user context:\n"
        prompt += f"- Mood: {mood}\n"
        prompt += f"- Stress level: {stress_level}\n"
        prompt += f"- Recent conversation topics: {', '.join(context.get('recent_intents', []))}\n\n"
        prompt += f"User's current message: \"{user_message}\"\n\n"
        prompt += self._get_response_guidelines()
        
        return prompt
    
    def _identify_scenario(self, recent_intents: List[str]) -> str:
        """Identify the primary mental health scenario"""
        
        scenario_mapping = {
            'crisis_support': 'crisis',
            'academic_pressure': 'academic_stress',
            'social_anxiety': 'social_anxiety', 
            'sleep_issues': 'sleep_problems',
            'feeling_overwhelmed': 'overwhelm',
            'feeling_anxious': 'anxiety',
            'feeling_stressed': 'general_stress'
        }
        
        # Find the most relevant scenario
        for intent in recent_intents:
            if intent in scenario_mapping:
                return scenario_mapping[intent]
        
        return 'general_support'
    
    def _get_prompt_template(self, scenario: str) -> str:
        """Get specialized prompt template for different scenarios"""
        
        templates = {
            'crisis': """You are a crisis-aware mental health companion. The user may be in immediate danger. 
            Your response should be compassionate but directive toward professional help. 
            Always prioritize safety and encourage immediate professional intervention.""",
            
            'academic_stress': """You are supporting a student with academic pressures. 
            Focus on practical study strategies, time management, and stress reduction techniques. 
            Validate their academic struggles while offering hope and concrete solutions.""",
            
            'social_anxiety': """You are helping someone with social anxiety. 
            Provide gentle encouragement, social coping strategies, and gradual exposure suggestions. 
            Validate their social fears while building confidence.""",
            
            'sleep_problems': """You are addressing sleep-related issues that affect mental health. 
            Suggest sleep hygiene practices, relaxation techniques, and lifestyle adjustments. 
            Consider the connection between sleep and emotional wellbeing.""",
            
            'anxiety': """You are supporting someone experiencing anxiety. 
            Offer grounding techniques, breathing exercises, and cognitive strategies. 
            Help them understand anxiety while providing immediate coping tools.""",
            
            'overwhelm': """You are helping someone who feels overwhelmed. 
            Focus on breaking down problems, prioritization strategies, and stress management. 
            Provide structure and hope while validating their feelings.""",
            
            'general_stress': """You are providing general stress support. 
            Offer a balanced approach of validation, coping strategies, and practical advice. 
            Tailor your response to their specific stressors.""",
            
            'general_support': """You are a compassionate mental health companion for students. 
            Provide empathetic support, validate feelings, and offer appropriate guidance. 
            Be warm, understanding, and helpful."""
        }
        
        return templates.get(scenario, templates['general_support'])
    
    def _get_response_guidelines(self) -> str:
        """Get consistent response guidelines"""
        
        return """
        Response Guidelines:
        - Keep responses under 150 words
        - Use warm, empathetic tone appropriate for peer support
        - Validate the user's feelings and experiences
        - Offer practical, actionable advice when appropriate
        - Suggest professional resources for serious concerns
        - Avoid giving medical or clinical advice
        - Focus on immediate support and coping strategies
        - End with encouragement or a supportive statement
        - Use "I" statements to show empathy (e.g., "I understand", "I hear you")
        """
    
    def _post_process_response(self, response: str, context: Dict) -> str:
        """Post-process and enhance the Gemini response"""
        
        # Clean up the response
        response = response.strip()
        
        # Ensure appropriate length
        if len(response) > 600:
            sentences = response.split('. ')
            response = '. '.join(sentences[:4]) + '.'
        
        # Add crisis resources if needed
        recent_intents = context.get('recent_intents', [])
        if 'crisis_support' in recent_intents and 'crisis' not in response.lower():
            response += "\n\nRemember: If you're in immediate danger, please call 911 or the National Suicide Prevention Lifeline at 988."
        
        # Ensure supportive closing
        if len(response) < 50:
            response += " I'm here to support you through this."
        
        return response
    
    def get_crisis_keywords(self) -> List[str]:
        """Get list of crisis keywords for monitoring"""
        
        return [
            'suicide', 'kill myself', 'end my life', 'want to die',
            'hurt myself', 'self harm', 'not worth living', 'better off dead',
            'hopeless', 'can\'t go on', 'want to disappear', 'end it all'
        ]
    
    def assess_crisis_risk(self, message: str) -> Tuple[bool, str]:
        """Assess crisis risk level from user message"""
        
        message_lower = message.lower()
        crisis_keywords = self.get_crisis_keywords()
        
        # High risk indicators
        high_risk_phrases = [
            'kill myself', 'end my life', 'want to die', 'suicide plan',
            'hurt myself tonight', 'can\'t take it anymore'
        ]
        
        # Check for high risk
        if any(phrase in message_lower for phrase in high_risk_phrases):
            return True, 'high'
        
        # Check for moderate risk
        if any(keyword in message_lower for keyword in crisis_keywords):
            return True, 'moderate'
        
        return False, 'low'


class PromptTemplateManager:
    """Manage and customize prompt templates"""
    
    @staticmethod
    def get_custom_prompt(intent: str, user_data: Dict) -> str:
        """Get customized prompt based on intent and user data"""
        
        templates = {
            'study_tips': """
            The user is asking for study help. Consider their stress level and academic situation.
            Provide practical, evidence-based study techniques that are specifically helpful for stressed students.
            Include time management and focus strategies.
            """,
            
            'relaxation_techniques': """
            The user needs immediate stress relief. Provide quick, effective relaxation techniques.
            Focus on breathing exercises, grounding techniques, and mindfulness practices.
            Make instructions clear and easy to follow.
            """,
            
            'social_support': """
            The user is struggling with social connections. Provide gentle guidance on building relationships.
            Consider social anxiety and offer gradual, manageable steps for social engagement.
            Validate their social struggles while encouraging connection.
            """
        }
        
        return templates.get(intent, "Provide empathetic, supportive guidance appropriate for a student mental health companion.")


# Utility functions for integration
def initialize_gemini_service() -> GeminiMentalHealthService:
    """Initialize and return Gemini service instance"""
    return GeminiMentalHealthService()

def format_context_for_gemini(tracker_data: Dict) -> Dict:
    """Format Rasa tracker data for Gemini context"""
    
    return {
        'recent_intents': tracker_data.get('recent_intents', []),
        'current_mood': tracker_data.get('current_mood'),
        'stress_level': tracker_data.get('stress_level'),
        'session_duration': tracker_data.get('session_duration', 0),
        'previous_topics': tracker_data.get('previous_topics', [])
    }
