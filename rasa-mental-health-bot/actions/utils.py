# Utility functions for mental health bot actions
import re
import json
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class MentalHealthUtils:
    """Utility functions for mental health support"""
    
    @staticmethod
    def extract_emotions(text: str) -> List[str]:
        """Extract emotion words from user text"""
        
        emotion_patterns = {
            'anxiety': r'\b(anxious|worried|nervous|panic|fear|scared|terrified)\b',
            'depression': r'\b(sad|depressed|down|hopeless|empty|numb|worthless)\b',
            'stress': r'\b(stressed|overwhelmed|pressure|burden|exhausted|burnt out)\b',
            'anger': r'\b(angry|mad|furious|irritated|frustrated|rage)\b',
            'loneliness': r'\b(lonely|isolated|alone|disconnected|abandoned)\b',
            'positive': r'\b(happy|good|great|excited|confident|proud|grateful)\b'
        }
        
        emotions = []
        text_lower = text.lower()
        
        for emotion, pattern in emotion_patterns.items():
            if re.search(pattern, text_lower):
                emotions.append(emotion)
        
        return emotions
    
    @staticmethod
    def assess_urgency(text: str, recent_intents: List[str]) -> str:
        """Assess urgency level of user's situation"""
        
        # Crisis indicators
        crisis_words = ['suicide', 'kill', 'die', 'hurt myself', 'end it', 'can\'t go on']
        high_urgency_words = ['emergency', 'crisis', 'help me', 'desperate', 'can\'t take it']
        
        text_lower = text.lower()
        
        if any(word in text_lower for word in crisis_words):
            return 'crisis'
        elif any(word in text_lower for word in high_urgency_words):
            return 'high'
        elif 'crisis_support' in recent_intents:
            return 'high'
        elif any(intent in recent_intents for intent in ['feeling_overwhelmed', 'academic_pressure']):
            return 'medium'
        else:
            return 'low'
    
    @staticmethod
    def get_coping_strategies(emotion_type: str) -> List[str]:
        """Get appropriate coping strategies for specific emotions"""
        
        strategies = {
            'anxiety': [
                "Try the 4-7-8 breathing technique: breathe in for 4, hold for 7, out for 8",
                "Use the 5-4-3-2-1 grounding technique: name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste",
                "Practice progressive muscle relaxation starting from your toes",
                "Take a short walk or do gentle stretching"
            ],
            'stress': [
                "Break large tasks into smaller, manageable steps",
                "Use the Pomodoro technique: 25 minutes focused work, 5 minute break",
                "Practice deep breathing for 2-3 minutes",
                "Write down your worries to get them out of your head"
            ],
            'depression': [
                "Try to get some sunlight or bright light exposure",
                "Do one small, achievable task to build momentum",
                "Reach out to a friend or family member",
                "Engage in gentle physical activity, even just a short walk"
            ],
            'loneliness': [
                "Join a study group or campus organization",
                "Attend campus events or activities",
                "Volunteer for a cause you care about",
                "Use campus resources like counseling groups"
            ]
        }
        
        return strategies.get(emotion_type, [
            "Take slow, deep breaths",
            "Practice self-compassion and kindness toward yourself",
            "Remember that difficult feelings are temporary",
            "Consider reaching out to someone you trust"
        ])
    
    @staticmethod
    def format_crisis_resources() -> str:
        """Format crisis resources for immediate display"""
        
        return """🚨 IMMEDIATE HELP AVAILABLE:

• Emergency Services: 911
• National Suicide Prevention Lifeline: 988
• Crisis Text Line: Text HOME to 741741
• Campus Counseling Center (24/7)

You are not alone. Help is available right now."""
    
    @staticmethod
    def validate_mood_input(mood_text: str) -> Optional[str]:
        """Validate and normalize mood input"""
        
        if not mood_text or len(mood_text.strip()) < 1:
            return None
        
        mood_text = mood_text.strip().lower()
        
        # Normalize common mood expressions
        mood_mappings = {
            'ok': 'okay',
            'fine': 'okay', 
            'alright': 'okay',
            'terrible': 'awful',
            'horrible': 'awful',
            'great': 'good',
            'amazing': 'good',
            'fantastic': 'good'
        }
        
        return mood_mappings.get(mood_text, mood_text)
    
    @staticmethod
    def generate_session_summary(events: List[Dict]) -> Dict[str, Any]:
        """Generate summary of user's session for context"""
        
        summary = {
            'duration_minutes': 0,
            'topics_discussed': [],
            'emotions_expressed': [],
            'crisis_indicators': False,
            'support_provided': []
        }
        
        if not events:
            return summary
        
        # Calculate session duration
        start_time = events[0].get('timestamp', 0)
        end_time = events[-1].get('timestamp', 0)
        summary['duration_minutes'] = max(0, (end_time - start_time) / 60)
        
        # Extract topics and emotions
        for event in events:
            if event.get('event') == 'user':
                intent = event.get('parse_data', {}).get('intent', {}).get('name')
                if intent:
                    summary['topics_discussed'].append(intent)
                
                text = event.get('text', '')
                emotions = MentalHealthUtils.extract_emotions(text)
                summary['emotions_expressed'].extend(emotions)
        
        # Remove duplicates
        summary['topics_discussed'] = list(set(summary['topics_discussed']))
        summary['emotions_expressed'] = list(set(summary['emotions_expressed']))
        
        # Check for crisis indicators
        crisis_intents = ['crisis_support', 'feeling_overwhelmed']
        summary['crisis_indicators'] = any(intent in summary['topics_discussed'] for intent in crisis_intents)
        
        return summary


class ResponseFormatter:
    """Format responses for better user experience"""
    
    @staticmethod
    def format_with_empathy(response: str, emotion: str = None) -> str:
        """Add empathetic framing to responses"""
        
        empathy_starters = {
            'anxiety': "I can hear the anxiety in what you're sharing. ",
            'stress': "It sounds like you're carrying a lot of stress right now. ",
            'sadness': "I sense you're going through a difficult time. ",
            'default': "I hear you, and I want you to know that your feelings are valid. "
        }
        
        starter = empathy_starters.get(emotion, empathy_starters['default'])
        return starter + response
    
    @staticmethod
    def add_supportive_closing(response: str) -> str:
        """Add supportive closing to responses"""
        
        closings = [
            "Remember, you're not alone in this.",
            "I'm here to support you through this.",
            "Take things one step at a time.",
            "You're taking positive steps by reaching out.",
            "Your wellbeing matters."
        ]
        
        import random
        closing = random.choice(closings)
        
        if not response.endswith('.'):
            response += '.'
        
        return f"{response} {closing}"
    
    @staticmethod
    def format_list_response(items: List[str], intro: str = "Here are some suggestions:") -> str:
        """Format list items into readable response"""
        
        if not items:
            return "I'd like to help, but I need a bit more information about your situation."
        
        formatted = f"{intro}\n\n"
        for i, item in enumerate(items[:4], 1):  # Limit to 4 items
            formatted += f"{i}. {item}\n"
        
        return formatted.strip()
