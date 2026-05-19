# Test script for Gemini API integration
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from actions.gemini_service import GeminiMentalHealthService
from actions.utils import MentalHealthUtils
import json

def test_gemini_service():
    """Test the Gemini service with sample mental health scenarios"""
    
    print("🧠 Testing Gemini Mental Health Service")
    print("=" * 50)
    
    service = GeminiMentalHealthService()
    
    if not service.model:
        print("❌ Gemini API not configured. Please set GEMINI_API_KEY environment variable.")
        return
    
    # Test scenarios
    test_cases = [
        {
            "message": "I'm really stressed about my upcoming exams",
            "context": {
                "recent_intents": ["academic_pressure", "feeling_stressed"],
                "current_mood": "anxious",
                "stress_level": "high"
            }
        },
        {
            "message": "I can't sleep and I'm worried about everything",
            "context": {
                "recent_intents": ["sleep_issues", "feeling_anxious"],
                "current_mood": "worried",
                "stress_level": "moderate"
            }
        },
        {
            "message": "I feel like I don't belong here and everyone is smarter than me",
            "context": {
                "recent_intents": ["social_anxiety", "academic_pressure"],
                "current_mood": "insecure",
                "stress_level": "high"
            }
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test Case {i}:")
        print(f"User Message: {test_case['message']}")
        print(f"Context: {json.dumps(test_case['context'], indent=2)}")
        
        response = service.generate_response(test_case['message'], test_case['context'])
        
        if response:
            print(f"✅ Gemini Response:\n{response}")
        else:
            print("❌ No response generated")
        
        print("-" * 30)

def test_crisis_assessment():
    """Test crisis assessment functionality"""
    
    print("\n🚨 Testing Crisis Assessment")
    print("=" * 50)
    
    service = GeminiMentalHealthService()
    
    crisis_messages = [
        "I want to hurt myself",
        "I'm thinking about suicide", 
        "I can't go on anymore",
        "I'm just feeling really sad",
        "I'm stressed about school"
    ]
    
    for message in crisis_messages:
        is_crisis, level = service.assess_crisis_risk(message)
        status = "🚨 CRISIS" if is_crisis else "✅ Safe"
        print(f"{status} - '{message}' -> Risk Level: {level}")

def test_utilities():
    """Test utility functions"""
    
    print("\n🔧 Testing Utility Functions")
    print("=" * 50)
    
    # Test emotion extraction
    test_text = "I'm feeling really anxious and overwhelmed about my exams"
    emotions = MentalHealthUtils.extract_emotions(test_text)
    print(f"Emotions detected in '{test_text}': {emotions}")
    
    # Test urgency assessment
    urgency = MentalHealthUtils.assess_urgency(test_text, ["academic_pressure"])
    print(f"Urgency level: {urgency}")
    
    # Test coping strategies
    strategies = MentalHealthUtils.get_coping_strategies("anxiety")
    print(f"Anxiety coping strategies: {strategies[:2]}")  # Show first 2

if __name__ == "__main__":
    print("🤖 Mental Health Bot - Gemini Integration Test")
    print("=" * 60)
    
    try:
        test_gemini_service()
        test_crisis_assessment()
        test_utilities()
        
        print("\n✅ All tests completed!")
        print("\nTo run the bot:")
        print("1. Set your GEMINI_API_KEY in .env file")
        print("2. Run: rasa train")
        print("3. Run: rasa run actions (in separate terminal)")
        print("4. Run: rasa shell")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
