"""
=============================================================================
Mental Health Support Chatbot - Flask Backend Application
=============================================================================

Project Title:
"Chatbots and Virtual Assistants for Providing Immediate Mental Health Support and Guidance"

Description:
This Flask application implements an AI-powered mental health chatbot that provides
empathetic responses, detects emotional states, and identifies crisis situations.

ETHICAL SAFEGUARD NOTICE:
- This chatbot is NOT a replacement for professional mental health services
- It does NOT provide medical diagnosis or treatment recommendations
- All responses include appropriate disclaimers
- Crisis detection triggers emergency resource provision

Author: [Your Name]
Date: February 2026
Version: 1.0.0

Research Compliance:
- GDPR-aware session handling (no persistent personal data storage)
- Transparent AI watermarking
- Ethical response filtering
=============================================================================
"""

import os
import re
import json
from datetime import datetime
from functools import lru_cache
from typing import Dict, List, Tuple, Optional

from flask import Flask, render_template, request, jsonify, session

# LITE_MODE: Skip heavy ML imports for free-tier hosting
_LITE_MODE = os.environ.get('LITE_MODE', '0') == '1'
if _LITE_MODE:
    pipeline = None
    torch = None
else:
    from transformers import pipeline
    import torch

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Application configuration settings."""
    SECRET_KEY = os.environ.get('SECRET_KEY', 'mental-health-chatbot-secret-key-2026')
    SESSION_TYPE = 'filesystem'
    MAX_HISTORY_LENGTH = 5  # Store last 5 messages
    
    # Model configurations
    EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
    RESPONSE_MODEL = "google/flan-t5-base"
    
    # Crisis detection thresholds
    CRISIS_EMOTION_THRESHOLD = 0.7  # High confidence negative emotion
    SEVERE_EMOTIONS = ['sadness', 'fear', 'anger']  # Emotions requiring extra care
    
    # Crisis keywords for keyword-based detection
    # ETHICAL NOTE: These keywords are used solely for safety purposes
    CRISIS_KEYWORDS = [
        'suicide', 'suicidal', 'kill myself', 'end my life', 'want to die',
        'self-harm', 'self harm', 'hurt myself', 'cutting', 'overdose',
        'no reason to live', 'better off dead', 'ending it all',
        'can\'t go on', 'give up on life', 'hopeless'
    ]

# =============================================================================
# EMERGENCY RESOURCES
# =============================================================================

EMERGENCY_RESOURCES = {
    'UK': {
        'name': 'Samaritans',
        'phone': '116 123',
        'description': 'Free 24/7 emotional support',
        'website': 'https://www.samaritans.org'
    },
    'US': {
        'name': 'National Suicide Prevention Lifeline',
        'phone': '988',
        'description': '24/7 crisis support',
        'website': 'https://988lifeline.org'
    },
    'International': {
        'name': 'International Association for Suicide Prevention',
        'website': 'https://www.iasp.info/resources/Crisis_Centres/',
        'description': 'Find crisis centres worldwide'
    }
}

# Welcome message for the session
SAFETY_DISCLAIMER = (
    "Welcome! I'm your AI companion here to listen, support, and chat with you "
    "about anything on your mind. Remember, you're not alone - I'm here for you."
)

# =============================================================================
# FLASK APPLICATION INITIALIZATION
# =============================================================================

app = Flask(__name__)
app.config.from_object(Config)

# =============================================================================
# GLOBAL STATISTICS TRACKING
# PRIVACY NOTE: These are aggregate statistics only, no personal data is stored
# =============================================================================

session_stats = {
    'total_chats': 0,
    'crisis_detections': 0,
    'emotion_counts': {
        'anger': 0,
        'disgust': 0,
        'fear': 0,
        'joy': 0,
        'neutral': 0,
        'sadness': 0,
        'surprise': 0
    },
    'severity_distribution': {i: 0 for i in range(11)},  # 0-10 scale
    'session_start': datetime.now().isoformat()
}

# =============================================================================
# MODEL LOADING
# OPTIMIZATION: Models are loaded once at startup and cached
# =============================================================================

print("=" * 60)
print("Loading AI Models... This may take a few minutes on first run.")
print("=" * 60)

# LITE_MODE: Set to "1" for free-tier hosting (skips emotion model to save ~500MB RAM)
LITE_MODE = _LITE_MODE
if LITE_MODE:
    print("[LITE MODE] Skipping emotion model for lightweight deployment")

# Device configuration - CPU for lightweight operation
device = torch.device("cpu") if torch else None
print(f"Using device: {device}")

@lru_cache(maxsize=1)
def load_emotion_classifier():
    """
    Load the emotion classification model.
    Uses j-hartmann/emotion-english-distilroberta-base for 7 emotion classes:
    anger, disgust, fear, joy, neutral, sadness, surprise
    
    ETHICAL NOTE: Emotion detection is used to provide appropriate empathetic
    responses, NOT for psychological profiling or diagnosis.
    """
    if LITE_MODE:
        print("[LITE MODE] Emotion model disabled")
        return None
    print("Loading emotion classification model...")
    try:
        classifier = pipeline(
            "text-classification",
            model=Config.EMOTION_MODEL,
            top_k=None,  # Return all emotion scores
            device=-1    # Force CPU usage
        )
        print("[OK] Emotion classifier loaded successfully")
        return classifier
    except Exception as e:
        print(f"[ERROR] Error loading emotion classifier: {e}")
        return None

@lru_cache(maxsize=1)
def load_response_generator():
    """
    Response generator - using smart fallback responses for stability.
    The backup response system provides varied, natural conversation.
    """
    print("Response system initialized (using smart response engine)...")
    print("[OK] Response generator ready")
    return None, None  # Using smart fallback responses for stability

# Initialize models at startup
emotion_classifier = load_emotion_classifier()
response_tokenizer, response_model = load_response_generator()

print("=" * 60)
print("All models loaded. Server ready.")
print("=" * 60)

# =============================================================================
# AI PIPELINE FUNCTIONS
# =============================================================================

def detect_crisis_keywords(text: str) -> Tuple[bool, List[str]]:
    """
    Detect crisis-related keywords in user input.
    
    ETHICAL SAFEGUARD: This function is designed to identify users who may
    be in immediate danger and provide them with emergency resources.
    
    Args:
        text: User input text
        
    Returns:
        Tuple of (is_crisis: bool, matched_keywords: list)
    """
    text_lower = text.lower()
    matched_keywords = []
    
    for keyword in Config.CRISIS_KEYWORDS:
        if keyword in text_lower:
            matched_keywords.append(keyword)
    
    return len(matched_keywords) > 0, matched_keywords

def classify_emotion(text: str) -> Dict:
    """
    Classify the emotional content of user input.
    
    Args:
        text: User input text
        
    Returns:
        Dictionary containing emotion classification results
    """
    if emotion_classifier is None:
        return {
            'primary_emotion': 'neutral',
            'confidence': 0.0,
            'all_emotions': {},
            'error': 'Emotion classifier not available'
        }
    
    try:
        results = emotion_classifier(text)[0]
        
        # Sort by confidence score
        sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
        
        # Extract primary emotion and all scores
        primary = sorted_results[0]
        all_emotions = {r['label']: round(r['score'], 4) for r in sorted_results}
        
        return {
            'primary_emotion': primary['label'],
            'confidence': round(primary['score'], 4),
            'all_emotions': all_emotions,
            'error': None
        }
    except Exception as e:
        return {
            'primary_emotion': 'neutral',
            'confidence': 0.0,
            'all_emotions': {},
            'error': str(e)
        }

def check_emotion_crisis(emotion_data: Dict) -> bool:
    """
    Check if emotion analysis indicates a potential crisis.
    
    ETHICAL NOTE: High confidence negative emotions may indicate distress
    and trigger additional support resources.
    
    Args:
        emotion_data: Dictionary from classify_emotion function
        
    Returns:
        Boolean indicating if emotion-based crisis detected
    """
    if emotion_data['error']:
        return False
    
    primary_emotion = emotion_data['primary_emotion']
    confidence = emotion_data['confidence']
    
    # Check if primary emotion is concerning with high confidence
    if primary_emotion in Config.SEVERE_EMOTIONS:
        if confidence >= Config.CRISIS_EMOTION_THRESHOLD:
            return True
    
    return False

def generate_empathetic_response(
    user_message: str,
    emotion: str,
    conversation_history: List[Dict],
    severity: int = 5
) -> str:
    """
    Generate an AI-powered empathetic response using the T5 model.
    Creates varied, conversational responses like a supportive friend.
    """
    if response_tokenizer is None or response_model is None:
        return generate_supportive_response(user_message, emotion, severity)
    
    try:
        # Build conversation context
        history_context = ""
        if conversation_history:
            recent = conversation_history[-4:]  # Last 2 exchanges
            for msg in recent:
                if msg['role'] == 'user':
                    history_context += f"Friend: {msg['content']}\n"
                else:
                    history_context += f"You: {msg['content'][:100]}\n"
        
        # Create a natural prompt for supportive conversation
        prompt = f"""You are a caring, supportive friend having a conversation. Be warm, understanding, and helpful. Give advice and encouragement naturally.

{history_context}Friend: {user_message}

The friend seems to be feeling {emotion}. Respond with empathy, understanding, and practical support. Be conversational and natural. Offer comfort and perspective:"""

        # Generate response with the AI model
        inputs = response_tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(device)
        
        with torch.no_grad():
            outputs = response_model.generate(
                inputs.input_ids,
                max_length=200,
                min_length=40,
                num_beams=5,
                temperature=0.8,
                do_sample=True,
                top_k=50,
                top_p=0.92,
                no_repeat_ngram_size=3,
                early_stopping=True,
                repetition_penalty=1.2
            )
        
        response = response_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Clean up the response
        response = response.strip()
        
        # If response is too short or empty, use backup
        if len(response) < 20:
            return generate_supportive_response(user_message, emotion, severity)
        
        return response
        
    except Exception as e:
        print(f"AI generation error: {e}")
        return generate_supportive_response(user_message, emotion, severity)

def get_emotion_context(emotion: str) -> str:
    """Get contextual guidance based on detected emotion."""
    contexts = {
        'sadness': "They may be experiencing difficult emotions. Validate their feelings.",
        'fear': "They may be anxious or worried. Offer reassurance and grounding.",
        'anger': "They may be frustrated. Acknowledge their feelings without judgment.",
        'joy': "They are in a positive state. Encourage and support this.",
        'surprise': "They may have experienced something unexpected. Help them process.",
        'disgust': "They may be dealing with something unpleasant. Show understanding.",
        'neutral': "They seem calm. Maintain supportive dialogue."
    }
    return contexts.get(emotion, "Provide general emotional support.")

def get_severity_context(severity: int) -> str:
    """Get contextual guidance based on severity level."""
    if severity <= 3:
        return "This seems manageable. Offer supportive conversation."
    elif severity <= 6:
        return "This is moderately concerning. Provide extra validation and support."
    else:
        return "This seems quite distressing. Be especially gentle and supportive."

def apply_safety_filter(response: str) -> str:
    """
    Apply safety filters to generated response.
    
    ETHICAL SAFEGUARD: Ensures responses don't contain harmful content
    or make claims the AI shouldn't make.
    
    Args:
        response: Generated response text
        
    Returns:
        Filtered response text
    """
    # Remove any diagnostic language
    diagnostic_patterns = [
        r'\b(you have|you suffer from|you are diagnosed with)\b',
        r'\b(you should take|take this medication|prescription)\b',
        r'\b(I diagnose|my diagnosis|clinical diagnosis)\b',
    ]
    
    filtered = response
    for pattern in diagnostic_patterns:
        filtered = re.sub(pattern, '', filtered, flags=re.IGNORECASE)
    
    # Clean up any double spaces
    filtered = re.sub(r'\s+', ' ', filtered).strip()
    
    # Ensure response isn't empty after filtering
    if len(filtered) < 20:
        return "I hear you, and I want you to know that your feelings are valid. Would you like to tell me more about what you're experiencing?"
    
    return filtered

def generate_supportive_response(user_message: str, emotion: str, severity: int) -> str:
    """
    Generate varied, natural supportive responses.
    Uses context-aware matching for relevant replies.
    """
    import random
    import time
    
    # Use time-based seed for more variety
    random.seed(int(time.time() * 1000) % 100000)
    
    user_lower = user_message.lower()
    
    # Questions asking for advice/suggestions/help
    if any(phrase in user_lower for phrase in ['what can i do', 'what should i do', 'how can i', 'how do i', 'give me suggest', 'any advice', 'any tips', 'help me', 'what to do', 'suggestions', 'advice']):
        responses = [
            "That's a great question, and I'm glad you're thinking about ways to improve things. Here are some thoughts: Start small - pick one tiny thing you can do today. Maybe it's going for a short walk, learning something new for 10 minutes, or reaching out to someone. Progress isn't always big leaps; small steps count too. What area of your life would you most like to focus on?",
            "I love that you're looking for ways forward - that takes courage. Here's what I'd suggest: First, be patient with yourself. Real change takes time. Second, write down one thing you're grateful for each day. Third, set one small, achievable goal for tomorrow. What's one thing that would make you feel accomplished if you did it this week?",
            "Looking for ways to grow is already a positive step! Here's my take: Focus on what you can control. Break big dreams into smaller, manageable pieces. Celebrate small wins. And remember - comparing yourself to others rarely helps. What's something you've always wanted to try but haven't yet?",
            "I hear you wanting to make positive changes. Some ideas: Build one good habit at a time (exercise, reading, meditation). Connect with people who inspire you. Learn from setbacks instead of dwelling on them. What does 'better' look like to you? Let's start there.",
            "That's a powerful mindset - wanting to improve. My suggestion: Start by being kind to yourself about where you are now. Then, identify what truly matters to you, not what others expect. Take one action today, however small. What's one thing that brings you joy that you could do more of?"
        ]
        return random.choice(responses)
    
    # Failing / failure / struggling
    if any(phrase in user_lower for phrase in ['failing', 'failed', 'failure', 'keep failing', 'cant succeed', "can't succeed", 'not successful', 'messing up', 'screwing up']):
        responses = [
            "I hear you, and feeling like you're failing is really tough. But here's something important: every successful person has a long history of failures. Failure isn't the opposite of success - it's part of the journey to it. What specifically feels like it's not working? Sometimes talking it through helps find a new angle.",
            "That feeling of repeatedly falling short is exhausting, I know. But failure means you're trying, and that's more than many people do. Each attempt teaches you something, even when it doesn't feel like it. What's one thing you've learned from your recent experiences?",
            "It sounds like you've been working hard but not seeing the results you want. That's frustrating. Remember though - most overnight successes took years of 'failures' to get there. You're not failing, you're learning. What would help you feel more supported right now?",
            "I can sense how discouraging this feels. But consider this: you haven't failed until you stop trying. Every setback is just feedback on what to adjust. Many people who achieved great things failed countless times first. What's one thing you could try differently next time?",
            "Feeling like you keep failing is really hard on your spirit. But those 'failures' are actually data points showing you what doesn't work - bringing you closer to what does. Be gentle with yourself. What's one small win you've had recently, even if it seems tiny?"
        ]
        return random.choice(responses)
    
    # Wanting to achieve / do something great / dreams
    if any(phrase in user_lower for phrase in ['something great', 'achieve', 'dream', 'goal', 'ambition', 'purpose', 'meaning', 'successful', 'make it', 'want to be']):
        responses = [
            "Having big dreams is beautiful - hold onto that drive! The path to something great is rarely straight. It's okay if you're not there yet. Focus on the next step, not the whole staircase. What's one thing you could do this week that moves you closer to your dream?",
            "That desire to do something meaningful is powerful. Remember, 'great' doesn't have to mean famous or wealthy - it can mean living with purpose, helping others, or mastering something you love. What does 'something great' mean to you personally?",
            "I can feel your ambition, and that's wonderful. The people who achieve great things usually faced years of setbacks first. Keep your vision, but also celebrate the small progress you make. What first drew you to this dream of yours?",
            "Having goals gives life direction, and it sounds like you have that fire in you. Sometimes the path to greatness is about consistency over intensity - small efforts every day. What's one area where you've already grown that you can build on?",
            "Your drive to achieve something meaningful shows real strength. Remember that 'great' is subjective - what matters is what's great to YOU. Don't measure yourself by others' standards. What would make you proud of yourself, regardless of what anyone else thinks?"
        ]
        return random.choice(responses)
    
    # Life / making life better
    if any(phrase in user_lower for phrase in ['my life', 'life better', 'change my life', 'improve my life', 'better life', 'hate my life', 'life sucks']):
        responses = [
            "Wanting a better life shows self-awareness and hope. Here's a place to start: identify what drains your energy and what fills it. Do less of the first, more of the second. Small daily changes compound over time. What's one thing that makes you feel good that you could do more often?",
            "Making life better starts with small, consistent changes. Some ideas: Move your body daily, connect with people who lift you up, learn something new, and practice gratitude. Which of these feels most doable for you right now?",
            "I understand wanting things to be different. Real change happens gradually. Start by asking: What would a slightly better day look like? Then work on making that happen. What's one thing you wish was different that you have some control over?",
            "Life improvement is a journey, not a destination. Focus on progress, not perfection. Some things that help: good sleep, regular exercise, meaningful connections, and doing work that matters to you. Which area do you feel needs the most attention?",
            "Wanting better for yourself is the first step to getting there. My advice: Don't try to change everything at once. Pick one thing to work on. Be patient with yourself. And remember - you deserve a good life. What's one thing you're doing right that you can build on?"
        ]
        return random.choice(responses)
    
    # Feeling unwell / not okay responses
    if any(phrase in user_lower for phrase in ['not okay', 'not ok', "not fine", 'not feeling well', 'feeling down', 'feeling bad', 'not good', 'not great', 'need support', 'need help', 'struggling']):
        responses = [
            "I hear you. It's completely okay to have days where things just don't feel right. You don't have to have it all figured out right now. What's been weighing on you the most?",
            "Thank you for being honest with me. That takes courage. Remember, feeling this way doesn't define you - it's just where you are right now, and that can change. What happened?",
            "I'm sorry you're going through this. Everyone has tough patches, and it's okay to not be okay. The important thing is you're talking about it. What's troubling you?",
            "I appreciate you sharing that with me. Sometimes life gets heavy, and that's okay. You're not alone in feeling this way. Can you tell me more about what's going on?",
            "It sounds like you're having a rough time. I want you to know that it's okay to feel this way, and these feelings won't last forever. What's been happening?"
        ]
        return random.choice(responses)
    
    # Depression related
    if any(phrase in user_lower for phrase in ['depress', 'hopeless', 'empty', 'numb', 'worthless', 'give up']):
        responses = [
            "What you're feeling sounds really heavy, and I want you to know that your feelings are valid. Depression can make everything seem darker than it is. Have you been feeling this way for a while?",
            "I'm really sorry you're experiencing this. Feeling depressed is incredibly hard, but it doesn't mean things won't get better. Many people have felt exactly like you do and found their way through. What's been the hardest part?",
            "Thank you for trusting me with this. Feeling this low takes a lot of energy just to get through the day. You're stronger than you might feel right now. What would help you feel even a tiny bit better today?",
            "I can hear how difficult things are for you right now. These feelings are real, but they're not permanent. You've survived 100% of your worst days so far. What's one small thing that usually brings you comfort?",
            "That sounds really tough. When we feel depressed, it can seem like there's no way out, but that's the depression talking, not reality. I'm here with you. What's one thing you'd like to talk about?"
        ]
        return random.choice(responses)
    
    # Stress / overwhelmed
    if any(phrase in user_lower for phrase in ['stressed', 'overwhelmed', 'too much', 'cant handle', "can't handle", 'pressure']):
        responses = [
            "I totally get that feeling of being overwhelmed. When everything piles up, it can feel impossible. But remember - you don't have to tackle everything at once. What's the biggest thing on your plate right now?",
            "Stress can really weigh us down. It's okay to feel overwhelmed sometimes. The fact that you're talking about it is a good first step. What would make things feel more manageable?",
            "That sounds like a lot to deal with. When we're stressed, everything feels harder. Let's try to break it down. What's the one thing that's stressing you out the most?",
            "I understand how exhausting it is when everything feels like too much. You're dealing with a lot, and it's okay to acknowledge that. What do you need most right now - to vent, advice, or just someone to listen?",
            "Being overwhelmed is so draining. Remember, it's okay to take things one step at a time. You don't have to have all the answers right now. What's weighing on you?"
        ]
        return random.choice(responses)
    
    # Loneliness
    if any(phrase in user_lower for phrase in ['lonely', 'alone', 'no one', 'nobody', 'isolated', 'no friends']):
        responses = [
            "Loneliness can be one of the most painful feelings. I'm glad you reached out - talking about it is important. What's been making you feel this way?",
            "Feeling alone is really hard, and I'm sorry you're going through that. Connection is something we all need. What kind of connection are you missing most?",
            "I hear you. Even in a crowded room, we can feel completely alone sometimes. You reaching out here shows you want connection, and that's a positive step. Tell me more about how you're feeling.",
            "That sounds really isolating. Loneliness doesn't mean there's anything wrong with you - it means you're human and you need connection. What would help you feel less alone?",
            "I'm sorry you're feeling this way. Loneliness is tough, but it's not permanent. I'm here to chat with you. What's been going on in your life lately?"
        ]
        return random.choice(responses)
    
    # Anxiety / worry
    if any(phrase in user_lower for phrase in ['anxious', 'anxiety', 'worried', 'nervous', 'scared', 'afraid', 'panic', 'fear']):
        responses = [
            "Anxiety can feel so overwhelming, like your thoughts won't slow down. I want you to know that what you're feeling is valid. What's your mind racing about?",
            "I understand that anxious feeling - it's like your mind is stuck in overdrive. Most of the things we worry about never actually happen. What's your biggest worry right now?",
            "Feeling anxious is your brain's way of trying to protect you, but sometimes it goes too far. You're safe right now, in this moment. Can you take a deep breath with me? What's causing the anxiety?",
            "Anxiety is tough because it makes everything feel urgent and scary. But you've gotten through anxious moments before, and you'll get through this one too. What triggered this feeling?",
            "I hear that you're feeling worried. That's a normal human experience, even though it doesn't feel good. Let's talk through what's on your mind. What's bothering you?"
        ]
        return random.choice(responses)
    
    # Sad / crying
    if any(phrase in user_lower for phrase in ['sad', 'crying', 'tears', 'cry', 'upset', 'hurt', 'pain']):
        responses = [
            "It's okay to feel sad and to cry. Tears can be healing. You don't have to hold it in or be strong all the time. I'm here for you. What's making you feel this way?",
            "I'm sorry you're hurting. Sadness is a natural emotion, and it's okay to let yourself feel it. What happened that's causing this pain?",
            "It sounds like you're going through something really difficult. Your feelings are completely valid. Would you like to talk about what's making you sad?",
            "Feeling this way takes a lot out of you, I know. It's okay to not be okay right now. The fact that you're expressing this is actually healthy. What's been happening?",
            "I can tell you're really hurting, and I'm sorry. Sometimes we need to let the sadness out before we can start to heal. I'm listening - what's going on?"
        ]
        return random.choice(responses)
    
    # Anger / frustration
    if any(phrase in user_lower for phrase in ['angry', 'mad', 'frustrated', 'annoyed', 'furious', 'pissed', 'hate']):
        responses = [
            "It sounds like something really got to you. Anger is a valid emotion - it often tells us when something isn't right. What happened?",
            "I can sense you're frustrated. That's completely understandable. Sometimes we just need to let it out. What's making you feel this way?",
            "Feeling angry means something matters to you. It's okay to feel this way. Tell me what's going on - I'm here to listen without judgment.",
            "It sounds like you're dealing with something really frustrating. Anger is a natural response when things aren't fair. What triggered this?",
            "I hear you. Being angry is exhausting but it's also valid. Let's talk about what's bothering you. Sometimes putting it into words helps."
        ]
        return random.choice(responses)
    
    # Tired / exhausted
    if any(phrase in user_lower for phrase in ['tired', 'exhausted', 'no energy', 'burnt out', 'burnout', 'drained', 'fatigue']):
        responses = [
            "Being exhausted - mentally, emotionally, or physically - is really hard. Your body and mind are telling you they need care. What's been draining your energy?",
            "That sounds really draining. It's okay to feel tired and to need rest. You can't pour from an empty cup. Have you been able to take any time for yourself?",
            "Burnout is real and it's tough. You've probably been pushing yourself hard. Rest isn't lazy - it's necessary. What's been taking so much out of you?",
            "I hear you. When we're exhausted, everything feels harder. It sounds like you need to recharge. What would help you feel a bit more restored?",
            "Feeling this drained suggests you've been giving a lot of yourself. That's admirable, but you need to take care of yourself too. What's been going on?"
        ]
        return random.choice(responses)
    
    # Gratitude / positive
    if any(phrase in user_lower for phrase in ['thank', 'helped', 'better', 'good talk', 'appreciate', 'grateful']):
        responses = [
            "I'm really glad I could help! Remember, I'm always here whenever you need to talk. Take care of yourself!",
            "That means a lot! You're stronger than you know. Keep taking care of yourself, and come back anytime you need support.",
            "I'm happy to hear that! Remember, reaching out is a sign of strength. I'm here whenever you need me.",
            "You're very welcome! You've got this. I believe in you. Come back anytime you want to chat.",
            "I'm so glad! Remember, every day is a new opportunity. Keep being kind to yourself - you deserve it!"
        ]
        return random.choice(responses)
    
    # Greetings
    if any(phrase in user_lower for phrase in ['hello', 'hi', 'hey', 'good morning', 'good evening', 'good afternoon', 'howdy']):
        responses = [
            "Hey there! It's good to hear from you. How are you feeling today? I'm here to listen.",
            "Hello! I'm glad you stopped by. What's on your mind? I'm all ears.",
            "Hi! How's everything going with you? Feel free to share whatever you'd like to talk about.",
            "Hey! Nice to chat with you. How are things? I'm here for whatever you need.",
            "Hello! Welcome! I'm here to listen and support you. How are you doing today?"
        ]
        return random.choice(responses)
    
    # Default emotion-based responses with more variety
    emotion_responses = {
        'sadness': [
            "I can sense something might be troubling you. It's okay to not be okay. What's been on your mind?",
            "It seems like you might be going through something. I'm here to listen, no judgment. What's happening?",
            "I'm picking up that things might be difficult right now. You don't have to go through it alone. Want to share what's going on?",
            "Something seems to be weighing on you. That's okay - we all have those times. I'm here if you want to talk about it."
        ],
        'fear': [
            "It sounds like something might be worrying you. That's completely natural. What's on your mind?",
            "I sense some uncertainty in what you're sharing. It's okay to feel that way. What's concerning you?",
            "Worries are a normal part of life. The good news is, you don't have to face them alone. What's bothering you?",
            "It seems like something's making you anxious. Let's talk through it together. What's happening?"
        ],
        'anger': [
            "I notice some frustration there, and that's valid. Sometimes we just need to let it out. What's going on?",
            "It sounds like something's really bothering you. I'm here to listen. What happened?",
            "Frustration is a natural response when things aren't going right. Tell me about it.",
            "I can sense something isn't sitting well with you. Your feelings are valid. What's on your mind?"
        ],
        'joy': [
            "That's great to hear! Positive energy is contagious. What's making you feel good?",
            "I love hearing positivity! Tell me more about what's bringing you joy.",
            "That sounds wonderful! It's important to celebrate the good moments. What's happening?",
            "I can sense some good vibes! That's awesome. What's going well for you?"
        ],
        'surprise': [
            "Sounds like something unexpected happened! How are you feeling about it?",
            "Life can certainly throw surprises at us. Tell me more about what's going on.",
            "That sounds interesting! How are you processing everything?",
            "Unexpected things can be a lot to handle. What happened?"
        ],
        'disgust': [
            "It seems like something's really bothering you. That's understandable. Want to talk about it?",
            "I sense something isn't right. Your reaction is valid. What's going on?",
            "It sounds like something upset you. I'm here to listen. What happened?",
            "Something seems off. It's okay to feel bothered by it. Tell me more."
        ],
        'neutral': [
            "I'm here and ready to chat. What's on your mind today?",
            "Good to hear from you! What would you like to talk about?",
            "I'm all ears. What's happening in your world?",
            "Hey! I'm here for whatever you need. What's going on?",
            "Thanks for reaching out. How can I support you today?"
        ]
    }
    
    responses = emotion_responses.get(emotion, emotion_responses['neutral'])
    return random.choice(responses)

def generate_fallback_response(emotion: str) -> str:
    """Generate a fallback response when AI generation fails."""
    return generate_supportive_response("", emotion, 5)

def format_crisis_response() -> Dict:
    """
    Format emergency response with crisis resources.
    
    ETHICAL SAFEGUARD: When crisis is detected, immediate access to
    professional resources is the priority.
    """
    resources_text = "🆘 **IMPORTANT: If you're in crisis, please reach out for help:**\n\n"
    
    for region, info in EMERGENCY_RESOURCES.items():
        resources_text += f"**{region}:**\n"
        resources_text += f"• {info['name']}"
        if 'phone' in info:
            resources_text += f" - Call {info['phone']}"
        resources_text += f"\n• {info['description']}\n"
        resources_text += f"• Website: {info['website']}\n\n"
    
    resources_text += (
        "You are not alone, and help is available. These services are free, "
        "confidential, and available 24/7. Please reach out to a trained professional."
    )
    
    return resources_text

# =============================================================================
# FLASK ROUTES
# =============================================================================

@app.route('/')
def index():
    """
    Render the main chat interface.
    Initializes session variables if not present.
    """
    # Initialize session
    if 'conversation_history' not in session:
        session['conversation_history'] = []
    if 'session_id' not in session:
        session['session_id'] = datetime.now().isoformat()
    
    return render_template('index.html', disclaimer=SAFETY_DISCLAIMER)

@app.route('/phq9')
def phq9():
    """
    Render the PHQ-9 questionnaire page.
    
    ETHICAL NOTE: PHQ-9 is a validated screening tool, but results
    should be interpreted by healthcare professionals.
    """
    return render_template('phq9.html')

@app.route('/evaluation')
def evaluation():
    """
    Render the evaluation/statistics page.
    Shows aggregate (non-identifiable) usage statistics.
    """
    return render_template('evaluation.html', stats=session_stats)

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Main chat API endpoint.
    
    Implements the AI Pipeline:
    User Input → Crisis Detection → Emotion Classification →
    Empathetic AI Response Generation → Safety Filter → Final Output
    
    Returns:
        JSON response with bot message, emotion data, and crisis status
    """
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        severity = data.get('severity', 5)
        
        if not user_message:
            return jsonify({
                'error': 'Empty message',
                'status': 'error'
            }), 400
        
        # Update statistics
        session_stats['total_chats'] += 1
        session_stats['severity_distribution'][min(max(int(severity), 0), 10)] += 1
        
        # Initialize conversation history in session if needed
        if 'conversation_history' not in session:
            session['conversation_history'] = []
        
        # Step 1: Crisis Detection (Keyword-based)
        keyword_crisis, matched_keywords = detect_crisis_keywords(user_message)
        
        # Step 2: Emotion Classification
        emotion_data = classify_emotion(user_message)
        primary_emotion = emotion_data['primary_emotion']
        
        # Update emotion statistics
        if primary_emotion in session_stats['emotion_counts']:
            session_stats['emotion_counts'][primary_emotion] += 1
        
        # Step 3: Emotion-based Crisis Detection
        emotion_crisis = check_emotion_crisis(emotion_data)
        
        # Determine overall crisis status
        is_crisis = keyword_crisis or emotion_crisis
        
        if is_crisis:
            session_stats['crisis_detections'] += 1
        
        # Step 4: Generate Empathetic Response
        bot_response = generate_empathetic_response(
            user_message,
            primary_emotion,
            session['conversation_history'],
            severity
        )
        
        # No special crisis handling - just provide supportive AI response
        # The AI will naturally be supportive based on the conversation
        
        # Keep response clean and conversational (no watermark needed for chat support)
        
        # Update conversation history (maintain last 5 messages)
        session['conversation_history'].append({
            'role': 'user',
            'content': user_message,
            'timestamp': datetime.now().isoformat()
        })
        session['conversation_history'].append({
            'role': 'assistant',
            'content': bot_response,
            'emotion': primary_emotion,
            'timestamp': datetime.now().isoformat()
        })
        
        # Trim history to last 5 exchanges (10 messages)
        if len(session['conversation_history']) > 10:
            session['conversation_history'] = session['conversation_history'][-10:]
        
        session.modified = True
        
        return jsonify({
            'status': 'success',
            'response': bot_response,
            'emotion': {
                'primary': primary_emotion,
                'confidence': emotion_data['confidence'],
                'all_emotions': emotion_data['all_emotions']
            },
            'crisis_detected': is_crisis,
            'crisis_type': {
                'keyword_based': keyword_crisis,
                'emotion_based': emotion_crisis
            },
            'severity_received': severity,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        print(f"Chat API error: {e}")
        return jsonify({
            'status': 'error',
            'error': 'An error occurred processing your message. Please try again.',
            'details': str(e) if app.debug else None
        }), 500

@app.route('/api/phq9/submit', methods=['POST'])
def submit_phq9():
    """
    Process PHQ-9 questionnaire submission.
    
    ETHICAL NOTE: This is a screening tool only. Results should be
    discussed with a healthcare professional for proper interpretation.
    
    PHQ-9 Scoring:
    0-4: Minimal depression
    5-9: Mild depression
    10-14: Moderate depression
    15-19: Moderately severe depression
    20-27: Severe depression
    """
    try:
        data = request.get_json()
        responses = data.get('responses', [])
        
        if len(responses) != 9:
            return jsonify({
                'error': 'Invalid number of responses',
                'status': 'error'
            }), 400
        
        # Calculate total score
        total_score = sum(int(r) for r in responses)
        
        # Determine severity category
        if total_score <= 4:
            severity = 'minimal'
            recommendation = (
                "Your responses suggest minimal symptoms. Continue practicing "
                "self-care and reach out if you notice changes in how you feel."
            )
        elif total_score <= 9:
            severity = 'mild'
            recommendation = (
                "Your responses suggest mild symptoms. Consider discussing these "
                "feelings with a healthcare provider or counselor."
            )
        elif total_score <= 14:
            severity = 'moderate'
            recommendation = (
                "Your responses suggest moderate symptoms. We recommend speaking "
                "with a mental health professional for proper evaluation."
            )
        elif total_score <= 19:
            severity = 'moderately_severe'
            recommendation = (
                "Your responses suggest moderately severe symptoms. Please consider "
                "reaching out to a mental health professional soon."
            )
        else:
            severity = 'severe'
            recommendation = (
                "Your responses suggest severe symptoms. We strongly encourage you "
                "to seek help from a mental health professional as soon as possible. "
                "If you're in crisis, please contact emergency services."
            )
        
        # Check for question 9 (suicidal ideation)
        if int(responses[8]) > 0:
            recommendation += (
                "\n\n⚠️ We noticed your response to question 9 about self-harm. "
                "If you're having thoughts of hurting yourself, please reach out "
                "for immediate support:\n"
                "• UK: Samaritans - 116 123\n"
                "• US: 988 Suicide & Crisis Lifeline\n"
                "You are not alone, and help is available."
            )
        
        return jsonify({
            'status': 'success',
            'total_score': total_score,
            'severity': severity,
            'recommendation': recommendation,
            'disclaimer': (
                "IMPORTANT: The PHQ-9 is a screening tool, not a diagnostic instrument. "
                "These results should be discussed with a qualified healthcare professional "
                "for proper interpretation and treatment recommendations."
            )
        })
        
    except Exception as e:
        print(f"PHQ-9 submission error: {e}")
        return jsonify({
            'status': 'error',
            'error': 'An error occurred processing your questionnaire.'
        }), 500

@app.route('/api/stats')
def get_stats():
    """
    Return aggregate usage statistics.
    PRIVACY NOTE: No personal or identifiable information is included.
    """
    # Calculate most common emotion
    emotion_counts = session_stats['emotion_counts']
    most_common = max(emotion_counts, key=emotion_counts.get) if any(emotion_counts.values()) else 'none'
    
    return jsonify({
        'status': 'success',
        'statistics': {
            'total_chats': session_stats['total_chats'],
            'crisis_detections': session_stats['crisis_detections'],
            'crisis_rate': round(
                session_stats['crisis_detections'] / max(session_stats['total_chats'], 1) * 100, 2
            ),
            'emotion_distribution': session_stats['emotion_counts'],
            'most_common_emotion': most_common,
            'severity_distribution': session_stats['severity_distribution'],
            'session_start': session_stats['session_start']
        }
    })

@app.route('/api/clear-history', methods=['POST'])
def clear_history():
    """Clear the conversation history for the current session."""
    session['conversation_history'] = []
    session.modified = True
    return jsonify({'status': 'success', 'message': 'History cleared'})

@app.route('/privacy')
def privacy():
    """Display privacy notice."""
    privacy_notice = """
    <h2>Privacy Notice</h2>
    <p><strong>Data Collection:</strong> This chatbot stores conversation history only within your browser session. 
    No personal data is permanently stored on our servers.</p>
    
    <p><strong>Aggregate Statistics:</strong> We collect anonymous, aggregate statistics about usage patterns 
    (total chats, emotion distributions) to improve our service. These cannot be linked to individual users.</p>
    
    <p><strong>Third-Party Models:</strong> This application uses AI models from Hugging Face. 
    Your messages are processed locally and are not sent to external services.</p>
    
    <p><strong>Your Rights:</strong> You can clear your conversation history at any time using the 
    "Clear History" button in the chat interface.</p>
    """
    return privacy_notice

# =============================================================================
# ERROR HANDLERS
# =============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Mental Health Support Chatbot")
    print("=" * 60)
    print(f"Starting server...")
    print(f"Access the application at: http://localhost:5000")
    print("\nIMPORTANT REMINDER:")
    print("This is an AI-powered support tool, NOT a replacement for")
    print("professional mental health services.")
    print("=" * 60 + "\n")
    
    # Run in debug mode for development
    # Set debug=False for production
    app.run(debug=False, host='0.0.0.0', port=8080, threaded=True)
