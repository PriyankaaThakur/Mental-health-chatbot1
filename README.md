# MindfulChat - AI Mental Health Support Chatbot

## Project Title
**"Chatbots and Virtual Assistants for Providing Immediate Mental Health Support and Guidance"**

---

## Table of Contents
1. [Overview](#overview)
2. [Features](#features)
3. [System Architecture](#system-architecture)
4. [Installation](#installation)
5. [Running the Application](#running-the-application)
6. [Project Structure](#project-structure)
7. [AI Pipeline](#ai-pipeline)
8. [Ethical Considerations](#ethical-considerations)
9. [Research Compliance](#research-compliance)
10. [Limitations](#limitations)
11. [Future Improvements](#future-improvements)
12. [References](#references)

---

## Overview

MindfulChat is an AI-powered mental health support chatbot designed to provide empathetic conversations and emotional support. Built with Flask and Hugging Face Transformers, it offers a safe space for users to express their feelings while ensuring appropriate safeguards for crisis situations.

**Important Disclaimer:** This chatbot is NOT a replacement for professional mental health services. It cannot provide medical advice, diagnosis, or treatment.

---

## Features

### Core Features
- **Empathetic AI Responses**: Uses Flan-T5 for generating contextually appropriate, supportive responses
- **Emotion Detection**: Real-time classification of user emotions using DistilRoBERTa
- **Crisis Detection**: Dual-layer system using keyword matching and emotion confidence thresholds
- **Emergency Resources**: Automatic provision of crisis hotlines (UK: 116 123, US: 988)
- **Session Memory**: Maintains context of last 5 message exchanges

### User Interface
- **Modern Chat Interface**: Clean, responsive design with calming color scheme
- **Severity Slider**: 0-10 scale for users to self-report their current state
- **PHQ-9 Questionnaire**: Validated depression screening tool
- **Statistics Dashboard**: Aggregate usage metrics for evaluation

### Safety Features
- **AI Watermarking**: All responses clearly marked as AI-generated
- **Safety Disclaimers**: Visible reminders about AI limitations
- **Content Filtering**: Response filtering to prevent harmful outputs
- **Privacy Protection**: No persistent personal data storage

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend (Browser)                       │
├─────────────────────────────────────────────────────────────────┤
│  index.html  │  phq9.html  │  evaluation.html  │  style.css    │
│              │             │                    │  script.js    │
└──────────────────────────────┬──────────────────────────────────┘
                               │ Fetch API (JSON)
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Flask Backend (app.py)                      │
├─────────────────────────────────────────────────────────────────┤
│  Routes:                     │  AI Pipeline:                     │
│  - / (chat interface)        │  - Crisis Detection               │
│  - /phq9 (questionnaire)     │  - Emotion Classification         │
│  - /evaluation (stats)       │  - Response Generation            │
│  - /api/chat (API endpoint)  │  - Safety Filtering               │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Hugging Face Models                         │
├─────────────────────────────────────────────────────────────────┤
│  Emotion Detection:           │  Response Generation:            │
│  j-hartmann/emotion-english-  │  google/flan-t5-base             │
│  distilroberta-base           │                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package installer)
- 4GB+ RAM recommended
- Internet connection (for initial model download)

### Step-by-Step Installation

1. **Clone or download the project:**
```bash
cd path/to/project
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Initial model download:**
The first run will automatically download the required AI models (~1.5GB). This is a one-time process.

---

## Running the Application

### Development Mode
```bash
python app.py
```

The server will start at `http://localhost:5000`

### Production Mode (Windows)
```bash
pip install waitress
waitress-serve --host=0.0.0.0 --port=5000 app:app
```

### Production Mode (Linux)
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

---

## Project Structure

```
mental-health-chatbot/
│
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This documentation
│
├── templates/
│   ├── index.html        # Main chat interface
│   ├── phq9.html         # PHQ-9 questionnaire
│   └── evaluation.html   # Statistics dashboard
│
├── static/
│   ├── style.css         # Stylesheet
│   └── script.js         # Frontend JavaScript
│
└── data/                  # (Optional) CSV data files
    └── *.csv
```

---

## AI Pipeline

The chatbot implements a multi-stage AI pipeline:

```
User Input
    │
    ▼
┌──────────────────────┐
│  Crisis Detection    │ ─── Keyword matching (suicide, self-harm, etc.)
│  (Layer 1: Keywords) │     If detected → Provide emergency resources
└──────────────────────┘
    │
    ▼
┌──────────────────────┐
│ Emotion Classification│ ─── j-hartmann/emotion-english-distilroberta-base
│  (7 emotion classes) │     anger, disgust, fear, joy, neutral, sadness, surprise
└──────────────────────┘
    │
    ▼
┌──────────────────────┐
│  Crisis Detection    │ ─── High confidence (>70%) negative emotions
│  (Layer 2: Emotion)  │     If detected → Provide emergency resources
└──────────────────────┘
    │
    ▼
┌──────────────────────┐
│ Response Generation  │ ─── google/flan-t5-base
│  (Contextual reply)  │     Considers emotion, severity, conversation history
└──────────────────────┘
    │
    ▼
┌──────────────────────┐
│   Safety Filter      │ ─── Remove diagnostic language
│                      │     Add AI watermark
└──────────────────────┘
    │
    ▼
Final Response
```

---

## Ethical Considerations

### Design Principles
1. **Non-maleficence**: The chatbot is designed to do no harm
2. **Transparency**: All AI-generated content is clearly labeled
3. **User Autonomy**: Users are always directed to professional help
4. **Privacy**: Minimal data collection, session-only storage

### Safety Measures
- Crisis keywords trigger immediate resource provision
- No diagnostic or prescriptive language
- Clear disclaimers on every page
- Emergency resources always visible

### Limitations Acknowledged
- Cannot replace human therapists
- May not understand complex emotional nuances
- Limited to English language
- Dependent on AI model capabilities

---

## Research Compliance

### GDPR Considerations
- No persistent personal data storage
- Session data cleared on browser close
- Aggregate statistics only (non-identifiable)
- Clear privacy notice provided

### Ethical AI Guidelines
- Transparent about AI nature
- No manipulation or dark patterns
- Accessible design principles
- Regular monitoring recommended

### Data Collection
The system collects only aggregate, anonymized statistics:
- Total chat count
- Emotion distribution
- Crisis detection rate
- Severity level distribution

No message content or personal identifiers are stored permanently.

---

## Limitations

1. **Language**: English only
2. **Cultural Sensitivity**: Models trained primarily on Western data
3. **Real-time Support**: Cannot provide immediate crisis intervention
4. **Diagnostic Capability**: Cannot diagnose mental health conditions
5. **Model Accuracy**: Emotion detection ~93% accuracy (model-dependent)
6. **Internet Required**: Initial model download requires internet

---

## Future Improvements

- [ ] Multi-language support
- [ ] Voice interaction capability
- [ ] Integration with professional services
- [ ] Mobile application
- [ ] Offline mode support
- [ ] Enhanced cultural sensitivity
- [ ] Integration with wearables for context
- [ ] Therapist dashboard for supervision

---

## References

### AI Models
1. Hartmann, J. (2022). Emotion English DistilRoBERTa-base. Hugging Face.
   https://huggingface.co/j-hartmann/emotion-english-distilroberta-base

2. Google (2022). Flan-T5-Base. Hugging Face.
   https://huggingface.co/google/flan-t5-base

### PHQ-9
3. Kroenke, K., Spitzer, R. L., & Williams, J. B. (2001). The PHQ-9: validity of a brief depression severity measure. Journal of general internal medicine, 16(9), 606-613.

### Mental Health Resources
4. Samaritans: https://www.samaritans.org
5. 988 Suicide & Crisis Lifeline: https://988lifeline.org
6. IASP Crisis Centres: https://www.iasp.info/resources/Crisis_Centres/

---

## License

This project is developed for educational and research purposes.

---

## Disclaimer

**This chatbot is an AI-powered support tool and NOT a replacement for professional mental health services. If you are experiencing a mental health crisis, please contact a qualified mental health professional or emergency services immediately.**

UK: Samaritans - 116 123 (24/7)
US: 988 Suicide & Crisis Lifeline (24/7)

---

*Developed with care for mental health awareness and support.*
