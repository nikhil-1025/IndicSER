# function that combines the transcribed text, predicted emotion, and confident score to decide call routing
def route_customer_call(transcript: str, emotion: str, confidence: float):
    # convert transcript to lower, because keyword matching is case-sensitive
    transcript = transcript.lower()

    # list of high_risk customer support trigger words that require special handling
    urgent_keywords = ['refund', 'cancel', 'complaint', 'manager', 'fraud', 'broken', 'delay']

    # Rule 1: if the speaker sounds angry AND the model is at least 60% confidence, escalate immediately
    if(emotion == "angry" and confidence >= 0.6):
        return {
            "priority": "CRITICAL (P1)",
            "action": "ESCALATE_TO_SENIOR_AGENT",
            "reason": f"High vical anger detected ({confidence*100:.1f}% confidence)."
        }

    # Rule 2: if any urgent keyword appears in the transcript OR the speaker sounds sad, route to retention
    elif(any(word in transcript for word in urgent_keywords) or emotion == "sad"):
        return {
            "priority": "HIGH (P2)",
            "action": "ROUTE_TO_RETENTION_SPECIALIST",
            "reason": "Distressed tone or escalation keyword detected in speech"
        }

    # Rule 3: if the speaker sounds happy, handle via automated bot asn trigger a feedback survey
    elif(emotion == "happy"):
        return {
            "priority": "NORMAL (P4)",
            "action": "AUTOMATED_BOT_AND_SURVEY",
            "reason": "Positive customer sentiment detected."
        }

    # Rule 4: for neutral tones without trigger urgent keywords, route to the standard virtual assistant
    else:
        return {
            "priority": "STANDARD (P3)",
            "action": "STANDARD_SELF_SERVICE_BOT",
            "reason": "Neutral inquiry routed to standard virtual assistant."
        }