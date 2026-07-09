from django.shortcuts import render
import numpy
import pickle
import string
import math
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from utils import text_process
from manage import importPipelines


# Common spam indicators
SPAM_KEYWORDS = {
    'click', 'verify', 'confirm', 'urgent', 'act', 'call', 'now', 'limited', 'offer', 'win',
    'free', 'claim', 'reward', 'prize', 'link', 'update', 'alert', 'approve', 'bank',
    'account', 'password', 'credit', 'card', 'payment', 'charge', 'confirm', 'code',
    'validation', 'suspicious', 'http', 'www', 'com', 'loan', 'guaranteed', 'apply'
}


# Create your views here.
def home(request):
    if request.method == 'POST':
        message = request.POST.get('message')
        message_cp = message
        processed_message = text_process([message])
        formatted_message = [' '.join(processed_message)]
        result_data = predict(formatted_message, processed_message)
        return render(request, 'home.html', {**result_data, 'original_message': message_cp})

    return render(request, 'home.html')


def get_spam_indicators(processed_words):
    """Extract spam indicators from the processed message"""
    indicators = []
    for word in processed_words:
        if word.lower() in SPAM_KEYWORDS:
            indicators.append(word)
    return list(set(indicators))  # Remove duplicates


def predict(message, processed_words):
    result = " "
    explanation = ""
    confidence = 0

    pipeline, pipeline_second = importPipelines()

    test = pipeline.predict(message)
    test_prob = pipeline.predict_proba(message)
    test_second = pipeline_second.predict(message)
    test_second_prob = pipeline_second.predict_proba(message)

    value_spam = test_prob[0][1]
    value_spam_second = test_second_prob[0][1]
    value_ham = test_prob[0][0]
    value_ham_second = test_second_prob[0][0]

    if value_spam > 0.5 and value_spam_second > 0.5:
        result = 'spam'
        confidence = max(value_spam, value_spam_second)

    elif value_spam <= 0.5 and value_spam_second <= 0.5:
        result = 'ham'
        confidence = max(value_ham, value_ham_second)
    elif value_spam > 0.5 or value_spam_second > 0.5:
        value = math.fabs(test_second_prob[0][1] - test_prob[0][1])

        if max(value_spam, value_spam_second) + 0.1 > max(value_ham, value_ham_second):
            confidence = max(value_spam, value_spam_second)
            result = 'spam'
        else:
            result = 'ham'
            confidence = max(value_ham, value_ham_second)
    else:
        result = 'ham'
        confidence = max(value_ham, value_ham_second)

    confidence_percentage = round(confidence, 3) * 100

    # Generate explanation based on result
    spam_indicators = get_spam_indicators(processed_words)
    
    if result == 'spam':
        if spam_indicators:
            explanation = f"This message contains common spam indicators: {', '.join(spam_indicators[:3])}. The model detected patterns commonly found in spam messages."
        else:
            explanation = "This message has characteristics similar to known spam patterns based on word distribution and structure."
    else:
        if spam_indicators:
            explanation = f"Despite containing some words like {', '.join(spam_indicators[:2])}, the overall message structure and context indicate this is a legitimate message."
        else:
            explanation = "This message matches patterns typical of legitimate communications based on its structure and word usage."

    # Friendly result message
    if result == 'spam':
        if confidence_percentage > 80:
            result_message = 'Very likely spam'
        else:
            result_message = 'Likely spam'
    else:
        if confidence_percentage > 80:
            result_message = 'Very likely legitimate'
        else:
            result_message = 'Likely legitimate'

    return {
        'result': result_message,
        'result_class': result,
        'accuracy': confidence_percentage,
        'explanation': explanation,
        'spam_indicators': spam_indicators[:5]
    }
