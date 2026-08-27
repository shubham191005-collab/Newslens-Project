import sys
sys.path.append('D:/Demo/SDE/newslens')

from transformers import pipeline

print("⏳ Loading sentiment model...")
# sentiment_analyzer = pipeline(
#     "text-classification",
#     model="ProsusAI/finbert",
#     tokenizer="ProsusAI/finbert"
# )
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)
print("✅ Sentiment model loaded")

# FinBERT outputs these exact labels
SENTIMENT_MAP = {
    "positive": "positive",
    "negative": "negative",
    "neutral":  "neutral"
}

def analyze_sentiment(title: str, description: str = "") -> tuple:
    """
    Takes article title + description
    Returns (sentiment_label, confidence_score)
    
    Example:
    Input:  "Markets crash amid recession fears"
    Output: ("negative", 0.91)
    """
    text = title
    if description:
        text = f"{title}. {description[:200]}"
    
    # FinBERT has a max token limit — truncate if too long
    if len(text) > 512:
        text = text[:512]
    
    try:
        result = sentiment_analyzer(text)[0]
        
        # result looks like:
        # {'label': 'negative', 'score': 0.91}
        
        label = SENTIMENT_MAP.get(result['label'].lower(), 'neutral')
        score = round(result['score'], 4)
        
        return label, score
    
    except Exception as e:
        print(f"  ❌ Sentiment error: {e}")
        return "neutral", 0.0


# Test it directly
if __name__ == "__main__":
    test_articles = [
        "Apple stock surges to all time record high",
        "Markets crash amid growing recession fears",
        "Federal Reserve holds interest rates steady",
        "Tesla reports massive losses in quarterly earnings",
        "Scientists make breakthrough discovery in cancer treatment"
    ]
    
    print("\n🧪 Testing sentiment analyzer:\n")
    for title in test_articles:
        sentiment, confidence = analyze_sentiment(title)
        
        # Visual indicator
        emoji = "🟢" if sentiment == "positive" else "🔴" if sentiment == "negative" else "⚪"
        
        print(f"  {emoji} {sentiment.upper()} ({confidence})")
        print(f"     {title}")
        print()