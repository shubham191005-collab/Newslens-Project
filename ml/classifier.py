import sys
sys.path.append('D:/Demo/SDE/newslens')

from transformers import pipeline

# Load model once — loading is slow, we don't want to reload every article
print("⏳ Loading topic classifier model...")
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)
print("✅ Topic classifier loaded")

# These are our 5 topic categories
TOPICS = [
    "technology and artificial intelligence",
    "business and stock markets",
    "sports and athletics",
    "politics and geopolitics",
    "science and environment"
]

def classify_topic(title: str, description: str = "") -> tuple:
    """
    Takes article title + description
    Returns (topic_label, confidence_score)
    
    Example:
    Input:  "Ronaldo scores hat trick against Barcelona"
    Output: ("sports and athletics", 0.97)
    """
    # Combine title and description for better accuracy
    text = title
    if description:
        text = f"{title}. {description[:200]}"  # limit description length
    
    try:
        result = classifier(text, TOPICS)
        
        # result looks like:
        # {
        #   'labels': ['sports and athletics', 'technology...', ...],
        #   'scores': [0.97, 0.01, ...]
        # }
        
        top_label = result['labels'][0]      # highest scoring topic
        top_score = result['scores'][0]      # confidence score
        
        # Clean up label — remove the "and ..." part for storage
        clean_label = top_label.split(" and ")[0]
        
        return clean_label, round(top_score, 4)
    
    except Exception as e:
        print(f"  ❌ Classification error: {e}")
        return "unknown", 0.0


# Test it directly
if __name__ == "__main__":
    test_articles = [
        "OpenAI releases GPT-5 with remarkable reasoning capabilities",
        "Ronaldo scores hat trick in Champions League final",
        "Federal Reserve raises interest rates amid inflation concerns",
        "Climate change causing unprecedented glacier melt in Antarctica",
        "Biden signs new executive order on immigration policy"
    ]
    
    print("\n🧪 Testing classifier:\n")
    for title in test_articles:
        topic, confidence = classify_topic(title)
        print(f"  Title:      {title[:60]}")
        print(f"  Topic:      {topic}")
        print(f"  Confidence: {confidence}")
        print()