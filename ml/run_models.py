import sys
sys.path.append('D:/Demo/SDE/newslens')

import wandb
from database.connection import SessionLocal
from database.models import Article
from ml.classifier import classify_topic
from ml.sentiment import analyze_sentiment

def process_unclassified_articles():
    db = SessionLocal()

    unprocessed = db.query(Article).filter(
        Article.topic == None
    ).all()

    total = len(unprocessed)

    if total == 0:
        print("✅ All articles already processed")
        db.close()
        return

    print(f"📊 Found {total} unprocessed articles")
    print("🤖 Running models...\n")

    # Initialize W&B run
    wandb.init(
        project="newslens",
        name="bert-bart-classification-2",
        config={
            "sentiment_model": "ProsusAI/finbert",
            "topic_model":     "facebook/bart-large-mnli",
            "articles_total":  total,
            "confidence_threshold": 0.5
        }
    )

    high_confidence   = 0
    topic_counts      = {}
    sentiment_counts  = {"positive": 0, "negative": 0, "neutral": 0}
    confidence_scores = []

    for i, article in enumerate(unprocessed):
        print(f"[{i+1}/{total}] {article.title[:70]}")

        topic, topic_conf = classify_topic(
            article.title,
            article.description or ""
        )
        sentiment, sent_conf = analyze_sentiment(
            article.title,
            article.description or ""
        )

        # Save to DB
        article.topic             = topic
        article.topic_confidence  = topic_conf
        article.sentiment         = sentiment
        article.sentiment_score   = sent_conf

        # Track metrics
        if topic_conf > 0.5:
            high_confidence += 1

        topic_counts[topic] = topic_counts.get(topic, 0) + 1
        sentiment_counts[sentiment] += 1
        confidence_scores.append(topic_conf)

        emoji = "🟢" if sentiment == "positive" else "🔴" if sentiment == "negative" else "⚪"
        print(f"       Topic: {topic} ({topic_conf}) | {emoji} {sentiment} ({sent_conf})")

        # Log each article as a W&B step
        wandb.log({
            "article_index":       i + 1,
            "topic_confidence":    topic_conf,
            "sentiment_confidence": sent_conf,
            "high_confidence_so_far": high_confidence
        })

        if (i + 1) % 10 == 0:
            db.commit()
            print(f"\n  💾 Saved {i+1} articles\n")

    db.commit()
    db.close()

    # Log final summary metrics
    avg_confidence = sum(confidence_scores) / len(confidence_scores)

    wandb.log({
        "final/total_processed":        total,
        "final/high_confidence_count":  high_confidence,
        "final/high_confidence_ratio":  round(high_confidence / total, 3),
        "final/avg_topic_confidence":   round(avg_confidence, 3),
        "final/positive_articles":      sentiment_counts["positive"],
        "final/negative_articles":      sentiment_counts["negative"],
        "final/neutral_articles":       sentiment_counts["neutral"],
    })

    # Log topic distribution as a table
    wandb.log({
        "topic_distribution": wandb.Table(
            columns=["topic", "count"],
            data=[[t, c] for t, c in topic_counts.items()]
        )
    })

    # Log sentiment distribution as bar chart
    wandb.log({
        "sentiment_distribution": wandb.Table(
            columns=["sentiment", "count"],
            data=[[s, c] for s, c in sentiment_counts.items()]
        )
    })

    print(f"\n🎉 Done! Processed {total} articles")
    print(f"📈 High confidence: {high_confidence}/{total}")
    print(f"📊 Avg confidence:  {round(avg_confidence, 3)}")
    print(f"🌐 View dashboard:  https://wandb.ai")

    wandb.finish()

if __name__ == "__main__":
    process_unclassified_articles()