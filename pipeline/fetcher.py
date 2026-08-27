import sys
sys.path.append('D:/Demo/SDE/newslens')

from newsapi import NewsApiClient
from database.connection import SessionLocal
from database.models import Article
from config.settings import NEWS_API_KEY
from datetime import datetime

newsapi = NewsApiClient(api_key=NEWS_API_KEY)

TOPICS = [
    "artificial intelligence",
    "climate change",
    "stock market",
    "sports",
    "geopolitics"
]

def fetch_and_store(query: str, page_size: int = 20):
    db = SessionLocal()
    stored = 0
    skipped = 0

    try:
        response = newsapi.get_everything(
            q=query,
            language='en',
            sort_by='publishedAt',
            page_size=page_size
        )

        for item in response['articles']:
            if not item['url'] or not item['title']:
                continue

            exists = db.query(Article).filter_by(url=item['url']).first()
            if exists:
                skipped += 1
                continue

            pub_date = None
            if item.get('publishedAt'):
                pub_date = datetime.fromisoformat(
                    item['publishedAt'].replace('Z', '+00:00'))

            article = Article(
                title        = item['title'] or "",
                description  = item['description'] or "",
                content      = item['content'] or "",
                url          = item['url'],
                source_name  = item['source']['name'],
                author       = item.get('author'),
                published_at = pub_date,
                word_count   = len((item['content'] or "").split()),
                has_image    = item.get('urlToImage') is not None,
                hour_published = pub_date.hour if pub_date else 0
            )
            db.add(article)
            stored += 1

        db.commit()
        print(f"  ✅ '{query}' → Stored: {stored} | Skipped: {skipped}")

    except Exception as e:
        print(f"  ❌ Error: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    print("🚀 Starting pipeline...\n")
    for topic in TOPICS:
        print(f"📰 Fetching: {topic}")
        fetch_and_store(topic)
    print("\n🎉 Pipeline complete!")