import sys
sys.path.append('D:/Demo/SDE/newslens')

from elasticsearch import Elasticsearch
from database.connection import SessionLocal
from database.models import Article

# Connect to Elasticsearch
es = Elasticsearch("http://localhost:9200")

INDEX_NAME = "newslens_articles"

def create_index():
    """
    Creates the Elasticsearch index with proper mapping
    Mapping = tells ES what type each field is
    Like CREATE TABLE in SQL
    """
    if es.indices.exists(index=INDEX_NAME):
        print(f"Index '{INDEX_NAME}' already exists")
        return

    mapping = {
        "mappings": {
            "properties": {
                "article_id":   {"type": "integer"},
                "title":        {"type": "text",    "analyzer": "english"},
                "description":  {"type": "text",    "analyzer": "english"},
                "content":      {"type": "text",    "analyzer": "english"},
                "source_name":  {"type": "keyword"},
                "topic":        {"type": "keyword"},
                "sentiment":    {"type": "keyword"},
                "published_at": {"type": "date"},
                "topic_confidence":  {"type": "float"},
                "sentiment_score":   {"type": "float"}
            }
        },
        "settings": {
            "number_of_shards":   1,
            "number_of_replicas": 0
        }
    }

    es.indices.create(index=INDEX_NAME, body=mapping)
    print(f"✅ Index '{INDEX_NAME}' created")


def index_articles():
    """
    Fetches all articles from PostgreSQL
    and indexes them into Elasticsearch
    """
    db = SessionLocal()
    articles = db.query(Article).filter(
        Article.topic != None  # only labelled articles
    ).all()
    db.close()

    print(f"📰 Indexing {len(articles)} articles...")

    for article in articles:
        doc = {
            "article_id":        article.id,
            "title":             article.title,
            "description":       article.description or "",
            "content":           article.content or "",
            "source_name":       article.source_name,
            "topic":             article.topic,
            "sentiment":         article.sentiment,
            "published_at":      article.published_at,
            "topic_confidence":  article.topic_confidence,
            "sentiment_score":   article.sentiment_score
        }

        es.index(
            index=INDEX_NAME,
            id=article.id,     # use DB id as ES id — avoids duplicates
            document=doc
        )

    print(f"✅ Indexed {len(articles)} articles successfully")


def search_articles(query: str, topic: str = None,
                   sentiment: str = None, size: int = 10):
    """
    Main search function
    query    = user's search text
    topic    = optional filter by topic
    sentiment = optional filter by sentiment
    size     = number of results to return
    """
    # Build the search query
    search_body = {
        "query": {
            "bool": {
                # must = text search across title, description, content
                "must": [
                    {
                        "multi_match": {
                            "query":  query,
                            "fields": ["title^3",       # title 3x more important
                                      "description^2",  # description 2x
                                      "content"],       # content normal weight
                            "fuzziness": "AUTO"         # handles typos
                        }
                    }
                ],
                # filter = optional exact filters (don't affect score)
                "filter": []
            }
        },
        "highlight": {
            "fields": {
                "title":       {},
                "description": {}
            }
        },
        "_source": ["article_id", "title", "source_name",
                   "topic", "sentiment", "published_at",
                   "topic_confidence"]
    }

    # Add topic filter if specified
    if topic:
        search_body["query"]["bool"]["filter"].append(
            {"term": {"topic": topic}}
        )

    # Add sentiment filter if specified
    if sentiment:
        search_body["query"]["bool"]["filter"].append(
            {"term": {"sentiment": sentiment}}
        )

    result = es.search(index=INDEX_NAME, body=search_body, size=size)

    # Format results nicely
    hits = []
    for hit in result["hits"]["hits"]:
        source = hit["_source"]
        hits.append({
            "score":       round(hit["_score"], 3),
            "title":       source["title"],
            "source":      source["source_name"],
            "topic":       source["topic"],
            "sentiment":   source["sentiment"],
            "published_at": source["published_at"],
            "highlight":   hit.get("highlight", {})
        })

    return {
        "total":   result["hits"]["total"]["value"],
        "results": hits
    }


if __name__ == "__main__":
    # Run this file directly to set up and test
    print("🔧 Setting up Elasticsearch...\n")

    # 1. Create index
    create_index()

    # 2. Index all articles from PostgreSQL
    index_articles()

    # 3. Test searches
    print("\n🔍 Test Search 1: 'artificial intelligence'\n")
    results = search_articles("artificial intelligence")
    print(f"Found {results['total']} articles:")
    for r in results["results"][:5]:
        print(f"  [{r['score']}] {r['title'][:70]}")
        print(f"           Topic: {r['topic']} | Sentiment: {r['sentiment']}")

    print("\n🔍 Test Search 2: 'market economy' — filter: business + negative\n")
    results = search_articles("market economy",
                             topic="business",
                             sentiment="negative")
    print(f"Found {results['total']} articles:")
    for r in results["results"][:5]:
        print(f"  [{r['score']}] {r['title'][:70]}")

    print("\n🔍 Test Search 3: Typo test — 'artifical inteligence'\n")
    results = search_articles("artifical inteligence")
    print(f"Found {results['total']} articles (typo handled):")
    for r in results["results"][:3]:
        print(f"  [{r['score']}] {r['title'][:70]}")