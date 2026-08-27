import sys
sys.path.append('D:/Demo/SDE/newslens')

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pickle
import os

from database.connection import SessionLocal
from database.models import Article, User, UserInteraction
from ml.recommender import (build_content_matrix,
                            build_user_item_matrix,
                            hybrid_recommend)
from pipeline.fetcher import fetch_and_store, TOPICS

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="NewsLens API",
    description="AI-powered news intelligence platform",
    version="1.0.0"
)

# Allow React frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ─────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "NewsLens API is running",
        "version": "1.0.0",
        "endpoints": [
            "/articles",
            "/articles/search",
            "/recommend/{user_id}",
            "/stats",
            "/users",
            "/fetch-news",
        ]
    }

@app.get("/health")
def health():
    db = SessionLocal()
    article_count = db.query(Article).count()
    db.close()
    return {
        "status":        "healthy",
        "articles_in_db": article_count
    }

# ─────────────────────────────────────────────
# Articles
# ─────────────────────────────────────────────

@app.get("/articles")
def get_articles(
    topic:     Optional[str] = Query(None,
                description="Filter by topic: technology/sports/business/science/politics"),
    sentiment: Optional[str] = Query(None,
                description="Filter by sentiment: positive/negative/neutral"),
    min_confidence: float    = Query(0.0,
                description="Minimum topic confidence score"),
    limit:     int           = Query(20,  description="Max articles to return"),
    offset:    int           = Query(0,   description="Pagination offset")
):
    """
    Fetch articles with optional filters.
    Used by React dashboard to populate news feed.
    """
    db = SessionLocal()

    query = db.query(Article).filter(Article.topic != None)

    if topic:
        query = query.filter(Article.topic == topic)
    if sentiment:
        query = query.filter(Article.sentiment == sentiment)
    if min_confidence > 0:
        query = query.filter(
            Article.topic_confidence >= min_confidence)

    total   = query.count()
    articles = query.order_by(
        Article.published_at.desc()
    ).offset(offset).limit(limit).all()

    db.close()

    return {
        "total":   total,
        "offset":  offset,
        "limit":   limit,
        "articles": [
            {
                "id":               a.id,
                "title":            a.title,
                "description":      a.description,
                "url":              a.url,
                "source_name":      a.source_name,
                "topic":            a.topic,
                "topic_confidence": round(a.topic_confidence or 0, 3),
                "sentiment":        a.sentiment,
                "sentiment_score":  round(a.sentiment_score or 0, 3),
                "word_count":       a.word_count,
                "has_image":        a.has_image,
                "hour_published":   a.hour_published,
                "published_at":     str(a.published_at)
            }
            for a in articles
        ]
    }


@app.get("/articles/search")
def search_articles(
    q:         str           = Query(..., description="Search query"),
    topic:     Optional[str] = Query(None),
    sentiment: Optional[str] = Query(None),
    limit:     int           = Query(10)
):
    """
    Simple keyword search using SQL ILIKE.
    (Elasticsearch would replace this in production)
    """
    db = SessionLocal()

    query = db.query(Article).filter(
        Article.topic != None,
        Article.title.ilike(f"%{q}%") |
        Article.description.ilike(f"%{q}%")
    )

    if topic:
        query = query.filter(Article.topic == topic)
    if sentiment:
        query = query.filter(Article.sentiment == sentiment)

    articles = query.limit(limit).all()
    db.close()

    if not articles:
        return {"total": 0, "query": q, "articles": []}

    return {
        "total":    len(articles),
        "query":    q,
        "articles": [
            {
                "id":          a.id,
                "title":       a.title,
                "description": a.description,
                "url":         a.url,
                "source":      a.source_name,
                "topic":       a.topic,
                "sentiment":   a.sentiment,
            }
            for a in articles
        ]
    }


@app.get("/articles/{article_id}")
def get_article(article_id: int):
    """Get a single article by ID"""
    db      = SessionLocal()
    article = db.query(Article).filter(
        Article.id == article_id).first()
    db.close()

    if not article:
        raise HTTPException(
            status_code=404,
            detail=f"Article {article_id} not found")

    return {
        "id":               article.id,
        "title":            article.title,
        "description":      article.description,
        "content":          article.content,
        "url":              article.url,
        "source_name":      article.source_name,
        "topic":            article.topic,
        "topic_confidence": article.topic_confidence,
        "sentiment":        article.sentiment,
        "sentiment_score":  article.sentiment_score,
        "word_count":       article.word_count,
        "published_at":     str(article.published_at)
    }

# ─────────────────────────────────────────────
# Recommendations
# ─────────────────────────────────────────────

@app.get("/recommend/{user_id}")
def get_recommendations(
    user_id:        int,
    last_article_id: Optional[int] = Query(None),
    n:              int            = Query(5),
    content_weight: float          = Query(0.6),
    collab_weight:  float          = Query(0.4)
):
    """
    Get hybrid recommendations for a user.
    Combines content-based + collaborative filtering.
    Optionally reranks with XGBoost CTR model.
    """
    db   = SessionLocal()
    user = db.query(User).filter(User.id == user_id).first()

    if not user:
        db.close()
        raise HTTPException(
            status_code=404,
            detail=f"User {user_id} not found")

    # Get last read article if not provided
    if not last_article_id:
        last_interaction = db.query(UserInteraction).filter(
            UserInteraction.user_id == user_id,
            UserInteraction.clicked == True
        ).order_by(UserInteraction.timestamp.desc()).first()

        if last_interaction:
            last_article_id = last_interaction.article_id
        else:
            # Fallback — use first article
            first = db.query(Article).filter(
                Article.topic != None).first()
            last_article_id = first.id if first else None

    db.close()

    if not last_article_id:
        raise HTTPException(
            status_code=400,
            detail="No articles found to base recommendations on")

    # Get hybrid recommendations
    recommendations = hybrid_recommend(
        user_id=user_id,
        last_read_article_id=last_article_id,
        n=n,
        content_weight=content_weight,
        collab_weight=collab_weight
    )

    # Try XGBoost reranking
    model_path = "D:/Demo/SDE/newslens/ml/ctr_model.pkl"
    ctr_applied = False

    if os.path.exists(model_path):
        try:
            db = SessionLocal()
            users    = db.query(User).all()
            articles = db.query(Article).all()
            interactions = db.query(UserInteraction).filter(
                UserInteraction.user_id == user_id).all()
            db.close()

            user_map    = {u.id: u for u in users}
            article_map = {a.id: a for a in articles}

            u_interactions = interactions
            user_stats = {}
            if u_interactions:
                import numpy as np
                user_stats[user_id] = {
                    "total_reads":    len(u_interactions),
                    "avg_read_time":  float(np.mean(
                        [i.read_time for i in u_interactions])),
                    "like_rate":      sum(1 for i in u_interactions
                                        if i.liked) / len(u_interactions),
                }

            from ml.ctr_model import rerank_recommendations
            recommendations = rerank_recommendations(
                user_id, recommendations,
                user_map, article_map, user_stats)
            ctr_applied = True

        except Exception as e:
            print(f"CTR reranking failed: {e}")

    return {
        "user_id":          user_id,
        "based_on_article": last_article_id,
        "ctr_reranking":    ctr_applied,
        "recommendations":  recommendations
    }


# ─────────────────────────────────────────────
# Stats — for dashboard
# ─────────────────────────────────────────────

@app.get("/stats")
def get_stats():
    """
    Dashboard statistics — topic distribution,
    sentiment breakdown, article counts
    """
    db = SessionLocal()

    total_articles = db.query(Article).count()
    labelled       = db.query(Article).filter(
        Article.topic != None).count()

    # Topic distribution
    from sqlalchemy import func
    topic_dist = db.query(
        Article.topic,
        func.count(Article.id).label("count")
    ).filter(Article.topic != None)\
     .group_by(Article.topic)\
     .all()

    # Sentiment distribution
    sent_dist = db.query(
        Article.sentiment,
        func.count(Article.id).label("count")
    ).filter(Article.sentiment != None)\
     .group_by(Article.sentiment)\
     .all()

    # Average confidence
    avg_conf = db.query(
        func.avg(Article.topic_confidence)
    ).scalar()

    # User stats
    total_users        = db.query(User).count()
    total_interactions = db.query(UserInteraction).count()

    db.close()

    return {
        "articles": {
            "total":           total_articles,
            "labelled":        labelled,
            "avg_confidence":  round(float(avg_conf or 0), 3)
        },
        "topic_distribution": {
            t: c for t, c in topic_dist
        },
        "sentiment_distribution": {
            s: c for s, c in sent_dist
        },
        "users": {
            "total":        total_users,
            "interactions": total_interactions
        }
    }


# ─────────────────────────────────────────────
# Users
# ─────────────────────────────────────────────

@app.get("/users")
def get_users():
    db    = SessionLocal()
    users = db.query(User).all()
    db.close()

    return {
        "total": len(users),
        "users": [
            {
                "id":               u.id,
                "username":         u.username,
                "preferred_topics": u.preferred_topics,
                "created_at":       str(u.created_at)
            }
            for u in users
        ]
    }


@app.get("/users/{user_id}/history")
def get_user_history(user_id: int, limit: int = Query(10)):
    """Get a user's reading history"""
    db = SessionLocal()

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        db.close()
        raise HTTPException(status_code=404,
                           detail="User not found")

    interactions = db.query(UserInteraction).filter(
        UserInteraction.user_id == user_id,
        UserInteraction.clicked == True
    ).order_by(UserInteraction.timestamp.desc())\
     .limit(limit).all()

    article_ids = [i.article_id for i in interactions]
    articles    = db.query(Article).filter(
        Article.id.in_(article_ids)).all()
    article_map = {a.id: a for a in articles}

    db.close()

    return {
        "user_id":  user_id,
        "username": user.username,
        "history":  [
            {
                "article_id": i.article_id,
                "title":      article_map.get(
                              i.article_id, Article()).title,
                "topic":      article_map.get(
                              i.article_id, Article()).topic,
                "read_time":  i.read_time,
                "liked":      i.liked,
                "timestamp":  str(i.timestamp)
            }
            for i in interactions
            if i.article_id in article_map
        ]
    }


# ─────────────────────────────────────────────
# Pipeline triggers
# ─────────────────────────────────────────────

@app.post("/fetch-news")
def trigger_fetch(topics: Optional[List[str]] = None):
    """
    Trigger NewsAPI fetch for given topics.
    If no topics provided, fetches all default topics.
    """
    topics_to_fetch = topics or TOPICS
    results = {}

    for topic in topics_to_fetch:
        try:
            fetch_and_store(topic)
            results[topic] = "success"
        except Exception as e:
            results[topic] = f"error: {str(e)}"

    db = SessionLocal()
    total = db.query(Article).count()
    db.close()

    return {
        "status":         "complete",
        "topics_fetched": results,
        "total_articles": total
    }