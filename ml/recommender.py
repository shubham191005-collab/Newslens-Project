import sys
sys.path.append('D:/Demo/SDE/newslens')

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from database.connection import SessionLocal
from database.models import Article, User, UserInteraction

# ─────────────────────────────────────────────
# PART A — CONTENT BASED FILTERING
# ─────────────────────────────────────────────

def build_content_matrix():
    """
    Builds TF-IDF matrix for all articles
    Each article → vector of TF-IDF scores

    TF-IDF = Term Frequency × Inverse Document Frequency
    Words that appear often in one article but rarely
    across all articles get high scores
    """
    db = SessionLocal()
    articles = db.query(Article).filter(
        Article.topic != None
    ).all()
    db.close()

    if not articles:
        return None, None

    # Combine title + description + topic as text features
    texts = []
    for a in articles:
        text = f"{a.title} {a.description or ''} {a.topic or ''}"
        texts.append(text)

    # Build TF-IDF matrix
    # max_features=500 → use top 500 most important words
    # stop_words='english' → ignore "the", "is", "and" etc.
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words='english',
        ngram_range=(1, 2)  # single words AND two-word phrases
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    print(f"✅ TF-IDF matrix: {tfidf_matrix.shape}")
    # Shape = (num_articles, 500)
    # Each row = one article as a 500-dimensional vector

    return articles, tfidf_matrix


def content_based_recommend(article_id: int,
                            articles: list,
                            tfidf_matrix,
                            n: int = 5) -> list:
    """
    Given an article ID, find n most similar articles

    Uses cosine similarity:
    similarity = cos(angle between two vectors)
    = 1.0 if identical, 0.0 if completely different
    """
    # Find index of this article in our list
    article_ids = [a.id for a in articles]

    if article_id not in article_ids:
        return []

    idx = article_ids.index(article_id)

    # Calculate cosine similarity between this article
    # and ALL other articles
    article_vector = tfidf_matrix[idx]
    similarities = cosine_similarity(article_vector, tfidf_matrix).flatten()

    # Sort by similarity — highest first
    # argsort gives indices that would sort the array
    similar_indices = similarities.argsort()[::-1]

    results = []
    for i in similar_indices:
        if i == idx:  # skip the article itself
            continue
        results.append({
            "article_id":  articles[i].id,
            "title":       articles[i].title,
            "topic":       articles[i].topic,
            "sentiment":   articles[i].sentiment,
            "score":       round(float(similarities[i]), 4),
            "method":      "content"
        })
        if len(results) >= n:
            break

    return results


# ─────────────────────────────────────────────
# PART B — COLLABORATIVE FILTERING
# ─────────────────────────────────────────────

def build_user_item_matrix():
    """
    Builds user-article interaction matrix

    Rows    = users
    Columns = articles
    Values  = engagement score (0 if not read)

    Engagement score = clicked(1) + liked(2) + read_time_normalized
    """
    db = SessionLocal()

    users        = db.query(User).all()
    articles     = db.query(Article).filter(Article.topic != None).all()
    interactions = db.query(UserInteraction).all()

    db.close()

    if not users or not articles or not interactions:
        return None, None, None

    # Create index mappings
    user_ids    = [u.id for u in users]
    article_ids = [a.id for a in articles]

    # Initialize matrix with zeros
    matrix = np.zeros((len(user_ids), len(article_ids)))

    # Fill in engagement scores
    for interaction in interactions:
        if interaction.user_id not in user_ids:
            continue
        if interaction.article_id not in article_ids:
            continue

        u_idx = user_ids.index(interaction.user_id)
        a_idx = article_ids.index(interaction.article_id)

        # Engagement score formula:
        score = 0
        if interaction.clicked:
            score += 1
        if interaction.liked:
            score += 2
        # Normalize read time to 0-1 range (max 300 seconds)
        score += min(interaction.read_time, 300) / 300

        matrix[u_idx][a_idx] = score

    print(f"✅ User-Item matrix: {matrix.shape}")
    print(f"   Sparsity: {(matrix == 0).sum() / matrix.size:.1%} zeros")

    return matrix, user_ids, article_ids


def collaborative_recommend(user_id: int,
                           matrix: np.ndarray,
                           user_ids: list,
                           article_ids: list,
                           articles: list,
                           n: int = 5) -> list:
    """
    Matrix Factorization using SVD
    (Singular Value Decomposition)

    Decomposes user-item matrix into:
    Matrix = U × Σ × V^T

    U = user factors (what each user likes)
    Σ = importance of each factor
    V = item factors (what each article is about)

    Similar users → similar rows in U
    → can predict missing interactions
    """
    if user_id not in user_ids:
        return []

    u_idx = user_ids.index(user_id)

    # Apply SVD — reduce to 10 latent factors
    # n_components = number of hidden factors to discover
    n_components = min(10, min(matrix.shape) - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)

    # U_reduced = user representations in latent space
    U_reduced = svd.fit_transform(matrix)

    # V_reduced = article representations in latent space
    V_reduced = svd.components_.T

    # Reconstruct predicted scores for this user
    user_vector   = U_reduced[u_idx]
    predicted     = user_vector @ V_reduced.T

    # Articles this user already read
    already_read = set(
        article_ids[i] for i in range(len(article_ids))
        if matrix[u_idx][i] > 0
    )

    # Sort by predicted score — highest first
    sorted_indices = predicted.argsort()[::-1]

    article_map = {a.id: a for a in articles}
    results = []

    for i in sorted_indices:
        a_id = article_ids[i]

        if a_id in already_read:
            continue  # don't recommend already read

        if a_id not in article_map:
            continue

        article = article_map[a_id]
        results.append({
            "article_id": article.id,
            "title":      article.title,
            "topic":      article.topic,
            "sentiment":  article.sentiment,
            "score":      round(float(predicted[i]), 4),
            "method":     "collaborative"
        })

        if len(results) >= n:
            break

    return results


# ─────────────────────────────────────────────
# PART C — HYBRID RECOMMENDER
# ─────────────────────────────────────────────

def hybrid_recommend(user_id: int,
                    last_read_article_id: int,
                    n: int = 5,
                    content_weight: float = 0.6,
                    collab_weight: float = 0.4) -> list:
    """
    Combines content-based and collaborative filtering

    content_weight + collab_weight should = 1.0

    Default: 60% content, 40% collaborative
    Reasoning: we have limited user data so content
    carries more weight
    """
    print(f"\n🔍 Hybrid recommendations for user {user_id}")
    print(f"   Last read article: {last_read_article_id}")
    print(f"   Weights: content={content_weight}, collab={collab_weight}\n")

    # Build both models
    articles, tfidf_matrix = build_content_matrix()
    matrix, user_ids, article_ids = build_user_item_matrix()

    if articles is None:
        print("❌ No articles found")
        return []

    # Get content-based recommendations
    content_recs = content_based_recommend(
        last_read_article_id, articles, tfidf_matrix, n=20)

    # Get collaborative recommendations
    collab_recs = []
    if matrix is not None and user_id in (user_ids or []):
        collab_recs = collaborative_recommend(
            user_id, matrix, user_ids, article_ids, articles, n=20)

    # Combine scores
    # Create score dictionaries
    content_scores = {r["article_id"]: r["score"] for r in content_recs}
    collab_scores  = {r["article_id"]: r["score"]  for r in collab_recs}

    # Normalize scores to 0-1 range
    def normalize(scores: dict) -> dict:
        if not scores:
            return {}
        max_val = max(scores.values()) or 1
        return {k: v / max_val for k, v in scores.items()}

    content_scores = normalize(content_scores)
    collab_scores  = normalize(collab_scores)

    # Get all candidate articles
    all_ids = set(content_scores.keys()) | set(collab_scores.keys())

    # Calculate hybrid scores
    hybrid_scores = {}
    for a_id in all_ids:
        c_score = content_scores.get(a_id, 0)
        f_score = collab_scores.get(a_id, 0)
        hybrid_scores[a_id] = (content_weight * c_score +
                               collab_weight  * f_score)

    # Sort by hybrid score
    sorted_ids = sorted(hybrid_scores.items(),
                       key=lambda x: x[1], reverse=True)

    # Build final results
    article_map = {a.id: a for a in articles}
    results = []

    for a_id, score in sorted_ids[:n]:
        if a_id not in article_map:
            continue

        article = article_map[a_id]
        results.append({
            "article_id":     article.id,
            "title":          article.title[:80],
            "topic":          article.topic,
            "sentiment":      article.sentiment,
            "hybrid_score":   round(score, 4),
            "content_score":  round(content_scores.get(a_id, 0), 4),
            "collab_score":   round(collab_scores.get(a_id, 0), 4)
        })

    return results


# ─────────────────────────────────────────────
# TEST IT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    db = SessionLocal()

    # Get first user and first article
    user    = db.query(User).first()
    article = db.query(Article).filter(Article.topic != None).first()
    db.close()

    if not user or not article:
        print("❌ No users or articles found")
        exit()

    print(f"👤 User: {user.username}")
    print(f"   Preferred topics: {user.preferred_topics}")
    print(f"\n📰 Last read article:")
    print(f"   {article.title[:80]}")
    print(f"   Topic: {article.topic}")

    # Get hybrid recommendations
    recommendations = hybrid_recommend(
        user_id=user.id,
        last_read_article_id=article.id,
        n=5
    )

    print(f"\n🎯 Top 5 Hybrid Recommendations:")
    print("-" * 70)
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['title']}")
        print(f"   Topic:    {rec['topic']} | Sentiment: {rec['sentiment']}")
        print(f"   Hybrid:   {rec['hybrid_score']} "
              f"(content: {rec['content_score']} + "
              f"collab: {rec['collab_score']})")