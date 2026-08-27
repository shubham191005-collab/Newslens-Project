import sys
sys.path.append('D:/Demo/SDE/newslens')

import numpy as np
import pandas as pd
import wandb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle
import os

from database.connection import SessionLocal
from database.models import Article, User, UserInteraction
from ml.recommender import (build_content_matrix, build_user_item_matrix,
                             content_based_recommend,
                             collaborative_recommend)


# ─────────────────────────────────────────────
# PART A — BUILD FEATURE DATASET
# ─────────────────────────────────────────────

def build_feature_dataset():
    """
    Builds a feature matrix from all user-article interactions
    Each row = one user-article pair
    Each column = a feature
    Target = clicked (1) or not (0)
    """
    db = SessionLocal()

    interactions = db.query(UserInteraction).all()
    users        = db.query(User).all()
    articles     = db.query(Article).filter(
                       Article.topic != None).all()

    db.close()

    if not interactions:
        print("❌ No interactions found. Run simulate_users.py first.")
        return None, None

    print(f"📊 Building features from {len(interactions)} interactions...")

    # Build lookup maps
    user_map    = {u.id: u for u in users}
    article_map = {a.id: a for a in articles}

    # Pre-compute user statistics
    user_stats = {}
    for u in users:
        u_interactions = [i for i in interactions if i.user_id == u.id]
        if u_interactions:
            user_stats[u.id] = {
                "total_reads":    len(u_interactions),
                "avg_read_time":  np.mean([i.read_time for i in u_interactions]),
                "like_rate":      sum(1 for i in u_interactions if i.liked) /
                                  len(u_interactions),
                "click_rate":     sum(1 for i in u_interactions if i.clicked) /
                                  len(u_interactions)
            }
        else:
            user_stats[u.id] = {
                "total_reads": 0, "avg_read_time": 0,
                "like_rate": 0, "click_rate": 0
            }

    # Encode categorical features
    topic_encoder     = LabelEncoder()
    sentiment_encoder = LabelEncoder()

    all_topics     = [a.topic for a in articles if a.topic]
    all_sentiments = [a.sentiment for a in articles if a.sentiment]

    topic_encoder.fit(all_topics)
    sentiment_encoder.fit(all_sentiments)

    # Build content and collab models once
    articles_list, tfidf_matrix = build_content_matrix()
    matrix, user_ids, article_ids = build_user_item_matrix()

    # Build feature rows
    rows = []

    for interaction in interactions:
        user    = user_map.get(interaction.user_id)
        article = article_map.get(interaction.article_id)

        if not user or not article:
            continue

        # ── Article features ──────────────────────
        topic_encoded = topic_encoder.transform(
            [article.topic])[0] if article.topic else -1
        sentiment_encoded = sentiment_encoder.transform(
            [article.sentiment])[0] if article.sentiment else -1

        # ── User features ─────────────────────────
        stats = user_stats.get(user.id, {})
        preferred = user.preferred_topics.split(",") \
                    if user.preferred_topics else []
        topic_match = 1 if article.topic in preferred else 0

        # ── Recommender scores ────────────────────
        content_score = 0.0
        collab_score  = 0.0

        # Get content score for this article relative to user's last read
        if articles_list and tfidf_matrix is not None:
            # Use first article in user's history as reference
            user_interactions = [i for i in interactions
                                 if i.user_id == user.id
                                 and i.article_id != article.id]
            if user_interactions:
                ref_article_id = user_interactions[0].article_id
                recs = content_based_recommend(
                    ref_article_id, articles_list, tfidf_matrix, n=83)
                for r in recs:
                    if r["article_id"] == article.id:
                        content_score = r["score"]
                        break

        # Get collab score
        if matrix is not None and user.id in user_ids:
            u_idx = user_ids.index(user.id)
            if article.id in article_ids:
                a_idx = article_ids.index(article.id)
                # collab_score = float(matrix[u_idx][a_idx])

        # ── Build feature row ─────────────────────
        row = {
    # Article features
    "topic_encoded":      topic_encoded,
    "sentiment_encoded":  sentiment_encoded,
    "topic_confidence":   article.topic_confidence or 0.0,
    "sentiment_score":    article.sentiment_score  or 0.0,
    "word_count":         article.word_count       or 0,
    "has_image":          int(article.has_image    or False),
    "hour_published":     article.hour_published   or 0,

    # User features
    "topic_match":        topic_match,
    "user_total_reads":   stats["total_reads"],
    "user_avg_read_time": stats["avg_read_time"],
    "user_like_rate":     stats["like_rate"],

    # Keep content score — it's based on text similarity, not interactions
    "content_score":      content_score,

    # Target
    "clicked":            int(interaction.clicked)
}
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"✅ Dataset built: {df.shape}")
    print(f"   Click rate: {df['clicked'].mean():.1%}")
    print(f"\nFeature columns: {list(df.columns[:-1])}")

    return df, topic_encoder


# ─────────────────────────────────────────────
# PART B — TRAIN XGBOOST
# ─────────────────────────────────────────────

def train_xgboost(df: pd.DataFrame, log_wandb: bool = True):
    """
    Trains XGBoost click-through rate predictor
    """
    # Separate features and target
    X = df.drop("clicked", axis=1)
    y = df["clicked"]

    print(f"\n📊 Dataset shape: {X.shape}")
    print(f"   Positive (clicked):     {y.sum()} ({y.mean():.1%})")
    print(f"   Negative (not clicked): {(1-y).sum()} ({(1-y.mean()):.1%})")

    # Train/test split — 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"\n   Train: {X_train.shape[0]} samples")
    print(f"   Test:  {X_test.shape[0]} samples")

    # XGBoost parameters
    params = {
        "n_estimators":    100,   # number of trees
        "max_depth":       4,     # max depth per tree
        "learning_rate":   0.1,   # how much each tree contributes
        "subsample":       0.8,   # fraction of data per tree
        "colsample_bytree":0.8,   # fraction of features per tree
        "use_label_encoder": False,
        "eval_metric":     "logloss",
        "random_state":    42
    }

    # Log to W&B
    if log_wandb:
        wandb.init(
            project="newslens",
            name="xgboost-ctr-model",
            config=params
        )

    print("\n🚀 Training XGBoost...")

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # ── Evaluate ──────────────────────────────
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc      = roc_auc_score(y_test, y_pred_prob)

    print(f"\n📈 Results:")
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   ROC-AUC:   {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    # ── Feature Importance ────────────────────
    importance = pd.DataFrame({
        "feature":   X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("🔍 Feature Importance (top 10):")
    print(importance.head(10).to_string(index=False))

    # Log metrics to W&B
    if log_wandb:
        wandb.log({
            "accuracy":  accuracy,
            "roc_auc":   auc,
            "n_trees":   params["n_estimators"],
            "max_depth": params["max_depth"],
        })

        # Log feature importance as table
        wandb.log({
            "feature_importance": wandb.Table(
                dataframe=importance.head(10))
        })

        wandb.finish()

    # ── Save model ────────────────────────────
    model_path = "D:/Demo/SDE/newslens/ml/ctr_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n💾 Model saved to {model_path}")

    return model, importance


# ─────────────────────────────────────────────
# PART C — USE MODEL TO RERANK RECOMMENDATIONS
# ─────────────────────────────────────────────

def rerank_recommendations(user_id: int,
                           recommendations: list,
                           user_map: dict,
                           article_map: dict,
                           user_stats: dict) -> list:
    """
    Takes hybrid recommendations and reranks them
    using XGBoost click probability prediction

    This is the final layer — combining recommender
    output with CTR prediction
    """
    model_path = "D:/Demo/SDE/newslens/ml/ctr_model.pkl"
    if not os.path.exists(model_path):
        print("⚠️  No trained model found. Run train first.")
        return recommendations

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    user = user_map.get(user_id)
    if not user:
        return recommendations

    stats     = user_stats.get(user_id, {})
    preferred = user.preferred_topics.split(",") \
                if user.preferred_topics else []

    # Build features for each recommendation
    feature_rows = []
    for rec in recommendations:
        article = article_map.get(rec["article_id"])
        if not article:
            continue

        row = {
            "topic_encoded":      hash(article.topic or "") % 10,
            "sentiment_encoded":  hash(article.sentiment or "") % 3,
            "topic_confidence":   article.topic_confidence or 0.0,
            "sentiment_score":    article.sentiment_score  or 0.0,
            "word_count":         article.word_count       or 0,
            "has_image":          int(article.has_image    or False),
            "hour_published":     article.hour_published   or 0,
            "topic_match":        1 if article.topic in preferred else 0,
            "user_total_reads":   stats.get("total_reads", 0),
            "user_avg_read_time": stats.get("avg_read_time", 0),
            "user_like_rate":     stats.get("like_rate", 0),
            "content_score":      rec.get("content_score", 0),
        }
        feature_rows.append(row)

    if not feature_rows:
        return recommendations

    X = pd.DataFrame(feature_rows)
    click_probs = model.predict_proba(X)[:, 1]

    # Add CTR probability to each recommendation
    for i, rec in enumerate(recommendations):
        if i < len(click_probs):
            rec["ctr_probability"] = round(float(click_probs[i]), 4)

    # Rerank by CTR probability
    recommendations.sort(
        key=lambda x: x.get("ctr_probability", 0), reverse=True)

    return recommendations


# ─────────────────────────────────────────────
# TEST IT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Build dataset
    df, encoder = build_feature_dataset()

    if df is not None:
        # Train model
        model, importance = train_xgboost(df)

        print("\n✅ XGBoost CTR model complete!")
        print("   Model trained and saved")
        print("   Feature importance shows which signals matter most")
        print("   View full results at wandb.ai")