import sys
sys.path.append('D:/Demo/SDE/newslens')

import random
from database.connection import SessionLocal
from database.models import User, UserInteraction, Article
from datetime import datetime, timedelta


def simulate_users():
    db = SessionLocal()

    articles = db.query(Article).filter(Article.topic != None).all()

    if not articles:
        print("❌ No labelled articles found. Run run_models.py first.")
        db.close()
        return

    by_topic = {}
    for a in articles:
        by_topic.setdefault(a.topic, []).append(a)

    print(f"📰 Found {len(articles)} articles across {len(by_topic)} topics")
    print(f"Topics: {list(by_topic.keys())}\n")

    user_profiles = [
        {"username": "tech_enthusiast",  "preferred": ["technology"],            "explore": 0.1},
        {"username": "business_analyst", "preferred": ["business"],              "explore": 0.2},
        {"username": "sports_fan",       "preferred": ["sports"],                "explore": 0.1},
        {"username": "science_lover",    "preferred": ["science"],               "explore": 0.15},
        {"username": "politics_watcher", "preferred": ["politics"],              "explore": 0.2},
        {"username": "curious_reader",   "preferred": ["technology", "science"], "explore": 0.4},
        {"username": "market_watcher",   "preferred": ["business", "politics"],  "explore": 0.3},
        {"username": "general_reader",   "preferred": list(by_topic.keys()),     "explore": 0.5},
        {"username": "ai_researcher",    "preferred": ["technology", "science"], "explore": 0.2},
        {"username": "news_junkie",      "preferred": list(by_topic.keys()),     "explore": 0.6},
    ]

    created_users        = 0
    created_interactions = 0

    for profile in user_profiles:
        existing = db.query(User).filter_by(
            username=profile["username"]).first()
        if existing:
            print(f"  ⏭️  User '{profile['username']}' already exists")
            continue

        user = User(
            username=profile["username"],
            preferred_topics=",".join(profile["preferred"])
        )
        db.add(user)
        db.flush()

        created_users += 1
        print(f"  ✅ Created user: {profile['username']}")

        articles_to_read = []

        for topic in profile["preferred"]:
            topic_articles = by_topic.get(topic, [])
            n = max(1, int(len(topic_articles) * random.uniform(0.6, 0.8)))
            articles_to_read.extend(random.sample(
                topic_articles, min(n, len(topic_articles))))

        other_topics = [t for t in by_topic.keys()
                       if t not in profile["preferred"]]
        for topic in other_topics:
            if random.random() < profile["explore"]:
                topic_articles = by_topic.get(topic, [])
                if topic_articles:
                    n = random.randint(1, min(3, len(topic_articles)))
                    articles_to_read.extend(
                        random.sample(topic_articles, n))

        articles_to_read = list(
            {a.id: a for a in articles_to_read}.values())

        for article in articles_to_read:
            is_preferred = article.topic in profile["preferred"]
            interaction  = UserInteraction(
                user_id   = user.id,
                article_id= article.id,
                clicked   = True,
                read_time = random.randint(60, 300) if is_preferred
                            else random.randint(5, 60),
                liked     = random.random() < (0.7 if is_preferred else 0.2),
                timestamp = datetime.utcnow() - timedelta(
                            hours=random.randint(0, 72))
            )
            db.add(interaction)
            created_interactions += 1

        print(f"       → {len(articles_to_read)} articles read")

    db.commit()
    db.close()

    print(f"\n🎉 Done!")
    print(f"   Users created:        {created_users}")
    print(f"   Interactions created: {created_interactions}")


def add_negative_samples():
    """
    Adds harder negative samples — articles from preferred
    topics that the user didn't click.
    Deletes old negatives first to avoid duplicates.
    """
    db = SessionLocal()

    users    = db.query(User).all()
    articles = db.query(Article).filter(Article.topic != None).all()
    existing = db.query(UserInteraction).all()

    # Delete existing negative samples first
    existing_negatives = [i for i in existing if not i.clicked]
    for neg in existing_negatives:
        db.delete(neg)
    db.commit()
    print(f"  🗑️  Deleted {len(existing_negatives)} old negative samples")

    # Rebuild read map with only positive interactions
    existing = db.query(UserInteraction).all()
    read_map = {}
    for i in existing:
        if i.clicked:
            read_map.setdefault(i.user_id, set()).add(i.article_id)

    added = 0
    for user in users:
        already_read = read_map.get(user.id, set())
        preferred    = user.preferred_topics.split(",") \
                       if user.preferred_topics else []

        # Harder negatives — same preferred topic but not read
        preferred_unread = [
            a for a in articles
            if a.id not in already_read
            and a.topic in preferred
        ]

        # Easy negatives — different topic
        other_unread = [
            a for a in articles
            if a.id not in already_read
            and a.topic not in preferred
        ]

        # 60% hard negatives, 40% easy negatives
        n_same  = max(3, int(len(preferred_unread) * 0.4))
        n_other = max(2, int(len(other_unread) * 0.2))

        neg_articles = (
            random.sample(preferred_unread,
                         min(n_same, len(preferred_unread))) +
            random.sample(other_unread,
                         min(n_other, len(other_unread)))
        )

        for article in neg_articles:
            interaction = UserInteraction(
                user_id    = user.id,
                article_id = article.id,
                clicked    = False,
                read_time  = 0,
                liked      = False,
                timestamp  = datetime.utcnow() - timedelta(
                             hours=random.randint(0, 72))
            )
            db.add(interaction)
            added += 1

    db.commit()
    db.close()
    print(f"  ✅ Added {added} harder negative samples")


if __name__ == "__main__":
    print("🚀 Simulating user data...\n")
    simulate_users()
    print("\n➕ Adding negative samples...")
    add_negative_samples()