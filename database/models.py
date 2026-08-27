from sqlalchemy import (Column, Integer, String, Float,
                        DateTime, Text, Boolean,ForeignKey)
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()

class Article(Base):
    __tablename__ = "articles"

    id            = Column(Integer, primary_key=True, index=True)
    title         = Column(String(500), nullable=False)
    description   = Column(Text)
    content       = Column(Text)
    url           = Column(String(1000), unique=True)
    source_name   = Column(String(200))
    author        = Column(String(200))
    published_at  = Column(DateTime)
    created_at    = Column(DateTime, default=datetime.utcnow)

    # ML predictions — empty for now, filled in Step 3
    topic              = Column(String(100))
    topic_confidence   = Column(Float)
    sentiment          = Column(String(50))
    sentiment_score    = Column(Float)

    # Features for XGBoost — filled automatically
    word_count         = Column(Integer)
    has_image          = Column(Boolean, default=False)
    hour_published     = Column(Integer)

class User(Base):
    __tablename__ = "users"

    id               = Column(Integer, primary_key=True)
    username         = Column(String(100), unique=True)
    preferred_topics = Column(String(500))  # comma separated e.g. "technology,business"
    created_at       = Column(DateTime, default=datetime.utcnow)

class UserInteraction(Base):
    __tablename__ = "user_interactions"

    id         = Column(Integer, primary_key=True)
    user_id    = Column(Integer, ForeignKey("users.id"))
    article_id = Column(Integer, ForeignKey("articles.id"))
    clicked    = Column(Boolean, default=False)
    read_time  = Column(Integer, default=0)  # seconds spent reading
    liked      = Column(Boolean, default=False)
    timestamp  = Column(DateTime, default=datetime.utcnow)