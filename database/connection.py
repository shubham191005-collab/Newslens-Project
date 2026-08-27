import sys
sys.path.append('D:/Demo/SDE/newslens')

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database.models import Base
from config.settings import DATABASE_URL

engine = create_engine(DATABASE_URL)
#if we would have written create_engine(DATABASE_URL,echo = true) it wpudl have also printed in the terminal what would be committed
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
#python doesn't automatically store updates in postgreSQL unitl deliberate db.commit

def init_db():
    Base.metadata.create_all(bind=engine)
    print("✅ Database tables created successfully")

def get_db():
    db = SessionLocal()
    #a return statement would have ended the code and wouldn't have executed db.close() which causes memory leaks
    try:
        yield db
    finally:
        db.close()