import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL",
               "postgresql://postgres:khare123@localhost/newslens")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "2bd350bc0a284fda89cac97972cc0113")   