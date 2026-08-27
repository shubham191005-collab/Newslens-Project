# from sklearn.preprocessing import LabelEncoder

# # Fixed the typos in the list and the import statement
# ttopic = ["Technology", "Sports", "Politics", "Geopoltics"]
# topic = LabelEncoder()
# topic.fit(ttopic)

# # To see the encoding, we can map the classes to their transformed integer values
# mapping = dict(zip(topic.classes_, topic.transform(topic.classes_)))
# #
# print(mapping)
from elasticsearch import Elasticsearch

# Initialize the client (assuming a local instance running on the default port)
es = Elasticsearch("http://localhost:9200")

index_name = "library"

# 1. Indexing some sample documents
documents = [
    {"id": 1, "title": "The Old Man and the Sea", "summary": "An old fisherman battles a giant marlin in the Gulf Stream."},
    {"id": 2, "title": "Moby Dick", "summary": "A whaling ship captain seeks revenge on a giant white whale."},
    {"id": 3, "title": "Life of Pi", "summary": "A young boy survives a shipwreck and shares a lifeboat with a Bengal tiger."},
    {"id": 4, "title": "The Perfect Storm", "summary": "A commercial fishing boat is lost at sea during a massive storm."}
]

for doc in documents:
    es.index(index=index_name, id=doc["id"], document={"title": doc["title"], "summary": doc["summary"]})

# Refresh the index to make the newly added documents immediately searchable
es.indices.refresh(index=index_name)

# 2. Searching with BM25 (default behavior for 'match' queries)
search_query = {
    "match": {
        "summary": "giant whale"
    }
}

response = es.search(index=index_name, query=search_query)

# 3. Displaying results and their calculated BM25 scores
print("Search Results for 'giant whale':")
print("-" * 40)
for hit in response['hits']['hits']:
    score = hit['_score']
    title = hit['_source']['title']
    print(f"Score: {score:.4f} | Title: {title}")