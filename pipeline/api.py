import requests
API_KEY = '2bd350bc0a284fda89cac97972cc0113'
TOPIC = 'artificial intelligence'
URL = f'https://newsapi.org/v2/everything?q={TOPIC}&apiKey={API_KEY}'
response = requests.get(URL)
if response.status_code == 200:
    data = response.json()
    # print(type(data))
    # print(data)
    # print(data["bitcoin"]["usd"])
    articles = data.get('articles', [])
    for art in articles[:3]:
        print(f"Headline: {art['title']}")
        print(f"Source: {art['source']['name']}")
        print("-" * 20)
else:
    print(f"Error: {response.status_code}")