import { useEffect, useState } from 'react'
import { getArticles } from '../api'

export default function NewsFeed() {
  const [articles, setArticles] = useState([])
  const [loading, setLoading]   = useState(true)
  const [topic, setTopic]       = useState('')
  const [sentiment, setSentiment] = useState('')

  const load = () => {
    setLoading(true)
    const params = {}
    if (topic)     params.topic     = topic
    if (sentiment) params.sentiment = sentiment
    params.limit = 30

    getArticles(params)
      .then(r => { setArticles(r.data.articles); setLoading(false) })
      .catch(() => setLoading(false))
  }

  useEffect(() => { load() }, [topic, sentiment])

  return (
    <div className="page">
      <div className="page-title">📰 News Feed</div>

      <div className="filters">
        <select value={topic} onChange={e => setTopic(e.target.value)}>
          <option value="">All Topics</option>
          <option value="technology">Technology</option>
          <option value="sports">Sports</option>
          <option value="business">Business</option>
          <option value="science">Science</option>
          <option value="politics">Politics</option>
        </select>

        <select value={sentiment} onChange={e => setSentiment(e.target.value)}>
          <option value="">All Sentiments</option>
          <option value="positive">Positive</option>
          <option value="negative">Negative</option>
          <option value="neutral">Neutral</option>
        </select>

        <span style={{ color: '#718096', fontSize: '0.85rem',
                       alignSelf: 'center' }}>
          {articles.length} articles
        </span>
      </div>

      {loading
        ? <div className="loading">Loading articles...</div>
        : articles.length === 0
          ? <div className="empty">No articles found</div>
          : <div className="articles-grid">
              {articles.map(a => (
                <div key={a.id} className="article-card">
                  <div className="article-title">{a.title}</div>
                  <div className="article-meta">
                    <span className={`badge ${a.topic}`}>{a.topic}</span>
                    <span className={`badge ${a.sentiment}`}>{a.sentiment}</span>
                    <span className="badge">
                      {(a.topic_confidence * 100).toFixed(0)}% conf
                    </span>
                  </div>
                  <div className="source">
                    {a.source_name} · {a.word_count} words
                    {a.has_image && ' · 🖼️'}
                  </div>
                  {a.url && (
                    <a href={a.url} target="_blank" rel="noreferrer">
                      Read article →
                    </a>
                  )}
                </div>
              ))}
            </div>
      }
    </div>
  )
}