import { useState } from 'react'
import { searchArticles } from '../api'

export default function Search() {
  const [query, setQuery]     = useState('')
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [searched, setSearched] = useState(false)

  const search = () => {
    if (!query.trim()) return
    setLoading(true)
    setSearched(true)
    searchArticles(query, { limit: 20 })
      .then(r => { setResults(r.data.articles); setLoading(false) })
      .catch(() => setLoading(false))
  }

  return (
    <div className="page">
      <div className="page-title">🔍 Search Articles</div>

      <div className="search-box">
        <input
          value={query}
          onChange={e => setQuery(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && search()}
          placeholder="Search articles... (e.g. artificial intelligence, climate)"
        />
        <button onClick={search}>Search</button>
      </div>

      {loading && <div className="loading">Searching...</div>}

      {!loading && searched && results.length === 0 && (
        <div className="empty">No articles found for "{query}"</div>
      )}

      {!loading && results.length > 0 && (
        <>
          <div style={{ color: '#718096', fontSize: '0.85rem',
                        marginBottom: '1rem' }}>
            {results.length} results for "{query}"
          </div>
          <div className="articles-grid">
            {results.map(a => (
              <div key={a.id} className="article-card">
                <div className="article-title">{a.title}</div>
                <div className="article-meta">
                  <span className={`badge ${a.topic}`}>{a.topic}</span>
                  <span className={`badge ${a.sentiment}`}>{a.sentiment}</span>
                </div>
                <div className="source">{a.source}</div>
                {a.url && (
                  <a href={a.url} target="_blank" rel="noreferrer">
                    Read article →
                  </a>
                )}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}