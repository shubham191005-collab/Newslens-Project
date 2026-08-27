import { useEffect, useState } from 'react'
import { getUsers, getRecommend } from '../api'

export default function Recommend() {
  const [users, setUsers]   = useState([])
  const [userId, setUserId] = useState(1)
  const [recs, setRecs]     = useState([])
  const [loading, setLoading] = useState(false)
  const [user, setUser]     = useState(null)

  useEffect(() => {
    getUsers().then(r => setUsers(r.data.users))
  }, [])

  useEffect(() => {
    setLoading(true)
    getRecommend(userId)
      .then(r => {
        setRecs(r.data.recommendations)
        setUser(users.find(u => u.id === userId))
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [userId, users])

  return (
    <div className="page">
      <div className="page-title">🎯 Personalized Recommendations</div>

      <div className="user-select">
        <span style={{ color: '#a0aec0', fontSize: '0.9rem' }}>User:</span>
        <select value={userId}
                onChange={e => setUserId(Number(e.target.value))}>
          {users.map(u => (
            <option key={u.id} value={u.id}>
              {u.username} — {u.preferred_topics}
            </option>
          ))}
        </select>
      </div>

      {user && (
        <div style={{ background: '#1a1d27', border: '1px solid #2d3748',
                      borderRadius: '8px', padding: '1rem',
                      marginBottom: '1.5rem', fontSize: '0.85rem',
                      color: '#a0aec0' }}>
          👤 <strong style={{ color: '#e2e8f0' }}>{user.username}</strong>
          &nbsp;· Prefers: <strong style={{ color: '#63b3ed' }}>
            {user.preferred_topics}
          </strong>
        </div>
      )}

      {loading
        ? <div className="loading">Generating recommendations...</div>
        : recs.length === 0
          ? <div className="empty">No recommendations found</div>
          : recs.map((r, i) => (
              <div key={r.article_id} className="rec-card">
                <div className="rec-info">
                  <div className="rec-title">
                    {i + 1}. {r.title}
                  </div>
                  <div className="article-meta" style={{ marginTop: '0.4rem' }}>
                    <span className={`badge ${r.topic}`}>{r.topic}</span>
                    <span className={`badge ${r.sentiment}`}>{r.sentiment}</span>
                  </div>
                  <div className="rec-scores">
                    <span>Hybrid: {r.hybrid_score}</span>
                    <span>Content: {r.content_score}</span>
                    <span>Collab: {r.collab_score}</span>
                    {r.ctr_probability !== undefined && (
                      <span style={{ color: '#68d391' }}>
                        CTR: {(r.ctr_probability * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>
                </div>
                <div style={{ minWidth: '80px', textAlign: 'right' }}>
                  <div style={{ fontSize: '1.2rem', fontWeight: 700,
                                color: '#63b3ed' }}>
                    {(r.hybrid_score * 100).toFixed(0)}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: '#718096' }}>
                    score
                  </div>
                  <div className="score-bar" style={{ marginTop: '8px' }}>
                    <div className="score-fill"
                         style={{ width: `${r.hybrid_score * 100}%` }} />
                  </div>
                </div>
              </div>
            ))
      }
    </div>
  )
}