import { useEffect, useState } from 'react'
import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis,
         Tooltip, ResponsiveContainer } from 'recharts'
import { getStats } from '../api'

const TOPIC_COLORS = {
  technology: '#63b3ed',
  sports:     '#68d391',
  business:   '#fc8181',
  science:    '#b794f4',
  politics:   '#f6ad55'
}

const SENT_COLORS = {
  positive: '#68d391',
  negative: '#fc8181',
  neutral:  '#a0aec0'
}

export default function Dashboard() {
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    getStats()
      .then(r => { setStats(r.data); setLoading(false) })
      .catch(() => setLoading(false))
  }, [])

  if (loading) return <div className="loading">Loading dashboard...</div>
  if (!stats)  return <div className="empty">Failed to load stats</div>

  const topicData = Object.entries(stats.topic_distribution)
    .map(([name, value]) => ({ name, value }))

  const sentData = Object.entries(stats.sentiment_distribution)
    .map(([name, value]) => ({ name, value }))

  return (
    <div className="page">
      <div className="page-title">📊 NewsLens Dashboard</div>

      {/* Stats cards */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="label">Total Articles</div>
          <div className="value">{stats.articles.total}</div>
          <div className="sub">{stats.articles.labelled} labelled</div>
        </div>
        <div className="stat-card">
          <div className="label">Avg Confidence</div>
          <div className="value">
            {(stats.articles.avg_confidence * 100).toFixed(1)}%
          </div>
          <div className="sub">topic classification</div>
        </div>
        <div className="stat-card">
          <div className="label">Total Users</div>
          <div className="value">{stats.users.total}</div>
          <div className="sub">simulated profiles</div>
        </div>
        <div className="stat-card">
          <div className="label">Interactions</div>
          <div className="value">{stats.users.interactions}</div>
          <div className="sub">clicks + reads + likes</div>
        </div>
      </div>

      {/* Charts */}
      <div className="charts-row">
        <div className="chart-card">
          <h3>Topic Distribution</h3>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={topicData} dataKey="value"
                   nameKey="name" cx="50%" cy="50%"
                   outerRadius={80} label={({name, value}) => `${name}: ${value}`}
                   labelLine={false}>
                {topicData.map((entry) => (
                  <Cell key={entry.name}
                        fill={TOPIC_COLORS[entry.name] || '#718096'} />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="chart-card">
          <h3>Sentiment Distribution</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={sentData}>
              <XAxis dataKey="name" tick={{ fill: '#a0aec0', fontSize: 12 }} />
              <YAxis tick={{ fill: '#a0aec0', fontSize: 12 }} />
              <Tooltip
                contentStyle={{ background: '#1a1d27', border: '1px solid #2d3748' }}
              />
              <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                {sentData.map((entry) => (
                  <Cell key={entry.name}
                        fill={SENT_COLORS[entry.name] || '#718096'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Topic breakdown table */}
      <div className="chart-card">
        <h3>Topic Breakdown</h3>
        <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap',
                      marginTop: '1rem' }}>
          {topicData.map(({ name, value }) => (
            <div key={name} style={{ flex: '1', minWidth: '120px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between',
                            marginBottom: '4px', fontSize: '0.85rem' }}>
                <span className={`badge ${name}`}>{name}</span>
                <span style={{ color: '#a0aec0' }}>{value}</span>
              </div>
              <div className="score-bar">
                <div className="score-fill"
                     style={{ width: `${(value / stats.articles.labelled) * 100}%`,
                              background: TOPIC_COLORS[name] }} />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}