import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import NewsFeed  from './pages/NewsFeed'
import Recommend from './pages/Recommend'
import Search    from './pages/Search'
import './index.css'

export default function App() {
  return (
    <BrowserRouter>
      <nav className="navbar">
        <h1>📡 NewsLens</h1>
        <NavLink to="/"          end>Dashboard</NavLink>
        <NavLink to="/feed"         >News Feed</NavLink>
        <NavLink to="/recommend"    >Recommendations</NavLink>
        <NavLink to="/search"       >Search</NavLink>
      </nav>

      <Routes>
        <Route path="/"          element={<Dashboard />} />
        <Route path="/feed"      element={<NewsFeed />}  />
        <Route path="/recommend" element={<Recommend />} />
        <Route path="/search"    element={<Search />}    />
      </Routes>
    </BrowserRouter>
  )
}