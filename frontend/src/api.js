import axios from 'axios'

const BASE = 'http://127.0.0.1:8000'

export const getStats      = () => axios.get(`${BASE}/stats`)
export const getArticles   = (params) => axios.get(`${BASE}/articles`, { params })
export const searchArticles= (q, params) => axios.get(`${BASE}/articles/search`, { params: { q, ...params } })
export const getRecommend  = (userId, params) => axios.get(`${BASE}/recommend/${userId}`, { params })
export const getUsers      = () => axios.get(`${BASE}/users`)
export const getUserHistory= (userId) => axios.get(`${BASE}/users/${userId}/history`)