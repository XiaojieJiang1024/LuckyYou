import { defineStore } from 'pinia'
import {
  createSession as apiCreateSession,
  getSessions as apiGetSessions,
  getMessages as apiGetMessages,
  chatOnDocs,
  ApiError,
} from '../api'
import { useAuthStore } from './auth'

/**
 * 一条消息的统一结构：
 *   { role, content, stages, streaming, error, create_time }
 * - user 消息：content 为提问原文。
 * - assistant 消息：content 为最终回答（累加 answer 分块得到，渲染为 markdown），
 *   stages 为 agent 阶段性提示（action_started / rag_enriched / actions_completed）。
 */
function newAssistantMessage() {
  return { role: 'assistant', content: '', stages: [], streaming: true, error: null, create_time: null }
}

export const useChatStore = defineStore('chat', {
  state: () => ({
    sessions: [],          // [{ session_id, session_name, ... }]
    currentSessionId: null,
    messages: [],          // 当前会话的消息列表
    loadingSessions: false,
    loadingMessages: false,
    sending: false,        // 是否正在流式发送
    error: null,
    _abort: null,          // AbortController，用于中断当前流
  }),

  getters: {
    hasSession: (state) => !!state.currentSessionId,
    currentSession: (state) => state.sessions.find((s) => s.session_id === state.currentSessionId) || null,
  },

  actions: {
    _token() {
      return useAuthStore().token
    },

    /** 401 统一处理：清登录态并抛出，由路由守卫把用户引到登录页。 */
    _onUnauthorized(e) {
      useAuthStore().handleUnauthorized()
      this.error = e.message
      this.sending = false
      throw e
    },

    /** 进入聊天页时调用：拉取会话列表，默认选中最近一个。 */
    async fetchSessions() {
      this.loadingSessions = true
      this.error = null
      try {
        const data = await apiGetSessions(this._token())
        this.sessions = data.sessions || []
        if (this.sessions.length && !this.currentSessionId) {
          await this.selectSession(this.sessions[0].session_id)
        }
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return this._onUnauthorized(e)
        this.error = e.message || '加载会话列表失败'
      } finally {
        this.loadingSessions = false
      }
    },

    /** 选中某个会话并加载其历史消息。 */
    async selectSession(sessionId) {
      if (this.currentSessionId === sessionId && this.messages.length) return
      this.currentSessionId = sessionId
      this.messages = []
      this.error = null
      await this.loadMessages(sessionId)
    },

    async loadMessages(sessionId) {
      this.loadingMessages = true
      try {
        const list = await apiGetMessages(this._token(), sessionId)
        // 每条记录拆成 user 提问 + assistant 回答两条消息
        const paired = []
        for (const m of list || []) {
          const time = m.create_time || null
          paired.push({ role: 'user', content: m.user_question || '', stages: [], streaming: false, error: null, create_time: time })
          paired.push({ role: 'assistant', content: m.model_answer || '', stages: [], streaming: false, error: null, create_time: time })
        }
        this.messages = paired
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return this._onUnauthorized(e)
        this.error = e.message || '加载历史消息失败'
      } finally {
        this.loadingMessages = false
      }
    },

    /** 新建会话：后端创建后插入列表顶部并选中。 */
    async createSession() {
      try {
        const data = await apiCreateSession(this._token())
        const session = { session_id: data.session_id, session_name: '新对话', created_at: '', updated_at: '' }
        this.sessions.unshift(session)
        this.currentSessionId = data.session_id
        this.messages = []
        this.error = null
        return session
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return this._onUnauthorized(e)
        this.error = e.message || '创建会话失败'
        return null
      }
    },

    /** 刷新当前会话名（后端在首条消息后会自动改名）。 */
    async refreshCurrentSessionName() {
      try {
        const data = await apiGetSessions(this._token())
        const fresh = data.sessions || []
        // 保留当前选中的位置，整体替换以便拿到最新名称与排序
        const curId = this.currentSessionId
        this.sessions = fresh
        if (curId && !fresh.some((s) => s.session_id === curId)) {
          // 极端情况：当前会话不在最新列表里，则回到第一个
          this.currentSessionId = fresh[0]?.session_id || null
        }
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return this._onUnauthorized(e)
        // 改名刷新失败不影响主流程
      }
    },

    /** 中断当前流式请求。 */
    stopStreaming() {
      if (this._abort) {
        this._abort.abort()
        this._abort = null
      }
      this.sending = false
      const last = this.messages[this.messages.length - 1]
      if (last && last.role === 'assistant' && last.streaming) {
        last.streaming = false
      }
    },

    /**
     * 发送一条消息：确保有会话 -> 追加 user/assistant 占位 -> 流式接收。
     * @returns {Promise<boolean>} 是否成功发起（true 表示流程走完）
     */
    async sendMessage(text) {
      const question = (text || '').trim()
      if (!question || this.sending) return false

      // 没有会话时先建一个，避免直接发送导致 422。
      if (!this.currentSessionId) {
        const s = await this.createSession()
        if (!s) return false
      }

      const sessionId = this.currentSessionId
      this.messages.push({ role: 'user', content: question, stages: [], streaming: false, error: null, create_time: null })
      const assistant = newAssistantMessage()
      this.messages.push(assistant)

      this.sending = true
      this.error = null
      const abort = new AbortController()
      this._abort = abort

      try {
        for await (const ev of chatOnDocs({ token: this._token(), sessionId, message: question, signal: abort.signal })) {
          this._consumeEvent(ev, assistant)
        }
        assistant.streaming = false
        // 流结束后后端可能已据首条提问改了会话名，刷新一次
        await this.refreshCurrentSessionName()
      } catch (e) {
        assistant.streaming = false
        if (e.name === 'AbortError') {
          assistant.error = '已停止'
        } else if (e instanceof ApiError && e.status === 401) {
          return this._onUnauthorized(e)
        } else {
          assistant.error = e.message || '生成回答失败'
          this.error = assistant.error
        }
      } finally {
        this.sending = false
        this._abort = null
      }
      return true
    },

    /** 把单个 SSE 事件应用到 assistant 占位消息上。 */
    _consumeEvent(ev, assistant) {
      if (ev.event === 'done') return
      const data = ev.data || {}
      const stage = data.stage
      if (stage === 'answer') {
        // 最终回答按分块累加，整体渲染为 markdown
        assistant.content += data.content || ''
      } else if (stage) {
        // action_started / rag_enriched / actions_completed 等阶段性提示
        assistant.stages.push({ stage, content: data.content || '', action_name: data.action_name || '' })
      }
    },
  },
})
