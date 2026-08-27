<script setup>
import { ref, nextTick, onMounted, watch, computed } from 'vue'
import { useRouter } from 'vue-router'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { useAuthStore } from '../stores/auth'
import { useChatStore } from '../stores/chat'

marked.setOptions({ breaks: true, gfm: true })

const router = useRouter()
const auth = useAuthStore()
const chat = useChatStore()

const input = ref('')
const listRef = ref(null)
const textareaRef = ref(null)

// 渲染最终回答为 markdown，并经 DOMPurify 消毒后供 v-html 使用。
function renderMarkdown(text) {
  if (!text) return ''
  return DOMPurify.sanitize(marked.parse(text))
}

// 阶段性提示的友好文案：action_started 等已带中文 content，直接展示即可。
const title = computed(() => chat.currentSession?.session_name || '新对话')

function scrollToBottom() {
  nextTick(() => {
    const el = listRef.value
    if (el) el.scrollTop = el.scrollHeight
  })
}

async function onSend() {
  const text = input.value.trim()
  if (!text || chat.sending) return
  input.value = ''
  resetTextareaHeight()
  try {
    await chat.sendMessage(text)
  } catch {
    // 401 已由 auth.token watcher 处理，此处忽略
  }
  scrollToBottom()
}

function onStop() {
  chat.stopStreaming()
}

function onEnter(e) {
  // Enter 发送，Shift+Enter 换行
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    onSend()
  }
}

function autoGrow() {
  const el = textareaRef.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 160) + 'px'
}

function resetTextareaHeight() {
  const el = textareaRef.value
  if (el) el.style.height = 'auto'
}

function onLogout() {
  chat.stopStreaming()
  auth.logout()
  router.replace({ name: 'login' })
}

async function newChat() {
  if (chat.sending) chat.stopStreaming()
  await chat.createSession()
  scrollToBottom()
}

async function pickSession(id) {
  if (chat.sending) chat.stopStreaming()
  await chat.selectSession(id)
  scrollToBottom()
}

// 流式过程中内容持续增长，自动跟随到底部。
watch(
  () => chat.messages.map((m) => (m.role === 'assistant' ? m.content.length + m.stages.length : m.content.length)),
  () => scrollToBottom(),
)

// 401 或其它原因导致 token 被清 -> 回登录页。
watch(
  () => auth.token,
  (t) => {
    if (!t) router.replace({ name: 'login' })
  },
)

onMounted(async () => {
  try {
    await chat.fetchSessions()
  } catch {
    // 401 已由上面的 watcher 处理，此处忽略
  }
  scrollToBottom()
})
</script>

<template>
  <div class="chat-layout">
    <!-- 侧边栏：会话列表 -->
    <aside class="sidebar">
      <div class="sidebar-head">
        <div class="brand">八字命理</div>
        <div class="brand-sub">Lucky You</div>
      </div>

      <button class="new-btn" @click="newChat">+ 新对话</button>

      <div class="session-list">
        <div v-if="chat.loadingSessions && !chat.sessions.length" class="session-empty">加载中…</div>
        <div v-else-if="!chat.sessions.length" class="session-empty">暂无会话</div>
        <div
          v-for="s in chat.sessions"
          :key="s.session_id"
          class="session-item"
          :class="{ active: s.session_id === chat.currentSessionId }"
          :title="s.session_name"
          @click="pickSession(s.session_id)"
        >
          {{ s.session_name }}
        </div>
      </div>
    </aside>

    <!-- 主区域 -->
    <section class="main">
      <header class="topbar">
        <div class="title">{{ title }}</div>
        <div class="user">
          <span>{{ auth.username }}</span>
          <button class="btn-ghost" @click="onLogout">退出</button>
        </div>
      </header>

      <div ref="listRef" class="message-list">
        <div class="message-inner">
          <!-- 空状态 -->
          <div v-if="!chat.messages.length && !chat.loadingMessages" class="empty-state">
            <div class="big">☯</div>
            <div class="tip">
              请输入出生信息进行排盘分析，例如：<br />
              <code>男，1983-04-01 22:00:00</code><br />
              <code>女，2000-05-20 04:30:00</code>
            </div>
          </div>

          <div v-if="chat.loadingMessages" class="empty-state"><div class="tip">加载历史记录…</div></div>

          <!-- 消息流 -->
          <div
            v-for="(msg, i) in chat.messages"
            :key="i"
            class="msg"
            :class="msg.role"
          >
            <div class="bubble">
              <!-- assistant：先展示阶段性提示 -->
              <div v-if="msg.stages.length" class="stages">
                <div v-for="(st, j) in msg.stages" :key="j" class="stage">{{ st.content }}</div>
              </div>

              <!-- user：纯文本；assistant：markdown 渲染 -->
              <div v-if="msg.role === 'assistant'" class="content" v-html="renderMarkdown(msg.content)"></div>
              <div v-else class="content">{{ msg.content }}</div>

              <!-- 流式光标 -->
              <span v-if="msg.streaming" class="cursor">▍</span>

              <!-- 错误提示 -->
              <div v-if="msg.error" class="stage" style="border-left-color: var(--vermilion); color: var(--vermilion);">
                {{ msg.error }}
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- 输入区 -->
      <div class="input-area">
        <div class="input-inner">
          <div class="input-box">
            <textarea
              ref="textareaRef"
              v-model="input"
              rows="1"
              placeholder="输入出生信息，如：男，1983-04-01 22:00:00"
              @keydown="onEnter"
              @input="autoGrow"
            ></textarea>
            <button v-if="chat.sending" class="send" @click="onStop">停止</button>
            <button v-else class="send" :disabled="!input.trim()" @click="onSend">发送</button>
          </div>
          <div class="input-hint">Enter 发送 · Shift+Enter 换行</div>
        </div>
      </div>
    </section>
  </div>
</template>
