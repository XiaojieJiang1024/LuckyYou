<script setup>
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const router = useRouter()
const auth = useAuthStore()

const username = ref('')
const error = ref('')
const loading = ref(false)

async function onLogin() {
  if (loading.value) return
  error.value = ''
  loading.value = true
  try {
    await auth.login(username.value)
    router.replace({ name: 'chat' })
  } catch (e) {
    error.value = e?.message || '登录失败，请重试'
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="login-wrap">
    <div class="login-card">
      <div class="logo">八字命理</div>
      <div class="sub">Lucky You · 输入用户名即可开始</div>

      <form @submit.prevent="onLogin">
        <div class="field">
          <label for="username">用户名</label>
          <input
            id="username"
            v-model="username"
            type="text"
            placeholder="请输入用户名"
            autocomplete="username"
            :disabled="loading"
            autofocus
          />
        </div>

        <button class="btn btn-primary" type="submit" :disabled="loading || !username.trim()">
          {{ loading ? '进入中…' : '进入' }}
        </button>
      </form>

      <div class="login-error">{{ error }}</div>

      <div class="login-hint">
        首次输入的用户名会自动注册。<br />
        进入后可输入出生信息进行排盘分析，例如：<br />
        <code>男，1983-04-01 22:00:00</code>
      </div>
    </div>
  </div>
</template>
