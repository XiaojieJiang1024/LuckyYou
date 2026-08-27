import { defineStore } from 'pinia'
import { login as apiLogin } from '../api'

// token 即后端 /login 返回的 user_uuid；无独立密码体系，用户名即可登录/注册。
const TOKEN_KEY = 'luckyyou_token'
const NAME_KEY = 'luckyyou_username'

export const useAuthStore = defineStore('auth', {
  state: () => ({
    token: localStorage.getItem(TOKEN_KEY) || '',
    username: localStorage.getItem(NAME_KEY) || '',
  }),

  getters: {
    isLoggedIn: (state) => !!state.token,
  },

  actions: {
    /**
     * 用户名登录/注册。后端会自动创建用户并返回 user_uuid 作为 token。
     * 失败时抛出错误，由调用方决定如何展示。
     */
    async login(username) {
      const name = (username || '').trim()
      if (!name) throw new Error('请输入用户名')
      const data = await apiLogin(name)
      this.token = data.user_uuid
      this.username = data.username || name
      localStorage.setItem(TOKEN_KEY, this.token)
      localStorage.setItem(NAME_KEY, this.username)
      return data
    },

    logout() {
      this.token = ''
      this.username = ''
      localStorage.removeItem(TOKEN_KEY)
      localStorage.removeItem(NAME_KEY)
    },

    /** 401 等场景下由其它模块调用，仅清本地态。 */
    clear() {
      this.logout()
    },

    /** 请求层报 401 时，统一在此处理：清登录态。返回 true 表示确实被清了。 */
    handleUnauthorized() {
      if (this.token) {
        this.logout()
        return true
      }
      return false
    },
  },
})
