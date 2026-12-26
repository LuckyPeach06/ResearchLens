"use strict";

/**
 * 研镜 ResearchLens 聊天页面交互脚本。
 *
 * 页面职责
 * --------
 * 1. **两态切换**：首页态（#home-view）与工作台态（#workspace-view）；
 *    首页发送问题或打开历史会话后进入工作台，点击“开启新对话”回到首页；
 * 2. **会话管理**：调用 `/sessions` 列表 / 详情 / 删除，按时间分组展示，
 *    支持前端搜索过滤；同一会话的后续提问自动携带 `thread_id`；
 * 3. **流式问答**：调用 `/chat` SSE，按 `start / progress / answer / done /
 *    error` 事件更新研究过程卡片、答案正文、校验徽标、引用与提示；
 * 4. **状态与错误**：调用 `/health` 展示服务状态；把 429/413/422 等 HTTP
 *    错误与 SSE 错误转换为用户可读提示，并提供重试与停止生成。
 *
 * 安全约定
 * --------
 * 所有来自接口或模型的文本都通过 textContent 写入 DOM，不拼接 HTML 字符串，
 * 不执行任何动态脚本；心跳注释行（以 ":" 开头）直接忽略。
 */
(function () {
  "use strict";

  /* ------------------------------ 常量 ------------------------------ */

  const API_SESSIONS = "/sessions";
  const API_CHAT = "/chat";
  const API_HEALTH = "/health";
  const API_AUTH = "/auth";
  const MAX_QUESTION_LENGTH = 2000;
  const SESSION_LIST_LIMIT = 50;
  const MOBILE_MEDIA_QUERY = "(max-width: 768px)";

  /** 研究过程节点中文名称（与后端节点名一一对应）。 */
  const NODE_LABELS = Object.freeze({
    prepare_turn: "准备对话",
    router: "理解问题",
    direct_reply: "固定回复",
    plan: "规划步骤",
    parse_params: "解析参数",
    retrieve: "检索公告",
    act: "查询数据",
    answer: "生成回答",
    verify: "校验答案",
    prepare_retry: "调整重试",
  });

  /** 问题范围与意图中文标签（来自 /chat 的 answer 事件与 progress 摘要）。 */
  const INTENT_LABELS = Object.freeze({
    fact: "事实查询",
    compare: "对比分析",
    analyze: "诊股分析",
    screen: "条件选股",
    backtest: "因子回测",
    chitchat: "寒暄",
    out_of_scope: "非投研问题",
    restricted: "合规限制",
  });

  /** 范围/合规类直接回复意图：不显示校验徽标与引用区。 */
  const DIRECT_REPLY_INTENTS = new Set(["chitchat", "out_of_scope", "restricted"]);

  /** 工具名中文标签（与工具层真实函数名保持一致）。 */
  const TOOL_LABELS = Object.freeze({
    search_disclosures: "公告检索",
    get_financials: "财务查询",
    calc_metrics: "指标计算",
    screen_stocks: "条件选股",
    export_excel: "导出 Excel",
  });

  /** 后端/前端错误码对应的可读文案。 */
  const ERROR_MESSAGES = Object.freeze({
    rate_limited: "请求过于频繁，请稍后重试",
    request_too_large: "问题内容过长，请精简后重试",
    unsupported_media_type: "请求格式不受支持",
    session_not_found: "会话不存在或已过期",
    session_store_unavailable: "会话服务暂不可用",
    stream_error: "生成过程出现异常，请稍后重试",
    timeout: "请求处理超时，请稍后重试",
  });

  /* ------------------------------ 全局状态 ------------------------------ */

  const state = {
    view: "home",
    authMode: "login",
    currentUser: null,
    sessions: [],
    activeSessionId: null,
    isStreaming: false,
    abortController: null,
    stopRequested: false,
    currentAssistant: null,
    toastTimer: null,
  };

  const dom = {};

  /* ------------------------------ DOM 工具 ------------------------------ */

  /**
   * 按 id 查询 DOM 元素。
   * @param {string} id 元素 id
   * @returns {HTMLElement}
   */
  function byId(id) {
    return document.getElementById(id);
  }

  /** 缓存页面中需要频繁访问的 DOM 元素与模板。 */
  function cacheDom() {
    dom.app = byId("app");
    dom.authView = byId("auth-view");
    dom.authForm = byId("auth-form");
    dom.authTitle = byId("auth-title");
    dom.authUsername = byId("auth-username");
    dom.authPassword = byId("auth-password");
    dom.authPasswordToggle = byId("auth-password-toggle");
    dom.authConfirmWrap = byId("auth-confirm-wrap");
    dom.authConfirmPassword = byId("auth-confirm-password");
    dom.authConfirmToggle = byId("auth-confirm-toggle");
    dom.authSubmit = byId("auth-submit");
    dom.authSwitch = byId("auth-switch");
    dom.authError = byId("auth-error");
    dom.currentUserEl = byId("current-user");
    dom.logoutBtn = byId("logout-btn");
    dom.homeView = byId("home-view");
    dom.homeSidebarBtn = byId("home-sidebar-btn");
    dom.homeSearchBtn = byId("home-search-btn");
    dom.homeNewChatBtn = byId("home-new-chat-btn");
    dom.homeForm = byId("home-form");
    dom.homeInput = byId("home-input");
    dom.homeCharCount = byId("home-char-count");
    dom.homeSendBtn = byId("home-send-btn");
    dom.workspaceView = byId("workspace-view");
    dom.sidebarOverlay = byId("sidebar-overlay");
    dom.sidebar = byId("sidebar");
    dom.sidebarSearchBtn = byId("sidebar-search-btn");
    dom.sidebarToggle = byId("sidebar-toggle");
    dom.newChatBtn = byId("new-chat-btn");
    dom.sessionList = byId("session-list");
    dom.sessionEmpty = byId("session-empty");
    dom.sidebarHealth = byId("sidebar-health");
    dom.sidebarHealthText = byId("sidebar-health-text");
    dom.sidebarOpenBtn = byId("sidebar-open-btn");
    dom.workspaceSearchBtn = byId("workspace-search-btn");
    dom.workspaceNewChatBtn = byId("workspace-new-chat-btn");
    dom.chatTitle = byId("chat-title");
    dom.emptyWorkspace = byId("empty-workspace");
    dom.messages = byId("messages");
    dom.composerForm = byId("composer-form");
    dom.questionInput = byId("question-input");
    dom.charCount = byId("char-count");
    dom.stopBtn = byId("stop-btn");
    dom.sendBtn = byId("send-btn");
    dom.toast = byId("toast");
    dom.tplSessionItem = byId("tpl-session-item");
    dom.tplUserMessage = byId("tpl-user-message");
    dom.tplAssistantMessage = byId("tpl-assistant-message");
    dom.tplProcessStep = byId("tpl-process-step");
    dom.tplCitationItem = byId("tpl-citation-item");
    dom.tplNoticeItem = byId("tpl-notice-item");
    dom.tplSearchResult = byId("tpl-search-result");
    dom.searchModal = byId("search-modal");
    dom.searchModalBackdrop = byId("search-modal-backdrop");
    dom.searchModalInput = byId("search-modal-input");
    dom.searchModalClose = byId("search-modal-close");
    dom.searchModalResults = byId("search-modal-results");
  }

  /** 克隆模板内容（返回 DocumentFragment，调用方可直接 appendChild）。 */
  function cloneTemplate(template) {
    return template.content.cloneNode(true);
  }

  /** 判断当前是否处于窄屏布局（<= 768px）。 */
  function isMobileLayout() {
    return typeof window.matchMedia === "function" && window.matchMedia(MOBILE_MEDIA_QUERY).matches;
  }

  /** 在页面底部显示 3 秒轻提示。 */
  function showToast(message) {
    if (!message) return;
    dom.toast.textContent = message;
    dom.toast.hidden = false;
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(function () {
      dom.toast.hidden = true;
    }, 3000);
  }

  /* ------------------------------ 值规整工具 ------------------------------ */

  function toText(value) {
    return typeof value === "string" ? value : "";
  }

  function toNumber(value) {
    return typeof value === "number" && Number.isFinite(value) ? value : null;
  }

  function asArray(value) {
    return Array.isArray(value) ? value : [];
  }

  /* ------------------------------ HTTP 请求 ------------------------------ */

  /**
   * 把非 2xx 响应转换为用户可读的错误文案（优先使用后端统一错误码）。
   * @param {Response} response fetch 响应
   * @param {object|null} payload 解析后的 JSON 错误体
   * @returns {string}
   */
  function buildHttpErrorMessage(response, payload) {
    const status = response.status;
    const code = payload && typeof payload.code === "string" ? payload.code : "";
    let message = "";
    if (code && ERROR_MESSAGES[code]) {
      message = ERROR_MESSAGES[code];
    } else if (payload && typeof payload.message === "string" && payload.message.trim()) {
      message = payload.message.trim();
    } else if (status === 429) {
      message = "请求过于频繁，请稍后重试";
    } else if (status === 413) {
      message = "问题内容过长，请精简后重试";
    } else if (status === 422) {
      message = "问题格式不合法，请检查后重试";
    } else if (status >= 500) {
      message = "服务暂时不可用，请稍后重试";
    } else {
      message = "请求失败，请稍后重试";
    }
    if (status === 429) {
      const retryAfter = response.headers ? response.headers.get("Retry-After") : null;
      const seconds = Number(retryAfter);
      if (Number.isFinite(seconds) && seconds > 0) {
        message += "（约 " + Math.ceil(seconds) + " 秒后可重试）";
      }
    }
    return message;
  }

  /**
   * 发送 JSON 请求并在非 2xx 时抛出带 status / code 的 Error。
   * @param {string} url 请求地址
   * @param {RequestInit} [options] fetch 选项
   * @returns {Promise<any>}
   */
  async function requestJson(url, options) {
    const requestOptions = Object.assign(
      { credentials: "same-origin" },
      options || {}
    );
    const response = await fetch(url, requestOptions);
    if (!response.ok) {
      let payload = null;
      try {
        payload = await response.json();
      } catch (error) {
        payload = null;
      }
      if (response.status === 401 && !String(url).startsWith("/auth/")) {
        showAuthView("login");
      }
      const requestError = new Error(buildHttpErrorMessage(response, payload));
      requestError.status = response.status;
      requestError.code = payload && typeof payload.code === "string" ? payload.code : "";
      throw requestError;
    }
    if (response.status === 204) return null;
    try {
      return await response.json();
    } catch (error) {
      return null;
    }
  }

  /* ------------------------------ 视图切换 ------------------------------ */

  /** 把当前视图与会话 ID 同步到地址栏（保存在 ?session= 参数中，刷新可恢复）。 */
  function syncUrl() {
    if (typeof window.history.replaceState !== "function") return;
    const url = new URL(window.location.href);
    if (state.view === "workspace" && state.activeSessionId) {
      url.searchParams.set("session", state.activeSessionId);
    } else {
      url.searchParams.delete("session");
    }
    window.history.replaceState({}, "", url.toString());
  }

  /** 关闭窄屏侧栏抽屉（同时隐藏遮罩）。 */
  function closeSidebarDrawer() {
    dom.workspaceView.classList.remove("sidebar-open");
    dom.sidebarOverlay.hidden = true;
  }

  /** 打开窄屏侧栏抽屉（显示遮罩）。 */
  function openSidebarDrawer() {
    dom.workspaceView.classList.add("sidebar-open");
    dom.sidebarOverlay.hidden = false;
  }

  /** 切换到首页态（极简欢迎页）。 */
  function showHome() {
    state.view = "home";
    dom.app.dataset.view = "home";
    dom.app.dataset.auth = "authenticated";
    dom.authView.hidden = true;
    dom.homeView.hidden = false;
    dom.workspaceView.hidden = true;
    closeSidebarDrawer();
    syncUrl();
  }

  /** 切换到工作台态（侧栏 + 消息列 + 底部输入区）。 */
  function showWorkspace() {
    state.view = "workspace";
    dom.app.dataset.view = "workspace";
    dom.app.dataset.auth = "authenticated";
    dom.authView.hidden = true;
    dom.homeView.hidden = true;
    dom.workspaceView.hidden = false;
    closeSidebarDrawer();
    syncUrl();
  }

  /* ------------------------------ 登录 / 注册视图 ------------------------------ */

  /** 清空登录/注册错误提示。 */
  function clearAuthError() {
    dom.authError.textContent = "";
    dom.authError.hidden = true;
  }

  /** 在登录/注册表单内显示错误提示。 */
  function showAuthError(message) {
    dom.authError.textContent = message || "操作失败，请稍后重试";
    dom.authError.hidden = false;
  }

  /** 重置密码可见性按钮的文案与输入类型。 */
  function resetPasswordInput(input, button, label) {
    input.type = "password";
    button.setAttribute("aria-label", label);
    button.title = label;
  }

  /** 切换某个密码框的明文/密文显示。 */
  function togglePasswordVisibility(input, button, showLabel, hideLabel) {
    const showPlain = input.type === "password";
    input.type = showPlain ? "text" : "password";
    const label = showPlain ? hideLabel : showLabel;
    button.setAttribute("aria-label", label);
    button.title = label;
  }

  /** 在登录态与注册态之间切换表单文案、确认密码框与输入属性。 */
  function setAuthMode(mode) {
    state.authMode = mode === "register" ? "register" : "login";
    const isRegister = state.authMode === "register";
    clearAuthError();
    dom.authTitle.textContent = isRegister ? "注册研镜" : "登录研镜";
    dom.authUsername.placeholder = "请输入用户名";
    dom.authUsername.autocomplete = "username";
    dom.authPassword.value = "";
    dom.authConfirmPassword.value = "";
    resetPasswordInput(dom.authPassword, dom.authPasswordToggle, "显示密码");
    resetPasswordInput(
      dom.authConfirmPassword,
      dom.authConfirmToggle,
      "显示确认密码"
    );
    dom.authConfirmWrap.hidden = !isRegister;
    dom.authPassword.placeholder = isRegister
      ? "请输入密码（至少 6 位）"
      : "请输入密码";
    dom.authPassword.autocomplete = isRegister
      ? "new-password"
      : "current-password";
    dom.authSubmit.textContent = isRegister ? "注册并登录" : "登录";
    dom.authSwitch.textContent = isRegister ? "已有账号？去登录" : "立即注册";
    dom.authUsername.focus();
  }

  /** 显示独立登录/注册视图：隐藏首页/工作台，关闭弹窗并清空当前用户状态。 */
  function showAuthView(mode) {
    resetStreamState();
    closeSessionMenus();
    closeSearchModal();
    closeSidebarDrawer();
    state.view = "auth";
    state.currentUser = null;
    dom.app.dataset.view = "auth";
    dom.app.dataset.auth = "guest";
    dom.homeView.hidden = true;
    dom.workspaceView.hidden = true;
    dom.authView.hidden = false;
    dom.currentUserEl.textContent = "";
    setAuthMode(mode || "login");
  }

  /** 登录/注册成功后进入首页（或按 URL 的 ?session= 恢复历史会话）。 */
  function enterAuthenticatedApp(user) {
    state.currentUser = user || null;
    dom.app.dataset.auth = "authenticated";
    dom.authView.hidden = true;
    dom.currentUserEl.textContent = state.currentUser
      ? state.currentUser.username
      : "";
    dom.currentUserEl.title = state.currentUser
      ? "当前用户：" + state.currentUser.username
      : "当前用户";
    refreshHealth();
    const params = new URLSearchParams(window.location.search);
    const sessionId = params.get("session");
    if (sessionId) {
      refreshSessions();
      openSession(sessionId);
    } else {
      refreshSessions();
      showHome();
    }
  }

  /** 查询当前登录用户；未登录返回 null。 */
  async function fetchCurrentUser() {
    try {
      const response = await fetch(API_AUTH + "/me", {
        credentials: "same-origin",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) return null;
      const data = await response.json();
      return data && typeof data.username === "string" ? data : null;
    } catch (error) {
      console.warn("检查登录状态失败", error);
      return null;
    }
  }

  /** 提交登录或注册表单：前端基础校验 → 调用 /auth/login|register → 进入应用。 */
  async function submitAuth(event) {
    if (event) event.preventDefault();
    clearAuthError();
    const mode = state.authMode;
    const username = dom.authUsername.value.trim();
    const password = dom.authPassword.value;
    const confirmPassword = dom.authConfirmPassword.value;

    if (!username) {
      showAuthError("请输入用户名");
      dom.authUsername.focus();
      return;
    }
    if (!password) {
      showAuthError("请输入密码");
      dom.authPassword.focus();
      return;
    }
    if (mode === "register") {
      if (password.length < 6) {
        showAuthError("密码长度不能少于 6 位");
        dom.authPassword.focus();
        return;
      }
      if (password !== confirmPassword) {
        showAuthError("两次输入的密码不一致");
        dom.authConfirmPassword.focus();
        return;
      }
    }

    dom.authSubmit.disabled = true;
    dom.authSubmit.textContent = "处理中…";
    try {
      const endpoint = API_AUTH + (mode === "register" ? "/register" : "/login");
      const user = await requestJson(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username, password: password }),
      });
      dom.authPassword.value = "";
      dom.authConfirmPassword.value = "";
      enterAuthenticatedApp(user);
    } catch (error) {
      showAuthError(error && error.message ? error.message : "操作失败，请稍后重试");
    } finally {
      dom.authSubmit.disabled = false;
      dom.authSubmit.textContent =
        state.authMode === "register" ? "注册并登录" : "登录";
    }
  }

  /** 退出登录：调用 /auth/logout 清 Cookie/令牌，清空本地状态并回到登录视图。 */
  async function logout() {
    try {
      await fetch(API_AUTH + "/logout", {
        method: "POST",
        credentials: "same-origin",
      });
    } catch (error) {
      console.warn("退出登录请求失败", error);
    }
    resetStreamState();
    state.activeSessionId = null;
    state.sessions = [];
    state.currentUser = null;
    dom.messages.replaceChildren();
    dom.sessionList.replaceChildren();
    dom.homeInput.value = "";
    dom.questionInput.value = "";
    autoResize(dom.homeInput);
    autoResize(dom.questionInput);
    if (typeof window.history.replaceState === "function") {
      const url = new URL(window.location.href);
      url.searchParams.delete("session");
      window.history.replaceState({}, "", url.toString());
    }
    showAuthView("login");
  }

  /** 中止当前流式请求并清空流式状态（切换会话 / 新建对话前调用）。 */
  function resetStreamState() {
    if (state.abortController) {
      state.stopRequested = true;
      try {
        state.abortController.abort();
      } catch (error) {
        console.warn("中止流式请求失败", error);
      }
    }
    state.isStreaming = false;
    state.abortController = null;
    state.currentAssistant = null;
    updateComposerState();
  }

  /* ------------------------------ 会话列表 ------------------------------ */

  /**
   * 把会话按最近活跃时间归入时间分组。
   * 分组顺序：今天 / 昨天 / 7 天内 / 30 天内 / 更早按 YYYY-MM 倒序。
   * @param {Array<object>} sessions 会话数组（后端已按 updated_at 倒序）
   * @param {Date} [now] 当前时间，默认 new Date()
   * @returns {Array<{label: string, items: Array<object>}>}
   */
  function groupSessionsByTime(sessions, now) {
    const reference = now instanceof Date ? now : new Date();
    const groups = new Map();
    for (const session of sessions) {
      const label = sessionGroupLabel(session.updated_at, reference);
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(session);
    }
    const result = [];
    groups.forEach(function (items, label) {
      result.push({ label: label, items: items });
    });
    return result;
  }

  /**
   * 计算单个会话所属的时间分组标签。
   * @param {string} updatedAt ISO-8601 时间字符串
   * @param {Date} now 当前时间
   * @returns {string}
   */
  function sessionGroupLabel(updatedAt, now) {
    const date = new Date(updatedAt);
    if (Number.isNaN(date.getTime())) return "更早";
    const startOfDay = function (value) {
      return new Date(value.getFullYear(), value.getMonth(), value.getDate());
    };
    const dayDiff = Math.round((startOfDay(now) - startOfDay(date)) / 86400000);
    if (dayDiff <= 0) return "今天";
    if (dayDiff === 1) return "昨天";
    if (dayDiff <= 7) return "7 天内";
    if (dayDiff <= 30) return "30 天内";
    const month = String(date.getMonth() + 1).padStart(2, "0");
    return date.getFullYear() + "-" + month;
  }

  /** 关闭所有会话项的“更多操作”菜单。 */
  function closeSessionMenus() {
    document.querySelectorAll(".session-menu").forEach(function (menu) {
      menu.hidden = true;
    });
    document.querySelectorAll(".session-item.menu-open").forEach(function (item) {
      item.classList.remove("menu-open");
    });
  }

  /** 根据当前会话列表渲染左侧栏会话列表（搜索过滤在搜索弹窗中进行）。 */
  function renderSessionList() {
    dom.sessionList.replaceChildren();
    if (!state.sessions.length) {
      dom.sessionEmpty.hidden = false;
      dom.sessionEmpty.textContent = "暂无历史会话";
      return;
    }
    dom.sessionEmpty.hidden = true;
    const groups = groupSessionsByTime(state.sessions);
    for (const group of groups) {
      const groupEl = document.createElement("div");
      groupEl.className = "session-group";
      const labelEl = document.createElement("div");
      labelEl.className = "session-group-label";
      labelEl.textContent = group.label;
      groupEl.appendChild(labelEl);
      for (const session of group.items) {
        groupEl.appendChild(createSessionItem(session));
      }
      dom.sessionList.appendChild(groupEl);
    }
  }

  /**
   * 构造单个会话列表项（标题 + 更多操作菜单）。
   * @param {object} session 会话元数据
   * @returns {DocumentFragment}
   */
  function createSessionItem(session) {
    const fragment = cloneTemplate(dom.tplSessionItem);
    const item = fragment.querySelector(".session-item");
    const openBtn = fragment.querySelector(".session-open");
    const titleEl = fragment.querySelector(".session-title");
    const moreBtn = fragment.querySelector(".session-more");
    const menu = fragment.querySelector(".session-menu");
    const deleteBtn = fragment.querySelector(".session-delete");
    const title = session.title || "新对话";
    item.dataset.sessionId = session.session_id;
    if (session.session_id === state.activeSessionId) item.classList.add("active");
    titleEl.textContent = title;
    openBtn.title = title;
    openBtn.addEventListener("click", function () {
      closeSessionMenus();
      openSession(session.session_id);
    });
    moreBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      const wasOpen = !menu.hidden;
      closeSessionMenus();
      if (!wasOpen) {
        menu.hidden = false;
        item.classList.add("menu-open");
      }
    });
    deleteBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      closeSessionMenus();
      requestSessionDelete(session);
    });
    return fragment;
  }

  /** 弹出确认框并删除会话。 */
  function requestSessionDelete(session) {
    const title = session.title || "新对话";
    if (window.confirm("确定删除会话「" + title + "」吗？")) {
      deleteSessionById(session.session_id);
    }
  }

  /** 调用 DELETE /sessions/{id} 并更新本地列表。 */
  async function deleteSessionById(sessionId) {
    try {
      await requestJson(API_SESSIONS + "/" + encodeURIComponent(sessionId), { method: "DELETE" });
    } catch (error) {
      if (error.status === 401) return;
      if (error.status !== 404) {
        showToast(error.message || "删除会话失败");
        return;
      }
    }
    state.sessions = state.sessions.filter(function (item) {
      return item.session_id !== sessionId;
    });
    if (state.activeSessionId === sessionId) {
      newChat({ noFocus: true });
    } else {
      renderSessionList();
    }
  }

  /** 从后端刷新会话列表，并同步当前会话标题。 */
  async function refreshSessions() {
    try {
      const data = await requestJson(API_SESSIONS + "?limit=" + SESSION_LIST_LIMIT);
      state.sessions = data && Array.isArray(data.sessions) ? data.sessions : [];
    } catch (error) {
      if (error && error.status === 401) return;
      console.warn("加载会话列表失败", error);
      showToast("会话列表加载失败");
    }
    renderSessionList();
    updateChatTitle();
  }

  /** 根据当前会话更新顶栏标题。 */
  function updateChatTitle() {
    if (!state.activeSessionId) {
      dom.chatTitle.textContent = "新对话";
      return;
    }
    const session = state.sessions.find(function (item) {
      return item.session_id === state.activeSessionId;
    });
    if (session && !dom.chatTitle.dataset.loading) {
      dom.chatTitle.textContent = session.title || "新对话";
    }
  }

  /* ------------------------------ 会话打开 / 新建 ------------------------------ */

  /**
   * 打开指定会话：切换到工作台态并加载历史消息。
   * @param {string} sessionId 会话 ID（即 thread_id）
   */
  async function openSession(sessionId) {
    if (!sessionId) return;
    const keepCollapsed = state.view === "workspace" && dom.workspaceView.classList.contains("sidebar-collapsed");
    resetStreamState();
    closeSearchModal();
    closeSessionMenus();
    state.activeSessionId = sessionId;
    dom.messages.replaceChildren();
    dom.emptyWorkspace.hidden = true;
    if (!keepCollapsed) dom.workspaceView.classList.remove("sidebar-collapsed");
    showWorkspace();
    syncUrl();
    renderSessionList();
    const known = state.sessions.find(function (item) {
      return item.session_id === sessionId;
    });
    dom.chatTitle.textContent = known ? known.title || "新对话" : "加载中…";
    try {
      const detail = await requestJson(API_SESSIONS + "/" + encodeURIComponent(sessionId));
      if (state.activeSessionId !== sessionId) return;
      dom.chatTitle.textContent = (detail && detail.title) || "新对话";
      renderHistoryMessages(detail && Array.isArray(detail.messages) ? detail.messages : []);
      renderSessionList();
    } catch (error) {
      if (state.activeSessionId !== sessionId) return;
      if (error.status === 401) return;
      showToast(error.message || "会话加载失败");
      if (error.code === "session_not_found" || error.status === 404) {
        state.sessions = state.sessions.filter(function (item) {
          return item.session_id !== sessionId;
        });
        state.activeSessionId = null;
        dom.messages.replaceChildren();
        showHome();
        renderSessionList();
      }
    }
  }

  /**
   * 新建对话：中止进行中的请求，清空消息与输入，回到首页态。
   * @param {{noFocus?: boolean}} [options]
   */
  function newChat(options) {
    const opts = options || {};
    resetStreamState();
    closeSearchModal();
    closeSessionMenus();
    state.activeSessionId = null;
    dom.questionInput.value = "";
    dom.homeInput.value = "";
    autoResize(dom.homeInput);
    autoResize(dom.questionInput);
    dom.messages.replaceChildren();
    dom.emptyWorkspace.hidden = true;
    dom.chatTitle.textContent = "新对话";
    showHome();
    updateComposerState();
    if (!opts.noFocus) dom.homeInput.focus();
  }

  /**
   * 从首页进入会话列表视图（点击首页侧栏图标时使用）。
   * 桌面端显示侧栏 + 中间引导文案；窄屏自动打开侧栏抽屉。
   */
  function openWorkspaceList() {
    resetStreamState();
    closeSearchModal();
    closeSessionMenus();
    state.activeSessionId = null;
    dom.messages.replaceChildren();
    dom.chatTitle.textContent = "新对话";
    dom.emptyWorkspace.textContent = "从左侧选择会话，或点击「开启新对话」开始。";
    dom.emptyWorkspace.hidden = false;
    dom.workspaceView.classList.remove("sidebar-collapsed");
    showWorkspace();
    syncUrl();
    renderSessionList();
    refreshSessions();
    if (isMobileLayout()) openSidebarDrawer();
  }

  /* ------------------------------ 健康状态 ------------------------------ */

  /** 更新侧栏底部健康状态点与文案。 */
  function setHealthStatus(status, text) {
    dom.sidebarHealth.dataset.status = status;
    dom.sidebarHealthText.textContent = text;
  }

  /** 调用 GET /health 刷新服务状态。 */
  async function refreshHealth() {
    try {
      const data = await requestJson(API_HEALTH);
      const version = data && data.version ? "v" + data.version : "";
      setHealthStatus("ok", version ? "服务正常 · " + version : "服务正常");
    } catch (error) {
      setHealthStatus("error", "服务异常");
    }
  }

  /* ------------------------------ 消息渲染 ------------------------------ */

  /** 把消息容器滚动到底部。 */
  function scrollToBottom() {
    if (!dom.messages) return;
    dom.messages.scrollTop = dom.messages.scrollHeight;
  }

  /**
   * 构造用户消息节点（左对齐纯文本）。
   * @param {string} text 用户问题
   * @returns {HTMLElement}
   */
  function createUserMessage(text) {
    const fragment = cloneTemplate(dom.tplUserMessage);
    const root = fragment.querySelector(".message-user");
    fragment.querySelector(".user-text").textContent = text || "";
    return root;
  }

  /** 向消息列追加一条用户消息。 */
  function appendUserMessage(text) {
    const node = createUserMessage(text);
    dom.messages.appendChild(node);
    scrollToBottom();
    return node;
  }

  /**
   * 创建助手消息结构并绑定复制 / 重试事件。
   * @param {{streaming?: boolean}} [options] streaming=false 用于历史消息
   * @returns {object} assistant 状态对象（含 root、refs、steps 等）
   */
  function createAssistantMessage(options) {
    const opts = options || {};
    const fragment = cloneTemplate(dom.tplAssistantMessage);
    const root = fragment.querySelector(".message-assistant");
    const refs = {
      processCard: root.querySelector(".process-card"),
      processSteps: root.querySelector(".process-steps"),
      processState: root.querySelector(".process-state"),
      meta: root.querySelector(".answer-meta"),
      intentBadge: root.querySelector(".badge-intent"),
      verifyBadge: root.querySelector(".badge-verify"),
      retryBadge: root.querySelector(".badge-retry"),
      answerText: root.querySelector(".answer-text"),
      citations: root.querySelector(".answer-citations"),
      citationList: root.querySelector(".citation-list"),
      notices: root.querySelector(".answer-notices"),
      noticeList: root.querySelector(".notice-list"),
      actions: root.querySelector(".answer-actions"),
      copyBtn: root.querySelector(".copy-btn"),
      traceChip: root.querySelector(".trace-chip"),
      loading: root.querySelector(".assistant-loading"),
      stoppedNote: root.querySelector(".stopped-note"),
      error: root.querySelector(".message-error"),
      errorText: root.querySelector(".error-text"),
      retryBtn: root.querySelector(".retry-btn"),
    };
    const assistant = {
      root: root,
      refs: refs,
      steps: [],
      question: "",
      answered: false,
      failed: false,
      stopped: false,
      closed: false,
    };
    if (opts.streaming === false) {
      refs.loading.hidden = true;
      refs.processCard.hidden = true;
    }
    refs.copyBtn.addEventListener("click", function () {
      copyAssistantAnswer(assistant);
    });
    refs.retryBtn.addEventListener("click", function () {
      retryAssistant(assistant);
    });
    return assistant;
  }

  /** 重试前把助手消息恢复到初始“分析中”状态。 */
  function resetAssistantMessage(assistant) {
    assistant.steps = [];
    assistant.answered = false;
    assistant.failed = false;
    assistant.stopped = false;
    assistant.closed = false;
    const refs = assistant.refs;
    refs.processSteps.replaceChildren();
    refs.processCard.hidden = false;
    refs.processCard.open = true;
    refs.processState.textContent = "分析中…";
    refs.meta.hidden = true;
    refs.intentBadge.hidden = true;
    refs.verifyBadge.hidden = true;
    refs.retryBadge.hidden = true;
    refs.answerText.textContent = "";
    refs.answerText.hidden = true;
    refs.citations.hidden = true;
    refs.citationList.replaceChildren();
    refs.notices.hidden = true;
    refs.noticeList.replaceChildren();
    refs.actions.hidden = true;
    refs.traceChip.hidden = true;
    refs.loading.hidden = false;
    refs.stoppedNote.hidden = true;
    refs.error.hidden = true;
    refs.errorText.textContent = "";
    scrollToBottom();
  }

  /** 构造历史会话中的助手文本消息（无研究过程 / 引用 / 校验信息）。 */
  function createHistoryAssistantMessage(content) {
    const assistant = createAssistantMessage({ streaming: false });
    assistant.refs.processCard.hidden = true;
    assistant.refs.meta.hidden = true;
    assistant.refs.answerText.textContent = content || "";
    assistant.refs.answerText.hidden = false;
    assistant.refs.actions.hidden = false;
    assistant.refs.loading.hidden = true;
    return assistant.root;
  }

  /**
   * 渲染历史会话消息（GET /sessions/{id} 的 messages 字段）。
   * 只有 user / assistant 角色会展示，其他角色忽略。
   * @param {Array<object>} messages 消息数组
   */
  function renderHistoryMessages(messages) {
    dom.messages.replaceChildren();
    const valid = Array.isArray(messages) ? messages : [];
    if (!valid.length) {
      dom.emptyWorkspace.textContent = "这个会话还没有消息，问点什么吧。";
      dom.emptyWorkspace.hidden = false;
      return;
    }
    dom.emptyWorkspace.hidden = true;
    for (const item of valid) {
      if (!item || typeof item !== "object") continue;
      const content = typeof item.content === "string" ? item.content : "";
      if (item.role === "user") {
        dom.messages.appendChild(createUserMessage(content));
      } else if (item.role === "assistant") {
        dom.messages.appendChild(createHistoryAssistantMessage(content));
      }
    }
    scrollToBottom();
  }

  /* ------------------------------ 研究过程摘要 ------------------------------ */

  /**
   * 把 progress 事件的 summary 转成单行中文说明。
   * @param {string} node 节点名
   * @param {object} summary 安全摘要
   * @returns {string}
   */
  function formatProgressSummary(node, summary) {
    const data = summary && typeof summary === "object" ? summary : {};
    if (node === "prepare_turn") return "重置本轮上下文";
    if (node === "router") {
      const intent = toText(data.intent);
      return intent ? INTENT_LABELS[intent] || intent : "";
    }
    if (node === "plan") {
      const tools = asArray(data.tools)
        .filter(function (tool) { return typeof tool === "string" && tool; })
        .map(function (tool) { return TOOL_LABELS[tool] || tool; });
      return tools.length ? "工具：" + tools.join("、") : "";
    }
    if (node === "parse_params") {
      const parts = [];
      const codes = asArray(data.codes).filter(function (item) { return typeof item === "string" && item; });
      const code = toText(data.code);
      const symbols = codes.length ? codes : code ? [code] : [];
      if (symbols.length) parts.push(symbols.join("、"));
      const timeScope = data.time_scope && typeof data.time_scope === "object" ? data.time_scope : {};
      const periods = asArray(timeScope.periods).filter(function (item) { return typeof item === "string" && item; });
      const years = asArray(timeScope.years).filter(function (item) { return typeof item === "number"; });
      if (periods.length) parts.push(periods.join("、"));
      else if (years.length) parts.push(years.join("、") + " 年");
      return parts.join(" · ");
    }
    if (node === "retrieve") {
      const parts = [];
      const docsCount = toNumber(data.docs_count);
      const citationsCount = toNumber(data.citations_count);
      if (docsCount !== null) parts.push("检索 " + docsCount + " 条片段");
      if (citationsCount !== null) parts.push("引用 " + citationsCount + " 处");
      return parts.join(" · ");
    }
    if (node === "act") {
      const tools = asArray(data.tools)
        .filter(function (item) { return item && typeof item === "object"; })
        .map(function (item) {
          const name = TOOL_LABELS[item.name] || toText(item.name) || "工具";
          const status = item.status === "ok" ? "成功" : item.status === "error" ? "失败" : "";
          return status ? name + " " + status : name;
        });
      if (tools.length) {
        const shown = tools.slice(0, 5).join("、");
        return tools.length > 5 ? "工具：" + shown + " 等 " + tools.length + " 项" : "工具：" + shown;
      }
      const count = toNumber(data.tool_results_count);
      return count !== null ? "工具调用 " + count + " 次" : "";
    }
    if (node === "answer") {
      const length = toNumber(data.answer_length);
      return length !== null ? "生成 " + length + " 字" : "";
    }
    if (node === "verify") {
      const passed = data.verify_passed === true;
      let text = passed ? "通过" : "未通过";
      const errors = toNumber(data.verify_errors_count);
      if (!passed && errors !== null) text += "（" + errors + " 项问题）";
      const target = toText(data.retry_target);
      if (target) text += " · 回到 " + (NODE_LABELS[target] || target);
      return text;
    }
    if (node === "prepare_retry") {
      const target = toText(data.retry_target);
      const count = toNumber(data.retry_count);
      let text = count !== null ? "第 " + count + " 次重试" : "准备重试";
      if (target) text += " · 回到 " + (NODE_LABELS[target] || target);
      return text;
    }
    return "";
  }

  /**
   * 向助手消息的研究过程卡片追加一个节点步骤。
   * @param {object} assistant 助手消息状态对象
   * @param {string} node 节点名
   * @param {object} summary 安全摘要
   */
  function appendProgressStep(assistant, node, summary) {
    const nodeName = toText(node);
    const label = NODE_LABELS[nodeName] || nodeName || "处理中";
    const detail = formatProgressSummary(nodeName, summary);
    const fragment = cloneTemplate(dom.tplProcessStep);
    fragment.querySelector(".step-name").textContent = label;
    const summaryEl = fragment.querySelector(".step-summary");
    summaryEl.textContent = detail;
    summaryEl.hidden = !detail;
    assistant.refs.processSteps.appendChild(fragment);
    assistant.steps.push({ node: nodeName, summary: summary || {} });
    assistant.refs.processCard.hidden = false;
    assistant.refs.processCard.open = true;
    assistant.refs.processState.textContent = "分析中…（" + assistant.steps.length + " 步）";
    scrollToBottom();
  }

  /* ------------------------------ 答案渲染 ------------------------------ */

  /** 渲染参考引用列表（company_name / report_year / page / doc_id）。 */
  function renderCitations(assistant, citations) {
    const list = assistant.refs.citationList;
    list.replaceChildren();
    const items = citations.filter(function (item) {
      return item && typeof item === "object";
    });
    if (!items.length) {
      assistant.refs.citations.hidden = true;
      return;
    }
    items.forEach(function (citation, index) {
      const fragment = cloneTemplate(dom.tplCitationItem);
      fragment.querySelector(".citation-index").textContent = "[" + (index + 1) + "]";
      const company = toText(citation.company_name);
      const docId = toText(citation.doc_id);
      const yearValue = toNumber(citation.report_year) || toText(citation.report_year);
      const page = toNumber(citation.page);
      const parts = [];
      if (company) parts.push(company);
      if (yearValue) parts.push(yearValue + " 年报");
      if (page !== null) parts.push("第 " + page + " 页");
      fragment.querySelector(".citation-main").textContent = parts.length
        ? parts.join(" · ")
        : docId || "公告片段";
      const docEl = fragment.querySelector(".citation-doc");
      docEl.textContent = docId ? "doc_id: " + docId : "";
      docEl.hidden = !docId;
      list.appendChild(fragment);
    });
    assistant.refs.citations.hidden = false;
  }

  /** 渲染 notices 提示列表。 */
  function renderNotices(assistant, notices) {
    const list = assistant.refs.noticeList;
    list.replaceChildren();
    const items = notices.filter(function (item) {
      return typeof item === "string" && item.trim();
    });
    if (!items.length) {
      assistant.refs.notices.hidden = true;
      return;
    }
    for (const item of items) {
      const fragment = cloneTemplate(dom.tplNoticeItem);
      fragment.querySelector(".notice-item").textContent = item;
      list.appendChild(fragment);
    }
    assistant.refs.notices.hidden = false;
  }

  /**
   * 处理 answer 事件：渲染最终答案、意图 / 校验 / 重试信息、引用与提示。
   * @param {object} assistant 助手消息状态对象
   * @param {object} payload answer 事件数据
   */
  function finalizeAnswer(assistant, payload) {
    const data = payload && typeof payload === "object" ? payload : {};
    const refs = assistant.refs;
    assistant.answered = true;
    refs.loading.hidden = true;
    refs.stoppedNote.hidden = true;
    refs.error.hidden = true;

    const intent = toText(data.intent);
    const intentLabel = INTENT_LABELS[intent] || intent;
    const isDirectReply =
      data.direct_reply === true || DIRECT_REPLY_INTENTS.has(intent);
    const passed = data.verify_passed === true;
    const retryCount = toNumber(data.retry_count) || 0;

    refs.answerText.textContent = toText(data.answer);
    refs.answerText.hidden = false;

    refs.intentBadge.textContent = intentLabel;
    refs.intentBadge.hidden = !intentLabel;

    if (isDirectReply) {
      // 范围/合规固定回复不展示校验徽标、重试徽标、引用与提示。
      refs.verifyBadge.hidden = true;
      refs.retryBadge.hidden = true;
      refs.citations.hidden = true;
      refs.notices.hidden = true;
      refs.meta.hidden = !intentLabel;
    } else {
      refs.verifyBadge.textContent = passed
        ? "已通过数字与引用校验"
        : "校验未通过";
      refs.verifyBadge.classList.toggle("ok", passed);
      refs.verifyBadge.classList.toggle("warn", !passed);
      refs.verifyBadge.hidden = false;

      refs.retryBadge.textContent = "重试 " + retryCount + " 次";
      refs.retryBadge.hidden = retryCount <= 0;
      refs.meta.hidden = false;

      renderCitations(assistant, asArray(data.citations));
      renderNotices(assistant, asArray(data.notices));
    }

    refs.actions.hidden = false;
    const traceId = toText(data.trace_id);
    refs.traceChip.textContent = traceId ? "Trace " + traceId : "";
    refs.traceChip.hidden = !traceId;

    if (assistant.steps.length) {
      refs.processCard.hidden = false;
      refs.processCard.open = false;
      let stateText;
      if (isDirectReply) {
        stateText = "已完成";
      } else {
        stateText = passed ? "已完成 · 通过校验" : "已完成 · 校验未通过";
        if (!passed && retryCount > 0) {
          stateText += "（重试 " + retryCount + " 次）";
        }
      }
      refs.processState.textContent = stateText;
    } else {
      refs.processCard.hidden = true;
    }
    scrollToBottom();
  }

  /** 复制助手答案正文到剪贴板，并在按钮上短暂反馈。 */
  function copyAssistantAnswer(assistant) {
    const text = assistant.refs.answerText.textContent || "";
    if (!text) return;
    const button = assistant.refs.copyBtn;
    const feedback = function (label) {
      button.textContent = label;
      window.setTimeout(function () {
        button.textContent = "复制";
      }, 1500);
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(function () {
        feedback("已复制");
      }).catch(function () {
        feedback("复制失败");
      });
    } else {
      feedback("复制失败");
    }
  }

  /** 在助手消息内展示错误提示卡片（保留重试入口）。 */
  function showAssistantError(assistant, message) {
    const refs = assistant.refs;
    assistant.failed = true;
    refs.loading.hidden = true;
    refs.stoppedNote.hidden = true;
    refs.errorText.textContent = message || "请求失败，请稍后重试";
    refs.error.hidden = false;
    if (assistant.steps.length) {
      refs.processCard.hidden = false;
      refs.processState.textContent = "已中断";
    } else {
      refs.processCard.hidden = true;
    }
    scrollToBottom();
  }

  /** 用户停止生成时更新助手消息状态。 */
  function markAssistantStopped(assistant) {
    const refs = assistant.refs;
    assistant.stopped = true;
    refs.loading.hidden = true;
    refs.stoppedNote.hidden = false;
    if (assistant.steps.length) {
      refs.processCard.hidden = false;
      refs.processState.textContent = "已停止";
    } else {
      refs.processCard.hidden = true;
    }
  }

  /* ------------------------------ SSE 解析与事件处理 ------------------------------ */

  /**
   * 解析一个 SSE 事件块（两个换行之间）。
   * 忽略注释行（":" 开头，例如心跳），支持多行 data。
   * @param {string} block 事件块文本
   * @returns {{event: string, data: any}|null}
   */
  function parseSseBlock(block) {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];
    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return null;
    const raw = dataLines.join("\n");
    try {
      return { event: eventName, data: JSON.parse(raw) };
    } catch (error) {
      console.warn("忽略无法解析的 SSE 事件数据", error);
      return null;
    }
  }

  /**
   * 消费 fetch 响应体流，按 SSE 事件块回调 onEvent。
   * @param {ReadableStream} body response.body
   * @param {(event: {event: string, data: any}) => void} onEvent 事件回调
   */
  async function consumeSseStream(body, onEvent) {
    if (!body || typeof body.getReader !== "function") {
      throw new Error("当前浏览器不支持流式响应");
    }
    const reader = body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    try {
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");
        let separatorIndex = buffer.indexOf("\n\n");
        while (separatorIndex !== -1) {
          const block = buffer.slice(0, separatorIndex);
          buffer = buffer.slice(separatorIndex + 2);
          const event = parseSseBlock(block);
          if (event) onEvent(event);
          separatorIndex = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      buffer = buffer.replace(/\r\n/g, "\n");
      if (buffer.trim()) {
        const event = parseSseBlock(buffer);
        if (event) onEvent(event);
      }
    } finally {
      if (typeof reader.releaseLock === "function") reader.releaseLock();
    }
  }

  /**
   * 处理单个 SSE 事件。
   * @param {object} assistant 当前助手消息状态对象
   * @param {{event: string, data: any}} sseEvent 解析后的事件
   */
  function handleSseEvent(assistant, sseEvent) {
    const data = sseEvent && sseEvent.data && typeof sseEvent.data === "object" ? sseEvent.data : {};
    const eventName = sseEvent ? sseEvent.event : "";
    if (eventName === "start") {
      const threadId = toText(data.thread_id);
      if (threadId && threadId !== state.activeSessionId) {
        state.activeSessionId = threadId;
        if (!dom.chatTitle.textContent || dom.chatTitle.textContent === "新对话") {
          dom.chatTitle.textContent = "新对话";
        }
        syncUrl();
        renderSessionList();
        refreshSessions();
      }
      return;
    }
    if (eventName === "progress") {
      appendProgressStep(assistant, data.node, data.summary);
      return;
    }
    if (eventName === "answer") {
      finalizeAnswer(assistant, data);
      return;
    }
    if (eventName === "done") {
      assistant.closed = true;
      assistant.refs.loading.hidden = true;
      if (!assistant.steps.length) {
        assistant.refs.processCard.hidden = true;
      } else if (assistant.refs.processState.textContent.indexOf("分析中") === 0) {
        assistant.refs.processState.textContent = "已完成";
      }
      refreshSessions();
      scrollToBottom();
      return;
    }
    if (eventName === "error") {
      const code = toText(data.code);
      const rawMessage = toText(data.message);
      const message = rawMessage || ERROR_MESSAGES[code] || "生成过程出现异常，请稍后重试";
      showAssistantError(assistant, message);
    }
  }

  /* ------------------------------ 发送 / 停止 / 重试 ------------------------------ */

  /**
   * 对指定助手消息重新发送同一问题（重试按钮调用）。
   * @param {object} assistant 助手消息状态对象
   */
  function retryAssistant(assistant) {
    if (state.isStreaming) return;
    const question = assistant.question || "";
    if (!question) return;
    resetAssistantMessage(assistant);
    handleSend(question, { replaceAssistant: assistant });
  }

  /**
   * 发送问题并消费 /chat 的 SSE 流。
   * @param {string} rawQuestion 用户问题（会去除首尾空白）
   * @param {{replaceAssistant?: object}} [options] 重试时复用已有助手消息
   */
  async function handleSend(rawQuestion, options) {
    const opts = options || {};
    const question = String(rawQuestion || "").trim();
    if (!question) return;
    if (question.length > MAX_QUESTION_LENGTH) {
      showToast("问题长度不能超过 " + MAX_QUESTION_LENGTH + " 字符");
      return;
    }
    if (state.isStreaming) return;

    // 从首页发送：切换到工作台态并开始新会话。
    if (state.view === "home" && !opts.replaceAssistant) {
      state.activeSessionId = null;
      closeSessionMenus();
      dom.messages.replaceChildren();
      dom.emptyWorkspace.hidden = true;
      dom.chatTitle.textContent = "新对话";
      dom.workspaceView.classList.remove("sidebar-collapsed");
      showWorkspace();
    }

    let assistant = opts.replaceAssistant || null;
    if (!assistant) {
      appendUserMessage(question);
      assistant = createAssistantMessage({ streaming: true });
      dom.messages.appendChild(assistant.root);
    }
    assistant.question = question;
    state.currentAssistant = assistant;
    state.isStreaming = true;
    state.stopRequested = false;
    const controller = new AbortController();
    state.abortController = controller;
    updateComposerState();
    scrollToBottom();

    const requestBody = { question: question };
    if (state.activeSessionId) requestBody.thread_id = state.activeSessionId;

    try {
      const response = await fetch(API_CHAT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
        signal: controller.signal,
        credentials: "same-origin",
      });
      if (!response.ok) {
        let payload = null;
        try {
          payload = await response.json();
        } catch (error) {
          payload = null;
        }
        if (response.status === 401) {
          showAuthView("login");
          return;
        }
        const httpError = new Error(buildHttpErrorMessage(response, payload));
        httpError.status = response.status;
        httpError.code = payload && typeof payload.code === "string" ? payload.code : "";
        throw httpError;
      }
      await consumeSseStream(response.body, function (event) {
        handleSseEvent(assistant, event);
      });
      if (!assistant.answered && !assistant.failed && !assistant.stopped && !assistant.closed) {
        showAssistantError(assistant, "连接中断，请重试");
      }
    } catch (error) {
      if (error && error.name === "AbortError") {
        markAssistantStopped(assistant);
        return;
      }
      if (state.stopRequested) {
        markAssistantStopped(assistant);
        return;
      }
      showAssistantError(assistant, error && error.message ? error.message : "请求失败，请稍后重试");
    } finally {
      if (state.abortController === controller) {
        state.isStreaming = false;
        state.abortController = null;
        state.stopRequested = false;
        if (state.currentAssistant === assistant) state.currentAssistant = null;
        updateComposerState();
      }
      scrollToBottom();
    }
  }

  /** 停止当前流式请求（触发 AbortController.abort）。 */
  function handleStop() {
    if (!state.abortController) return;
    state.stopRequested = true;
    state.abortController.abort();
  }

  /* ------------------------------ 输入区状态 ------------------------------ */

  /** 自动调整 textarea 高度（最高 180px）。 */
  function autoResize(textarea) {
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = Math.min(textarea.scrollHeight, 180) + "px";
  }

  /** 更新首页输入框的发送按钮状态与字数提示。 */
  function updateHomeComposer() {
    const length = dom.homeInput.value.length;
    const trimmed = dom.homeInput.value.trim();
    dom.homeSendBtn.disabled = state.isStreaming || !trimmed || length > MAX_QUESTION_LENGTH;
    dom.homeCharCount.hidden = length < 1800;
    dom.homeCharCount.textContent = length + "/" + MAX_QUESTION_LENGTH;
  }

  /** 更新工作台输入框的发送 / 停止按钮状态与字数提示。 */
  function updateWorkspaceComposer() {
    const length = dom.questionInput.value.length;
    const trimmed = dom.questionInput.value.trim();
    const streaming = state.isStreaming;
    dom.sendBtn.disabled = streaming || !trimmed || length > MAX_QUESTION_LENGTH;
    dom.sendBtn.hidden = streaming;
    dom.stopBtn.hidden = !streaming;
    dom.charCount.textContent = length + "/" + MAX_QUESTION_LENGTH;
  }

  /** 同时刷新两套输入区的按钮与计数状态。 */
  function updateComposerState() {
    updateHomeComposer();
    updateWorkspaceComposer();
  }

  /** 首页表单提交：读取问题、清空输入并发送。 */
  function handleHomeSubmit(event) {
    event.preventDefault();
    if (state.isStreaming) return;
    const question = dom.homeInput.value.trim();
    if (!question) return;
    if (question.length > MAX_QUESTION_LENGTH) {
      showToast("问题长度不能超过 " + MAX_QUESTION_LENGTH + " 字符");
      return;
    }
    dom.homeInput.value = "";
    autoResize(dom.homeInput);
    updateHomeComposer();
    handleSend(question);
  }

  /** 工作台表单提交：读取问题、清空输入并发送（沿用当前 thread_id）。 */
  function handleWorkspaceSubmit(event) {
    event.preventDefault();
    if (state.isStreaming) return;
    const question = dom.questionInput.value.trim();
    if (!question) return;
    if (question.length > MAX_QUESTION_LENGTH) {
      showToast("问题长度不能超过 " + MAX_QUESTION_LENGTH + " 字符");
      return;
    }
    dom.questionInput.value = "";
    autoResize(dom.questionInput);
    updateWorkspaceComposer();
    handleSend(question);
  }

  /** Enter 发送、Shift+Enter 换行（中文输入法组合期间不发送）。 */
  function handleTextareaKeydown(event) {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (event.target === dom.homeInput) {
      dom.homeForm.requestSubmit();
    } else {
      dom.composerForm.requestSubmit();
    }
  }

  /* ------------------------------ 侧栏交互 ------------------------------ */

  /** 桌面端折叠 / 展开侧栏；窄屏关闭抽屉。 */
  function handleSidebarToggle() {
    if (isMobileLayout()) {
      closeSidebarDrawer();
    } else {
      dom.workspaceView.classList.toggle("sidebar-collapsed");
    }
  }

  /** 展开侧栏：桌面端取消折叠，窄屏打开抽屉。 */
  function openSidebar() {
    dom.workspaceView.classList.remove("sidebar-collapsed");
    if (isMobileLayout()) openSidebarDrawer();
  }

  /* ------------------------------ 会话搜索弹窗 ------------------------------ */

  /**
   * 打开居中搜索弹窗：背景模糊遮罩 + 搜索框聚焦；同时刷新会话列表以便搜索最新会话。
   */
  function openSearchModal() {
    dom.searchModal.hidden = false;
    dom.searchModalInput.value = "";
    dom.searchModalResults.replaceChildren();
    dom.searchModalResults.hidden = true;
    dom.searchModalInput.focus();
    refreshSessions().then(function () {
      if (!dom.searchModal.hidden) renderSearchResults();
    });
  }

  /** 关闭搜索弹窗并清理输入与结果。 */
  function closeSearchModal() {
    if (!dom.searchModal || dom.searchModal.hidden) return;
    dom.searchModal.hidden = true;
    dom.searchModalInput.value = "";
    dom.searchModalResults.replaceChildren();
    dom.searchModalResults.hidden = true;
  }

  /**
   * 把文本写入元素，并将命中关键字用 <mark> 高亮（仅用 DOM API 与 textContent）。
   * @param {HTMLElement} element 目标容器
   * @param {string} text 原始文本
   * @param {string} keyword 小写关键字
   */
  function appendHighlightedText(element, text, keyword) {
    element.replaceChildren();
    const source = String(text || "");
    if (!keyword) {
      element.textContent = source;
      return;
    }
    const lower = source.toLowerCase();
    let start = 0;
    while (start < source.length) {
      const index = lower.indexOf(keyword, start);
      if (index === -1) {
        element.appendChild(document.createTextNode(source.slice(start)));
        break;
      }
      if (index > start) {
        element.appendChild(document.createTextNode(source.slice(start, index)));
      }
      const mark = document.createElement("mark");
      mark.textContent = source.slice(index, index + keyword.length);
      element.appendChild(mark);
      start = index + keyword.length;
    }
  }

  /** 根据搜索框内容过滤会话（匹配标题与最近问题）并渲染弹窗结果列表。 */
  function renderSearchResults() {
    const keywordRaw = dom.searchModalInput.value.trim();
    const keyword = keywordRaw.toLowerCase();
    dom.searchModalResults.replaceChildren();
    if (!keyword) {
      dom.searchModalResults.hidden = true;
      return;
    }
    const matches = state.sessions.filter(function (session) {
      const title = String(session.title || "").toLowerCase();
      const question = String(session.last_question || "").toLowerCase();
      return title.includes(keyword) || question.includes(keyword);
    });
    dom.searchModalResults.hidden = false;
    if (!matches.length) {
      const empty = document.createElement("p");
      empty.className = "search-result-empty";
      empty.textContent = "没有找到相关会话";
      dom.searchModalResults.appendChild(empty);
      return;
    }
    for (const session of matches) {
      const fragment = cloneTemplate(dom.tplSearchResult);
      const item = fragment.querySelector(".search-result-item");
      appendHighlightedText(
        item.querySelector(".search-result-title"),
        session.title || "新对话",
        keyword
      );
      const previewText = session.last_question || "";
      const previewEl = item.querySelector(".search-result-preview");
      if (previewText) {
        appendHighlightedText(previewEl, previewText, keyword);
      } else {
        previewEl.hidden = true;
      }
      item.addEventListener("click", function () {
        closeSearchModal();
        openSession(session.session_id);
      });
      dom.searchModalResults.appendChild(fragment);
    }
  }

  /* ------------------------------ 事件绑定与初始化 ------------------------------ */

  /** 绑定所有按钮、输入框与全局事件。 */
  function bindEvents() {
    // 登录 / 注册视图：表单提交、登录注册切换、密码可见切换、退出登录。
    dom.authForm.addEventListener("submit", submitAuth);
    dom.authSwitch.addEventListener("click", function () {
      setAuthMode(state.authMode === "register" ? "login" : "register");
    });
    dom.authPasswordToggle.addEventListener("click", function () {
      togglePasswordVisibility(
        dom.authPassword,
        dom.authPasswordToggle,
        "显示密码",
        "隐藏密码"
      );
    });
    dom.authConfirmToggle.addEventListener("click", function () {
      togglePasswordVisibility(
        dom.authConfirmPassword,
        dom.authConfirmToggle,
        "显示确认密码",
        "隐藏确认密码"
      );
    });
    dom.logoutBtn.addEventListener("click", logout);

    dom.homeForm.addEventListener("submit", handleHomeSubmit);
    dom.composerForm.addEventListener("submit", handleWorkspaceSubmit);
    dom.homeInput.addEventListener("input", function () {
      autoResize(dom.homeInput);
      updateHomeComposer();
    });
    dom.questionInput.addEventListener("input", function () {
      autoResize(dom.questionInput);
      updateWorkspaceComposer();
    });
    dom.homeInput.addEventListener("keydown", handleTextareaKeydown);
    dom.questionInput.addEventListener("keydown", handleTextareaKeydown);

    dom.homeSidebarBtn.addEventListener("click", function () {
      openWorkspaceList();
    });
    dom.homeSearchBtn.addEventListener("click", openSearchModal);
    dom.homeNewChatBtn.addEventListener("click", function () {
      dom.homeInput.value = "";
      autoResize(dom.homeInput);
      updateHomeComposer();
      dom.homeInput.focus();
    });

    // 首页投研问题分类卡片：点击后只把示例问题填入首页输入框，由用户修改后自行发送。
    document.querySelectorAll(".category-card").forEach(function (card) {
      card.addEventListener("click", function () {
        if (state.isStreaming) return;
        const question = card.dataset.question || "";
        if (!question) return;
        dom.homeInput.value = question;
        autoResize(dom.homeInput);
        updateHomeComposer();
        dom.homeInput.focus();
        const end = dom.homeInput.value.length;
        if (typeof dom.homeInput.setSelectionRange === "function") {
          dom.homeInput.setSelectionRange(end, end);
        }
      });
    });

    dom.newChatBtn.addEventListener("click", function () {
      newChat();
    });
    dom.sidebarToggle.addEventListener("click", handleSidebarToggle);
    dom.sidebarOpenBtn.addEventListener("click", openSidebar);
    dom.workspaceSearchBtn.addEventListener("click", openSearchModal);
    dom.workspaceNewChatBtn.addEventListener("click", function () {
      newChat();
    });
    dom.sidebarOverlay.addEventListener("click", closeSidebarDrawer);
    dom.sidebarSearchBtn.addEventListener("click", openSearchModal);
    dom.stopBtn.addEventListener("click", handleStop);

    // 搜索弹窗：关闭按钮 / 背景遮罩点击 / 输入实时过滤。
    dom.searchModalClose.addEventListener("click", closeSearchModal);
    dom.searchModalBackdrop.addEventListener("click", closeSearchModal);
    dom.searchModalInput.addEventListener("input", renderSearchResults);

    document.querySelectorAll(".home-brand, .sidebar-brand").forEach(function (link) {
      link.addEventListener("click", function (event) {
        event.preventDefault();
        newChat();
      });
    });

    // 点击空白区域或按 Esc 时关闭会话菜单与窄屏抽屉；搜索弹窗优先关闭。
    document.addEventListener("click", closeSessionMenus);
    document.addEventListener("keydown", function (event) {
      if (event.key !== "Escape") return;
      if (!dom.searchModal.hidden) {
        closeSearchModal();
        return;
      }
      closeSessionMenus();
      closeSidebarDrawer();
    });
  }

  /** 页面初始化：缓存 DOM、绑定事件、检查登录态并进入对应视图。 */
  function init() {
    cacheDom();
    bindEvents();
    updateComposerState();
    refreshHealth();
    fetchCurrentUser().then(function (user) {
      if (user) {
        enterAuthenticatedApp(user);
      } else {
        showAuthView("login");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
