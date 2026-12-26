#!/usr/bin/env bash
# 研镜 ResearchLens 启动脚本（Git Bash / Linux / macOS 通用）。
#
# 用法：
#   bash scripts/run.sh                 # 启动 FastAPI 服务（默认 127.0.0.1:8000）
#   bash scripts/run.sh --setup         # 创建 .venv 并安装 requirements.txt
#   bash scripts/run.sh --check         # 仅检查运行环境，不启动服务
#   bash scripts/run.sh --reload        # 开发模式热重载
#   bash scripts/run.sh --host 0.0.0.0 --port 8080
#
# 说明：
# - 自动定位项目根目录，可在任意目录执行；
# - 优先使用项目虚拟环境 .venv（Windows 为 Scripts/python.exe，其他系统为 bin/python），
#   也可通过 PYTHON_BIN 环境变量指定 Python 路径；
# - .env 是唯一密钥位置，脚本只读取 APP_HOST / APP_PORT，不会打印任何密钥；
# - 应用创建本身不访问外部服务，无密钥也能启动 /health 与 /ui；/chat 需补全 .env。

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

MODE="run"
RELOAD=0
HOST_ARG=""
PORT_ARG=""

usage() {
  cat <<'EOF'
研镜 ResearchLens 启动脚本

用法：
  bash scripts/run.sh [选项]

选项：
  --setup            创建 .venv（如不存在）并安装 requirements.txt 依赖
  --check            仅检查环境（Python 版本、依赖、.env、数据目录），不启动服务
  --reload           开发模式：代码变更自动重载
  --host HOST        监听地址（默认读取 .env 的 APP_HOST，未配置为 127.0.0.1）
  --port PORT        监听端口（默认读取 .env 的 APP_PORT，未配置为 8000）
  -h, --help         显示本帮助

示例：
  bash scripts/run.sh --setup
  cp .env.example .env    # 填写 LLM / Embedding / Qdrant 等密钥（可留空先离线启动）
  bash scripts/run.sh
  # 浏览器打开 http://127.0.0.1:8000/ui（首次使用先注册账号）
EOF
}

# 解析命令行参数；未知参数直接报错退出，避免静默忽略。
while [ $# -gt 0 ]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --setup)
      MODE="setup"
      shift
      ;;
    --check)
      MODE="check"
      shift
      ;;
    --reload)
      RELOAD=1
      shift
      ;;
    --host)
      if [ $# -lt 2 ]; then
        echo "错误：--host 需要一个参数" >&2
        exit 2
      fi
      HOST_ARG="$2"
      shift 2
      ;;
    --host=*)
      HOST_ARG="${1#*=}"
      shift
      ;;
    --port)
      if [ $# -lt 2 ]; then
        echo "错误：--port 需要一个参数" >&2
        exit 2
      fi
      PORT_ARG="$2"
      shift 2
      ;;
    --port=*)
      PORT_ARG="${1#*=}"
      shift
      ;;
    *)
      echo "错误：未知参数 $1" >&2
      usage
      exit 2
      ;;
  esac
done

# 返回项目虚拟环境中的 Python 路径（Windows Git Bash / 类 Unix 两套目录）。
venv_python() {
  if [ -x "$PROJECT_ROOT/.venv/Scripts/python.exe" ]; then
    printf '%s' "$PROJECT_ROOT/.venv/Scripts/python.exe"
    return 0
  fi
  if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
    printf '%s' "$PROJECT_ROOT/.venv/bin/python"
    return 0
  fi
  return 1
}

# 判断命令/路径是否可执行（兼容 PYTHON_BIN=python3 这类命令名）。
python_usable() {
  [ -n "$1" ] || return 1
  if [ -x "$1" ] || command -v "$1" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

# 在 PATH 中寻找 Python >= 3.12，用于 --setup 创建虚拟环境。
find_system_python() {
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
        printf '%s' "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

# 校验 Python 版本是否满足项目要求（pyproject: requires-python >= 3.12）。
check_python_version() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1
}

# 检查运行服务所需的最小依赖集合。
check_runtime_dependencies() {
  "$1" -c 'import fastapi, uvicorn, pydantic_settings' >/dev/null 2>&1
}

# 检查 requirements.txt 中的主要依赖是否都已安装（用于 --check）。
check_full_dependencies() {
  "$1" -c 'import fastapi, uvicorn, pydantic, pydantic_settings, langgraph, langchain_core, langchain_openai, httpx, duckdb, pandas, pdfplumber, qdrant_client, openpyxl' >/dev/null 2>&1
}

# 读取 .env 中某个键的值（去掉 Windows CR 与简单引号；未找到返回空）。
read_env_value() {
  local key="$1"
  local env_file="$PROJECT_ROOT/.env"
  [ -f "$env_file" ] || return 0
  local line
  line="$(grep -E "^[[:space:]]*${key}=" "$env_file" | tail -n 1 | tr -d '\r' || true)"
  if [ -z "$line" ]; then
    return 0
  fi
  local value="${line#*=}"
  case "$value" in
    \"*\")
      value="${value#\"}"
      value="${value%\"}"
      ;;
    \'*\')
      value="${value#\'}"
      value="${value%\'}"
      ;;
  esac
  printf '%s' "$value"
}

# --setup：创建虚拟环境并安装依赖。
do_setup() {
  local base_python=""
  if [ -n "${PYTHON_BIN:-}" ]; then
    base_python="$PYTHON_BIN"
  else
    base_python="$(find_system_python || true)"
  fi
  if [ -z "$base_python" ]; then
    echo "错误：未找到 Python 3.12+。请先安装 Python 3.12 或更高版本，并确保 python3/python 在 PATH 中。" >&2
    exit 1
  fi

  local existing_venv
  existing_venv="$(venv_python || true)"
  if [ -z "$existing_venv" ]; then
    echo "创建虚拟环境 .venv ..."
    "$base_python" -m venv "$PROJECT_ROOT/.venv" || {
      echo "错误：创建虚拟环境失败，请检查 Python 是否包含 venv 模块。" >&2
      exit 1
    }
  fi

  local py
  py="$(venv_python || true)"
  if [ -z "$py" ]; then
    echo "错误：虚拟环境已创建但未找到 Python 可执行文件（.venv/Scripts/python.exe 或 .venv/bin/python）。" >&2
    exit 1
  fi
  if ! check_python_version "$py"; then
    echo "错误：虚拟环境 Python 版本低于 3.12，请删除 .venv 后重新运行 --setup。" >&2
    exit 1
  fi

  echo "安装依赖 requirements.txt ..."
  "$py" -m pip install -r "$PROJECT_ROOT/requirements.txt" || {
    echo "错误：依赖安装失败，请检查网络或 pip 配置。" >&2
    exit 1
  }
  echo "依赖安装完成：$py"
  echo "下一步：复制 .env.example 为 .env 并填写密钥，然后运行 bash scripts/run.sh"
}

# --check：只检查环境与关键数据，不启动服务。
do_check() {
  local failed=0
  echo "== 研镜 ResearchLens 环境检查 =="

  local py=""
  if [ -n "${PYTHON_BIN:-}" ]; then
    py="$PYTHON_BIN"
  else
    py="$(venv_python || true)"
  fi

  if [ -z "$py" ]; then
    echo "[失败] 未找到项目虚拟环境 .venv（请运行：bash scripts/run.sh --setup）"
    failed=1
  elif ! python_usable "$py"; then
    echo "[失败] 指定的 Python 不可执行：$py"
    failed=1
  else
    local version
    version="$("$py" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || true)"
    if check_python_version "$py"; then
      echo "[通过] Python $version（$py）"
    else
      echo "[失败] Python 版本过低：$version，需要 >= 3.12"
      failed=1
    fi
    if check_full_dependencies "$py"; then
      echo "[通过] 主要依赖可导入"
    else
      echo "[失败] 依赖缺失或不完整（请运行：bash scripts/run.sh --setup）"
      failed=1
    fi
  fi

  if [ -f "$PROJECT_ROOT/.env" ]; then
    echo "[通过] .env 已存在"
    local missing_keys=""
    for key in LLM_API_KEY EMBED_API_KEY QDRANT_URL; do
      if [ -z "$(read_env_value "$key")" ]; then
        missing_keys="${missing_keys}${missing_keys:+ }${key}"
      fi
    done
    if [ -n "$missing_keys" ]; then
      echo "[提示] .env 中以下键未填写：$missing_keys（/health 与 /ui 可离线启动，/chat 需补全）"
    fi
  else
    echo "[提示] 未找到 .env：首次启动会自动从 .env.example 复制；/chat 需补全密钥"
  fi

  if [ -d "$PROJECT_ROOT/data" ]; then
    echo "[通过] data/ 目录存在"
    [ -f "$PROJECT_ROOT/data/research_lens.duckdb" ] || echo "[提示] 未找到 data/research_lens.duckdb（财务/行情工具依赖该库）"
    [ -d "$PROJECT_ROOT/data/chunks" ] || echo "[提示] 未找到 data/chunks（公告检索与原文弹窗依赖切块数据）"
    [ -d "$PROJECT_ROOT/data/pdfs" ] || echo "[提示] 未找到 data/pdfs（原页图片与 PDF 下载依赖年报文件）"
  else
    echo "[提示] 未找到 data/ 目录（仅启动 /health 与 /ui 不受影响；/chat 需要本地数据与外部服务）"
  fi

  echo "=="
  if [ "$failed" -ne 0 ]; then
    echo "环境检查未通过，请按上方提示处理后重试。"
    exit 1
  fi
  echo "环境检查通过。启动命令：bash scripts/run.sh"
}

# 默认模式：检查环境并启动 uvicorn。
do_run() {
  if [ ! -f "$PROJECT_ROOT/.env" ]; then
    if [ -f "$PROJECT_ROOT/.env.example" ]; then
      cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
      echo "[提示] 未找到 .env，已从 .env.example 复制；如需使用 /chat，请编辑 .env 填写密钥。"
    else
      echo "[提示] 未找到 .env，将使用默认配置启动（/health 与 /ui 可用，/chat 需外部服务配置）。"
    fi
  fi

  local py=""
  if [ -n "${PYTHON_BIN:-}" ]; then
    py="$PYTHON_BIN"
  else
    py="$(venv_python || true)"
  fi
  if [ -z "$py" ]; then
    echo "错误：未找到项目虚拟环境 .venv。请先运行：bash scripts/run.sh --setup" >&2
    exit 1
  fi
  if ! python_usable "$py"; then
    echo "错误：指定的 Python 不可执行：$py" >&2
    exit 1
  fi
  if ! check_python_version "$py"; then
    echo "错误：Python 版本低于 3.12，请删除 .venv 后重新运行：bash scripts/run.sh --setup" >&2
    exit 1
  fi
  if ! check_runtime_dependencies "$py"; then
    echo "错误：缺少运行依赖（fastapi / uvicorn / pydantic-settings）。请先运行：bash scripts/run.sh --setup" >&2
    exit 1
  fi

  local host="${HOST_ARG:-${APP_HOST:-$(read_env_value APP_HOST)}}"
  host="${host:-127.0.0.1}"
  local port="${PORT_ARG:-${APP_PORT:-$(read_env_value APP_PORT)}}"
  port="${port:-8000}"
  case "$port" in
    '' | *[!0-9]*)
      echo "错误：端口必须是数字：$port" >&2
      exit 2
      ;;
  esac
  if [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
    echo "错误：端口必须在 1~65535 之间：$port" >&2
    exit 2
  fi

  local args=(-m uvicorn app.main:app --host "$host" --port "$port")
  if [ "$RELOAD" -eq 1 ]; then
    args+=(--reload)
  fi

  echo "启动研镜 ResearchLens"
  echo "  聊天页面：http://${host}:${port}/ui"
  echo "  接口文档：http://${host}:${port}/docs"
  echo "  健康检查：http://${host}:${port}/health"
  echo "按 Ctrl+C 停止服务"
  exec "$py" "${args[@]}"
}

case "$MODE" in
  setup) do_setup ;;
  check) do_check ;;
  run) do_run ;;
esac
