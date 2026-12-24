#!/usr/bin/env bash
# 读取项目 .env，语义与 backend/annotate_ag/config.py 的 load_dotenv 一致：
#   - 支持 KEY=VALUE、export KEY=VALUE、# 注释、单/双引号；
#   - 已经由 shell export / 赋值的同名变量优先，不会被 .env 覆盖。
#
# 用法（在其它脚本里）：
#   . "$ROOT/scripts/load_env.sh"
#   load_env_file "$ROOT/.env"

load_env_file() {
    local file="${1:-}"
    [ -n "$file" ] && [ -f "$file" ] || return 0

    local line key value
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        # 去掉行首空白
        line="${line#"${line%%[![:space:]]*}"}"
        [ -n "$line" ] || continue
        case "$line" in
            \#*) continue ;;
        esac
        case "$line" in
            "export "*|"export	"*)
                line="${line#export}"
                line="${line#"${line%%[![:space:]]*}"}"
                ;;
        esac
        case "$line" in
            *=*) ;;
            *) continue ;;
        esac

        key="${line%%=*}"
        value="${line#*=}"
        key="${key#"${key%%[![:space:]]*}"}"
        key="${key%"${key##*[![:space:]]}"}"
        [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        # shell 中已经存在的变量优先（包括显式设为空的情况）
        if [ -n "${!key+x}" ]; then
            continue
        fi

        value="${value#"${value%%[![:space:]]*}"}"
        value="${value%"${value##*[![:space:]]}"}"
        local quoted=0
        if [ "${#value}" -ge 2 ]; then
            case "$value" in
                \"*\")
                    value="${value:1:${#value}-2}"
                    value="${value//\\n/$'\n'}"
                    value="${value//\\t/$'\t'}"
                    value="${value//\\\"/\"}"
                    quoted=1
                    ;;
                \'*\')
                    value="${value:1:${#value}-2}"
                    quoted=1
                    ;;
            esac
        fi
        if [ "$quoted" -eq 0 ]; then
            # 未加引号时，空白后的 # 视为行尾注释
            case "$value" in
                *[[:space:]]\#*)
                    value="${value%%[[:space:]]#*}"
                    value="${value%"${value##*[![:space:]]}"}"
                    ;;
            esac
        fi
        export "$key=$value"
    done < "$file"
}
