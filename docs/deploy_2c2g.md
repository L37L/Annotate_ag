# Annotate_ag 部署手册

> 环境：Ubuntu 22.04 云服务器（2 核 2G、有公网 IP、无域名）+ 当前 GPU 机器。
> 约束：用户只用浏览器，不装 VPN；GPU 机器的 `ddc` 用户没有 sudo。
>
> 文档里所有命令都标了 **【云服务器】** 或 **【GPU 机器】**，
> 请先看清提示符再执行：
>
> - `root@iZ7x...:~#` → 云服务器
> - `ddc@ddc-ddc:...$` → GPU 机器

---

## 0. 这套部署在做什么

```text
浏览器
  │ HTTPS（DuckDNS 免费域名 + Let's Encrypt 证书）
  ▼
云服务器 2C2G
  ├── Caddy：TLS、Basic Auth、前端静态文件
  └── sshd：只监听 127.0.0.1:18010
        │ SSH 反向隧道（GPU 机器主动连云）
        ▼
GPU 机器
  ├── FastAPI API  127.0.0.1:8010
  ├── SAM3 worker  127.0.0.1:9101
  ├── Vision       127.0.0.1:9102
  └── SQLite / 图片 / 导出
```

### 0.1 机器分工

| 机器 | 跑什么 | 不跑什么 |
|---|---|---|
| 云服务器 | Caddy、sshd、前端 `dist` | Python、worker、Vision、数据库 |
| GPU 机器 | API、worker、Vision、隧道客户端、数据 | 公网服务、Caddy |

两条铁律：

1. **GPU 机器不开放任何公网端口**；
2. **云服务器不碰业务数据**。

### 0.2 先填好这些值

| 占位符 | 例子 | 用在哪 |
|---|---|---|
| `云IP` | `203.0.113.10` | GPU 连云、rsync |
| `DDNS域名` | `annotate-abc123.duckdns.org` | Caddy 证书 |
| `DuckDNS_TOKEN` | DuckDNS 页面上的 token | 自动更新 IP |
| `webuser` / `webpass` | 浏览器登录账号 | Caddy Basic Auth |
| `SSH_PORT` | `22` | 云服务器 SSH 端口 |

---

# 第一部分：云服务器端

## 1.1 必要操作

### 1.1.1 更新系统、配置防火墙

**作用**：打补丁，只开放必要端口。

**【云服务器】**

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y curl gnupg ufw fail2ban unattended-upgrades

sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow SSH_PORT/tcp      # 例如 22/tcp
sudo ufw allow 80/tcp            # Let's Encrypt 验证
sudo ufw allow 443/tcp           # 用户访问
sudo ufw enable
sudo ufw status verbose
```

**原因**：80 用于证书验证，443 用于访问；8010/9101/9102/18010 一律不开放。

### 1.1.2 加固 SSH

**作用**：只允许密钥登录，关闭密码爆破入口。

**【云服务器】** 编辑 `/etc/ssh/sshd_config`：

```text
PermitRootLogin no
PasswordAuthentication no
PubkeyAuthentication yes
GatewayPorts no
```

```bash
sudo systemctl restart ssh
```

**原因**：密码登录是公网 VPS 最常见的入侵方式；`GatewayPorts no`
保证 SSH 反向转发只绑定 `127.0.0.1`。

> 改之前先确认自己的公钥能登录，否则会把自己锁在外面。

### 1.1.3 注册免费 DuckDNS 子域名

**作用**：没有自有域名也能用 HTTPS。

1. 打开 <https://www.duckdns.org/> 登录；
2. 新建 `annotate-abc123`，得到 `annotate-abc123.duckdns.org`；
3. 把 IP 填成 `云IP`，点 `update ip`；
4. 记下 token。

**验证【云服务器】**：

```bash
dig +short annotate-abc123.duckdns.org
# 必须返回云公网 IP
```

**原因**：Let's Encrypt 不给裸 IP 签常规证书；免费子域名最省事。

### 1.1.4 安装 Caddy（官方源）

**作用**：自动 HTTPS、反向代理、Basic Auth、托管静态文件。

**【云服务器】**

```bash
sudo apt install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
  | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
  | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt update
sudo apt install -y caddy
```

**验证**：

```bash
caddy version
# 需要 v2.8.0 或更高
```

**原因**：Ubuntu 22.04 自带的是 Caddy 2.5.x，只认旧指令 `basicauth`；
本文用 2.8+ 的 `basic_auth`。

### 1.1.5 创建 tunnel 用户

**作用**：只给它「SSH 反向端口转发」权限。

**【云服务器】**

```bash
sudo adduser --disabled-password --gecos "" tunnel
sudo mkdir -p /home/tunnel/.ssh
sudo chmod 700 /home/tunnel/.ssh
sudo touch /home/tunnel/.ssh/authorized_keys
sudo chmod 600 /home/tunnel/.ssh/authorized_keys
sudo chown -R tunnel:tunnel /home/tunnel/.ssh
```

编辑 `/etc/ssh/sshd_config`，末尾加：

```text
Match User tunnel
    AllowTcpForwarding remote
    PermitListen 127.0.0.1:18010
    X11Forwarding no
    AllowAgentForwarding no
    PermitTTY no
```

```bash
sudo sshd -t
sudo systemctl reload ssh
```

**原因**：
- `AllowTcpForwarding remote`：只允许 `-R`；
- `PermitListen 127.0.0.1:18010`：只能占这一个本机端口；
- `PermitTTY no`：不能拿交互 shell。

### 1.1.6 创建 deploy 用户（强烈推荐）

**作用**：只负责上传前端，不能做别的事。

**【云服务器】**

```bash
sudo adduser --disabled-password --gecos "" deploy
sudo mkdir -p /home/deploy/.ssh
sudo chmod 700 /home/deploy/.ssh
sudo touch /home/deploy/.ssh/authorized_keys
sudo chmod 600 /home/deploy/.ssh/authorized_keys
sudo chown -R deploy:deploy /home/deploy/.ssh

sudo mkdir -p /var/www/annotate
sudo chown -R deploy:deploy /var/www/annotate
sudo find /var/www/annotate -type d -exec chmod 755 {} \;
sudo find /var/www/annotate -type f -exec chmod 644 {} \;

sudo apt install -y rsync
```

**原因**：`tunnel` 只该做隧道；给它写 Web 目录会让密钥泄露的后果变大。
`deploy` 保留 shell 是因为 rsync 要在远端执行 `rsync --server`。

### 1.1.7 生成并校验 Caddyfile

**作用**：HTTPS + 登录 + 反代 API/WS + 静态文件。

**【云服务器】** 一键生成（推荐）：

```bash
read -rp "DuckDNS 域名: " SITE
read -rp "登录用户名: " WEBUSER
read -rsp "登录密码: " WEBPASS; echo

[ -n "$SITE" ] && [ -n "$WEBUSER" ] && [ -n "$WEBPASS" ] || {
  echo "域名/用户名/密码不能为空"; exit 1;
}

HASH="$(caddy hash-password --plaintext "$WEBPASS")" || true
case "$HASH" in
  \$2a\$*|\$2b\$*) : ;;
  *) echo "哈希生成失败：确认 caddy >= 2.8"; exit 1 ;;
esac

sudo tee /etc/caddy/Caddyfile >/dev/null <<EOF
${SITE} {
    root * /var/www/annotate
    encode gzip

    route {
        basic_auth {
            ${WEBUSER} ${HASH}
        }

        handle /internal/* { respond 404 }
        handle /api/* { reverse_proxy 127.0.0.1:18010 }
        handle /ws/*  { reverse_proxy 127.0.0.1:18010 }
        handle /health { reverse_proxy 127.0.0.1:18010 }

        handle {
            try_files {path} /index.html
            file_server
        }
    }

    header /assets/* Cache-Control "public, max-age=31536000, immutable"
}
EOF
```

校验：

```bash
sudo caddy validate --config /etc/caddy/Caddyfile
```

**必须看到 `Valid configuration`。**

**原因**：
- `basic_auth` 是唯一入口（代码没有应用层登录）；
- `/internal/*` 无鉴权，必须 404；
- `/api`、`/ws` 反代到 `127.0.0.1:18010`（SSH 隧道）；
- `try_files` 保证刷新前端路由不 404。

#### 登录用户名和密码是什么

**没有默认账号。** 用户名和密码就是你在上面 `read -rp "登录用户名"` /
`read -rsp "登录密码"` 时自己输入的那两个值。

Caddyfile 里只保存**用户名 + bcrypt 哈希**，不保存明文：

```bash
sudo grep -A3 'basic_auth' /etc/caddy/Caddyfile
# 输出类似：
#   basic_auth {
#       webuser $2a$14$....
#   }
# 第一个字段 webuser 就是用户名；$2a$14$... 是密码哈希。
```

如果忘了密码，只能重置（无法从哈希反推）：

```bash
# 1. 生成新哈希
caddy hash-password --plaintext '新密码'

# 2. 编辑 Caddyfile，把对应行改成：
#      你的用户名 $2a$14$新哈希
sudo vim /etc/caddy/Caddyfile

# 3. 校验并重载
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

添加第二个用户，就在 `basic_auth { ... }` 里加一行：

```caddyfile
basic_auth {
    webuser  $2a$14$...
    guest $2a$14$另一个哈希
}
```

**注意**：
- Basic Auth 是浏览器级别的弹窗登录，没有“退出登录”按钮；要换账号请关掉
  所有标签页/用无痕窗口，或重启浏览器；
- 密码只能通过哈希验证，忘了就重置，不能找回；
- 这是当前系统唯一的登录保护（代码没有应用层账号体系）。

### 1.1.8 启动 Caddy

**作用**：让公网入口生效。

**【云服务器】** 先确认 80/443 没被占用：

```bash
sudo ss -lntp 'sport = :80'
sudo ss -lntp 'sport = :443'
```

有输出就停掉占用者（常见是 nginx/apache）：

```bash
sudo systemctl stop nginx 2>/dev/null || true
sudo systemctl disable nginx 2>/dev/null || true
sudo systemctl stop apache2 2>/dev/null || true
sudo systemctl disable apache2 2>/dev/null || true
```

然后：

```bash
sudo systemctl enable --now caddy
sudo systemctl status caddy --no-pager
```

**原因**：Caddy 要同时监听 80（证书验证/跳转）和 443；端口被占会
`bind: address already in use`。

### 1.1.9 云侧自检

```bash
curl -I https://DDNS域名
# 期望 401（未登录）

curl -u webuser:webpass https://DDNS域名/health
# 期望 {"status":"ok",...}（需要隧道和 GPU API 已启动）

curl -o /dev/null -w '%{http_code}\n' https://DDNS域名/internal/claim
# 期望 404
```

---

## 1.2 云服务器端：强烈推荐

- **fail2ban**：已装，确认在跑：
  ```bash
  sudo systemctl status fail2ban --no-pager
  ```
  作用：多次登录失败自动封 IP。
- **自动安全更新**：`unattended-upgrades` 已装，确认：
  ```bash
  sudo systemctl status unattended-upgrades --no-pager
  ```
- **备份 Caddyfile**：
  ```bash
  sudo cp /etc/caddy/Caddyfile /root/Caddyfile.bak
  ```
  作用：改坏时能快速回滚。
- **Caddy 日志**：默认在 journald，排障用：
  ```bash
  sudo journalctl -u caddy -n 50 --no-pager
  ```

---

# 第二部分：GPU 机器端

## 2.1 必要操作

### 2.1.1 确认服务只监听本机

**【GPU 机器】**

```bash
ss -lntp | grep -E ':8010|:9101|:9102'
```

期望只看到 `127.0.0.1:8010`、`127.0.0.1:9101`、`127.0.0.1:9102`。
如果出现 `0.0.0.0`，说明服务暴露到了局域网/公网，需要改回 `127.0.0.1`。

**原因**：公网入口只能有云服务器一个；GPU 机器不开放端口。

### 2.1.2 启动 API / worker / Vision

**【GPU 机器】**

```bash
cd "/media/ddc/新加卷/hys/ljf/Annotate_ag"

# 先按 2.1.5 在 .env 里填 TUNNEL_HOST；没填则只启动本机三个服务
./scripts/user_services.sh start
./scripts/user_services.sh status
```

期望：

```text
API      127.0.0.1:8010 ✓
Worker   127.0.0.1:9101 ✓
Vision   127.0.0.1:9102 ✓
Tunnel   未运行（还没配 TUNNEL_HOST 时正常）
```

**原因**：不要用 `start_all.sh`，它会多启动一个 Vite 开发服务器（:5173），
本部署用不到。

### 2.1.3 生成隧道密钥

**【GPU 机器】**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/annotate_tunnel -N ""
cat ~/.ssh/annotate_tunnel.pub
```

把公钥加到 **【云服务器】** 的 tunnel 用户：

```bash
# 云服务器
echo 'ssh-ed25519 AAAA...' | sudo tee -a /home/tunnel/.ssh/authorized_keys
sudo chown tunnel:tunnel /home/tunnel/.ssh/authorized_keys
sudo chmod 600 /home/tunnel/.ssh/authorized_keys
```

**原因**：隧道密钥和日常 SSH 密钥分开；`-N ""` 无口令，cron 才能无人值守。

### 2.1.4 手动测试隧道

**【GPU 机器】** 保持运行：

```bash
ssh -N -i ~/.ssh/annotate_tunnel \
    -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:18010:127.0.0.1:8010 \
    tunnel@云IP
```

**【云服务器】** 另开终端验证：

```bash
sudo ss -lntp | grep 18010
curl -s http://127.0.0.1:18010/health
```

看到 `{"status":"ok",...}` 即成功。然后回 GPU 机器 `Ctrl+C`。

**原因**：先手动确认链路，再交给守护脚本；失败时容易判断是密钥、sshd 还是 API 问题。

### 2.1.5 配置 `.env`

**【GPU 机器】** 在项目根目录 `.env` 追加：

```bash
TUNNEL_HOST=云IP
TUNNEL_USER=tunnel
TUNNEL_PORT=22
TUNNEL_KEY=/home/ddc/.ssh/annotate_tunnel
```

**原因**：`user_services.sh` 读这些值来建隧道；不填会跳过隧道。

### 2.1.6 构建前端

**【GPU 机器】**

```bash
cd "/media/ddc/新加卷/hys/ljf/Annotate_ag/frontend"
npm ci --registry=https://registry.npmmirror.com
npm run build
```

**验证**：

```bash
ls dist/index.html
```

**原因**：云服务器不装 Node；只上传构建后的静态文件。

> 如果 `npm ci` 报 `ENOTEMPTY`，先 `rm -rf node_modules` 再重试。
> 如果 `tsc: not found`，说明安装中断，重装即可。

### 2.1.7 生成 deploy 密钥

**【GPU 机器】**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/cloud_deploy -N ""
cat ~/.ssh/cloud_deploy.pub
```

把公钥加到 **【云服务器】** 的 deploy 用户：

```bash
# 云服务器
echo 'ssh-ed25519 AAAA...' | sudo tee -a /home/deploy/.ssh/authorized_keys
sudo chown deploy:deploy /home/deploy/.ssh/authorized_keys
sudo chmod 600 /home/deploy/.ssh/authorized_keys
```

**【GPU 机器】** 测试：

```bash
ssh -i ~/.ssh/cloud_deploy deploy@云IP 'echo ok'
# 输出 ok
```

**原因**：发布密钥和隧道密钥分开，权限最小化。

### 2.1.8 上传前端

**【GPU 机器】** 在 `frontend/` 目录：

```bash
cd "/media/ddc/新加卷/hys/ljf/Annotate_ag/frontend"

rsync -av --delete -e "ssh -i ~/.ssh/cloud_deploy" \
  dist/ deploy@云IP:/var/www/annotate/
```

**注意**：源是 `dist/`，不是 `frontend/dist/`。

**【云服务器】** 验证：

```bash
ls -l /var/www/annotate/index.html
```

**原因**：`--delete` 清掉旧 hash 文件，避免越积越多和旧页面加载旧资源。

---

## 2.2 GPU 机器端：强烈推荐

### 2.2.1 用 `user_services.sh` + crontab 守护

**作用**：没有 sudo 也能开机自启、崩溃重启、断线重连。

**【GPU 机器】**

```bash
crontab -e
```

加入：

```cron
@reboot sleep 30 && /media/ddc/新加卷/hys/ljf/Annotate_ag/scripts/user_services.sh start
*/2 * * * * /media/ddc/新加卷/hys/ljf/Annotate_ag/scripts/user_services.sh start
```

**原因**：
- 每 2 分钟巡检，API/worker/Vision/隧道缺哪个补哪个；
- 脚本幂等（先查端口/进程），不会重复启动；
- 不依赖登录会话，退出 SSH 后仍然执行。

**验证**：

```bash
crontab -l
./scripts/user_services.sh status
tail -n 20 data/logs/tunnel.log
```

### 2.2.2 数据备份

**【GPU 机器】**

```bash
sqlite3 "/media/ddc/新加卷/hys/ljf/Annotate_ag/data/annotate.db" \
  ".backup '/backup/annotate-$(date +%F).db'"

tar czf /backup/annotate-data-$(date +%F).tar.gz \
  -C "/media/ddc/新加卷/hys/ljf/Annotate_ag" data
```

**原因**：SQLite/图片只有一份，丢了不可恢复；不要直接 `cp` 正在写的库。

---

# 第三部分：启动整体服务

从零到可用的顺序：

### 第 1 步：云服务器 Caddy 在跑

```bash
sudo systemctl status caddy --no-pager
```

### 第 2 步：GPU 机器四个服务在跑

```bash
cd "/media/ddc/新加卷/hys/ljf/Annotate_ag"
./scripts/user_services.sh start
./scripts/user_services.sh status
```

### 第 3 步：隧道通

**【云服务器】**

```bash
curl -s http://127.0.0.1:18010/health
```

### 第 4 步：前端已上传

**【云服务器】**

```bash
ls -l /var/www/annotate/index.html
```

### 第 5 步：公网验证

```bash
curl -I https://DDNS域名                    # 401
curl -u webuser:webpass https://DDNS域名/health
curl -u webuser:webpass https://DDNS域名/api/config
curl -o /dev/null -w '%{http_code}\n' https://DDNS域名/internal/claim  # 404
```

### 第 6 步：浏览器端到端

- [ ] 打开 `https://DDNS域名/`，输入 Basic Auth；
- [ ] 首页静态资源 200；
- [ ] 刷新 `/projects/xxx` 不 404；
- [ ] 新建项目，缩略图能加载；
- [ ] Agent 能对话；
- [ ] 建任务后 worker 能认领；
- [ ] WebSocket 进度实时更新；
- [ ] 导出正常。

### 常用状态命令

```bash
# GPU 机器
./scripts/user_services.sh status
tail -f data/logs/tunnel.log
tail -f data/logs/api.log

# 云服务器
sudo systemctl status caddy --no-pager
sudo journalctl -u caddy -n 50 --no-pager
```

---

# 第四部分：可选操作（非必要）

以下都可以不做，按需选择。

## 4.1 把 deploy 限制成只能 rsync

**作用**：即使 deploy 密钥泄露，也不能拿 shell。

**【云服务器】** 先找 `rrsync`：

```bash
command -v rrsync || ls /usr/share/rsync/scripts/rrsync
```

在 `/etc/ssh/sshd_config` 加：

```text
Match User deploy
    ForceCommand /usr/bin/rrsync -wo /var/www/annotate
```

（路径按上面命令的实际结果填）

```bash
sudo sshd -t
sudo systemctl reload ssh
```

## 4.2 用 root + 密钥代替 deploy（不推荐）

**作用**：少建一个用户，但权限过大。

**【云服务器】** `sshd_config`：

```text
PermitRootLogin prohibit-password
```

把 GPU 公钥加入 `/root/.ssh/authorized_keys`，然后 **【GPU 机器】**：

```bash
rsync -av --delete -e "ssh -i ~/.ssh/cloud_deploy" \
  dist/ root@云IP:/var/www/annotate/
```

## 4.3 多用户登录：OAuth2 Proxy / Authelia

**作用**：Basic Auth 只适合小团队；多人使用时可接 SSO。

思路：Caddy 前面加 OAuth2 Proxy，或在 Caddy 里用 `forward_auth`。
不影响现有 API，只是把「用户名密码」换成统一登录。

## 4.4 图片/缩略图缓存

**作用**：图片请求要经 SSH 隧道回 GPU 机器，带宽紧张时可在云上缓存。

Caddy 本身不带缓存插件，简单做法：

- 给缩略图加长缓存头（静态资源已做）；
- 或在前面套一层 CDN；
- 不建议在 2C2G 上额外跑一个缓存服务。

## 4.5 Mem0 开关

**作用**：Agent 长期记忆；会多占 CPU/内存。

`configs/default.yaml`：

```yaml
memory:
  enabled: true   # 2C2G 云不影响（API 在 GPU 机器）
```

## 4.6 GPU 机器加 swap

**作用**：内存紧张时防止进程被 OOM 杀掉。

```bash
# GPU 机器（有 sudo 才做；没有 sudo 跳过）
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

云服务器只跑 Caddy，不需要 swap。

---

# 第五部分：完整流程与每个操作的作用和原因

这部分用最直白的话，把整条链路再串一遍。

## 5.1 一句话数据流

1. 用户浏览器访问 `https://DDNS域名`；
2. DNS 把域名解析到云服务器公网 IP；
3. 云服务器 Caddy 出示证书、要求输入账号密码；
4. 登录后，浏览器请求 `/api/...`；
5. Caddy 把请求转发到云上的 `127.0.0.1:18010`；
6. 这个端口是 SSH 反向隧道，实际通到 GPU 机器的 `127.0.0.1:8010`；
7. GPU 机器的 API 处理请求，需要标注时调用本机 worker/Vision；
8. 结果回到 API，再沿隧道、Caddy 返回浏览器。

## 5.2 每个操作用来干什么、为什么必须做

| # | 机器 | 操作 | 作用 | 不做会怎样 |
|---|---|---|---|---|
| 1 | 云 | 更新系统、开 ufw 22/80/443 | 补漏洞、限制入口 | 公网暴露面过大，容易被扫 |
| 2 | 云 | SSH 禁密码、只允许密钥 | 防爆破 | 弱密码会被撞开 |
| 3 | 云 | 注册 DuckDNS | 给证书一个域名 | 只能裸 IP，HTTPS 很麻烦 |
| 4 | 云 | 装 Caddy 2.8+ | 自动 HTTPS、反代、鉴权 | 手动管证书、无法统一入口 |
| 5 | 云 | 建 tunnel 用户并限端口 | 让 GPU 只能转发 18010 | 隧道密钥泄露后能开任意端口/拿 shell |
| 6 | 云 | 建 deploy 用户 | 只给前端目录写权限 | 用 tunnel 传文件会扩大权限 |
| 7 | 云 | 写 Caddyfile 并 validate | 配好路由与登录 | 语法错/占位符会导致 Caddy 起不来 |
| 8 | 云 | 启动 Caddy | 公网入口生效 | 浏览器打不开 |
| 9 | GPU | 确认 API 只监听 127.0.0.1 | 不暴露 GPU 机器 | 8010 可能被公网/局域网访问 |
| 10 | GPU | 启动 API/worker/Vision | 让系统有处理能力 | 只能看前端，不能标注 |
| 11 | GPU | 生成 tunnel 密钥并加到云 | 建立反向隧道凭据 | 云无法访问 GPU API |
| 12 | GPU | 手动测试 `ssh -R` | 确认链路 | 出问题时不知道卡在哪 |
| 13 | GPU | 配 `TUNNEL_*` 到 `.env` | 让守护脚本知道连哪 | 脚本跳过隧道 |
| 14 | GPU | `npm ci && npm run build` | 产出静态前端 | 云上没有可托管页面 |
| 15 | GPU | 生成 deploy 密钥并加到云 | 允许安全上传 | rsync 认证失败 |
| 16 | GPU | `rsync --delete` 上传 | 把页面放到云 | 访问 404 |
| 17 | GPU | `user_services.sh` + cron | 开机自启、崩溃重启 | 重启/断线后服务不会自己恢复 |
| 18 | GPU | 备份 SQLite/data | 数据可恢复 | 磁盘坏/误删无法挽回 |
| 19 | 云 | 公网验收 `curl` | 确认整条链路 | 上线后才发现 502/401/404 |

## 5.3 常见误解

**「有公网 IP 就必须上 HTTPS 域名吗？」**
不是必须，但公网 HTTP 会让密码和图片明文传输。用免费 DuckDNS 就能拿到
正规证书，成本为零，所以推荐 HTTPS。

**「用户不装 VPN，云和 GPU 之间也不用私网吗？」**
不行。用户可以不装 VPN，但云到 GPU 的 API 必须有私网/隧道；
否则要么把 GPU 的 8010 暴露公网，要么 `/internal` 无鉴权接口裸奔。

**「tunnel 用户已经能 SSH，为什么还要 deploy 用户？」**
`tunnel` 的权限被刻意限制成只能转发；rsync 需要远端执行命令并写
`/var/www/annotate`。职责分开，泄露后的影响面才小。

**「GPU 机器没有 sudo，怎么开机自启？」**
用 `scripts/user_services.sh` + 用户 crontab，不需要 systemd。
脚本每 2 分钟巡检一次，缺什么补什么。

**「Caddy 起不来怎么办？」**
先 `caddy validate --config /etc/caddy/Caddyfile`。
最常见三种：`basic_auth` 里用户名/哈希为空、Caddy 版本低于 2.8、
80 端口被 nginx/apache 占用。

**「刷新前端路由 404 怎么办？」**
检查 Caddyfile 里 `handle { try_files {path} /index.html; file_server }`。

**「接口 502 怎么办？」**
按顺序查：GPU API 是否在跑 → 隧道是否在跑 → 云上
`curl 127.0.0.1:18010/health` 是否通 → Caddy 是否 active。

---

# 第六部分：部署后如何使用

## 6.1 登录

浏览器打开：

```text
https://你的DuckDNS域名/
```

会弹出浏览器的用户名/密码框。输入 1.1.7 里设置的用户名和密码。

- 没有默认账号；
- 忘了密码看 1.1.7「登录用户名和密码是什么」；
- 换账号请用无痕窗口，Basic Auth 会缓存凭据。

### 反复弹登录框怎么办

浏览器反复弹框，说明每次请求都返回 401。先用 curl 绕开浏览器判断：

```bash
curl -u 'webuser:你输入的密码' -I https://你的DuckDNS域名/
```

- `401`：用户名/哈希不匹配，重新生成哈希（见 1.1.7）；
- `200`/`302`：Caddy 正常，问题在浏览器缓存，用无痕窗口或清除该站点密码。

重新生成哈希时建议用脚本写入，避免 `$` 被 shell 展开：

```bash
read -rp "用户名: " U
read -rsp "新密码: " P; echo
HASH="$(caddy hash-password --plaintext "$P")"

sudo python3 - "$U" "$HASH" <<'PY'
import re, sys
u, h = sys.argv[1], sys.argv[2]
p = "/etc/caddy/Caddyfile"
s = open(p).read()
s2, n = re.subn(
    r'(basic_auth\s*\{[^}]*?\n\s*)[^\n]+',
    lambda m: m.group(1) + f"{u} {h}",
    s, count=1, flags=re.S,
)
if not n:
    sys.exit("找不到 basic_auth 块")
open(p, "w").write(s2)
print("已更新用户:", u)
PY

sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
curl -u "$U:$P" -I https://你的DuckDNS域名/
```

## 6.2 首页：项目列表

登录后进入项目列表。每张项目卡片可以：

| 操作 | 作用 |
|---|---|
| 打开 | 进入工作台 |
| 重命名 | 改项目名 |
| 重新索引 | 重新扫描项目文件夹，新增图片 |
| 删除 | 删除项目及其标注/mask/缩略图（**不删除原始图片文件**） |

## 6.3 新建项目

点「新建项目」，填：

- 项目名；
- 图片根目录（必须是 **GPU 机器上** 的绝对路径）。

**重要限制**：图片不会被浏览器上传。系统只索引 GPU 机器本地目录，
而且该目录必须在 `configs/default.yaml` 的 `paths.allowed_roots` 白名单里。
默认白名单是：

```yaml
paths:
  allowed_roots:
    - /media/ddc/新加卷/hys
```

如果图片在别的盘，先在 GPU 机器修改这个配置，再重启 API。

新建后系统会索引图片、后台生成缩略图；几千张图第一次打开可能需要等一会儿。

## 6.4 工作台：手动标注

进入项目后是图片网格 + 画布。常用快捷键：

| 键 | 作用 |
|---|---|
| `V` | 选择/编辑 |
| `B` | 画矩形框 |
| `G` | 画多边形 |
| `S` | SAM 点提示（左键正样本，Shift+左键负样本） |
| `Shift+B` | SAM 框提示 |
| `Enter` | 采用 SAM 结果 |
| `Esc` | 清除当前提示 |
| `←` / `→` | 上一张/下一张（有未保存修改会先自动保存） |
| `Ctrl+S` | 保存 |
| `F` | 适应窗口 |

右侧「本图标注」选中一条后，可以点「AI 精修选中」，用原框重新分割以贴合边缘。

> 手动 SAM 和 AI 精修都需要 GPU 机器的 worker（9101）在运行。

## 6.5 Agent 自动标注

右侧切到「Agent」页签，直接用自然语言说需求，例如：

```text
把 /media/ddc/新加卷/hys/ljf/data/demo 里的水和船标注出来
```

Agent 会：

1. 确认目录和图片数量；
2. 抽样探测（probe），返回统计数字；
3. 生成探测拼图和参数计划卡片；
4. 等你点确认；
5. 建任务，worker 逐图标注；
6. 任务完成后汇报数量、零检出、待复核。

对话里还可以让它：

- 查进度：「任务跑完了吗？」
- 复查：「列出最低分的标注和零检出图，用视觉看看有没有误标」
- 清理重复：「分析重复标注」
- 导出：「导出成 COCO，按 8:1:1 划分」

**前置条件**：

- GPU 机器的 API/worker 在跑；
- `.env` 里配置了 `DEEPSEEK_API_KEY`（Agent 需要）；
- 可选：Vision 服务在跑（视觉复查才需要）。

## 6.6 复核

左侧/顶部进入「复核」页，系统会把以下图片挑出来：

- 低置信；
- 零检出；
- 极小目标/异常长宽比；
- Agent 视觉复查标记的可疑项。

每条可以标记为：

| 状态 | 含义 |
|---|---|
| 接受 | 保留自动标注，图片标记为已确认 |
| 已修正 | 人工改过，图片标记为 manual |
| 忽略 | 保留标注，只清掉复核分 |

## 6.7 导出

进入「导出」页，选择：

- 格式：`yolo-detect` / `yolo-segment` / `coco` / `voc` / `labelme`；
- 划分：单文件夹，或 train/val/test 比例（如 8:1:1）；
- 是否只导出人工确认过的标注。

导出物在 GPU 机器的 `data/exports/` 下。

## 6.8 日常运维要检查什么

```bash
# GPU 机器
./scripts/user_services.sh status
tail -n 50 data/logs/api.log
tail -n 50 data/logs/tunnel.log

# 云服务器
sudo systemctl status caddy --no-pager
sudo journalctl -u caddy -n 30 --no-pager
```

| 现象 | 先查什么 |
|---|---|
| 浏览器 401 | 用户名/密码错；1.1.7 重置 |
| 反复弹登录框 | `curl -u 用户:密码 -I https://域名/` 验证；401 就重置哈希，200 就用无痕窗口/清浏览器密码 |
| 浏览器 502 | GPU API 是否在跑；隧道是否通；云上 `curl 127.0.0.1:18010/health` |
| 页面能开但图片空 | 项目路径不在 `allowed_roots`；图片不在 GPU 机器 |
| Agent 不可用 | `.env` 的 `DEEPSEEK_API_KEY`；API 日志 |
| 自动标注没反应 | worker 是否在 9101；任务页看进度 |
| 刷新路由 404 | Caddyfile 的 `try_files` |

---

## 附：最小上线检查清单

- [ ] 云：ufw 只有 22/80/443；
- [ ] 云：SSH 禁密码登录；
- [ ] 云：`tunnel` 只能转发 `127.0.0.1:18010`；
- [ ] 云：`deploy` 只能写 `/var/www/annotate`；
- [ ] 云：`caddy validate` 通过，Caddy active；
- [ ] 云：未登录 401，`/internal/*` 404；
- [ ] GPU：API 只监听 `127.0.0.1:8010`；
- [ ] GPU：`user_services.sh status` 四项 ✓；
- [ ] GPU：crontab 有 `@reboot` 和 `*/2` 两条；
- [ ] GPU：前端 `dist` 已上传；
- [ ] 端到端：登录 → 建项目 → 自动标注 → 导出；
- [ ] 备份可执行、可恢复。
