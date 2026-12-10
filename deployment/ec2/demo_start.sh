#!/bin/bash
# Invoked through SSM; /opt/deepcase/demo/users contains a password hash only.
set -euo pipefail
minutes="$1"
[[ "$minutes" =~ ^[0-9]+$ ]] && (( minutes >= 5 && minutes <= 240 ))
# This EBS-backed instance was verified to stop, not terminate, on OS shutdown.
shutdown -h "+$minutes"
dnf install -y nginx https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-x86_64.rpm
chown root:nginx /opt/deepcase/demo/users
chmod 640 /opt/deepcase/demo/users
cat > /opt/deepcase/demo/nginx.conf <<'NGINX'
user nginx;
worker_processes 1;
pid /run/deepcase-demo-nginx.pid;
error_log stderr warn;
events { worker_connections 256; }
http {
  access_log off;
  server {
    listen 127.0.0.1:8081;
    server_name _;
    auth_basic "DeepCASE presentation";
    auth_basic_user_file /opt/deepcase/demo/users;
    add_header Cache-Control "no-store" always;
    location / {
      proxy_pass http://127.0.0.1:8000;
      proxy_set_header Host $host;
      proxy_set_header Authorization "";
      proxy_set_header X-Forwarded-Proto https;
      proxy_read_timeout 60s;
    }
  }
}
NGINX
/usr/sbin/nginx -t -c /opt/deepcase/demo/nginx.conf
systemctl stop deepcase-demo-tunnel.service deepcase-demo-proxy.service 2>/dev/null || true
systemctl reset-failed deepcase-demo-tunnel.service deepcase-demo-proxy.service 2>/dev/null || true
systemd-run --collect --unit=deepcase-demo-proxy --property="RuntimeMaxSec=$((minutes*60))" \
  /usr/sbin/nginx -c /opt/deepcase/demo/nginx.conf -g 'daemon off;'
for attempt in $(seq 1 15); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8081/api/training || true)
  [ "$code" = 401 ] && break
  sleep 1
done
[ "$code" = 401 ] || { echo 'Authentication proxy did not reject anonymous requests' >&2; exit 1; }
systemd-run --collect --unit=deepcase-demo-tunnel --property="RuntimeMaxSec=$((minutes*60))" \
  --property=DynamicUser=yes --property=NoNewPrivileges=yes \
  /usr/bin/cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8081
for attempt in $(seq 1 45); do
  url=$(journalctl -u deepcase-demo-tunnel.service --since '-2 minutes' --no-pager -o cat | grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1 || true)
  if [ -n "$url" ]; then
    printf 'DEMO_URL=%s\n' "$url"
    printf 'EC2 auto-stop scheduled in at most %s minutes.\n' "$minutes"
    cat /run/systemd/shutdown/scheduled
    exit 0
  fi
  sleep 2
done
journalctl -u deepcase-demo-tunnel.service --since '-2 minutes' --no-pager -n 25
exit 1
