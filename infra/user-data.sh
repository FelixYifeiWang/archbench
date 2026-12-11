#!/bin/bash
# archbench-host bootstrap (runs once as root on first boot)
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  docker.io docker-compose-v2 docker-buildx git rsync curl jq tmux unzip build-essential \
  python3-venv python3-dev pipx libarchive-tools pkg-config fonts-dejavu-core p7zip-full unar \
  assimp-utils
usermod -aG docker ubuntu
systemctl enable --now docker
sudo -u ubuntu pipx install uv
sudo -u ubuntu mkdir -p /home/ubuntu/archbench

# --- idle auto-stop: stop the instance after 60 idle minutes ---
cat > /usr/local/bin/archbench-idle-check <<'SH'
#!/bin/bash
# Active if: an SSH connection is open, a container is running, or the keepalive file was touched in the last 60 min.
STATE=/var/lib/archbench-idle-since
LIMIT_MIN=${ARCHBENCH_IDLE_LIMIT_MIN:-60}
active=0
[ "$(ss -Htn state established '( sport = :22 )' | wc -l)" -gt 0 ] && active=1
[ "$(docker ps -q 2>/dev/null | wc -l)" -gt 0 ] && active=1
[ -n "$(find /var/tmp/archbench-keepalive -mmin -60 2>/dev/null)" ] && active=1
if [ "$active" = 1 ]; then rm -f "$STATE"; echo active; exit 0; fi
[ -f "$STATE" ] || date +%s > "$STATE"
idle_min=$(( ( $(date +%s) - $(cat "$STATE") ) / 60 ))
echo "idle ${idle_min}m"
if [ "$idle_min" -ge "$LIMIT_MIN" ] && [ "${DRY_RUN:-0}" != 1 ]; then rm -f "$STATE"; shutdown -h now; fi
SH
chmod +x /usr/local/bin/archbench-idle-check
cat > /etc/systemd/system/archbench-idle.service <<'U'
[Unit]
Description=archbench idle check
[Service]
Type=oneshot
ExecStart=/usr/local/bin/archbench-idle-check
U
cat > /etc/systemd/system/archbench-idle.timer <<'U'
[Unit]
Description=archbench idle check every 5 min
[Timer]
OnBootSec=10min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
U
systemctl daemon-reload
systemctl enable --now archbench-idle.timer
touch /var/lib/archbench-bootstrap-done
