#!/bin/bash
# Set up publish.py on the receiving machine: its own clone of the site and a
# systemd user timer. Safe to run again. No sudo needed.
#
#   install-publisher.sh          install and start the timer
#   install-publisher.sh remove   stop and remove the timer
set -euo pipefail

clone="$HOME/.local/share/w2asm-sstv"
units="$HOME/.config/systemd/user"
origin="${W2ASM_REMOTE:-git@github.com:morria/w2asm.git}"

if [ "${1:-}" = remove ]; then
	systemctl --user disable --now sstv-publish.timer
	rm -f "$units"/sstv-publish.{service,timer}
	systemctl --user daemon-reload
	echo "Timer removed. The clone is still in $clone."
	exit
fi

# The timer has nobody to type a passphrase, so fail here if one is needed.
export GIT_SSH_COMMAND="ssh -o BatchMode=yes"
[ -d "$clone/.git" ] || git clone -q "$origin" "$clone"
git -C "$clone" config sstv.publisher true
git -C "$clone" config user.name "W2ASM"
git -C "$clone" config user.email "387209+morria@users.noreply.github.com"
git -C "$clone" pull -q --rebase origin main
git -C "$clone" push -q --dry-run origin HEAD:main
echo "GitHub: can push."

echo "First look (nothing is published yet):"
python3 "$clone/sstv/publish.py" --dry-run

mkdir -p "$units"
cat > "$units/sstv-publish.service" <<UNIT
[Unit]
Description=Publish new SSTV decodes to w2asm.com/sstv

[Service]
Type=oneshot
Environment="GIT_SSH_COMMAND=ssh -o BatchMode=yes"
ExecStart=/usr/bin/python3 $clone/sstv/publish.py
TimeoutStartSec=5min
Nice=10
UNIT
cat > "$units/sstv-publish.timer" <<UNIT
[Unit]
Description=Publish new SSTV decodes every 10 minutes

[Timer]
OnCalendar=*:0/10
RandomizedDelaySec=60

[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now sstv-publish.timer
echo "Timer on: checks every 10 minutes. Log: journalctl --user -u sstv-publish"

if [ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" != yes ]; then
	echo "Note: it only runs while you're logged in. To change that: loginctl enable-linger"
fi
