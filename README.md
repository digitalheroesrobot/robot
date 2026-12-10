# How to back up the base code?
```bash
cd ~/openarmx_ws

git fetch origin

git checkout main

git reset --hard origin/backup/megapose-rgbd-recovery-2026-12-10

git push --force-with-lease origin main
```