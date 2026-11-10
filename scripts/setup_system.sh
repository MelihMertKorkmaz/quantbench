#!/usr/bin/env bash
# System-level setup (run once as root): apt packages, CUDA 12.8 toolkit,
# docker-ce + NVIDIA Container Toolkit (replaces snap docker).
# The NVIDIA driver (580 from Ubuntu) is NOT touched.
# Usage: sudo bash scripts/setup_system.sh
set -euo pipefail

TARGET_USER="${SUDO_USER:-mekayevski}"
CODENAME="$(. /etc/os-release && echo "$VERSION_CODENAME")"   # noble
export DEBIAN_FRONTEND=noninteractive

echo "== 1. base packages"
apt-get update
apt-get install -y build-essential git-lfs ccache libcurl4-openssl-dev pkg-config \
    nvtop lm-sensors jq ca-certificates curl gnupg wget

echo "== 2. CUDA toolkit 12.8 (no driver)"
# Keep the Ubuntu driver: never take driver packages from the NVIDIA CUDA repo.
cat > /etc/apt/preferences.d/no-nvidia-cuda-repo-driver <<'EOF'
Package: nvidia-* libnvidia-* xserver-xorg-video-nvidia-* cuda-drivers*
Pin: origin developer.download.nvidia.com
Pin-Priority: -1
EOF
if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    tmp="$(mktemp -d)"
    wget -qO "$tmp/cuda-keyring.deb" \
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"
    dpkg -i "$tmp/cuda-keyring.deb"
    rm -rf "$tmp"
fi
apt-get update
apt-get install -y cuda-toolkit-12-8

echo "== 3. replace snap docker with docker-ce"
if snap list docker >/dev/null 2>&1; then
    echo "snap docker containers/images (snap remove keeps an automatic snapshot):"
    /snap/bin/docker ps -a || true
    /snap/bin/docker images || true
    snap remove docker
fi
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $CODENAME stable" \
    > /etc/apt/sources.list.d/docker.list

echo "== 4. NVIDIA Container Toolkit"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin \
    docker-compose-plugin nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl enable --now docker
systemctl restart docker
groupadd -f docker
usermod -aG docker "$TARGET_USER"

echo "== done"
/usr/local/cuda-12.8/bin/nvcc --version | tail -2
docker --version
nvidia-ctk --version | head -1
echo "Log out and back in (or reboot) so '$TARGET_USER' gets the docker group."
