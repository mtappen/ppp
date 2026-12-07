#!/usr/bin/env bash
set -euo pipefail

# Setup script for Gantry Scoop Robot Simulator
# Installs uv (if missing), creates .venv, installs Python dependencies,
# and verifies headless MuJoCo rendering (EGL or OSMesa).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "==> Checking uv installation..."
if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found; installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi
uv --version

echo "==> Creating virtual environment and installing dependencies..."
uv sync --extra dev

echo "==> Trying optional coacd convex-decomposition package (best-effort)..."
if uv pip install coacd 2>/dev/null; then
    echo "coacd installed successfully."
else
    echo "coacd wheel unavailable for this platform/Python; built-in geometric decomposition will be used."
fi

echo "==> Verifying MuJoCo import and headless rendering backend..."
RENDERED=0
for backend in egl osmesa; do
    if MUJOCO_GL="${backend}" uv run python -c "
import mujoco
xml = '<mujoco><worldbody><light pos=\"0 0 2\"/><geom type=\"box\" size=\".1 .1 .1\"/></worldbody></mujoco>'
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
with mujoco.Renderer(m, height=64, width=64) as r:
    r.update_scene(d)
    img = r.render()
    print(f'MuJoCo {mujoco.__version__} headless render OK with MUJOCO_GL=${backend}, shape={img.shape}')
" 2>/dev/null; then
        RENDERED=1
        break
    fi
done
if [ "${RENDERED}" -ne 1 ]; then
    echo "WARNING: No headless OpenGL backend available. Install libegl1 or libosmesa6."
    exit 1
fi

echo "==> Setup complete! Activate with: source .venv/bin/activate (or run via 'uv run ...')"
