#!/usr/bin/env bash
# Build ODP MLflow environment tarball FROM LOCAL SOURCE CODE (Frontend UI + Python Backend)
#
# Usage:
#   cd odp/
#   ./buildtarball.sh                   # full build (installs prereqs, compiles UI + Python venv, packs tarball)
#   ./buildtarball.sh --skip-prereqs    # skip install_prereqs.sh
#   ./buildtarball.sh --skip-ui-build   # reuse existing mlflow/server/js/build
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MLFLOW_SOURCE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SKIP_PREREQS="false"
SKIP_UI_BUILD="false"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-prereqs)  SKIP_PREREQS="true"; shift ;;
        --skip-ui-build) SKIP_UI_BUILD="true"; shift ;;
        *)               echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Ensure /usr/local/bin is first so Node 24 installed by install_prereqs.sh takes precedence
export PATH="/usr/local/bin:${PATH}"

# Resolve Python interpreter from Bigtop's PYTHON_VER (with EL10 -> python3.12 handling)
select_python() {
    local py="${PYTHON_VER:-python3.11}"
    if [ -f /etc/os-release ]; then
        local os_id os_major
        # shellcheck disable=SC1091
        os_id="$(. /etc/os-release && printf '%s' "${ID:-}")"
        # shellcheck disable=SC1091
        os_major="$(. /etc/os-release && ver_id="${VERSION_ID:-}" && printf '%s' "${ver_id%%.*}")"
        case "${os_id}" in
            rhel|centos|rocky|almalinux|ol|oraclelinux)
                if [ "${os_major}" = "10" ] && [ "${py}" != "python3.12" ]; then
                    echo "EL10 ships Python 3.12 only; using python3.12 instead of ${py}"
                    py="python3.12"
                fi
                ;;
        esac
    fi
    PY="${py}"
    PY_VERSION="${py#python}"
    export PYTHON_VER="${PY}"
}
select_python

# Verify MLflow source root
if [ ! -f "${MLFLOW_SOURCE_ROOT}/pyproject.toml" ] || [ ! -f "${MLFLOW_SOURCE_ROOT}/mlflow/version.py" ]; then
    echo "ERROR: MLflow source tree not found at ${MLFLOW_SOURCE_ROOT}"
    exit 1
fi

REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements.txt"
if [ ! -f "${REQUIREMENTS_FILE}" ]; then
    echo "ERROR: requirements.txt not found at ${REQUIREMENTS_FILE}"
    exit 1
fi

# Step 1: Install Prerequisites
echo ""
echo "[Step 1/6] Installing Prerequisites"
if [ "${SKIP_PREREQS}" = "true" ]; then
    echo "Skipping prerequisites installation (--skip-prereqs)"
else
    PREREQS_SCRIPT="${SCRIPT_DIR}/install_prereqs.sh"
    if [ -f "${PREREQS_SCRIPT}" ]; then
        chmod +x "${PREREQS_SCRIPT}"
        bash "${PREREQS_SCRIPT}"
    else
        echo "WARNING: install_prereqs.sh not found at ${PREREQS_SCRIPT}; skipping."
    fi
fi

export PATH="/usr/local/bin:${PATH}"
hash -r

for cmd in "${PY}" node; do
    if ! command -v "${cmd}" &>/dev/null; then
        echo "ERROR: Required command '${cmd}' not found on PATH"
        exit 1
    fi
done

# Extract MLflow base version from mlflow/version.py
MLFLOW_VERSION=$("${PY}" -c '
import pathlib, re
text = (pathlib.Path("'"${MLFLOW_SOURCE_ROOT}"'") / "mlflow" / "version.py").read_text()
print(re.search(r"VERSION\s*=\s*\"([^\"]+)\"", text).group(1))
')

# Prefer ODP_VERSION_WITH_BN exported by Bigtop; fall back to odp/VERSION for standalone runs
VERSION_FILE="${SCRIPT_DIR}/VERSION"
if [ -n "${ODP_VERSION_WITH_BN:-}" ]; then
    ODP_VERSION="${ODP_VERSION_WITH_BN}"
elif [ -f "${VERSION_FILE}" ]; then
    ODP_VERSION="$(tr -d '[:space:]' < "${VERSION_FILE}")"
else
    echo "ERROR: Neither ODP_VERSION_WITH_BN nor ${VERSION_FILE} is available"
    exit 1
fi

ODP_MLFLOW_VERSION="${MLFLOW_VERSION}.${ODP_VERSION}"
ODP_MLFLOW_VERSION_UNDERSCORE="${ODP_MLFLOW_VERSION//./_}"
ODP_MLFLOW_VERSION_UNDERSCORE="${ODP_MLFLOW_VERSION_UNDERSCORE//-/_}"

TARBALL_NAME="mlflow_environment_${ODP_MLFLOW_VERSION_UNDERSCORE}.tar.gz"
VENV_DIR="${SCRIPT_DIR}/mlflow-env"
JS_DIR="${MLFLOW_SOURCE_ROOT}/mlflow/server/js"
JS_BUILD_DIR="${JS_DIR}/build"
YARN_CJS="${JS_DIR}/yarn/releases/yarn-4.12.0.cjs"

echo "============================================"
echo "MLflow Tarball Builder (FROM SOURCE)"
echo "============================================"
echo "Source Directory  : ${MLFLOW_SOURCE_ROOT}"
echo "MLflow Version    : ${MLFLOW_VERSION}"
echo "ODP Version       : ${ODP_VERSION}"
echo "Combined Version  : ${ODP_MLFLOW_VERSION}"
echo "Python            : ${PY} ($(${PY} --version 2>&1))"
echo "Node              : $(node --version)"
echo "Tarball           : ${TARBALL_NAME}"
echo "============================================"

# Initialize optional git submodules if building inside a git checkout
if [ -d "${MLFLOW_SOURCE_ROOT}/.git" ] && command -v git &>/dev/null; then
    git -C "${MLFLOW_SOURCE_ROOT}" submodule update --init --recursive || \
        echo "WARNING: git submodule update failed (non-fatal)"
fi

# Step 2: Compile MLflow React Frontend UI from Source
echo ""
echo "[Step 2/6] Building MLflow Frontend UI"
if [ "${SKIP_UI_BUILD}" = "true" ]; then
    echo "Skipping UI build (--skip-ui-build)"
else
    if [ ! -f "${YARN_CJS}" ]; then
        echo "ERROR: Vendored Yarn binary not found at ${YARN_CJS}"
        exit 1
    fi
    pushd "${JS_DIR}" >/dev/null
    rm -rf build
    echo "Running Yarn install (--immutable)..."
    node "${YARN_CJS}" install --immutable
    echo "Running Yarn production build..."
    node "${YARN_CJS}" build
    popd >/dev/null
fi

if [ ! -f "${JS_BUILD_DIR}/index.html" ]; then
    echo "ERROR: Compiled UI index.html not found at ${JS_BUILD_DIR}/index.html"
    exit 1
fi
UI_ASSET_COUNT="$(find "${JS_BUILD_DIR}" -type f | wc -l | tr -d ' ')"
echo "UI build verified: ${UI_ASSET_COUNT} files in ${JS_BUILD_DIR}"

# Step 3: Create Virtualenv & Install Local MLflow[auth] + ODP Requirements
echo ""
echo "[Step 3/6] Creating Python Virtualenv & Installing MLflow from Source"

export CFLAGS="-std=gnu99"
export CXXFLAGS="-std=gnu99"

rm -rf "${VENV_DIR}"
"${PY}" -m venv "${VENV_DIR}"
set +u
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
set -u

echo "Upgrading pip, setuptools (<82), and wheel..."
pip install --upgrade pip "setuptools<82" wheel

echo "Installing MLflow[auth] from local source (${MLFLOW_SOURCE_ROOT})..."
pip install --no-cache-dir "${MLFLOW_SOURCE_ROOT}[auth]"

echo "Installing additional ODP runtime dependencies from ${REQUIREMENTS_FILE}..."
pip install --no-cache-dir -r "${REQUIREMENTS_FILE}"

# Step 4: Verify Installed MLflow Package, UI Assets, and Basic-Auth Entrypoint
echo ""
echo "[Step 4/6] Verifying MLflow Installation"
python - <<'PYEOF'
import importlib.metadata as md
import os
import mlflow
import mlflow.server.auth as auth_app

ui_index = os.path.join(os.path.dirname(mlflow.__file__), "server", "js", "build", "index.html")
eps = {ep.name: ep.value for ep in md.entry_points(group="mlflow.app")}

if not os.path.isfile(ui_index):
    raise SystemExit(f"ERROR: UI index.html missing in installed package at {ui_index}")
if "basic-auth" not in eps:
    raise SystemExit(f"ERROR: 'basic-auth' entrypoint missing from mlflow.app entrypoints: {eps}")

print("Verified MLflow version        :", mlflow.__version__)
print("Verified installed module      :", mlflow.__file__)
print("Verified UI index.html         :", ui_index)
print("Verified basic-auth entrypoint :", eps["basic-auth"], "->", auth_app.create_app)
PYEOF

# Step 5: Generate BUILD_INFO Manifest Inside Virtualenv
echo ""
echo "[Step 5/6] Generating BUILD_INFO Manifest"

if [ -f /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    BUILD_OS="${ID}-${VERSION_ID:-unknown}"
else
    BUILD_OS="unknown"
fi

PYTHON_FULL_VERSION="$(python --version 2>&1 | awk '{print $2}')"
GIT_SHA="$(git -C "${MLFLOW_SOURCE_ROOT}" rev-parse HEAD 2>/dev/null || echo "source-tarball")"

BUILD_INFO_FILE="${VENV_DIR}/BUILD_INFO"
cat > "${BUILD_INFO_FILE}" <<EOF
MLFLOW_VERSION=${MLFLOW_VERSION}
ODP_VERSION=${ODP_VERSION}
ODP_MLFLOW_VERSION=${ODP_MLFLOW_VERSION}
BUILD_TYPE=source
GIT_SHA=${GIT_SHA}
BUILD_DATE=$(date -u +"%Y-%m-%d %H:%M:%S UTC")
BUILD_OS=${BUILD_OS}
PYTHON_VERSION=${PYTHON_FULL_VERSION}
NODE_VERSION=$(node --version)
EOF

echo "BUILD_INFO contents:"
cat "${BUILD_INFO_FILE}"

# Step 6: Pack Environment Tarball
echo ""
echo "[Step 6/6] Packing Virtualenv into ${TARBALL_NAME}"
rm -f "${SCRIPT_DIR}/${TARBALL_NAME}"
venv-pack -f -o "${SCRIPT_DIR}/${TARBALL_NAME}"
set +u
deactivate
set -u

if [ ! -f "${SCRIPT_DIR}/${TARBALL_NAME}" ]; then
    echo "ERROR: Failed to create ${SCRIPT_DIR}/${TARBALL_NAME}"
    exit 1
fi

echo "============================================"
echo "Successfully created ${SCRIPT_DIR}/${TARBALL_NAME}"
echo "Size: $(du -h "${SCRIPT_DIR}/${TARBALL_NAME}" | cut -f1)"
echo "============================================"
