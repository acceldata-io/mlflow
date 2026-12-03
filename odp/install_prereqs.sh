#!/usr/bin/env bash
# Install system prerequisites for building ODP MLflow (Frontend UI + Python C extensions) from source.
# Idempotent — safe to run multiple times.
# Supported OS: RHEL/CentOS/Rocky/AlmaLinux/OracleLinux 8, 9, 10 (including UBI), Ubuntu 20.04/22.04/24.04, Debian
set -euo pipefail

NODE_MIN_MAJOR=24
NODE_MIN_MINOR=14
NODE_TMP_DIR=""

cleanup() {
    if [ -n "${NODE_TMP_DIR:-}" ] && [ -d "${NODE_TMP_DIR}" ]; then
        rm -rf "${NODE_TMP_DIR}"
    fi
}
trap cleanup EXIT

if [ "$(id -u)" -eq 0 ]; then
    SUDO=""
else
    SUDO="sudo"
fi

log()  { echo "[mlflow install_prereqs] $*"; }
die()  { echo "[mlflow install_prereqs] ERROR: $*" >&2; exit 1; }

detect_os() {
    if [ ! -f /etc/os-release ]; then
        die "Cannot detect OS — /etc/os-release not found"
    fi
    # shellcheck disable=SC1091
    . /etc/os-release
    OS_ID="${ID}"
    OS_VERSION="${VERSION_ID:-}"
    OS_MAJOR="${OS_VERSION%%.*}"
    log "Detected OS: ${OS_ID} ${OS_VERSION}"
}

select_python() {
    local py="${PYTHON_VER:-python3.11}"
    case "${OS_ID}" in
        rhel|centos|rocky|almalinux|ol|oraclelinux)
            if [ "${OS_MAJOR}" = "10" ] && [ "${py}" != "python3.12" ]; then
                log "EL10 ships Python 3.12 only; using python3.12 instead of ${py}"
                py="python3.12"
            fi
            ;;
    esac
    PY="${py}"
    PY_VERSION="${py#python}"
}

install_rhel_packages() {
    local pkg_mgr="yum"
    if command -v dnf &>/dev/null; then
        pkg_mgr="dnf"
    fi

    log "Installing RHEL/EL${OS_MAJOR} system build packages using ${pkg_mgr}..."
    ${SUDO} ${pkg_mgr} install -y \
        git curl tar gzip bzip2 xz unzip which \
        gcc gcc-c++ make pkgconfig \
        openssl-devel libffi-devel zlib-devel \
        krb5-devel openldap-devel cyrus-sasl-devel libpq-devel

    if ! command -v "${PY}" &>/dev/null; then
        log "Installing ${PY}..."
        ${SUDO} ${pkg_mgr} install -y "${PY}" "${PY}-pip" "${PY}-devel"
    else
        ${SUDO} ${pkg_mgr} install -y "${PY}-devel" || true
    fi

    if ! "${PY}" -m pip --version &>/dev/null; then
        "${PY}" -m ensurepip --upgrade || curl -fsSL https://bootstrap.pypa.io/get-pip.py | "${PY}"
    fi
}

install_ubuntu_packages() {
    export DEBIAN_FRONTEND=noninteractive
    log "Updating apt package lists..."
    ${SUDO} apt-get update -y

    log "Installing Ubuntu/Debian system build packages..."
    ${SUDO} apt-get install -y \
        git curl tar gzip bzip2 xz-utils unzip \
        build-essential pkg-config \
        libssl-dev libffi-dev zlib1g-dev \
        libkrb5-dev libldap2-dev libsasl2-dev libpq-dev

    if ! command -v "${PY}" &>/dev/null; then
        log "${PY} not found; installing via apt / deadsnakes PPA..."
        if ! ${SUDO} apt-get install -y "${PY}" "${PY}-venv" "${PY}-dev"; then
            ${SUDO} apt-get install -y software-properties-common
            ${SUDO} add-apt-repository -y ppa:deadsnakes/ppa
            ${SUDO} apt-get update -y
            ${SUDO} apt-get install -y "${PY}" "${PY}-venv" "${PY}-dev"
        fi
    else
        ${SUDO} apt-get install -y "${PY}-venv" "${PY}-dev" || true
    fi

    if ! "${PY}" -m pip --version &>/dev/null; then
        "${PY}" -m ensurepip --upgrade || curl -fsSL https://bootstrap.pypa.io/get-pip.py | "${PY}"
    fi
}

node_is_sufficient() {
    export PATH="/usr/local/bin:${PATH}"
    if ! command -v node &>/dev/null; then
        return 1
    fi
    local ver major minor
    ver="$(node --version | sed 's/^v//')"
    major="$(echo "${ver}" | cut -d. -f1)"
    minor="$(echo "${ver}" | cut -d. -f2)"
    if [ "${major}" -gt "${NODE_MIN_MAJOR}" ]; then
        return 0
    fi
    if [ "${major}" -eq "${NODE_MIN_MAJOR}" ] && [ "${minor}" -ge "${NODE_MIN_MINOR}" ]; then
        return 0
    fi
    return 1
}

install_node24() {
    if node_is_sufficient; then
        log "Node.js >= ${NODE_MIN_MAJOR}.${NODE_MIN_MINOR}.0 already installed: $(node --version)"
        return 0
    fi

    local arch node_arch
    arch="$(uname -m)"
    case "${arch}" in
        x86_64)  node_arch="x64" ;;
        aarch64) node_arch="arm64" ;;
        *)       die "Unsupported CPU architecture for Node.js binary install: ${arch}" ;;
    esac

    local shasums_line node_tarball expected_sha actual_sha
    NODE_TMP_DIR="$(mktemp -d)"

    log "Fetching latest Node.js v${NODE_MIN_MAJOR}.x metadata for linux-${node_arch}..."
    shasums_line="$(curl -fsSL "https://nodejs.org/dist/latest-v${NODE_MIN_MAJOR}.x/SHASUMS256.txt" \
        | awk "/linux-${node_arch}\\.tar\\.xz$/ {print; exit}")"
    if [ -z "${shasums_line}" ]; then
        die "Could not find linux-${node_arch}.tar.xz in Node.js v${NODE_MIN_MAJOR}.x SHASUMS256.txt"
    fi

    expected_sha="$(echo "${shasums_line}" | awk '{print $1}')"
    node_tarball="$(echo "${shasums_line}" | awk '{print $2}')"

    log "Downloading ${node_tarball}..."
    curl -fsSL "https://nodejs.org/dist/latest-v${NODE_MIN_MAJOR}.x/${node_tarball}" -o "${NODE_TMP_DIR}/${node_tarball}"

    actual_sha="$(sha256sum "${NODE_TMP_DIR}/${node_tarball}" | awk '{print $1}')"
    if [ "${actual_sha}" != "${expected_sha}" ]; then
        die "SHA-256 mismatch for ${node_tarball}: expected ${expected_sha}, got ${actual_sha}"
    fi

    log "Extracting ${node_tarball} to /usr/local..."
    ${SUDO} tar -xJf "${NODE_TMP_DIR}/${node_tarball}" -C /usr/local --strip-components=1
    rm -rf "${NODE_TMP_DIR}"
    NODE_TMP_DIR=""
    export PATH="/usr/local/bin:${PATH}"
    hash -r
    log "Node.js installed: $(node --version)"
}

main() {
    log "============================================"
    log "Installing MLflow Build Prerequisites"
    log "============================================"

    detect_os
    select_python

    case "${OS_ID}" in
        rhel|centos|rocky|almalinux|ol|oraclelinux|fedora)
            install_rhel_packages
            ;;
        ubuntu|debian)
            install_ubuntu_packages
            ;;
        *)
            die "Unsupported OS: ${OS_ID}. Supported: RHEL/CentOS/Rocky/AlmaLinux 8+, Ubuntu 20.04+, Debian"
            ;;
    esac

    install_node24

    log "============================================"
    log "Prerequisites ready:"
    log "  Python : $(${PY} --version 2>&1)"
    log "  Node   : $(node --version 2>&1)"
    log "============================================"
}

main "$@"
