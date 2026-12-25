#!/bin/sh
set -eu

REPO="trfar/theodore"
BINARY="td"

github_curl() {
    token="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
    if [ -n "${token}" ]; then
        curl -fsSL \
            -H "Authorization: Bearer ${token}" \
            -H "Accept: application/vnd.github+json" \
            -H "User-Agent: theodore-install" \
            "$@"
    else
        curl -fsSL \
            -H "Accept: application/vnd.github+json" \
            -H "User-Agent: theodore-install" \
            "$@"
    fi
}

is_windows() {
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) return 0 ;;
        *) return 1 ;;
    esac
}

# Works for both pretty-printed and single-line GitHub API JSON.
latest_tag() {
    github_curl "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
        | head -n 1
}

default_install_dir() {
    if is_windows; then
        if [ -n "${LOCALAPPDATA:-}" ]; then
            printf '%s\n' "${LOCALAPPDATA}/theodore"
        else
            printf '%s\n' "${HOME}/.local/bin"
        fi
    else
        printf '%s\n' "${HOME}/.local/bin"
    fi
}

path_has_dir() {
    dir="$1"
    case ":${PATH}:" in
        *":${dir}:"*) return 0 ;;
        *) return 1 ;;
    esac
}

warn_path() {
    dir="$1"
    if path_has_dir "${dir}"; then
        return 0
    fi
    echo "note: ${dir} is not in PATH; add it to your shell config, e.g.:"
    echo "  export PATH=\"${dir}:\$PATH\""
}

# ~/.local/bin is not on macOS's default PATH, so persist it for the user's
# shell instead of only warning. Idempotent: an exact-match line is left alone.
ensure_path() {
    dir="$1"
    if path_has_dir "${dir}"; then
        return 0
    fi
    case "${SHELL:-}" in
        */zsh)  rc="${HOME}/.zshrc" ;;
        */bash) rc="${HOME}/.bashrc" ;;
        *) warn_path "${dir}"; return 0 ;;
    esac
    line="export PATH=\"${dir}:\$PATH\""
    if [ -f "${rc}" ] && grep -Fqx "${line}" "${rc}" 2>/dev/null; then
        echo "note: ${dir} already in ${rc} (open a new terminal to use ${BINARY})"
        return 0
    fi
    if printf '\n%s\n' "${line}" >> "${rc}" 2>/dev/null; then
        echo "added ${dir} to PATH in ${rc} (open a new terminal, or: source ${rc})"
    else
        warn_path "${dir}"
    fi
}

warn_shadowed() {
    dest="$1"
    resolved="$(command -v "${BINARY}" 2>/dev/null || true)"
    if [ -n "${resolved}" ] && [ "${resolved}" != "${dest}" ]; then
        echo "note: '${BINARY}' resolves to ${resolved}, which shadows ${dest};"
        echo "  remove it or reorder PATH so the new install comes first"
    fi
}

add_windows_user_path() {
    dir="$1"
    # Convert to Windows path when possible so PATH works outside Git Bash.
    if command -v cygpath > /dev/null 2>&1; then
        win_dir="$(cygpath -w "${dir}")"
    else
        win_dir="${dir}"
    fi
    powershell.exe -NoProfile -Command "
\$dir = '${win_dir}' -replace '/', '\\'
\$sep = [IO.Path]::PathSeparator
\$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (\$null -eq \$userPath) { \$userPath = '' }
\$entries = \$userPath -split [regex]::Escape(\$sep) | Where-Object { \$_ -ne '' }
\$already = \$entries | Where-Object { \$_.TrimEnd('\\') -ieq \$dir.TrimEnd('\\') }
if (\$already) { exit 0 }
\$newPath = if (\$userPath.Trim()) { \"\$userPath\$sep\$dir\" } else { \$dir }
[Environment]::SetEnvironmentVariable('Path', \$newPath, 'User')
Write-Host \"added \$dir to user PATH (restart terminal if project is not found)\"
" || true
}

main() {
    need_cmd curl

    if is_windows; then
        # Only x86_64 Windows builds are published; ARM64 runs them under emulation.
        target="x86_64-pc-windows-msvc"
        archive_ext="zip"
        bin_name="${BINARY}.exe"
        need_cmd unzip
    else
        case "$(uname -s)" in
            Linux)   os="unknown-linux-musl" ;;
            Darwin)  os="apple-darwin" ;;
            FreeBSD) os="unknown-freebsd" ;;
            NetBSD)  os="unknown-netbsd" ;;
            *) err "unsupported OS: $(uname -s)" ;;
        esac

        # NetBSD arm64 reports the machine as evbarm, the cpu as aarch64
        machine="$(uname -m)"
        [ "$machine" = "evbarm" ] && machine="$(uname -p)"
        case "$machine" in
            x86_64|amd64)   arch="x86_64" ;;
            aarch64|arm64)  arch="aarch64" ;;
            *) err "unsupported architecture: $machine" ;;
        esac

        target="${arch}-${os}"
        archive_ext="tar.gz"
        bin_name="${BINARY}"
    fi

    # THEODORE_INSTALL_DIR is what `td update` sets; PROJECT_INSTALL_DIR is the
    # pre-rename spelling, kept so old scripts keep working.
    INSTALL_DIR="${THEODORE_INSTALL_DIR:-${PROJECT_INSTALL_DIR:-$(default_install_dir)}}"

    tag="${1:-$(latest_tag)}"
    [ -n "${tag}" ] || err "failed to determine latest release tag"

    archive="${BINARY}-${tag}-${target}.${archive_ext}"
    url="https://github.com/${REPO}/releases/download/${tag}/${archive}"
    tmp="$(mktemp -d)"
    trap 'rm -rf "${tmp}"' EXIT

    echo "downloading ${BINARY} ${tag} for ${target}..."
    github_curl "${url}" -o "${tmp}/${archive}"
    verify_checksum "${tmp}/${archive}" "${archive}" "${tag}"

    if [ "${archive_ext}" = "zip" ]; then
        unzip -qo "${tmp}/${archive}" -d "${tmp}"
    else
        tar xz -f "${tmp}/${archive}" -C "${tmp}"
    fi

    [ -f "${tmp}/${bin_name}" ] || err "archive did not contain ${bin_name}"

    dest="${INSTALL_DIR}/${bin_name}"

    if mkdir -p "${INSTALL_DIR}" 2>/dev/null && [ -w "${INSTALL_DIR}" ]; then
        mv "${tmp}/${bin_name}" "${dest}"
        chmod +x "${dest}"
    elif command -v sudo > /dev/null 2>&1; then
        echo "installing to ${INSTALL_DIR} (requires sudo)..."
        sudo sh -c '
            set -e
            mkdir -p "$1"
            mv "$2" "$3"
            chmod +x "$3"
        ' theodore-install "${INSTALL_DIR}" "${tmp}/${bin_name}" "${dest}"
    else
        err "cannot write to ${INSTALL_DIR} (set THEODORE_INSTALL_DIR to a writable directory)"
    fi

    echo "${BINARY} ${tag} installed to ${dest}"

    seed_config "${tag}"

    if is_windows; then
        add_windows_user_path "${INSTALL_DIR}"
    else
        ensure_path "${INSTALL_DIR}"
        warn_shadowed "${dest}"
    fi
    echo ""
}

# Best-effort: a missing sha256sums.txt or hasher warns and installs anyway,
# but a present checksum that does not match aborts the install.
verify_checksum() {
    file="$1"
    name="$2"
    tag="$3"
    if command -v sha256sum > /dev/null 2>&1; then
        hasher="sha256sum"
    elif command -v shasum > /dev/null 2>&1; then
        hasher="shasum -a 256"
    else
        echo "note: no sha256sum/shasum found; skipping checksum verification"
        return 0
    fi
    sums="$(github_curl "https://github.com/${REPO}/releases/download/${tag}/sha256sums.txt" 2>/dev/null || true)"
    [ -n "${sums}" ] || { echo "note: no sha256sums.txt for ${tag}; skipping checksum verification"; return 0; }
    expected="$(printf '%s\n' "${sums}" | awk -v n="${name}" '$2 == n || $2 == "*" n { print $1; exit }')"
    [ -n "${expected}" ] || { echo "note: no checksum listed for ${name}; skipping verification"; return 0; }
    actual="$(${hasher} "${file}" | awk '{ print $1 }')"
    if [ "${actual}" != "${expected}" ]; then
        err "checksum mismatch for ${name} (expected ${expected}, got ${actual})"
    fi
    echo "checksum verified"
}

# Create the config dir and seed providers.toml from the release's example,
# unless one already exists: `td update` re-runs this script and must never
# clobber a user's providers. A failed download only warns; the binary
# creates the dir itself on first run either way.
config_dir_for() {
    if is_windows; then
        [ -n "${APPDATA:-}" ] && printf '%s/theodore\n' "${APPDATA}" || return 1
    elif [ "$(uname -s)" = "Linux" ] && [ -n "${XDG_CONFIG_HOME:-}" ]; then
        printf '%s/theodore\n' "${XDG_CONFIG_HOME}"
    else
        printf '%s/.config/theodore\n' "${HOME}"
    fi
}

seed_config() {
    tag="$1"
    [ -n "${HOME:-}" ] || return 0
    cfg="$(config_dir_for)" || return 0
    mkdir -p "${cfg}" 2>/dev/null || return 0
    [ -e "${cfg}/providers.toml" ] && return 0
    echo "seeding ${cfg}/providers.toml from the ${tag} example..."
    if curl -fsSL "https://raw.githubusercontent.com/${REPO}/${tag}/providers.toml.example" \
            -o "${cfg}/.providers.toml.tmp" 2>/dev/null; then
        mv "${cfg}/.providers.toml.tmp" "${cfg}/providers.toml"
        echo "edit ${cfg}/providers.toml to point at your engine"
    else
        rm -f "${cfg}/.providers.toml.tmp"
        echo "note: could not download providers.toml.example; create ${cfg}/providers.toml by hand"
    fi
}

need_cmd() {
    command -v "$1" > /dev/null 2>&1 || err "need '$1' (not found)"
}

err() {
    echo "error: $1" >&2
    exit 1
}

main "$@"
