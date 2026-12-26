use std::time::Duration;

use reqwest::redirect::Policy;
use reqwest::{Client, ClientBuilder, RequestBuilder};

pub const CURRENT: &str = env!("CARGO_PKG_VERSION");
const RELEASES_URL: &str = "https://api.github.com/repos/trfar/theodore/releases/latest";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const USER_AGENT: &str = "theodore";

/// Set `THEODORE_DISABLE_UPDATE` at build time to anything but empty or `0` to turn off
/// self-update, rollback and the startup version check, e.g. in distro packages.
pub const UPDATE_DISABLED: bool = is_disable_flag(option_env!("THEODORE_DISABLE_UPDATE"));

#[derive(Debug, thiserror::Error)]
pub enum VersionError {
    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("server returned HTTP {0}")]
    Status(u16),
    #[error("invalid response: {0}")]
    InvalidResponse(&'static str),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

const fn is_disable_flag(value: Option<&str>) -> bool {
    match value {
        Some(v) => !matches!(v.as_bytes(), [] | [b'0']),
        None => false,
    }
}

pub fn is_newer(latest: &str, current: &str) -> bool {
    // Tags are not always `vX.Y.Z` (`v1.1` shipped), and `CURRENT` is the
    // three-part Cargo version, so missing components pad to 0 and a leading
    // `v` is ignored. Requiring exactly three parts made every two-part tag
    // compare as unparseable, so `td update` reported "already up to date".
    let parse = |s: &str| -> Option<(u32, u32, u32)> {
        let numeric = s
            .trim()
            .strip_prefix('v')
            .unwrap_or(s.trim())
            .split(['-', '+'])
            .next()?;
        let mut parts = numeric.split('.');
        let mut nums = [0u32; 3];
        for slot in &mut nums {
            match parts.next() {
                Some(part) => *slot = part.parse().ok()?,
                None => break,
            }
        }
        Some(nums.into())
    };
    matches!((parse(latest), parse(current)), (Some(l), Some(c)) if l > c)
}

/// Redirects stay off.
pub fn client() -> ClientBuilder {
    Client::builder()
        .redirect(Policy::none())
        .user_agent(USER_AGENT)
}

fn version_client() -> Result<Client, VersionError> {
    Ok(client()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(REQUEST_TIMEOUT)
        .build()?)
}

fn request(client: &Client) -> RequestBuilder {
    client
        .get(RELEASES_URL)
        .header("Accept", "application/vnd.github+json")
}

fn parse_tag(bytes: &[u8]) -> Result<String, VersionError> {
    let v: serde_json::Value = serde_json::from_slice(bytes)?;
    let tag = v
        .get("tag_name")
        .and_then(|t| t.as_str())
        .ok_or(VersionError::InvalidResponse("missing tag_name"))?;
    Ok(tag.strip_prefix('v').unwrap_or(tag).to_owned())
}

pub async fn fetch_latest() -> Result<String, VersionError> {
    let resp = request(&version_client()?).send().await?;
    if !resp.status().is_success() {
        return Err(VersionError::Status(resp.status().as_u16()));
    }
    parse_tag(&resp.bytes().await?)
}

#[cfg(test)]
mod tests {
    use super::is_newer;

    #[test]
    fn two_part_tags_compare_against_cargo_version() {
        // The v1.1 regression: a two-part tag used to fail to parse, so
        // `td update` never saw it as newer than Cargo's 1.0.0.
        assert!(is_newer("1.1", "1.0.0"));
        assert!(!is_newer("1.1", "1.1.0"));
        assert!(!is_newer("1.0", "1.0.0"));
        assert!(is_newer("1.0.1", "1.0"));
        assert!(is_newer("2", "1.9.9"));
    }

    #[test]
    fn prefix_and_suffix_are_ignored() {
        assert!(is_newer("v1.2", "1.1.0"));
        assert!(is_newer("v1.2.0-rc.1", "1.1.9"));
        assert!(!is_newer("v1.1", "1.1.0"));
    }

    #[test]
    fn equal_and_unparseable_are_not_newer() {
        assert!(!is_newer("1.1.0", "1.1.0"));
        assert!(!is_newer("1.0.9", "1.1.0"));
        assert!(!is_newer("latest", "1.0.0"));
        assert!(!is_newer("1.1", "not-a-version"));
    }
}
