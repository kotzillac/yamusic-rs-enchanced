use std::{
    error::Error,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use directories::ProjectDirs;
use reqwest::{blocking::Client, StatusCode, Url};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::platform::{Arch, Os, Platform};

const DEFAULT_REPOSITORY: &str = "kotzillac/yamusic-rs-enchanced";
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize)]
pub struct Release {
    pub tag_name: String,
    assets: Vec<Asset>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Asset {
    pub name: String,
    pub size: u64,
    digest: Option<String>,
    browser_download_url: String,
}

#[derive(Clone, Debug)]
pub struct Choice {
    pub asset: Asset,
    pub cuda: bool,
}

pub struct Selection {
    pub preferred: Choice,
    pub cpu_fallback: Option<Choice>,
}

fn repository() -> &'static str {
    option_env!("GITHUB_REPOSITORY").unwrap_or(DEFAULT_REPOSITORY)
}

fn client(timeout: Duration) -> Result<Client> {
    Ok(Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(10))
        .timeout(timeout)
        .user_agent(concat!("yamusic-rs-launcher/", env!("CARGO_PKG_VERSION")))
        .build()?)
}

pub fn latest() -> Result<Release> {
    let url = format!(
        "https://api.github.com/repos/{}/releases/latest",
        repository()
    );
    let response = client(Duration::from_secs(30))?.get(url).send()?;
    if response.status() == StatusCode::NOT_FOUND {
        return Err(format!(
            "{} has no accessible published stable release.",
            repository()
        )
        .into());
    }
    Ok(response.error_for_status()?.json()?)
}

pub fn select(platform: &Platform, release: &Release) -> Option<Selection> {
    let (os, extension) = platform.os.release_names()?;
    let find = |cuda| {
        let backend = if cuda { "cuda" } else { "no-cuda" };
        platform
            .tiers
            .iter()
            .filter(|tier| !cuda || tier.arch() == platform.process)
            .find_map(|tier| {
                let suffix = format!("{}-{backend}.{extension}", tier.asset_label());
                let mut expected = vec![format!("yamusic-rs-{suffix}"), format!("{os}-{suffix}")];
                if platform.os == Os::Linux {
                    let prefix = if tier.arch() == Arch::Arm64 {
                        "aarch64"
                    } else {
                        "x86_64"
                    };
                    expected.push(format!("yamusic-rs-{prefix}-{suffix}"));
                }
                expected.iter().find_map(|name| {
                    let asset = release
                        .assets
                        .iter()
                        .find(|asset| asset.size > 0 && asset.name.eq_ignore_ascii_case(name))?;
                    Some(Choice {
                        asset: asset.clone(),
                        cuda,
                    })
                })
            })
    };
    let cpu = find(false);
    if let Some(preferred) = platform.cuda_works.then(|| find(true)).flatten() {
        return Some(Selection {
            preferred,
            cpu_fallback: cpu,
        });
    }
    cpu.map(|preferred| Selection {
        preferred,
        cpu_fallback: None,
    })
}

fn cache_path(tag: &str, name: &str) -> Result<PathBuf> {
    let dirs = ProjectDirs::from("", "YaMusic", "YaMusic RS Launcher")
        .ok_or("The current user's application data directory is unavailable.")?;
    // Hash the untrusted tag so it cannot contribute path components or reserved names.
    let tag_dir = format!("{:x}", Sha256::digest(tag.as_bytes()));
    Ok(dirs
        .data_local_dir()
        .join("releases")
        .join(tag_dir)
        .join(name))
}

fn digest(asset: &Asset) -> Result<Option<&str>> {
    let Some(raw) = &asset.digest else {
        return Ok(None);
    };
    let hash = raw
        .strip_prefix("sha256:")
        .filter(|hash| hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .ok_or("GitHub returned an invalid SHA-256 digest.")?;
    Ok(Some(hash))
}

fn check_file(file: &Path, asset: &Asset, expected: Option<&str>) -> Result<bool> {
    let mut file = File::open(file)?;
    if file.metadata()?.len() != asset.size {
        return Ok(false);
    }
    match expected {
        Some(expected) => {
            let mut hash = Sha256::new();
            std::io::copy(&mut file, &mut hash)?;
            Ok(expected.eq_ignore_ascii_case(&format!("{:x}", hash.finalize())))
        }
        None => Ok(true),
    }
}

fn download_url(asset: &Asset) -> Result<Url> {
    let url = Url::parse(&asset.browser_download_url)?;
    let prefix = format!("/{}/releases/download/", repository());
    if url.scheme() != "https"
        || url.host_str() != Some("github.com")
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || !url.path().starts_with(&prefix)
        || url.path_segments().and_then(Iterator::last) != Some(asset.name.as_str())
    {
        return Err("GitHub returned an unexpected download URL.".into());
    }
    Ok(url)
}

pub fn download(tag: &str, asset: &Asset, mut progress: impl FnMut(u64)) -> Result<PathBuf> {
    let url = download_url(asset)?;
    let expected = digest(asset)?;
    let destination = cache_path(tag, &asset.name)?;
    if expected.is_some() && check_file(&destination, asset, expected).unwrap_or(false) {
        return Ok(destination);
    }
    let parent = destination.parent().ok_or("Missing download directory.")?;
    fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;

    let mut response = client(Duration::from_secs(600))?
        .get(url)
        .send()?
        .error_for_status()?;
    let mut hash = Sha256::new();
    let mut done = 0;
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        done += count as u64;
        if done > asset.size {
            return Err("The download exceeds the size reported by GitHub.".into());
        }
        let bytes = &buffer[..count];
        temporary.write_all(bytes)?;
        hash.update(bytes);
        progress(done);
    }
    if done != asset.size {
        return Err("The download ended before reaching the size reported by GitHub.".into());
    }
    if let Some(expected) = expected {
        if !expected.eq_ignore_ascii_case(&format!("{:x}", hash.finalize())) {
            return Err("The download did not match GitHub's SHA-256 digest.".into());
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    temporary.as_file().sync_all()?;
    temporary.persist(&destination)?;
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::{Arch, Os, Tier};

    fn asset(name: &str) -> Asset {
        Asset {
            name: name.to_owned(),
            size: 1024,
            digest: None,
            browser_download_url: format!(
                "https://github.com/{}/releases/download/v2.0.0/{name}",
                repository()
            ),
        }
    }

    #[test]
    fn selects_available_cpu_tiers_and_carries_fallback() {
        let mut platform = Platform {
            os: Os::Windows,
            native: Arch::X64,
            process: Arch::X64,
            tiers: vec![Tier::V3, Tier::X64],
            cuda_works: true,
        };
        let release = Release {
            tag_name: "v2.0.0".into(),
            assets: [
                "Windows-x86-64-v4-cuda.exe",
                "WINDOWS-x86-64-v3-CUDA.exe",
                "yamusic-rs-x86-64-no-cuda.exe",
                "yamusic-rs-x86-64-v3-no-cuda.AppImage",
            ]
            .map(asset)
            .into(),
        };
        let selection = select(&platform, &release).unwrap();
        assert_eq!(selection.preferred.asset.name, "WINDOWS-x86-64-v3-CUDA.exe");
        assert_eq!(
            selection.cpu_fallback.unwrap().asset.name,
            "yamusic-rs-x86-64-no-cuda.exe"
        );
        platform.cuda_works = false;
        assert!(!select(&platform, &release).unwrap().preferred.cuda);
        platform.tiers.clear();
        assert!(select(&platform, &release).is_none());
    }

    #[test]
    fn prefers_native_arm_and_only_uses_listed_emulation() {
        let mut platform = Platform {
            os: Os::Linux,
            native: Arch::Arm64,
            process: Arch::Arm64,
            tiers: vec![Tier::Arm64, Tier::X64],
            cuda_works: true,
        };
        let mut release = Release {
            tag_name: "v2.0.0".into(),
            assets: [
                "yamusic-rs-aarch64-aarch64-no-cuda.AppImage",
                "yamusic-rs-x86-64-no-cuda.AppImage",
                "yamusic-rs-x86-64-cuda.AppImage",
            ]
            .map(asset)
            .into(),
        };
        assert_eq!(
            select(&platform, &release).unwrap().preferred.asset.name,
            release.assets[0].name
        );
        release.assets.remove(0);
        assert_eq!(
            select(&platform, &release).unwrap().preferred.asset.name,
            release.assets[0].name
        );
        platform.tiers.pop();
        assert!(select(&platform, &release).is_none());
    }

    #[test]
    fn rejects_untrusted_asset_urls_and_invalid_digests() {
        let mut asset = asset("yamusic-rs-x86-64-no-cuda.exe");
        assert!(download_url(&asset).is_ok());
        asset.browser_download_url = asset
            .browser_download_url
            .replace("github.com", "example.com");
        assert!(download_url(&asset).is_err());
        asset.digest = Some("sha256:xyz".to_owned());
        assert!(digest(&asset).is_err());
    }

    #[test]
    fn rejects_cached_binaries_with_wrong_size_or_content() {
        let mut binary = tempfile::NamedTempFile::new().unwrap();
        binary.write_all(b"test").unwrap();
        let mut asset = asset("yamusic-rs-x86-64-no-cuda.exe");
        assert!(!check_file(binary.path(), &asset, None).unwrap());
        asset.size = 4;
        let matching = format!("{:x}", Sha256::digest(b"test"));
        let corrupt = format!("{:x}", Sha256::digest(b"abcd"));
        assert!(check_file(binary.path(), &asset, Some(&matching)).unwrap());
        assert!(!check_file(binary.path(), &asset, Some(&corrupt)).unwrap());
    }
}
