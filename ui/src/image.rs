use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use image::{ImageBuffer, RgbaImage};
use agent::{ImageMediaType, ImageSource};

pub(crate) const MAX_IMAGE_PIXELS: usize = 8_000_000;
pub(crate) const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const FILE_TOO_LARGE_MSG: &str = "Image file exceeds 20MB limit";

const IMAGE_EXTENSIONS: &[(&str, ImageMediaType)] = &[
    ("png", ImageMediaType::Png),
    ("jpg", ImageMediaType::Jpeg),
    ("jpeg", ImageMediaType::Jpeg),
    ("gif", ImageMediaType::Gif),
    ("webp", ImageMediaType::Webp),
];

pub fn media_type_for(path: &Path) -> Option<ImageMediaType> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    IMAGE_EXTENSIONS
        .iter()
        .find(|(e, _)| *e == ext)
        .map(|&(_, mt)| mt)
}

pub(crate) fn try_parse_image_path(text: &str) -> Option<(PathBuf, ImageMediaType)> {
    let text = text.trim();
    let (path_str, was_file_uri) = match text.trim_matches('\'').strip_prefix("file://") {
        Some(rest) => (rest.replace("\\ ", " "), true),
        None => (unquote_shell_path(text)?, false),
    };
    if path_str.contains("://") {
        return None;
    }
    let is_absolute =
        path_str.starts_with('/') || (cfg!(windows) && path_str.get(1..3) == Some(":\\"));
    if !was_file_uri && !is_absolute && !path_str.starts_with("~/") {
        return None;
    }
    let path = if let Some(rest) = path_str.strip_prefix("~/") {
        storage::paths::home()?.join(rest)
    } else {
        PathBuf::from(&path_str)
    };
    let media_type = media_type_for(&path)?;
    Some((path, media_type))
}

fn unquote_shell_path(s: &str) -> Option<String> {
    if cfg!(windows) {
        return Some(s.trim_matches('\'').replace("\\ ", " "));
    }
    match shell_words::split(s).as_deref() {
        Ok([path]) => Some(path.clone()),
        _ => Path::new(s).is_file().then(|| s.to_owned()),
    }
}

pub fn load_file_image(path: &Path, media_type: ImageMediaType) -> Result<ImageSource, String> {
    let read_err = |e: io::Error| format!("{}: {e}", path.display());
    let limit = MAX_IMAGE_BYTES as u64;
    let file = File::open(path).map_err(read_err)?;
    let len = file.metadata().map_err(read_err)?.len();
    if len > limit {
        return Err(FILE_TOO_LARGE_MSG.into());
    }
    let mut bytes = Vec::with_capacity(len as usize);
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(read_err)?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(FILE_TOO_LARGE_MSG.into());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(ImageSource::new(media_type, Arc::from(b64)))
}

pub(crate) fn load_clipboard_image() -> Result<ImageSource, String> {
    let mut cb = arboard::Clipboard::new().map_err(|e| e.to_string())?;
    let img = cb.get_image().map_err(|e| e.to_string())?;
    let pixels = img
        .width
        .checked_mul(img.height)
        .ok_or_else(|| format!("Image dimensions overflow ({}x{})", img.width, img.height))?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!("Image too large ({}x{})", img.width, img.height));
    }
    let png_bytes = encode_rgba_to_png(img.width as u32, img.height as u32, &img.bytes)?;
    if png_bytes.len() > MAX_IMAGE_BYTES {
        return Err("Encoded image exceeds 20MB limit".into());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
    Ok(ImageSource::new(ImageMediaType::Png, Arc::from(b64)))
}

fn encode_rgba_to_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let img: RgbaImage =
        ImageBuffer::from_raw(width, height, rgba.to_vec()).ok_or("Invalid image dimensions")?;
    let mut buf = Vec::new();
    img.write_to(&mut io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(buf)
}
