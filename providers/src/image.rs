//! Wire safety for image blocks. Providers cap pixel dimensions and payload
//! size, and check the media type we declare against the magic bytes we send.
//! An image that trips any of that poisons the whole session, since it stays
//! in history and every later request fails on it again. Images come in from
//! all over (paste, file attach, tool results, ACP, SDK) and none of those
//! places knows the model, so the check lives where they all meet:
//! [`crate::adapt_images_for_model`].

use std::io::Cursor;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use image::imageops::{self, FilterType};
use image::{DynamicImage, ImageFormat, ImageReader, RgbImage, Rgba, RgbaImage};
use storage::blocking;
use tracing::warn;

use crate::types::{ImageMediaType, ImageSource};

/// No server in common use is more generous than this on dimensions and image
/// counts, and a smaller number is cheaper in tokens.
pub(crate) const MAX_EDGE: u32 = 1568;
pub(crate) const MAX_IMAGES: usize = 100;
/// How many slots one eviction frees past [`MAX_IMAGES`]. Evicting edits an
/// early message, which voids the cache and the thinking bound to it, so it
/// happens once per this many new images, not on every one. Saving evictions
/// in history would avoid even that, but one miss per step is cheaper than
/// the extra state.
pub(crate) const IMAGE_EVICTION_STEP: usize = 25;
/// Providers reject images over 5MB base64, and 3MB of raw bytes encodes to
/// roughly 4MB.
const MAX_RAW_BYTES: usize = 3 * 1024 * 1024;
/// Decode-bomb guard: a tiny header can declare gigabytes of RGBA.
const MAX_PIXELS: u64 = 50_000_000;
/// How much base64 a header probe may look at. Every format a provider takes
/// puts its dimensions in the first bytes, so this only has to cover what can
/// sit in front of them: a JPEG carrying an EXIF thumbnail is the fat case, and
/// the standard caps that block at 64KB.
const HEADER_PREFIX: usize = 192 * 1024;
/// Base64 turns four characters into three bytes, so a prefix that ends mid
/// group would decode to nothing usable.
const BASE64_GROUP: usize = 4;
/// How often the long edge may halve before an image is given up on.
const LOSSY_ATTEMPTS: u32 = 4;

#[derive(Clone)]
pub(crate) enum Fix {
    /// Already wire-safe.
    Keep,
    Replace(ImageSource),
    /// Undecodable here, so no provider will take it either.
    Drop,
}

/// The formats a provider will take. Anything else has to be transcoded,
/// however well it decodes here.
fn media_type(format: ImageFormat) -> Option<ImageMediaType> {
    Some(match format {
        ImageFormat::Png => ImageMediaType::Png,
        ImageFormat::Jpeg => ImageMediaType::Jpeg,
        ImageFormat::Gif => ImageMediaType::Gif,
        ImageFormat::WebP => ImageMediaType::Webp,
        _ => return None,
    })
}

/// Approximate: padding makes it off by at most two bytes, which no limit
/// here is tight enough to care about.
fn raw_len(base64_len: usize) -> usize {
    base64_len / 4 * 3
}

fn probe(bytes: &[u8]) -> Result<(ImageFormat, u32, u32), String> {
    let format = image::guess_format(bytes).map_err(|_| "unrecognized image format".to_owned())?;
    let (width, height) = ImageReader::with_format(Cursor::new(bytes), format)
        .into_dimensions()
        .map_err(|e| format!("cannot read image header: {e}"))?;
    Ok((format, width, height))
}

fn decode_base64(data: &[u8]) -> Result<Vec<u8>, String> {
    STANDARD
        .decode(data)
        .map_err(|e| format!("bad base64: {e}"))
}

/// Dimensions off a bounded prefix, so the common case, an image that is
/// already wire-safe, never decodes megabytes it then throws away. `None`
/// means the prefix was not enough to tell, which some payloads make
/// legitimate (a header past the cut, a format whose reader wants more), and
/// the caller falls back to the whole payload rather than rejecting the image.
/// Bytes rather than `str` slicing: a payload that is not even ASCII must come
/// out as bad base64, not a panic on a char boundary.
fn probe_prefix(data: &str) -> Option<(ImageFormat, u32, u32)> {
    let end = data.len().min(HEADER_PREFIX) / BASE64_GROUP * BASE64_GROUP;
    probe(&decode_base64(&data.as_bytes()[..end]).ok()?).ok()
}

fn fits(width: u32, height: u32, base64_len: usize) -> bool {
    width.max(height) <= MAX_EDGE && raw_len(base64_len) <= MAX_RAW_BYTES
}

/// Re-encode attempts, least destructive first: lossless at the cap, then
/// lossy at the cap, then halvings of the long edge. Shrinking before trying
/// the cheaper encoder would cost a screenshot half its resolution when JPEG
/// alone would have fit it. A photo skips the lossless attempt, where PNG is
/// both slower and larger than the payload that was already too big.
fn plan(decoded: ImageFormat) -> impl Iterator<Item = (ImageMediaType, u32)> {
    let lossless = (decoded != ImageFormat::Jpeg).then_some((ImageMediaType::Png, MAX_EDGE));
    let lossy = (0..LOSSY_ATTEMPTS).map(|halvings| (ImageMediaType::Jpeg, MAX_EDGE >> halvings));
    lossless.into_iter().chain(lossy)
}

/// Composes alpha over white. `to_rgb8` alone drops the channel rather than
/// resolving it, which leaves whatever colour sat under a transparent pixel,
/// usually black.
fn flatten(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let mut canvas = RgbaImage::from_pixel(img.width(), img.height(), Rgba([u8::MAX; 4]));
    imageops::overlay(&mut canvas, img, 0, 0);
    DynamicImage::ImageRgba8(canvas).into_rgb8()
}

/// The label is chosen before the bytes exist, so an output can never be sent
/// under a media type its own magic bytes disagree with.
fn encode(img: &DynamicImage, media: ImageMediaType) -> Result<Vec<u8>, String> {
    let (format, flattened) = match media {
        ImageMediaType::Png => (ImageFormat::Png, None),
        // JPEG carries no alpha channel, and the encoder refuses RGBA outright.
        ImageMediaType::Jpeg => (
            ImageFormat::Jpeg,
            Some(DynamicImage::ImageRgb8(flatten(img))),
        ),
        ImageMediaType::Gif | ImageMediaType::Webp => {
            return Err(format!("no encoder for {}", media.mime()));
        }
    };
    let mut out = Vec::new();
    flattened
        .as_ref()
        .unwrap_or(img)
        .write_to(&mut Cursor::new(&mut out), format)
        .map_err(|e| format!("cannot encode: {e}"))?;
    Ok(out)
}

/// Decode, judge, and if need be shrink and re-encode. Runs off the async
/// executor, so it may take its time.
fn decide(data: Arc<str>, declared: ImageMediaType) -> Result<Fix, String> {
    let mut decoded = None;
    let (format, width, height) = match probe_prefix(&data) {
        Some(probed) => probed,
        None => {
            let bytes = decode_base64(data.as_bytes())?;
            let probed = probe(&bytes)?;
            decoded = Some(bytes);
            probed
        }
    };
    if let Some(detected) = media_type(format)
        && fits(width, height, data.len())
    {
        // Providers match the magic bytes against the declared media type and
        // answer a mismatch with the same 400 an oversized image gets. A `.png`
        // that is really a JPEG only needs its label corrected, which costs no
        // pixels at all.
        if detected == declared {
            return Ok(Fix::Keep);
        }
        warn!(
            declared = declared.mime(),
            detected = detected.mime(),
            "relabelled an image whose bytes disagree with its media type"
        );
        return Ok(Fix::Replace(ImageSource::new(detected, data)));
    }
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!("image too large to decode ({width}x{height})"));
    }
    // Only a repair needs the pixels, and the guard above has already cleared
    // them for decoding.
    let bytes = match decoded {
        Some(bytes) => bytes,
        None => decode_base64(data.as_bytes())?,
    };
    let mut img = image::load_from_memory_with_format(&bytes, format)
        .map_err(|e| format!("cannot decode: {e}"))?;

    for (media, edge) in plan(format) {
        if img.width().max(img.height()) > edge {
            img = img.resize(edge, edge, FilterType::Triangle);
        }
        // The plan is a list of fallbacks, so one encoder refusing these
        // pixels is no reason to give up on the ones after it.
        let encoded = match encode(&img, media) {
            Ok(encoded) => encoded,
            Err(error) => {
                warn!(%error, attempted = media.mime(), "an encoder refused an image");
                continue;
            }
        };
        if encoded.len() <= MAX_RAW_BYTES {
            warn!(
                declared = declared.mime(),
                rewritten_as = media.mime(),
                original_bytes = raw_len(data.len()),
                rewritten_bytes = encoded.len(),
                width = img.width(),
                height = img.height(),
                "rewrote an image that no provider would accept"
            );
            return Ok(Fix::Replace(ImageSource::new(
                media,
                Arc::from(STANDARD.encode(&encoded)),
            )));
        }
    }
    Err(format!(
        "no encoding got the image under {MAX_RAW_BYTES} bytes"
    ))
}

/// What has to happen to `source` before it can go on the wire. The verdict
/// rides on the image itself, so every clone shares it and history hands it
/// back for free on every later request of this process. It is not persisted
/// with the pixels, so a session reloaded from disk decides once more.
pub(crate) async fn fix_for_wire(source: &ImageSource) -> Fix {
    if let Some(fix) = source.verdict.get() {
        return fix.clone();
    }
    let declared = source.media_type;
    let data = Arc::clone(&source.data);
    let fix = blocking(move || decide(data, declared))
        .await
        .unwrap_or_else(|error| {
            warn!(
                %error,
                media_type = declared.mime(),
                "dropping an unusable image so the request can still go through"
            );
            Fix::Drop
        });
    // A concurrent request may have settled it first. Either verdict is sound,
    // and taking the winner keeps what a request sends stable across turns.
    source.verdict.get_or_init(|| fix).clone()
}
