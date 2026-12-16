//! `theodore.image`: image primitives for plugins. Neovim has no image API to
//! mirror, so these are small blocks (probe, decode, resize, encode) that
//! plugins compose; provider policy stays in Lua. Errors follow the
//! `(nil, err)` convention of `theodore.fs`.

use std::io::Cursor;
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, ImageReader};
use lua_macro::{lua_class, lua_fn, lua_table};
use providers::{ImageMediaType, ImageSource};
use mlua::{
    AnyUserData, Lua, LuaString, Result as LuaResult, Table, UserDataRef, Value as LuaValue,
};
use tokio::task::spawn_blocking;

use super::util::convert::bytes_arg;
use super::util::pair::{Pair, try_pair};

/// Decode-bomb guard: a tiny file can declare huge dimensions and balloon
/// into gigabytes of RGBA. Host-fixed so no plugin can disable it; 50MP
/// still covers any real camera photo.
const MAX_PIXELS: u64 = 50_000_000;
/// How much base64 a header probe reads before it falls back to the whole
/// payload. A multiple of four, so the cut never lands inside a group, and
/// big enough for a JPEG with a maxed-out EXIF thumbnail before its size.
const HEADER_PREFIX: usize = 192 * 1024;

fn format_name(format: ImageFormat) -> &'static str {
    match format {
        // Only jpeg deviates from its primary extension ("jpg").
        ImageFormat::Jpeg => "jpeg",
        other => other.extensions_str().first().copied().unwrap_or("unknown"),
    }
}

fn image_format(media_type: ImageMediaType) -> ImageFormat {
    match media_type {
        ImageMediaType::Png => ImageFormat::Png,
        ImageMediaType::Jpeg => ImageFormat::Jpeg,
        ImageMediaType::Gif => ImageFormat::Gif,
        ImageMediaType::Webp => ImageFormat::WebP,
    }
}

/// gif/webp have no encoder here, so a resize can only keep JPEG as it is.
fn resized_media_type(source: ImageMediaType) -> ImageMediaType {
    match source {
        ImageMediaType::Jpeg => ImageMediaType::Jpeg,
        _ => ImageMediaType::Png,
    }
}

fn probe_bytes(bytes: &[u8]) -> Result<(ImageFormat, u32, u32), String> {
    let format =
        image::guess_format(bytes).map_err(|_| "not an image (unrecognized format)".to_owned())?;
    let (width, height) = ImageReader::with_format(Cursor::new(bytes), format)
        .into_dimensions()
        .map_err(|e| format!("cannot read image header: {e}"))?;
    Ok((format, width, height))
}

fn decode_bytes(bytes: &[u8]) -> Result<(ImageFormat, DynamicImage), String> {
    let (format, width, height) = probe_bytes(bytes)?;
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!(
            "image too large to decode ({width}x{height}; limit {MAX_PIXELS} pixels)"
        ));
    }
    let pixels = image::load_from_memory_with_format(bytes, format)
        .map_err(|e| format!("cannot decode: {e}"))?;
    Ok((format, pixels))
}

fn decode_payload(data: &str) -> Result<Vec<u8>, String> {
    BASE64
        .decode(data.as_bytes())
        .map_err(|e| format!("image payload is not valid base64: {e}"))
}

/// Dimensions off a bounded prefix, so asking for the size of a stored image
/// never base64-decodes megabytes. Some payloads need more than the prefix,
/// and those fall back to the whole thing.
fn probe_payload(data: &str) -> Result<(ImageFormat, u32, u32), String> {
    let prefix = &data.as_bytes()[..data.len().min(HEADER_PREFIX)];
    if prefix.len() < data.len()
        && let Some(probed) = BASE64
            .decode(prefix)
            .ok()
            .and_then(|b| probe_bytes(&b).ok())
    {
        return Ok(probed);
    }
    probe_bytes(&decode_payload(data)?)
}

fn encode_pixels(pixels: &DynamicImage, media_type: ImageMediaType) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    pixels
        .write_to(&mut Cursor::new(&mut out), image_format(media_type))
        .map_err(|e| format!("cannot encode: {e}"))?;
    Ok(out)
}

fn source_from_bytes(media_type: ImageMediaType, bytes: &[u8]) -> ImageSource {
    ImageSource::new(media_type, Arc::from(BASE64.encode(bytes)))
}

/// Always holds an encoded payload in a message media type. That way placing
/// an image into a message or JSON never encodes on the Lua thread: every
/// producer that has to encode (resize, a decode that transcodes) does it
/// off-thread. `pixels` is only a cache, decoded at most once.
///
/// `canonical` is true when this build's encoder wrote `source` at default
/// settings, so re-encoding to the same format could only reproduce it.
/// Bytes from outside are not: they may be oversized or oddly compressed,
/// and `encode` re-encodes them so a plugin can always shrink a file.
struct ImageState {
    source: ImageSource,
    canonical: bool,
    pixels: OnceLock<DynamicImage>,
}

impl ImageState {
    /// Decodes in full: a file with a valid header and a corrupt body would
    /// otherwise land in history and fail every later request. The pixels are
    /// kept, since the work is already done. A format no message can carry
    /// is transcoded to PNG.
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (format, pixels) = decode_bytes(bytes)?;
        let Some(media_type) = ImageMediaType::from_mime(format.to_mime_type()) else {
            return Self::from_pixels(ImageMediaType::Png, pixels);
        };
        Ok(Self {
            source: source_from_bytes(media_type, bytes),
            canonical: false,
            pixels: OnceLock::from(pixels),
        })
    }

    fn from_pixels(media_type: ImageMediaType, pixels: DynamicImage) -> Result<Self, String> {
        let bytes = encode_pixels(&pixels, media_type)?;
        Ok(Self {
            source: source_from_bytes(media_type, &bytes),
            canonical: true,
            pixels: OnceLock::from(pixels),
        })
    }

    fn pixels(&self) -> Result<&DynamicImage, String> {
        if let Some(pixels) = self.pixels.get() {
            return Ok(pixels);
        }
        let (_, decoded) = decode_bytes(&decode_payload(&self.source.data)?)?;
        Ok(self.pixels.get_or_init(|| decoded))
    }

    fn dimensions(&self) -> Result<(u32, u32), String> {
        if let Some(pixels) = self.pixels.get() {
            return Ok((pixels.width(), pixels.height()));
        }
        let (_, width, height) = probe_payload(&self.source.data)?;
        Ok((width, height))
    }

    fn encode(&self, media_type: ImageMediaType) -> Result<Vec<u8>, String> {
        if self.canonical && media_type == self.source.media_type {
            return decode_payload(&self.source.data);
        }
        encode_pixels(self.pixels()?, media_type)
    }

    /// An image that already fits comes back as itself, checked off the
    /// header so a no-op resize never decodes.
    fn resized(self: &Arc<Self>, max_w: u32, max_h: u32) -> Result<Arc<Self>, String> {
        let (width, height) = self.dimensions()?;
        if width <= max_w && height <= max_h {
            return Ok(Arc::clone(self));
        }
        let pixels = self.pixels()?.resize(max_w, max_h, FilterType::Triangle);
        Self::from_pixels(resized_media_type(self.source.media_type), pixels).map(Arc::new)
    }
}

/// `Arc` so resize/encode can hop to a blocking thread without copying, and
/// so a payload placed into a message is shared rather than copied.
pub(crate) struct LuaImage(Arc<ImageState>);

impl LuaImage {
    /// O(1): the payload is shared and nothing is decoded until asked for.
    pub(crate) fn from_source(source: ImageSource) -> Self {
        Self(Arc::new(ImageState {
            source,
            canonical: false,
            pixels: OnceLock::new(),
        }))
    }

    /// O(1): shares the payload.
    pub(crate) fn to_source(&self) -> ImageSource {
        self.0.source.clone()
    }
}

/// Get the width of the image in pixels. Reads only the header when the
/// pixels are not decoded yet.
///
/// @return (integer) Width in pixels.
#[lua_fn]
fn width(_lua: &Lua, this: &LuaImage) -> LuaResult<u32> {
    Ok(this.0.dimensions().map_err(mlua::Error::runtime)?.0)
}

/// Get the height of the image in pixels. Reads only the header when the
/// pixels are not decoded yet.
///
/// @return (integer) Height in pixels.
#[lua_fn]
fn height(_lua: &Lua, this: &LuaImage) -> LuaResult<u32> {
    Ok(this.0.dimensions().map_err(mlua::Error::runtime)?.1)
}

/// Shrink the image to fit inside {max_w} x {max_h}, keeping the aspect
/// ratio. If the image already fits, it is returned as-is. Never upscales.
/// A resized image is JPEG if the source was JPEG and PNG otherwise, which
/// decides its `media_type` when placed into a message.
///
/// @param max_w integer Maximum width in pixels. Must be positive.
/// @param max_h integer Maximum height in pixels. Must be positive.
/// @return (theodore.image.Image) A new image handle (or the same one if no resize was needed).
/// @example
/// local img = theodore.image.decode(raw_bytes)
/// local small = img:resize(800, 600)
/// local encoded = small:encode("jpeg")
#[lua_fn]
async fn resize(
    _lua: Lua,
    this: UserDataRef<LuaImage>,
    max_w: u32,
    max_h: u32,
) -> LuaResult<LuaImage> {
    let state = Arc::clone(&this.0);
    drop(this);
    if max_w == 0 || max_h == 0 {
        return Err(mlua::Error::runtime("resize: dimensions must be positive"));
    }
    let resized = spawn_blocking(move || state.resized(max_w, max_h))
        .await
        .map_err(mlua::Error::external)?
        .map_err(|e| mlua::Error::runtime(format!("resize: {e}")))?;
    Ok(LuaImage(resized))
}

/// Encode the image into raw bytes in the given format. Use this to prepare
/// images for sending over the network or writing to disk. Bytes that came
/// from outside are always re-encoded, so this can shrink an oversized file.
/// An image from `resize` asked for its own format comes back as is.
///
/// @param format string Output format: `"png"`, `"jpeg"`, or `"jpg"`.
/// @return (string) Encoded image bytes.
/// @example
/// local bytes = img:encode("png")
/// -- bytes is a Lua string containing the raw PNG data
#[lua_fn]
async fn encode(lua: Lua, this: UserDataRef<LuaImage>, format: String) -> LuaResult<LuaString> {
    let state = Arc::clone(&this.0);
    drop(this);
    let media_type = match format.as_str() {
        "png" => ImageMediaType::Png,
        "jpeg" | "jpg" => ImageMediaType::Jpeg,
        other => {
            return Err(mlua::Error::runtime(format!(
                "encode: unsupported format '{other}' (png, jpeg)"
            )));
        }
    };
    let encoded = spawn_blocking(move || state.encode(media_type))
        .await
        .map_err(mlua::Error::external)?
        .map_err(|e| mlua::Error::runtime(format!("encode: {e}")))?;
    lua.create_string(encoded)
}

lua_class! {
    /// An image you can inspect, resize, and re-encode.
    ///
    /// Get one from `theodore.image.decode()`. It always holds encoded bytes as
    /// png, jpeg, gif, or webp, and decodes the pixels on first use. As a
    /// message image source or through `theodore.json.encode` it becomes
    /// `{ type = "base64", media_type, data }`. The data lives in memory
    /// until the handle is garbage collected.
    "theodore.image.Image" => LuaImage, IMAGE_DOCS [width, height, resize, encode]
}

/// Read image metadata (format, dimensions) from raw bytes without fully
/// decoding the pixels. Much faster than `decode` when you only need to
/// check the size or format.
///
/// Returns a table with `format` (string), `width` (integer), `height`
/// (integer), or `(nil, err)` if the bytes are not a recognized image.
///
/// @param data string|buffer Raw image bytes.
/// @return (table?, string?) Info table, or `(nil, err)` on failure.
/// @example
/// local info, err = theodore.image.probe(raw_bytes)
/// if err then error(err) end
/// print(info.format, info.width, info.height)
#[lua_fn]
fn probe(lua: &Lua, data: LuaValue) -> LuaResult<Pair<Table>> {
    let bytes = bytes_arg(&data, "image.probe")?;
    let (format, width, height) = try_pair!(probe_bytes(&bytes));
    let info = lua.create_table()?;
    info.set("format", format_name(format))?;
    info.set("width", width)?;
    info.set("height", height)?;
    Ok((Some(info), None))
}

/// Decode raw image bytes into an Image handle you can resize and re-encode.
/// The whole image is decoded up front, so corrupt input fails here rather
/// than later. Images larger than 50 megapixels are rejected to prevent
/// memory bombs. Formats other than png, jpeg, gif, and webp (like bmp) are
/// converted to png, so the image can go into a message.
///
/// @param data string|buffer Raw image bytes.
/// @return (theodore.image.Image?, string?) Decoded image, or `(nil, err)` on failure.
/// @example
/// local img, err = theodore.image.decode(raw_bytes)
/// if err then error(err) end
/// print(img:width() .. "x" .. img:height())
#[lua_fn]
async fn decode(lua: Lua, data: LuaValue) -> LuaResult<Pair<AnyUserData>> {
    let bytes = bytes_arg(&data, "image.decode")?;
    let state = try_pair!(
        spawn_blocking(move || ImageState::from_bytes(&bytes))
            .await
            .map_err(mlua::Error::external)?
    );
    Ok((Some(lua.create_userdata(LuaImage(Arc::new(state)))?), None))
}

lua_table! {
    /// Small building blocks for working with images: probe metadata, decode
    /// pixels, resize, and encode back to bytes. Plugins compose these freely.
    ///
    /// Decoding is guarded against pixel-bomb attacks (50 MP limit).
    ///
    /// ```lua
    /// local img = theodore.image.decode(raw_bytes)
    /// local small = img:resize(1024, 768)
    /// local png = small:encode("png")
    /// ```
    "theodore.image" => pub(crate) fn create_image_table(), DOCS [
        probe, decode,
    ]
}
