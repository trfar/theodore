//! The process's one reader of stdin.
//!
//! Each `tokio::io::stdin()` handle has its own buffer and its own read in
//! flight, and std's `Stdin` keeps another buffer. A reader that stops waiting,
//! like an OAuth paste the browser callback beat, takes what it had read with
//! it. The async readers of stdin go through here instead, so a cancelled read
//! leaves its bytes for the next one.

use std::io::{self, Write};
use std::sync::LazyLock;

use futures::StreamExt;
use tokio::io::{AsyncRead, Stdin, stdin};
use tokio::sync::Mutex;
use tokio_util::codec::{FramedRead, LinesCodec, LinesCodecError};

static STDIN: LazyLock<Mutex<FramedRead<Stdin, LinesCodec>>> =
    LazyLock::new(|| Mutex::new(FramedRead::new(stdin(), LinesCodec::new())));

/// The next line of stdin without its line ending, or `None` once stdin is
/// closed. Cancel safe: a line read partway stays buffered for the next call.
///
/// A line that is not UTF-8 is an error, and the call after it answers `None`
/// once before reading on.
pub async fn read_line() -> io::Result<Option<String>> {
    next_line(&mut *STDIN.lock().await).await
}

/// Writes `question` to stdout and answers the next line of stdin, trimmed. A
/// closed stdin answers an empty line, as std's `read_line` does.
pub async fn prompt(question: &str) -> io::Result<String> {
    let mut stdout = io::stdout();
    write!(stdout, "{question}")?;
    stdout.flush()?;
    Ok(read_line()
        .await?
        .map(|line| line.trim().to_owned())
        .unwrap_or_default())
}

async fn next_line<R: AsyncRead + Unpin>(
    lines: &mut FramedRead<R, LinesCodec>,
) -> io::Result<Option<String>> {
    lines.next().await.transpose().map_err(|e| match e {
        LinesCodecError::Io(e) => e,
        e => io::Error::other(e),
    })
}
