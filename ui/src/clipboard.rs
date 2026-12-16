use crate::terminal::{self, ClipboardRoute};
use arboard::Clipboard;
#[cfg(target_os = "linux")]
use arboard::{GetExtLinux, LinuxClipboardKind, SetExtLinux};

pub(crate) enum CopyResult {
    Copied,
    Noop,
}

/// Reads the PRIMARY selection, the one middle-click pastes. Only Linux has
/// one, and on Wayland only when the compositor offers it. Blocks until the
/// app owning the selection answers, so never call it on the UI thread.
#[cfg(target_os = "linux")]
pub(crate) fn read_primary_selection() -> Option<String> {
    let mut clipboard = Clipboard::new().ok()?;
    let text = clipboard
        .get()
        .clipboard(LinuxClipboardKind::Primary)
        .text()
        .ok()?;
    (!text.is_empty()).then_some(text)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn read_primary_selection() -> Option<String> {
    None
}

/// Blocks, so never call it on the UI thread.
pub(crate) fn read_text() -> Option<String> {
    let text = Clipboard::new().ok()?.get_text().ok()?;
    (!text.is_empty()).then_some(text)
}

pub(crate) struct ClipboardState {
    native: Option<Clipboard>,
    route: ClipboardRoute,
}

impl ClipboardState {
    pub(crate) fn new() -> Self {
        Self {
            native: Clipboard::new().ok(),
            route: terminal::caps().clipboard,
        }
    }

    pub(crate) fn copy_text(&mut self, text: &str) -> Result<CopyResult, String> {
        let route = self.route;
        Self::copy_text_impl(
            text,
            route,
            |t| self.copy_native(t),
            terminal::copy_to_clipboard,
        )
    }

    fn copy_text_impl<F, G>(
        text: &str,
        route: ClipboardRoute,
        native: F,
        osc52: G,
    ) -> Result<CopyResult, String>
    where
        F: FnOnce(&str) -> Result<(), String>,
        G: FnOnce(&str) -> Result<(), String>,
    {
        if text.is_empty() {
            return Ok(CopyResult::Noop);
        }
        let native_result = native(text);
        if native_result.is_ok() && route == ClipboardRoute::NativeElseOsc52 {
            return Ok(CopyResult::Copied);
        }
        match (native_result, osc52(text)) {
            (Ok(()), _) | (_, Ok(())) => Ok(CopyResult::Copied),
            (Err(native_err), Err(osc52_err)) => {
                Err(format!("native ({native_err}); osc52 ({osc52_err})"))
            }
        }
    }

    fn copy_native(&mut self, text: &str) -> Result<(), String> {
        let Some(clipboard) = &mut self.native else {
            return Err("native clipboard unavailable".into());
        };

        #[cfg(target_os = "linux")]
        {
            let primary = clipboard
                .set()
                .clipboard(LinuxClipboardKind::Primary)
                .text(text);
            let system = clipboard
                .set()
                .clipboard(LinuxClipboardKind::Clipboard)
                .text(text);
            match (primary, system) {
                (_, Ok(())) | (Ok(()), _) => Ok(()),
                (Err(p), Err(s)) => Err(format!("primary: {p}; clipboard: {s}")),
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            clipboard.set_text(text).map_err(|e| e.to_string())
        }
    }
}
