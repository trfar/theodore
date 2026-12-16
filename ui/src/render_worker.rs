//! Queues tool-content rendering and lets callers discard stale results by ID.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use crate::components::code_view::{self, RenderLimits};
use agent::{ToolInput, ToolOutput};
use ratatui::text::Line;

pub struct RenderResult {
    pub id: u64,
    pub lines: Vec<Line<'static>>,
}

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(0);

pub struct RenderWorker {
    result_tx: Sender<RenderResult>,
    result_rx: Receiver<RenderResult>,
}

impl RenderWorker {
    pub fn new() -> Self {
        let (result_tx, result_rx) = channel();
        Self {
            result_tx,
            result_rx,
        }
    }

    pub fn send(
        &self,
        tool_input: Option<Arc<ToolInput>>,
        tool_output: Option<Arc<ToolOutput>>,
        limits: RenderLimits,
    ) -> u64 {
        let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let result_tx = self.result_tx.clone();
        highlight::pool::spawn(move || {
            let content = code_view::render_tool_content(
                tool_input.as_deref(),
                tool_output.as_deref(),
                true,
                limits,
            );
            let _ = result_tx.send(RenderResult {
                id,
                lines: content.lines,
            });
        });
        id
    }

    pub fn try_recv(&self) -> Option<RenderResult> {
        self.result_rx.try_recv().ok()
    }
}
