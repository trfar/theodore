//! Configuration and tier detection.

use std::path::Path;

/// Feature tier based on project size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// < 30 files: grep is instant, no index overhead
    Off,
    /// 30-49 files: symbol lookup available
    Index,
    /// 50-99 files: auto-recall injects context
    Recall,
    /// 100+ files: everything (hints, doc roots, larger k)
    Full,
}

/// Configuration for docsearch.
#[derive(Debug, Clone)]
pub struct Config {
    pub tier: Tier,
    pub enabled: bool,
    pub auto_recall: bool,
    pub max_results: usize,
}

impl Config {
    /// Create config based on project size.
    pub fn from_cwd(cwd: &Path) -> Self {
        let tier = detect_tier(cwd);
        
        Self {
            tier,
            enabled: tier != Tier::Off,
            auto_recall: matches!(tier, Tier::Recall | Tier::Full),
            max_results: match tier {
                Tier::Off | Tier::Index => 6,
                Tier::Recall => 6,
                Tier::Full => 10,
            },
        }
    }
}

/// Detect the tier based on file count.
pub fn detect_tier(cwd: &Path) -> Tier {
    let file_count = count_code_files(cwd);
    
    match file_count {
        0..=29 => Tier::Off,
        30..=49 => Tier::Index,
        50..=99 => Tier::Recall,
        _ => Tier::Full,
    }
}

/// Count code files in a directory (simplified).
fn count_code_files(root: &Path) -> usize {
    use ignore::WalkBuilder;
    
    let walker = WalkBuilder::new(root)
        .follow_links(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .build();
    
    walker
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|ft| ft.is_file()).unwrap_or(false))
        .filter(|e| {
            let ext = e.path().extension().and_then(|e| e.to_str()).unwrap_or("");
            matches!(ext,
                "rs" | "py" | "js" | "ts" | "tsx" | "jsx" |
                "c" | "cpp" | "h" | "hpp" | "cc" | "cxx" |
                "go" | "java" | "rb" | "php" | "swift" |
                "kt" | "scala" | "lua" | "sh" | "bash" | "zsh" |
                "md" | "txt" | "rst"
            )
        })
        .count()
}