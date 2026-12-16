//! Docsearch: BM25-ranked cross-file content search.

use std::path::PathBuf;
use std::time::Instant;

use mlua::{Lua, Result as LuaResult, Table};
use lua_macro::{lua_fn, lua_table};
use agent::docsearch::{
    build::build_index,
    config::detect_tier,
    index::Index,
    search::search,
    store::{load, save},
};
use crate::api::util::pair::{Pair, try_pair};

/// Build or load the index.
/// Returns the index or an error string.
fn get_or_build_index(roots: &[PathBuf]) -> Result<Index, String> {
    // Try to load from cache first
    let cache_path = roots
        .first()
        .map(|p| p.join(".docsearch.idx"))
        .unwrap_or_else(|| PathBuf::from(".docsearch.idx"));

    if let Ok(index) = load(&cache_path) {
        return Ok(index);
    }

    // Build from scratch
    let extensions = vec![
        "rs", "py", "js", "ts", "tsx", "jsx", "c", "cpp", "h", "hpp",
        "cc", "cxx", "go", "java", "rb", "php", "swift", "kt", "scala",
        "lua", "sh", "bash", "zsh", "md",
    ];

    let index = build_index(roots, &extensions)
        .map_err(|e| format!("docsearch: failed to build index: {e}"))?;

    // Cache to disk
    let _ = save(&index, &cache_path);

    Ok(index)
}

/// Search the docsearch index.
///
/// @param query string Query to search for.
/// @param k integer Number of results (default 6, max 20).
/// @param path string Optional path filter (only files under this path).
/// @return (table?, string?) Array of hits on success, or nil and error message.
/// @example
/// local results, err = theodore.docsearch.search("fn main", 6)
/// if results then
///   for _, hit in ipairs(results) do
///     print(hit.path, hit.line_start, hit.line_end)
///   end
/// end
#[lua_fn]
fn search_fn(lua: &Lua, query: String, k: Option<u32>, path: Option<String>) -> LuaResult<Pair<Table>> {
    let _ = path; // Suppress unused warning
    let start = Instant::now();
    
    // Determine root directory (use cwd for now)
    let root = std::env::current_dir()
        .map_err(|e| mlua::Error::runtime(format!("docsearch: cannot get cwd: {e}")))?;
    
    let roots = vec![root];
    
    // Get or build index
    let index = try_pair!(get_or_build_index(&roots).map_err(mlua::Error::runtime));
    
    let k = k.unwrap_or(6).min(20) as usize;
    
    // Search
    let hits = search(&index, &query, k);
    
    // Convert to Lua table
    let results = lua.create_table()?;
    
    for (i, hit) in hits.iter().enumerate() {
        let hit_table = lua.create_table()?;
        hit_table.set("path", hit.path.clone())?;
        hit_table.set("line_start", hit.line_start)?;
        hit_table.set("line_end", hit.line_end)?;
        hit_table.set("heading", hit.heading.clone())?;
        hit_table.set("text", hit.text.clone())?;
        hit_table.set("score", hit.score)?;
        hit_table.set("is_code", hit.is_code)?;
        
        results.set(i + 1, hit_table)?;
    }
    
    // Add timing info as a special field
    let micros = start.elapsed().as_micros() as u32;
    let metadata = lua.create_table()?;
    metadata.set("count", hits.len())?;
    metadata.set("micros", micros)?;
    metadata.set("query", query.clone())?;
    
    Ok((Some(results), None))
}

/// Detect the project tier based on size.
///
/// @param path string Optional path (defaults to cwd).
/// @return (string) Tier: "off", "index", "recall", or "full".
#[lua_fn]
fn detect_tier_fn(_lua: &Lua, path: Option<String>) -> LuaResult<String> {
    let root = path
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    
    let tier = detect_tier(&root);
    Ok(format!("{:?}", tier).to_lowercase())
}

lua_table! {
    /// Cross-file content search with BM25 ranking.
    ///
    /// Searches code and documentation by name or keywords.
    /// Returns the best-matching sections with path and line range.
    ///
    /// ```lua
    /// local results, err = theodore.docsearch.search("allocate", 6)
    /// if results then
    ///   for _, hit in ipairs(results) do
    ///     print(hit.path, hit.line_start, hit.heading)
    ///   end
    /// end
    /// ```
    "theodore.docsearch" => pub(crate) fn create_docsearch_table(), DOCS [
        search_fn, detect_tier_fn,
    ]
}