//! Tests for the docsearch module.

#![cfg(test)]

use std::fs;

use super::*;

#[test]
fn test_build_index() {
    let temp_dir = std::env::temp_dir().join("docsearch_test_build");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    
    let test_file = temp_dir.join("test.rs");
    
    fs::write(&test_file, "fn allocate(&self) -> usize { }").unwrap();
    
    let index = build_index(std::slice::from_ref(&temp_dir), &["rs"]).unwrap();
    
    assert!(index.num_sections() > 0);
    
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_search() {
    let temp_dir = std::env::temp_dir().join("docsearch_test_search");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    
    let test_file = temp_dir.join("pool.rs");
    
    let code = r#"
pub struct Pool {
size: usize,
}

impl Pool {
pub fn allocate(&self) -> usize {
    self.size
}

pub fn deallocate(&self, id: usize) {
    // implementation
}
}
"#;
    
    fs::write(&test_file, code).unwrap();
    
    let index = build_index(std::slice::from_ref(&temp_dir), &["rs"]).unwrap();
    
    let hits = search(&index, "allocate", 5);
    
    assert!(!hits.is_empty());
    
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_persistence() {
    let temp_dir = std::env::temp_dir().join("docsearch_test_persist");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    
    let test_file = temp_dir.join("test.rs");
    
    fs::write(&test_file, "fn test() {}").unwrap();
    
    let index = build_index(std::slice::from_ref(&temp_dir), &["rs"]).unwrap();
    
    let save_path = temp_dir.join("index.bin");
    store::save(&index, &save_path).unwrap();
    
    let loaded = store::load(&save_path).unwrap();
    
    assert_eq!(index.files.len(), loaded.files.len());
    assert_eq!(index.sections.len(), loaded.sections.len());
    
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_tier_detection() {
    let temp_dir = std::env::temp_dir().join("docsearch_test_tier");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    
    // Create a small project (< 30 files)
    for i in 0..10 {
        let file = temp_dir.join(format!("file{}.rs", i));
        fs::write(&file, "fn main() {}").unwrap();
    }
    
    let tier = detect_tier(&temp_dir);
    assert_eq!(tier, Tier::Off);
    
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_auto_recall() {
    let temp_dir = std::env::temp_dir().join("docsearch_test_recall");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    
    let test_file = temp_dir.join("allocator.rs");
    
    let code = r#"
fn allocate_memory(size: usize) -> *mut u8 {
unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(size, 1).unwrap()) }
}

fn free_memory(ptr: *mut u8, size: usize) {
unsafe { std::alloc::dealloc(ptr, std::alloc::Layout::from_size_align(size, 1).unwrap()) }
}
"#;
    
    fs::write(&test_file, code).unwrap();
    
    let index = build_index(std::slice::from_ref(&temp_dir), &["rs"]).unwrap();
    
    // Test auto-recall with a query that should match
    // Use a simpler query that will have better coverage
    let result = recall::auto_recall(&index, "allocate_memory");
    assert!(result.is_some(), "auto_recall should return Some for matching query");
    
    let recall_result = result.unwrap();
    assert!(!recall_result.sections.is_empty());
    assert!(recall_result.coverage > 0.5, "coverage should be reasonable, got {}", recall_result.coverage);
    
    // Test formatting
    let formatted = recall::format_recall(&recall_result);
    assert!(formatted.contains("<docsearch_auto>"));
    assert!(formatted.contains("allocate_memory"));
    
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_auto_recall_low_coverage() {
    let temp_dir = std::env::temp_dir().join("docsearch_test_recall_low");
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    
    let test_file = temp_dir.join("test.rs");
    fs::write(&test_file, "fn foo() {}\n").unwrap();
    
    let index = build_index(std::slice::from_ref(&temp_dir), &["rs"]).unwrap();
    
    // Query with terms that don't match well
    let result = recall::auto_recall(&index, "completely unrelated query about databases");
    assert!(result.is_none());
    
    let _ = fs::remove_dir_all(&temp_dir);
}
