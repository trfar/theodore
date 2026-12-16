//! Index construction: walk files, chunk them, build inverted index.

use std::fs;
use std::path::PathBuf;
use std::collections::HashMap;

use ignore::WalkBuilder;

use super::index::{Index, FileMeta, Section, Term, Posting};

/// Build an inverted index over files in the given roots.
pub fn build_index(roots: &[PathBuf], extensions: &[&str]) -> Result<Index, Box<dyn std::error::Error>> {
    // 1. Walk files
    let files = walk_files(roots, extensions)?;
    
    // 2. Parse files sequentially (can be parallelized later with rayon)
    let chunks: Vec<Vec<Chunk>> = files
        .iter()
        .map(chunk_file)
        .collect();
    
    // 3. Assemble inverted index
    let mut index = Index::new();
    
    for file in files.iter() {
        let meta = FileMeta {
            path: file.path.display().to_string(),
            mtime: file.mtime,
            size: file.size,
            is_code: file.is_code,
        };
        index.add_file(meta);
    }
    
    for (file_idx, chunks) in chunks.into_iter().enumerate() {
        for chunk in chunks {
            let section = Section::new(
                file_idx as u32,
                chunk.start_line,
                chunk.end_line,
                chunk.heading,
                chunk.text,
                chunk.is_code,
            );
            
            let section_id = index.add_section(section);
            
            // Index terms from this chunk
            let terms = tokenize(&index.sections[section_id as usize].text);
            let mut term_freq: HashMap<String, u32> = HashMap::new();
            
            for term in terms {
                *term_freq.entry(term).or_insert(0) += 1;
            }
            
            // Add terms to section
            for (term_name, _tf) in term_freq {
                let term_id = get_or_add_term(&mut index, term_name);
                index.sections[section_id as usize].terms.push(term_id);
                
                // Add posting
                let term_idx = term_id as usize;
                index.terms[term_idx].df += 1;
                index.terms[term_idx].postings.push(Posting::new(section_id, 0.0));
            }
        }
    }
    
    // 4. Compute BM25 weights
    finalize(&mut index);
    
    Ok(index)
}

/// A chunk of a file: a function, class, or documentation section.
struct Chunk {
    start_line: u32,
    end_line: u32,
    heading: String,
    text: String,
    is_code: bool,
}

/// Metadata about a file to be indexed.
struct FileEntry {
    path: PathBuf,
    mtime: i64,
    size: u64,
    is_code: bool,
}

/// Walk files matching the given extensions.
fn walk_files(roots: &[PathBuf], extensions: &[&str]) -> Result<Vec<FileEntry>, Box<dyn std::error::Error>> {
    let mut files = Vec::new();
    
    for root in roots {
        let walker = WalkBuilder::new(root)
            .follow_links(false)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .build();
        
        for result in walker {
            let entry = result?;
            if !entry.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                continue;
            }
            
            let path = entry.path();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            
            if !extensions.contains(&ext) {
                continue;
            }
            
            let metadata = entry.metadata()?;
            let mtime = metadata.modified()
                .map(|t| t.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0))
                .unwrap_or(0);
            
            files.push(FileEntry {
                path: path.to_path_buf(),
                mtime,
                size: metadata.len(),
                is_code: is_code_extension(ext),
            });
        }
    }
    
    Ok(files)
}

/// Check if an extension is a code file.
fn is_code_extension(ext: &str) -> bool {
    matches!(ext, 
        "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | 
        "c" | "cpp" | "h" | "hpp" | "cc" | "cxx" |
        "go" | "java" | "rb" | "php" | "swift" |
        "kt" | "scala" | "lua" | "sh" | "bash" | "zsh"
    )
}

/// Chunk a file into sections.
fn chunk_file(file: &FileEntry) -> Vec<Chunk> {
    let content = match fs::read_to_string(&file.path) {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    
    if file.is_code {
        chunk_code(&content)
    } else {
        chunk_markdown(&content)
    }
}

/// Chunk source code by function/class boundaries.
/// Simplified version: split by blank lines and common patterns.
fn chunk_code(content: &str) -> Vec<Chunk> {
    let lines: Vec<&str> = content.lines().collect();
    let mut chunks = Vec::new();
    let mut current_chunk: Vec<&str> = Vec::new();
    let mut current_start = 1;
    
    for (i, line) in lines.iter().enumerate() {
        let line_num = (i + 1) as u32;
        let trimmed = line.trim();
        
        // Detect function/class definitions
        let is_def = trimmed.starts_with("fn ") || trimmed.starts_with("def ") ||
                     trimmed.starts_with("class ") || trimmed.starts_with("struct ") ||
                     trimmed.starts_with("enum ") || trimmed.starts_with("trait ") ||
                     trimmed.starts_with("impl ") || trimmed.starts_with("pub fn ") ||
                     trimmed.starts_with("export function ") || trimmed.starts_with("function ");
        
        if is_def && !current_chunk.is_empty() {
            // Flush current chunk
            let text = current_chunk.join("\n");
            chunks.push(Chunk {
                start_line: current_start,
                end_line: line_num - 1,
                heading: extract_heading(&text),
                text,
                is_code: true,
            });
            current_chunk.clear();
            current_start = line_num;
        }
        
        current_chunk.push(line);
    }
    
    // Flush final chunk
    if !current_chunk.is_empty() {
        let text = current_chunk.join("\n");
        chunks.push(Chunk {
            start_line: current_start,
            end_line: lines.len() as u32,
            heading: extract_heading(&text),
            text,
            is_code: true,
        });
    }
    
    chunks
}

/// Chunk markdown by headings.
fn chunk_markdown(content: &str) -> Vec<Chunk> {
    let lines: Vec<&str> = content.lines().collect();
    let mut chunks = Vec::new();
    let mut current_chunk: Vec<&str> = Vec::new();
    let mut current_heading = String::new();
    let mut current_start = 1;
    
    for (i, line) in lines.iter().enumerate() {
        let line_num = (i + 1) as u32;
        let trimmed = line.trim();
        
        // Detect markdown headings
        if trimmed.starts_with('#') {
            if !current_chunk.is_empty() {
                let text = current_chunk.join("\n");
                chunks.push(Chunk {
                    start_line: current_start,
                    end_line: line_num - 1,
                    heading: current_heading.clone(),
                    text,
                    is_code: false,
                });
                current_chunk.clear();
            }
            
            current_heading = trimmed.trim_start_matches('#').trim().to_string();
            current_start = line_num;
        }
        
        current_chunk.push(line);
    }
    
    // Flush final chunk
    if !current_chunk.is_empty() {
        let text = current_chunk.join("\n");
        chunks.push(Chunk {
            start_line: current_start,
            end_line: lines.len() as u32,
            heading: current_heading,
            text,
            is_code: false,
        });
    }
    
    chunks
}

/// Extract a heading from code (first line or function signature).
fn extract_heading(text: &str) -> String {
    let first_line = text.lines().next().unwrap_or("");
    let trimmed = first_line.trim();
    
    // Try to extract function/class name
    if let Some(pos) = trimmed.find("fn ") {
        let after = &trimmed[pos + 3..];
        if let Some(end) = after.find('(') {
            return after[..end].trim().to_string();
        }
    }
    
    if let Some(pos) = trimmed.find("def ") {
        let after = &trimmed[pos + 4..];
        if let Some(end) = after.find('(') {
            return after[..end].trim().to_string();
        }
    }
    
    if let Some(pos) = trimmed.find("class ") {
        let after = &trimmed[pos + 6..];
        if let Some(end) = after.find(['(', ':', '{']) {
            return after[..end].trim().to_string();
        }
        return after.trim().to_string();
    }
    
    // Fallback: first 50 chars
    trimmed.chars().take(50).collect()
}

/// Tokenize text into terms (simplified).
fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|word| word.to_lowercase())
        .filter(|word| !word.is_empty() && word.len() > 2)
        .collect()
}

/// Get or add a term to the index.
fn get_or_add_term(index: &mut Index, name: String) -> u32 {
    if let Some(&id) = index.term_map.get(&name) {
        return id;
    }
    
    let id = index.terms.len() as u32;
    index.term_map.insert(name.clone(), id);
    index.terms.push(Term::new(name));
    id
}

/// Finalize the index: compute BM25 weights and averages.
fn finalize(index: &mut Index) {
    const K1: f32 = 1.2;
    const B: f32 = 0.75;
    
    let num_docs = index.sections.len();
    if num_docs == 0 {
        return;
    }
    
    // Compute average section length
    let total_len: u64 = index.sections.iter().map(|s| s.len() as u64).sum();
    index.avg_len = total_len as f64 / num_docs as f64;
    index.total_len = total_len;
    
    // Compute BM25 weights for each posting
    for term in &mut index.terms {
        let df = term.df as f64;
        let idf = ((num_docs as f64 - df + 0.5) / (df + 0.5) + 1.0).ln();
        
        for posting in &mut term.postings {
            let section = &index.sections[posting.section_id as usize];
            let tf = section.terms.iter().filter(|&&t| t == posting.section_id).count() as f32;
            let len_norm = 1.0 - B + B * (section.len() as f32 / index.avg_len as f32);
            
            posting.weight = idf as f32 * tf * (K1 + 1.0) / (tf + K1 * len_norm);
        }
    }
}