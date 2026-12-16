//! Persistence: save and load the index.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use super::index::Index;

/// Save the index to a file.
pub fn save(index: &Index, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // Create parent directories
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    
    let mut file = fs::File::create(path)?;
    
    // Write magic and version
    file.write_all(b"DOCSRCH")?;
    file.write_all(&1u32.to_le_bytes())?;
    
    // Write file count
    file.write_all(&(index.files.len() as u32).to_le_bytes())?;
    
    // Write files
    for file_meta in &index.files {
        file.write_all(file_meta.path.as_bytes())?;
        file.write_all(&[0])?; // Null terminator
        file.write_all(&file_meta.mtime.to_le_bytes())?;
        file.write_all(&file_meta.size.to_le_bytes())?;
        file.write_all(&[file_meta.is_code as u8])?;
    }
    
    // Write section count
    file.write_all(&(index.sections.len() as u32).to_le_bytes())?;
    
    // Write sections
    for section in &index.sections {
        file.write_all(&section.file_idx.to_le_bytes())?;
        file.write_all(&section.start_line.to_le_bytes())?;
        file.write_all(&section.end_line.to_le_bytes())?;
        file.write_all(section.heading.as_bytes())?;
        file.write_all(&[0])?;
        file.write_all(section.text.as_bytes())?;
        file.write_all(&[0])?;
        file.write_all(&[section.is_code as u8])?;
    }
    
    // Write term count
    file.write_all(&(index.terms.len() as u32).to_le_bytes())?;
    
    // Write terms
    for term in &index.terms {
        file.write_all(term.name.as_bytes())?;
        file.write_all(&[0])?;
        file.write_all(&term.df.to_le_bytes())?;
        file.write_all(&(term.postings.len() as u32).to_le_bytes())?;
        
        for posting in &term.postings {
            file.write_all(&posting.section_id.to_le_bytes())?;
            file.write_all(&posting.weight.to_le_bytes())?;
        }
    }
    
    Ok(())
}

/// Load the index from a file.
pub fn load(path: &Path) -> Result<Index, Box<dyn std::error::Error>> {
    let mut file = fs::File::open(path)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;
    
    let mut pos = 0;
    
    // Read magic and version
    let magic = &buffer[pos..pos+7];
    if magic != b"DOCSRCH" {
        return Err("Invalid magic".into());
    }
    pos += 7;
    
    let version = u32::from_le_bytes(buffer[pos..pos+4].try_into()?);
    if version != 1 {
        return Err(format!("Unsupported version: {}", version).into());
    }
    pos += 4;
    
    let mut index = Index::new();
    
    // Read files
    let file_count = u32::from_le_bytes(buffer[pos..pos+4].try_into()?) as usize;
    pos += 4;
    
    for _ in 0..file_count {
        let null_pos = buffer[pos..].iter().position(|&b| b == 0).ok_or("Invalid file path")?;
        let path = String::from_utf8_lossy(&buffer[pos..pos+null_pos]).to_string();
        pos += null_pos + 1;
        
        let mtime = i64::from_le_bytes(buffer[pos..pos+8].try_into()?);
        pos += 8;
        
        let size = u64::from_le_bytes(buffer[pos..pos+8].try_into()?);
        pos += 8;
        
        let is_code = buffer[pos] == 1;
        pos += 1;
        
        index.files.push(super::index::FileMeta {
            path,
            mtime,
            size,
            is_code,
        });
    }
    
    // Read sections
    let section_count = u32::from_le_bytes(buffer[pos..pos+4].try_into()?) as usize;
    pos += 4;
    
    for _ in 0..section_count {
        let file_idx = u32::from_le_bytes(buffer[pos..pos+4].try_into()?);
        pos += 4;
        
        let start_line = u32::from_le_bytes(buffer[pos..pos+4].try_into()?);
        pos += 4;
        
        let end_line = u32::from_le_bytes(buffer[pos..pos+4].try_into()?);
        pos += 4;
        
        let null_pos = buffer[pos..].iter().position(|&b| b == 0).ok_or("Invalid heading")?;
        let heading = String::from_utf8_lossy(&buffer[pos..pos+null_pos]).to_string();
        pos += null_pos + 1;
        
        let null_pos = buffer[pos..].iter().position(|&b| b == 0).ok_or("Invalid text")?;
        let text = String::from_utf8_lossy(&buffer[pos..pos+null_pos]).to_string();
        pos += null_pos + 1;
        
        let is_code = buffer[pos] == 1;
        pos += 1;
        
        index.sections.push(super::index::Section::new(
            file_idx,
            start_line,
            end_line,
            heading,
            text,
            is_code,
        ));
    }
    
    // Read terms
    let term_count = u32::from_le_bytes(buffer[pos..pos+4].try_into()?) as usize;
    pos += 4;
    
    for _ in 0..term_count {
        let null_pos = buffer[pos..].iter().position(|&b| b == 0).ok_or("Invalid term name")?;
        let name = String::from_utf8_lossy(&buffer[pos..pos+null_pos]).to_string();
        pos += null_pos + 1;
        
        let df = u32::from_le_bytes(buffer[pos..pos+4].try_into()?);
        pos += 4;
        
        let posting_count = u32::from_le_bytes(buffer[pos..pos+4].try_into()?) as usize;
        pos += 4;
        
        let mut postings = Vec::new();
        for _ in 0..posting_count {
            let section_id = u32::from_le_bytes(buffer[pos..pos+4].try_into()?);
            pos += 4;
            
            let weight = f32::from_le_bytes(buffer[pos..pos+4].try_into()?);
            pos += 4;
            
            postings.push(super::index::Posting::new(section_id, weight));
        }
        
        let term_id = index.terms.len() as u32;
        index.term_map.insert(name.clone(), term_id);
        index.terms.push(super::index::Term {
            name,
            df,
            postings,
        });
    }
    
    Ok(index)
}