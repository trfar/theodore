//! Core data structures for the inverted index.

use std::collections::HashMap;

/// Metadata about an indexed file.
#[derive(Debug, Clone)]
pub struct FileMeta {
    pub path: String,
    pub mtime: i64,
    pub size: u64,
    pub is_code: bool,
}

/// A section (chunk) of a file: a function, class, or documentation section.
#[derive(Debug, Clone)]
pub struct Section {
    pub file_idx: u32,
    pub start_line: u32,
    pub end_line: u32,
    pub heading: String,
    pub terms: Vec<u32>,
    pub entities: Vec<u32>,
    pub is_code: bool,
    pub text: String,
}

/// A term in the inverted index with pre-computed BM25 weights.
#[derive(Debug, Clone)]
pub struct Term {
    pub name: String,
    pub df: u32,
    pub postings: Vec<Posting>,
}

/// A posting: which section contains this term and with what weight.
#[derive(Debug, Clone, Copy)]
pub struct Posting {
    pub section_id: u32,
    pub weight: f32,
}

/// The inverted index.
#[derive(Debug, Clone)]
pub struct Index {
    pub files: Vec<FileMeta>,
    pub sections: Vec<Section>,
    pub terms: Vec<Term>,
    pub term_map: HashMap<String, u32>,
    pub def_map: HashMap<String, u32>,
    pub avg_len: f64,
    pub total_len: u64,
}

/// A search hit with score and section data.
#[derive(Debug, Clone)]
pub struct Hit {
    pub score: f32,
    pub path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub heading: String,
    pub text: String,
    pub is_code: bool,
}

impl Index {
    pub fn new() -> Self {
        Self {
            files: Vec::new(),
            sections: Vec::new(),
            terms: Vec::new(),
            term_map: HashMap::new(),
            def_map: HashMap::new(),
            avg_len: 0.0,
            total_len: 0,
        }
    }

    pub fn add_file(&mut self, meta: FileMeta) -> u32 {
        let idx = self.files.len() as u32;
        self.files.push(meta);
        idx
    }

    pub fn add_section(&mut self, section: Section) -> u32 {
        let idx = self.sections.len() as u32;
        self.sections.push(section);
        idx
    }

    pub fn get_section(&self, id: u32) -> Option<&Section> {
        self.sections.get(id as usize)
    }

    pub fn get_file(&self, id: u32) -> Option<&FileMeta> {
        self.files.get(id as usize)
    }

    pub fn num_sections(&self) -> usize {
        self.sections.len()
    }

    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }
}

impl Default for Index {
    fn default() -> Self {
        Self::new()
    }
}

impl Section {
    pub fn new(
        file_idx: u32,
        start_line: u32,
        end_line: u32,
        heading: String,
        text: String,
        is_code: bool,
    ) -> Self {
        Self {
            file_idx,
            start_line,
            end_line,
            heading,
            terms: Vec::new(),
            entities: Vec::new(),
            is_code,
            text,
        }
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

impl Term {
    pub fn new(name: String) -> Self {
        Self {
            name,
            df: 0,
            postings: Vec::new(),
        }
    }
}

impl Posting {
    pub fn new(section_id: u32, weight: f32) -> Self {
        Self { section_id, weight }
    }
}

impl Hit {
    pub fn new(index: &Index, section_id: u32, score: f32) -> Self {
        let section = index.get_section(section_id).expect("section exists");
        let file = index.get_file(section.file_idx).expect("file exists");
        
        Self {
            score,
            path: file.path.clone(),
            line_start: section.start_line,
            line_end: section.end_line,
            heading: section.heading.clone(),
            text: section.text.clone(),
            is_code: section.is_code,
        }
    }
}