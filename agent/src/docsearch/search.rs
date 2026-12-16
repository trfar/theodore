//! Search the inverted index.

use std::collections::HashMap;

use super::index::{Index, Hit};

/// Search the index for sections matching the query.
pub fn search(index: &Index, query: &str, k: usize) -> Vec<Hit> {
    // 1. Tokenize query
    let query_terms = tokenize_query(query);
    
    if query_terms.is_empty() {
        return Vec::new();
    }
    
    // 2. Walk postings for each term, accumulate BM25 scores
    let mut scores: HashMap<u32, f32> = HashMap::new();
    let mut matched_terms = 0;
    
    for term_name in &query_terms {
        if let Some(&term_id) = index.term_map.get(term_name)
            && let Some(term) = index.terms.get(term_id as usize) {
                matched_terms += 1;
                
                for posting in &term.postings {
                    *scores.entry(posting.section_id).or_insert(0.0) += posting.weight;
                }
            }
    }
    
    if scores.is_empty() {
        return Vec::new();
    }
    
    // 3. Apply coordination factor (how many query terms matched)
    let coordination = 0.5 + 0.5 * (matched_terms as f64 / query_terms.len() as f64);
    for score in scores.values_mut() {
        *score *= coordination as f32;
    }
    
    // 4. Definition boost (exact symbol match)
    for word in query.split_whitespace() {
        let word_lower = word.to_lowercase();
        if let Some(&section_id) = index.def_map.get(&word_lower) {
            *scores.entry(section_id).or_insert(0.0) += 1.0;
        }
    }
    
    // 5. Return top-k with per-file cap (max 3 hits per file)
    let mut hits: Vec<_> = scores
        .into_iter()
        .map(|(section_id, score)| (score, section_id))
        .collect();
    
    hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    
    // Per-file cap
    let mut file_counts: HashMap<u32, usize> = HashMap::new();
    hits.retain(|(_, section_id)| {
        let section = &index.sections[*section_id as usize];
        let count = file_counts.entry(section.file_idx).or_insert(0);
        if *count < 3 {
            *count += 1;
            true
        } else {
            false
        }
    });
    
    hits.into_iter()
        .take(k)
        .map(|(score, section_id)| Hit::new(index, section_id, score))
        .collect()
}

/// Tokenize a query into terms.
fn tokenize_query(query: &str) -> Vec<String> {
    query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|word| word.to_lowercase())
        .filter(|word| !word.is_empty() && word.len() > 2)
        .collect()
}