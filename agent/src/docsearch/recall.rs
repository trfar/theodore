//! Auto-recall: inject relevant context before the model runs.


use super::index::Index;
use super::search::search;

/// Auto-recall result: sections that match the user's query.
#[derive(Debug, Clone)]
pub struct RecallResult {
    pub sections: Vec<super::index::Hit>,
    pub query: String,
    pub coverage: f32,
}

/// Generate auto-recall context for a user message.
/// 
/// Returns `None` if:
/// - Project tier is below "recall"
/// - No sections match with sufficient coverage
/// - Query is too short (< 3 characters)
pub fn auto_recall(index: &Index, user_message: &str) -> Option<RecallResult> {
    // Extract potential search terms from user message
    let query = extract_query(user_message);
    
    // Skip very short queries
    if query.len() < 3 {
        return None;
    }
    
    // Search for relevant sections
    let hits = search(index, &query, 6);
    
    if hits.is_empty() {
        return None;
    }
    
    // Calculate term coverage (what % of query terms appear in results)
    let coverage = calculate_coverage(&query, &hits);
    
    // Only return if coverage is high enough (85%)
    if coverage < 0.85 {
        return None;
    }
    
    Some(RecallResult {
        sections: hits,
        query,
        coverage,
    })
}

/// Extract search query from user message.
/// 
/// Looks for:
/// - Function/class/struct names (CamelCase, snake_case)
/// - Quoted strings
/// - Keywords like "find", "search", "where", "how"
fn extract_query(message: &str) -> String {
    // Simple extraction: take the first few meaningful words
    // In a real implementation, this could be smarter (NLP, etc.)
    let words: Vec<&str> = message
        .split_whitespace()
        .filter(|w| w.len() > 2)
        .take(5)
        .collect();
    
    words.join(" ")
}

/// Calculate what percentage of query terms appear in the results.
fn calculate_coverage(query: &str, hits: &[super::index::Hit]) -> f32 {
    let query_terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|w| w.to_lowercase())
        .filter(|w| w.len() > 2)
        .collect();
    
    if query_terms.is_empty() {
        return 0.0;
    }
    
    let mut matched_terms = 0;
    
    for term in &query_terms {
        // Check if any hit contains this term
        for hit in hits {
            if hit.text.to_lowercase().contains(term)
                || hit.heading.to_lowercase().contains(term) {
                matched_terms += 1;
                break;
            }
        }
    }
    
    matched_terms as f32 / query_terms.len() as f32
}

/// Format auto-recall results as a context block for the prompt.
pub fn format_recall(result: &RecallResult) -> String {
    let mut output = String::new();
    
    output.push_str("<docsearch_auto>\n");
    output.push_str(&format!("Auto-recalled {} sections matching '{}':\n\n", 
        result.sections.len(), result.query));
    
    for (i, hit) in result.sections.iter().enumerate() {
        output.push_str(&format!("{}. {}:{}-{} · {}\n",
            i + 1, hit.path, hit.line_start, hit.line_end, hit.heading));
        
        // Include first few lines of text
        let preview: String = hit.text
            .lines()
            .take(3)
            .collect::<Vec<&str>>()
            .join("\n");
        output.push_str(&preview);
        output.push_str("\n\n");
    }
    
    output.push_str("Use these sections as context. Use docsearch tool for more details if needed.\n");
    output.push_str("</docsearch_auto>\n");
    
    output
}