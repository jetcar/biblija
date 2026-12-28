use pulldown_cmark::{html, Options, Parser};
use regex::Regex;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const BOOK_ORDER: &[(&str, &str)] = &[
    ("00-preface", "Предисловие"),
    ("01-book-of-origin", "Книга I. Книга Начала"),
    ("02-book-of-soul", "Книга II. Книга Искры"),
    ("03-book-of-limits", "Книга III. Книга Пределов"),
    ("04-book-of-parables", "Книга IV. Книга Притч"),
    ("05-book-of-choice", "Книга V. Книга Выбора"),
    ("06-book-of-silence", "Книга VI. Книга Тишины"),
];

#[derive(Clone, Serialize)]
pub struct ChapterSummary {
    pub id: String,
    pub book_id: String,
    pub book_title: String,
    pub title: String,
    pub epigraph: String,
    pub word_count: usize,
    pub reading_minutes: usize,
}

#[derive(Clone, Serialize)]
pub struct BookGroup {
    pub id: String,
    pub title: String,
    pub chapters: Vec<ChapterSummary>,
}

#[derive(Clone)]
pub struct Chapter {
    pub summary: ChapterSummary,
    pub html: String,
    pub markdown: String,
    pub plain_text: String,
    pub plain_lower: String,
    pub word_text: String,
    pub prev_id: Option<String>,
    pub next_id: Option<String>,
}

#[derive(Serialize)]
pub struct SearchHit {
    pub id: String,
    pub book_title: String,
    pub title: String,
    pub snippet: String,
}

pub struct BookRepository {
    pub books: Vec<BookGroup>,
    pub chapters: Vec<Chapter>,
    pub by_id: HashMap<String, usize>,
}

impl BookRepository {
    pub fn load(book_dir: &Path) -> Result<Self, String> {
        let verse_html_re = Regex::new(r"<p><strong>(\d+:\d+)</strong>\s*").unwrap();
        let link_re = Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap();
        let verse_text_re = Regex::new(r"(?m)^\s*\*{0,2}\d+:\d+\*{0,2}\s+").unwrap();
        let hr_re = Regex::new(r"(?m)^\s*---+\s*$").unwrap();
        let heading_re = Regex::new(r"(?m)^\s*#{1,6}\s+").unwrap();
        let quote_re = Regex::new(r"(?m)^\s*>\s*").unwrap();
        let bullet_re = Regex::new(r"(?m)^\s*[-*+]\s+").unwrap();

        let mut books = Vec::new();
        let mut chapters = Vec::new();

        for &(book_id, book_title) in BOOK_ORDER {
            let mut group_summaries = Vec::new();

            if book_id == "00-preface" {
                let p = book_dir.join("00-preface.md");
                if p.is_file() {
                    let chap = load_chapter(
                        &p,
                        "00-preface".to_string(),
                        book_id,
                        book_title,
                        &verse_html_re,
                        &link_re,
                        &verse_text_re,
                        &hr_re,
                        &heading_re,
                        &quote_re,
                        &bullet_re,
                    )?;
                    group_summaries.push(chap.summary.clone());
                    chapters.push(chap);
                }
            } else {
                let folder = book_dir.join(book_id);
                if folder.is_dir() {
                    let mut entries: Vec<_> = fs::read_dir(&folder)
                        .map_err(|e| format!("Failed reading {}: {e}", folder.display()))?
                        .filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("md"))
                        .collect();
                    entries.sort();

                    for md_path in entries {
                        let stem = md_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("chapter");
                        let chap_id = format!("{book_id}/{stem}");
                        let chap = load_chapter(
                            &md_path,
                            chap_id,
                            book_id,
                            book_title,
                            &verse_html_re,
                            &link_re,
                            &verse_text_re,
                            &hr_re,
                            &heading_re,
                            &quote_re,
                            &bullet_re,
                        )?;
                        group_summaries.push(chap.summary.clone());
                        chapters.push(chap);
                    }
                }
            }

            if !group_summaries.is_empty() {
                books.push(BookGroup {
                    id: book_id.to_string(),
                    title: book_title.to_string(),
                    chapters: group_summaries,
                });
            }
        }

        let len = chapters.len();
        let ids: Vec<String> = chapters.iter().map(|c| c.summary.id.clone()).collect();
        for (idx, chap) in chapters.iter_mut().enumerate() {
            chap.prev_id = if idx > 0 { Some(ids[idx - 1].clone()) } else { None };
            chap.next_id = if idx + 1 < len { Some(ids[idx + 1].clone()) } else { None };
        }

        let mut by_id = HashMap::with_capacity(len);
        for (idx, chap) in chapters.iter().enumerate() {
            by_id.insert(chap.summary.id.clone(), idx);
        }

        Ok(Self {
            books,
            chapters,
            by_id,
        })
    }

    pub fn get(&self, id: &str) -> Option<&Chapter> {
        self.by_id.get(id).map(|&idx| &self.chapters[idx])
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<SearchHit> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut results = Vec::new();
        for chap in &self.chapters {
            let title_match = chap.summary.title.to_lowercase().contains(&q);
            let byte_pos = chap.plain_lower.find(&q);
            if byte_pos.is_none() && !title_match {
                continue;
            }

            let snippet = if let Some(bpos) = byte_pos {
                // Convert byte position in lowercased string to char index, then slice original safely
                let char_pos = chap.plain_lower[..bpos].chars().count();
                let q_chars = q.chars().count();
                let chars: Vec<char> = chap.plain_text.chars().collect();
                let start = char_pos.saturating_sub(70);
                let end = (char_pos + q_chars + 110).min(chars.len());
                let mut s: String = chars[start..end]
                    .iter()
                    .map(|&c| if c == '\n' { ' ' } else { c })
                    .collect();
                s = s.trim().to_string();
                if start > 0 {
                    s.insert(0, '…');
                }
                if end < chars.len() {
                    s.push('…');
                }
                s
            } else if !chap.summary.epigraph.is_empty() {
                chap.summary.epigraph.clone()
            } else {
                chap.plain_text
                    .chars()
                    .take(160)
                    .map(|c| if c == '\n' { ' ' } else { c })
                    .collect()
            };

            results.push(SearchHit {
                id: chap.summary.id.clone(),
                book_title: chap.summary.book_title.clone(),
                title: chap.summary.title.clone(),
                snippet,
            });
            if results.len() >= limit {
                break;
            }
        }
        results
    }
}

#[allow(clippy::too_many_arguments)]
fn load_chapter(
    path: &Path,
    chap_id: String,
    book_id: &str,
    book_title: &str,
    verse_html_re: &Regex,
    link_re: &Regex,
    verse_text_re: &Regex,
    hr_re: &Regex,
    heading_re: &Regex,
    quote_re: &Regex,
    bullet_re: &Regex,
) -> Result<Chapter, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;

    let mut h1 = String::new();
    let mut h2 = String::new();
    let mut epigraph = String::new();
    for line in raw.lines().map(str::trim) {
        if h1.is_empty() && line.starts_with("# ") {
            h1 = line[2..].trim().to_string();
        } else if h2.is_empty() && line.starts_with("## ") {
            h2 = line[3..].trim().to_string();
        } else if epigraph.is_empty() && line.starts_with("> ") {
            epigraph = line[2..].trim().trim_matches('*').trim().to_string();
        }
    }
    let fallback = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("chapter")
        .to_string();
    let title = if !h2.is_empty() {
        h2
    } else if !h1.is_empty() {
        h1
    } else {
        fallback
    };

    // Render Markdown -> HTML
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    let parser = Parser::new_ext(&raw, opts);
    let mut rendered = String::new();
    html::push_html(&mut rendered, parser);
    let rendered = verse_html_re
        .replace_all(&rendered, r#"<p class="verse"><span class="verse-num">$1</span> "#)
        .into_owned();

    let clean = |src: &str| -> String {
        let s = hr_re.replace_all(src, "");
        let s = verse_text_re.replace_all(&s, "");
        let s = link_re.replace_all(&s, "$1");
        let s = heading_re.replace_all(&s, "");
        let s = quote_re.replace_all(&s, "");
        let s = bullet_re.replace_all(&s, "");
        s.replace("**", "")
            .replace("__", "")
            .replace('`', "")
            .replace('*', "")
            .trim()
            .to_string()
    };

    let plain_text = clean(&raw);
    let plain_lower = plain_text.to_lowercase();

    // Extract "I. Слово" / "I. Притча" section for browser speech fallback
    let word_text = extract_word_section(&raw)
        .map(|s| clean(&s))
        .unwrap_or_else(|| plain_text.clone());

    let word_count = plain_text.split_whitespace().count();
    let reading_minutes = ((word_count + 169) / 170).max(1);

    Ok(Chapter {
        summary: ChapterSummary {
            id: chap_id,
            book_id: book_id.to_string(),
            book_title: book_title.to_string(),
            title,
            epigraph,
            word_count,
            reading_minutes,
        },
        html: rendered,
        markdown: raw,
        plain_text,
        plain_lower,
        word_text,
        prev_id: None,
        next_id: None,
    })
}

fn extract_word_section(md: &str) -> Option<String> {
    let mut collecting = false;
    let mut buf = String::new();
    for line in md.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("### ") {
            let lower = rest.to_lowercase();
            if lower.contains("слово") || lower.contains("притча") {
                collecting = true;
                continue;
            } else if collecting {
                break;
            }
        }
        if collecting {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    if buf.trim().is_empty() {
        None
    } else {
        Some(buf)
    }
}
