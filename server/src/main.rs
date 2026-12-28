mod book;

use axum::{
    extract::{Path as AxumPath, Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use book::BookRepository;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::env;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tower::ServiceExt;
use tower_http::{
    compression::CompressionLayer,
    cors::CorsLayer,
    services::{ServeDir, ServeFile},
};
use tracing::info;

const VOICE_CATALOG: &[(&str, &str, &str)] = &[
    ("eugene", "Евгений (Silero v5, муж.)", "Глубокий, спокойный мужской голос"),
    ("aidar", "Айдар (Silero v5, муж.)", "Тёплый, выразительный мужской голос"),
    ("xenia", "Ксения (Silero v5, жен.)", "Живой, мягкий женский голос"),
    ("baya", "Бая (Silero v5, жен.)", "Чистый, светлый женский голос"),
];

const SECTIONS: &[&str] = &["full", "word", "reason"];

struct AppState {
    repo: BookRepository,
    audio_dir: PathBuf,
    static_dir: PathBuf,
}

#[derive(Deserialize)]
struct SearchQuery {
    q: String,
}

#[derive(Deserialize)]
struct AudioQuery {
    #[serde(default = "default_voice")]
    voice: String,
    #[serde(default = "default_section")]
    section: String,
}

fn default_voice() -> String {
    "eugene".to_string()
}

fn default_section() -> String {
    "full".to_string()
}

#[derive(Serialize)]
struct AudioVariant {
    voice: String,
    section: String,
    url: String,
}

#[derive(Serialize)]
struct VoiceInfo {
    id: String,
    name: String,
    description: String,
    chapters_ready: usize,
}

fn resolve_dir(env_key: &str, candidates: &[&str]) -> PathBuf {
    if let Ok(v) = env::var(env_key) {
        return PathBuf::from(v);
    }
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(candidates[0])
}

fn count_mp3_recursive(dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total += count_mp3_recursive(&p);
        } else if p.extension().and_then(|s| s.to_str()) == Some("mp3") {
            total += 1;
        }
    }
    total
}

fn audio_file_path(audio_dir: &Path, voice: &str, section: &str, chap_id: &str) -> PathBuf {
    let mut p = audio_dir.join(voice).join(section);
    for part in chap_id.split('/') {
        p.push(part);
    }
    p.set_extension("mp3");
    p
}

async fn api_health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let total_audio = count_mp3_recursive(&state.audio_dir);
    let voices: Vec<&str> = VOICE_CATALOG.iter().map(|(id, _, _)| *id).collect();
    Json(json!({
        "status": "ok",
        "runtime": "rust/axum",
        "title": "Книга Света и Меры",
        "books_count": state.repo.books.len(),
        "chapters_count": state.repo.chapters.len(),
        "voices": voices,
        "audio_files_count": total_audio,
    }))
}

async fn api_voices(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let list: Vec<VoiceInfo> = VOICE_CATALOG
        .iter()
        .map(|(id, name, desc)| {
            let ready = count_mp3_recursive(&state.audio_dir.join(id).join("full"));
            VoiceInfo {
                id: (*id).to_string(),
                name: (*name).to_string(),
                description: (*desc).to_string(),
                chapters_ready: ready,
            }
        })
        .collect();
    Json(json!({ "voices": list }))
}

async fn api_books(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "title": "Книга Света и Меры",
        "subtitle": "Современное Писание о Создателе, душе и законах бытия",
        "books": state.repo.books,
    }))
}

async fn api_search(
    State(state): State<Arc<AppState>>,
    Query(params): Query<SearchQuery>,
) -> impl IntoResponse {
    let results = state.repo.search(&params.q, 20);
    Json(json!({
        "query": params.q,
        "results": results,
    }))
}

async fn api_chapter(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
) -> Response {
    let id = raw_id.trim_matches('/');
    let Some(chap) = state.repo.get(id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Глава не найдена" })),
        )
            .into_response();
    };

    let mut available_audio = Vec::new();
    for &(voice_id, _, _) in VOICE_CATALOG {
        for &sec in SECTIONS {
            let p = audio_file_path(&state.audio_dir, voice_id, sec, &chap.summary.id);
            if p.is_file() {
                available_audio.push(AudioVariant {
                    voice: voice_id.to_string(),
                    section: sec.to_string(),
                    url: format!("api/audio/{}?voice={voice_id}&section={sec}", chap.summary.id),
                });
            }
        }
    }

    Json(json!({
        "id": chap.summary.id,
        "book_id": chap.summary.book_id,
        "book_title": chap.summary.book_title,
        "title": chap.summary.title,
        "epigraph": chap.summary.epigraph,
        "word_count": chap.summary.word_count,
        "reading_minutes": chap.summary.reading_minutes,
        "html": chap.html,
        "markdown": chap.markdown,
        "plain_text": chap.plain_text,
        "word_text": chap.word_text,
        "prev_id": chap.prev_id,
        "next_id": chap.next_id,
        "available_audio": available_audio,
    }))
    .into_response()
}

async fn api_audio(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    Query(params): Query<AudioQuery>,
    req: Request,
) -> Response {
    let id = raw_id.trim_matches('/');
    let Some(chap) = state.repo.get(id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Глава не найдена" })),
        )
            .into_response();
    };

    if !VOICE_CATALOG.iter().any(|(v, _, _)| *v == params.voice) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("Неизвестный голос '{}'", params.voice) })),
        )
            .into_response();
    }
    if !SECTIONS.contains(&params.section.as_str()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("Неизвестная секция '{}'", params.section) })),
        )
            .into_response();
    }

    let file_path = audio_file_path(&state.audio_dir, &params.voice, &params.section, &chap.summary.id);
    if !file_path.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "detail": "MP3 для этой главы/голоса ещё не сгенерирован. Запустите tools/generate_audio.py"
            })),
        )
            .into_response();
    }

    match ServeFile::new(file_path).oneshot(req).await {
        Ok(res) => res.into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn serve_index(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let index_path = state.static_dir.join("index.html");
    match ServeFile::new(index_path).oneshot(req).await {
        Ok(res) => res.into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "biblija_server=info".into()),
        )
        .init();

    let host = env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8000);

    let book_dir = resolve_dir("BOOK_DIR", &["./book", "../book"]);
    let audio_dir = resolve_dir("AUDIO_DIR", &["./audio", "../audio"]);
    let static_dir = resolve_dir("STATIC_DIR", &["./server/static", "./static"]);

    let repo = BookRepository::load(&book_dir).expect("Failed to load book markdown files");
    info!(
        books = repo.books.len(),
        chapters = repo.chapters.len(),
        book_dir = %book_dir.display(),
        audio_dir = %audio_dir.display(),
        "Loaded book repository"
    );

    let state = Arc::new(AppState {
        repo,
        audio_dir,
        static_dir: static_dir.clone(),
    });

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/health", get(api_health))
        .route("/api/health", get(api_health))
        .route("/api/voices", get(api_voices))
        .route("/api/books", get(api_books))
        .route("/api/search", get(api_search))
        .route("/api/chapters/{*id}", get(api_chapter))
        .route("/api/audio/{*id}", get(api_audio))
        .nest_service("/static", ServeDir::new(static_dir))
        .layer(CorsLayer::permissive())
        .layer(CompressionLayer::new())
        .with_state(state);

    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .expect("Invalid HOST:PORT");
    info!("Listening on http://{addr}");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind TCP listener");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .expect("Server error");
}
