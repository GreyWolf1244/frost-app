mod audio;
mod llm;
mod models;
mod stt;
#[cfg(desktop)]
mod popup;

use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

struct AppState {
    models_dir: PathBuf,
    recorder: Mutex<Option<audio::Recorder>>,
    stt: Arc<stt::Stt>,
    llm: Arc<llm::Llm>,
    downloading: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    shortcut: Mutex<ShortcutStatus>,
}

#[derive(Clone, Serialize, Default)]
struct ShortcutStatus {
    global: bool,
    error: Option<String>,
}

#[derive(Serialize)]
struct ModelInfo {
    ready: bool,
    size: u64,
    partial: u64,
    loaded: bool,
}

#[derive(Serialize)]
struct Status {
    stt: ModelInfo,
    llm: ModelInfo,
    downloading: bool,
    models_dir: String,
    shortcut: ShortcutStatus,
}

#[tauri::command]
fn models_status(state: State<'_, AppState>) -> Status {
    let d = &state.models_dir;
    let info = |spec: &models::Spec, loaded: bool| ModelInfo {
        ready: models::is_ready(d, spec),
        size: spec.size,
        partial: models::partial_bytes(d, spec),
        loaded,
    };
    Status {
        stt: info(&models::STT, state.stt.is_loaded()),
        llm: info(&models::LLM, state.llm.is_loaded()),
        downloading: state.downloading.load(Ordering::SeqCst),
        models_dir: d.to_string_lossy().into_owned(),
        shortcut: state.shortcut.lock().map(|s| s.clone()).unwrap_or_default(),
    }
}

/// Start (or resume) downloading every missing model in the background.
#[tauri::command]
fn models_download(app: AppHandle, state: State<'_, AppState>) -> bool {
    if state.downloading.swap(true, Ordering::SeqCst) {
        return false; // already running
    }
    state.cancel.store(false, Ordering::SeqCst);
    let dir = state.models_dir.clone();
    let cancel = state.cancel.clone();
    let downloading = state.downloading.clone();
    let stt = state.stt.clone();
    let llm = state.llm.clone();
    std::thread::spawn(move || {
        let res = models::download_all(app.clone(), dir, cancel);
        downloading.store(false, Ordering::SeqCst);
        let _ = app.emit("models-finished", res.is_ok());
        if res.is_ok() {
            warm(stt, llm);
        }
    });
    true
}

#[tauri::command]
fn models_cancel(state: State<'_, AppState>) {
    state.cancel.store(true, Ordering::SeqCst);
}

/// Load both models into memory in the background so the first dictation is quick.
fn warm(stt: Arc<stt::Stt>, llm: Arc<llm::Llm>) {
    std::thread::spawn(move || {
        if let Err(e) = stt.ensure_loaded() {
            eprintln!("[frost] stt warm-up: {e}");
        }
        if let Err(e) = llm.warm_up() {
            eprintln!("[frost] llm warm-up: {e}");
        }
    });
}

#[tauri::command]
fn stt_start(state: State<'_, AppState>, device: Option<String>) -> Result<(), String> {
    let mut g = state.recorder.lock().map_err(|_| "busy")?;
    if let Some(old) = g.take() {
        let _ = old.stop();
    }
    *g = Some(audio::Recorder::start(device)?);
    Ok(())
}

#[tauri::command]
async fn stt_stop(state: State<'_, AppState>) -> Result<String, String> {
    let rec = state.recorder.lock().map_err(|_| "busy")?.take();
    let rec = match rec {
        Some(r) => r,
        None => return Ok(String::new()),
    };
    let stt = state.stt.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let samples = rec.stop()?;
        stt.transcribe(&samples)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn stt_cancel(state: State<'_, AppState>) {
    if let Ok(mut g) = state.recorder.lock() {
        if let Some(r) = g.take() {
            std::thread::spawn(move || {
                let _ = r.stop();
            });
        }
    }
}

#[tauri::command]
async fn cleanup(state: State<'_, AppState>, text: String, context: Option<Vec<String>>) -> Result<llm::CleanResult, String> {
    let llm = state.llm.clone();
    let context = context.unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || llm.cleanup(&text, &context))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn focus_window(app: AppHandle) {
    show_main(&app);
}

fn show_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// Pass a toast (or an update to the toasts) from the main window to the popup window.
#[tauri::command]
fn popup_push(app: AppHandle, payload: serde_json::Value) -> Result<(), String> {
    #[cfg(desktop)]
    {
        popup::ensure(&app).map_err(|e| e.to_string())?;
        app.emit_to("popup", "popup", payload).map_err(|e| e.to_string())
    }
    #[cfg(not(desktop))]
    {
        let _ = (app, payload);
        Ok(())
    }
}

/// The popup window reports how tall its toast stack is; 0 hides it.
#[tauri::command]
fn popup_layout(app: AppHandle, height: f64) {
    #[cfg(desktop)]
    popup::layout(&app, height);
    #[cfg(not(desktop))]
    let _ = (app, height);
}

/// A toast in the popup was clicked: bring Frost forward and tell the main window what to do.
#[tauri::command]
fn popup_action(app: AppHandle, action: String, id: Option<String>) {
    show_main(&app);
    let _ = app.emit_to("main", "popup-action", serde_json::json!({ "action": action, "id": id }));
}

#[cfg(desktop)]
fn setup_shortcut(app: &tauri::App) -> ShortcutStatus {
    use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};
    let ptt = Shortcut::new(Some(Modifiers::CONTROL), Code::Space);
    let plugin = tauri_plugin_global_shortcut::Builder::new()
        .with_handler(move |app, shortcut, event| {
            if shortcut == &ptt {
                let s = match event.state() {
                    ShortcutState::Pressed => "pressed",
                    ShortcutState::Released => "released",
                };
                let _ = app.emit("ptt", s);
            }
        })
        .build();
    if let Err(e) = app.handle().plugin(plugin) {
        return ShortcutStatus { global: false, error: Some(e.to_string()) };
    }
    match app.global_shortcut().register(ptt) {
        Ok(()) => ShortcutStatus { global: true, error: None },
        Err(e) => ShortcutStatus { global: false, error: Some(e.to_string()) },
    }
}

#[cfg(not(desktop))]
fn setup_shortcut(_app: &tauri::App) -> ShortcutStatus {
    ShortcutStatus { global: false, error: Some("Not available on this platform".into()) }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let base = app.path().app_data_dir().unwrap_or_else(|_| std::env::temp_dir().join("frost"));
            let models_dir = base.join("models");
            let _ = std::fs::create_dir_all(&models_dir);
            let stt = Arc::new(stt::Stt::new(&models_dir));
            let llm = Arc::new(llm::Llm::new(&models_dir));
            if models::is_ready(&models_dir, &models::STT) || models::is_ready(&models_dir, &models::LLM) {
                // Load whatever is already downloaded.
                let (s, l) = (stt.clone(), llm.clone());
                let d = models_dir.clone();
                std::thread::spawn(move || {
                    if models::is_ready(&d, &models::STT) {
                        let _ = s.ensure_loaded();
                    }
                    if models::is_ready(&d, &models::LLM) {
                        let _ = l.warm_up();
                    }
                });
            }
            #[cfg(desktop)]
            if let Err(e) = popup::ensure(app.handle()) {
                eprintln!("[frost] popup window: {e}");
            }
            let shortcut = setup_shortcut(app);
            app.manage(AppState {
                models_dir,
                recorder: Mutex::new(None),
                stt,
                llm,
                downloading: Arc::new(AtomicBool::new(false)),
                cancel: Arc::new(AtomicBool::new(false)),
                shortcut: Mutex::new(shortcut),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            models_status,
            models_download,
            models_cancel,
            stt_start,
            stt_stop,
            stt_cancel,
            cleanup,
            focus_window,
            popup_push,
            popup_layout,
            popup_action
        ])
        .run(tauri::generate_context!())
        .expect("error while running Frost");
}
