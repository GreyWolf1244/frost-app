//! Frost's own notification popups: a small transparent, always-on-top window in the
//! bottom-right corner of the primary monitor's work area (above the taskbar / Dock).
//! It never takes focus, and it is hidden whenever it has no toasts so it never blocks clicks.

use tauri::{AppHandle, Manager, PhysicalPosition, PhysicalSize, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

pub const LABEL: &str = "popup";
/// Logical width of the popup window: a 330 px toast plus room for its shadow.
const WIDTH: f64 = 366.0;
/// Gap between the popup and the edge of the work area, in logical pixels.
const MARGIN: f64 = 8.0;

/// Create the (hidden) popup window if it does not exist yet.
pub fn ensure(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    if let Some(w) = app.get_webview_window(LABEL) {
        return Ok(w);
    }
    let w = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("popup.html".into()))
        .title("Frost")
        .inner_size(WIDTH, 120.0)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .visible_on_all_workspaces(true)
        .skip_taskbar(true)
        .resizable(false)
        .maximizable(false)
        .minimizable(false)
        .focused(false)
        .focusable(false)
        .accept_first_mouse(true)
        .use_https_scheme(true)
        .visible(false)
        .build()?;
    Ok(w)
}

/// Size the popup to its toast stack and pin it to the bottom-right corner; hide it when empty.
pub fn layout(app: &AppHandle, height: f64) {
    let Some(w) = app.get_webview_window(LABEL) else { return };
    if height < 1.0 {
        hide(&w);
        return;
    }
    let monitor = w
        .primary_monitor()
        .ok()
        .flatten()
        .or_else(|| app.get_webview_window("main").and_then(|m| m.current_monitor().ok().flatten()));
    let Some(monitor) = monitor else {
        show(&w);
        return;
    };
    let scale = monitor.scale_factor();
    let area = monitor.work_area();
    let max_h = (area.size.height as f64 / scale - MARGIN * 2.0).max(80.0);
    let pw = (WIDTH * scale).round() as u32;
    let ph = (height.min(max_h) * scale).round() as u32;
    let margin = (MARGIN * scale).round() as i32;
    let x = area.position.x + area.size.width as i32 - pw as i32 - margin;
    let y = area.position.y + area.size.height as i32 - ph as i32 - margin;
    let _ = w.set_size(PhysicalSize::new(pw, ph));
    let _ = w.set_position(PhysicalPosition::new(x, y));
    show(&w);
}

#[cfg(target_os = "windows")]
fn show(w: &WebviewWindow) {
    // ShowWindow(SW_SHOW) would activate the popup and pull focus from the app the
    // user is in, so show it without activating and keep it above other windows.
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, ShowWindow, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SW_SHOWNOACTIVATE,
    };
    if let Ok(h) = w.hwnd() {
        let hwnd = h.0 as windows_sys::Win32::Foundation::HWND;
        unsafe {
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        }
    }
}

#[cfg(target_os = "windows")]
fn hide(w: &WebviewWindow) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_HIDE};
    if let Ok(h) = w.hwnd() {
        unsafe {
            ShowWindow(h.0 as windows_sys::Win32::Foundation::HWND, SW_HIDE);
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn show(w: &WebviewWindow) {
    // The window can't become key (focusable = false), so showing it doesn't take focus.
    let _ = w.show();
    let _ = w.set_always_on_top(true);
}

#[cfg(not(target_os = "windows"))]
fn hide(w: &WebviewWindow) {
    let _ = w.hide();
}
