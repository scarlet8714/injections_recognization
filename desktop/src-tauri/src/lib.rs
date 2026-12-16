//! Tauri v2 native bridge.
//!
//! Currently provides clean command stubs so the React frontend can swap between
//! MockVerificationBackend, HttpPythonBackend, and TauriNativeBackend (future
//! Rust / mobile ONNX Runtime / CoreML on-device inference) without changing UI code.

use serde::Serialize;

#[derive(Serialize)]
struct BackendCapabilities {
    runtime: &'static str,
    supports_native_inference: bool,
    note: &'static str,
}

#[tauri::command]
fn get_backend_capabilities() -> BackendCapabilities {
    BackendCapabilities {
        runtime: "tauri-v2-rust-shell",
        supports_native_inference: false,
        note: "Native ONNX/CoreML mobile inference adapter reserved for future phase.",
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_backend_capabilities])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
