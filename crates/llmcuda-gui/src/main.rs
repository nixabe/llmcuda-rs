//! `llmcuda-gui` — a desktop launcher and monitor for the llmcuda server.
//!
//! ```sh
//! cargo build --release -p llmcuda-gui -p llmcuda-server   # for AMD: --no-default-features --features hip
//! ./target/release/llmcuda-gui
//! ```
//!
//! The GUI runs the server binary as a child process rather than linking the
//! engine: see `engine.rs` for why. Its form is built from the server's own
//! command-line definition (`llmcuda_server::cli`), so every flag the server
//! accepts is settable here, with the server's defaults and help text.
//! Documented in `docs/GUI.md`.

// A release build is a windowed program: no console window behind it. A
// debug build keeps the console, where `--log-level debug` output goes.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod console;
mod engine;
mod form;
mod icon;
mod models;
mod monitor;
mod schema;
mod scrollbar;
mod settings;
mod text_input;
mod theme;
mod title_bar;
mod tray;
mod widgets;

use gpui::{
    App, AppContext, Bounds, Entity, Global, WindowBounds, WindowHandle, WindowOptions, px, size,
};
use gpui_platform::application;

use app::Workspace;
use engine::Engine;
use monitor::Monitor;
use settings::Settings;

struct AppState {
    workspace: Entity<Workspace>,
    window: Option<WindowHandle<Workspace>>,
    /// A window was asked for and is not open yet: GPUI opens one in a
    /// task, and a second request in the meantime would open a second.
    opening: bool,
}

impl Global for AppState {}

fn main() {
    let rest = llmcuda_log::init_from_args();
    if let Some(unknown) = rest.first() {
        tracing::warn!("ignoring argument {unknown:?}: the GUI takes only --log-level");
    }

    application().run(|cx: &mut App| {
        cx.bind_keys(text_input::key_bindings());
        cx.bind_keys(console::key_bindings());

        let settings = Settings::load();
        theme::init(cx);
        theme::set_dark(settings.dark_theme);
        let engine = cx.new(Engine::new);
        let monitor = cx.new(Monitor::new);
        let workspace = cx.new(|cx| Workspace::new(settings, engine, monitor, cx));
        cx.set_global(AppState {
            workspace: workspace.clone(),
            window: None,
            opening: false,
        });

        if let Some(commands) = tray::install(cx) {
            cx.spawn(async move |cx| {
                while let Ok(command) = commands.recv().await {
                    cx.update(|cx| match command {
                        tray::Command::Show => show_window(cx),
                        tray::Command::Start => {
                            let workspace = cx.global::<AppState>().workspace.clone();
                            workspace.update(cx, |workspace, cx| workspace.start(cx));
                            show_window(cx);
                        }
                        tray::Command::Stop => {
                            let workspace = cx.global::<AppState>().workspace.clone();
                            workspace.update(cx, |workspace, cx| workspace.stop(cx));
                        }
                        tray::Command::Quit => quit(cx),
                    });
                }
            })
            .detach();
        }

        cx.on_window_closed(|cx, _| {
            if !cx.windows().is_empty() {
                return;
            }
            let workspace = cx.global::<AppState>().workspace.clone();
            let stay = tray::available(cx)
                && workspace.update(cx, |workspace, cx| {
                    workspace.save(cx);
                    workspace.take_stay_in_tray()
                });
            if !stay {
                quit(cx);
            }
        })
        .detach();

        cx.on_app_quit(|cx| {
            let workspace = cx.global::<AppState>().workspace.clone();
            workspace.update(cx, |workspace, cx| {
                workspace.save(cx);
                workspace.engine().update(cx, |engine, _| engine.shutdown());
            });
            async {}
        })
        .detach();

        show_window(cx);
    });
}

/// Bring the window forward, opening it again if it was hidden to the tray.
fn show_window(cx: &mut App) {
    let state = cx.global::<AppState>();
    if let Some(handle) = state.window
        && handle
            .update(cx, |_, window, _| window.activate_window())
            .is_ok()
    {
        cx.activate(true);
        return;
    }
    let state = cx.global::<AppState>();
    if state.opening {
        return;
    }
    let workspace = state.workspace.clone();
    let bounds = Bounds::centered(None, size(px(1200.), px(840.)), cx);
    let opened = cx.open_window(
        WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(title_bar::options()),
            // The title bar's controls need about this much.
            window_min_size: Some(size(px(1080.), px(600.))),
            app_id: Some("llmcuda-gui".into()),
            ..Default::default()
        },
        |_, _| workspace,
    );
    cx.global_mut::<AppState>().opening = true;
    // The task is the request: dropped before it completes, no window
    // opens.
    cx.spawn(async move |cx| {
        let handle = opened.await;
        cx.update(|cx| {
            let state = cx.global_mut::<AppState>();
            state.opening = false;
            match handle {
                Ok(handle) => {
                    state.window = Some(handle);
                    cx.activate(true);
                }
                Err(error) => tracing::error!("the window did not open: {error:#}"),
            }
        });
    })
    .detach();
}

fn quit(cx: &mut App) {
    let workspace = cx.global::<AppState>().workspace.clone();
    workspace.update(cx, |workspace, cx| {
        workspace.save(cx);
        workspace.engine().update(cx, |engine, _| engine.shutdown());
    });
    cx.quit();
}
