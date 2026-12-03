//! The notification-area icon the window hides to.
//!
//! GPUI has no tray API, so this is the `tray-icon` crate beside it. On
//! Windows its hidden window is pumped by GPUI's own message loop, since
//! both live on the main thread; on Linux it is a StatusNotifierItem served
//! from a worker thread, which needs no GTK loop. Clicks and menu choices
//! arrive on `tray-icon`'s threads and are forwarded to the UI as
//! [`Command`]s over a channel.

// Without the tray nothing sends these.
#[cfg_attr(not(feature = "tray"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Show,
    Start,
    Stop,
    Quit,
}

#[cfg(feature = "tray")]
mod imp {
    use super::Command;
    use gpui::{App, Global};
    use std::sync::Arc;
    use tracing::warn;
    use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    use tray_icon::{
        Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent,
    };

    pub struct Tray {
        icon: TrayIcon,
        start: MenuItem,
        stop: MenuItem,
    }

    impl Global for Tray {}

    pub fn install(cx: &mut App) -> Option<async_channel::Receiver<Command>> {
        let (sender, receiver) = async_channel::unbounded();
        let menu = Menu::new();
        let show = MenuItem::new("Show llmcuda", true, None);
        let start = MenuItem::new("Start engine", true, None);
        let stop = MenuItem::new("Stop engine", false, None);
        let quit = MenuItem::new("Quit", true, None);
        let built = menu.append_items(&[
            &show,
            &PredefinedMenuItem::separator(),
            &start,
            &stop,
            &PredefinedMenuItem::separator(),
            &quit,
        ]);
        if let Err(error) = built {
            warn!("tray menu: {error}");
            return None;
        }
        let ids = [
            (show.id().clone(), Command::Show),
            (start.id().clone(), Command::Start),
            (stop.id().clone(), Command::Stop),
            (quit.id().clone(), Command::Quit),
        ];
        let menu_sender = sender.clone();
        MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
            if let Some((_, command)) = ids.iter().find(|(id, _)| id == event.id()) {
                let _ = menu_sender.try_send(*command);
            }
        })));
        TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
            let show = matches!(
                event,
                TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } | TrayIconEvent::DoubleClick { .. }
            );
            if show {
                let _ = sender.try_send(Command::Show);
            }
        }));

        let icon = match TrayIconBuilder::new()
            .with_tooltip("llmcuda — stopped")
            .with_icon(icon())
            .with_menu(Box::new(menu))
            .with_menu_on_left_click(false)
            .build()
        {
            Ok(icon) => icon,
            Err(error) => {
                warn!("no tray icon: {error}");
                return None;
            }
        };
        cx.set_global(Tray { icon, start, stop });
        Some(receiver)
    }

    pub fn available(cx: &App) -> bool {
        cx.has_global::<Tray>()
    }

    pub fn update(cx: &App, tooltip: &str, running: bool) {
        if let Some(tray) = cx.try_global::<Tray>() {
            let _ = tray.icon.set_tooltip(Some(tooltip));
            tray.start.set_enabled(!running);
            tray.stop.set_enabled(running);
        }
    }

    /// A 32×32 mark drawn here rather than shipped as a file: a rounded
    /// accent square with a lighter bar across it.
    fn icon() -> Icon {
        const N: u32 = 32;
        let mut rgba = Vec::with_capacity((N * N * 4) as usize);
        for y in 0..N {
            for x in 0..N {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                // Signed distance to a rounded square inset by 2 px.
                let (cx, cy, half, radius) = (16.0f32, 16.0f32, 14.0f32, 6.0f32);
                let qx = (fx - cx).abs() - (half - radius);
                let qy = (fy - cy).abs() - (half - radius);
                let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt()
                    + qx.max(qy).min(0.0)
                    - radius;
                let alpha = (0.5 - outside).clamp(0.0, 1.0);
                let bar = (9.0..23.0).contains(&fx) && (14.0..18.0).contains(&fy);
                let stem = (9.0..13.0).contains(&fx) && (8.0..24.0).contains(&fy);
                let (r, g, b) = if bar || stem {
                    (0xe6, 0xee, 0xff)
                } else {
                    (0x4a, 0x82, 0xe6)
                };
                rgba.extend_from_slice(&[r, g, b, (alpha * 255.0) as u8]);
            }
        }
        Icon::from_rgba(rgba, N, N).expect("a 32x32 RGBA buffer is a valid icon")
    }
}

#[cfg(not(feature = "tray"))]
mod imp {
    use super::Command;
    use gpui::App;

    pub fn install(_cx: &mut App) -> Option<async_channel::Receiver<Command>> {
        None
    }

    pub fn available(_cx: &App) -> bool {
        false
    }

    pub fn update(_cx: &App, _tooltip: &str, _running: bool) {}
}

pub use imp::{available, install, update};
