//! The title bar, the menu and the console.

use gpui::prelude::*;
use gpui::{
    AnyElement, ClickEvent, Context, Div, MouseButton, Stateful, Window, WindowControlArea,
    deferred, div, px,
};

use super::parts::{id, mark, status_color};
use super::workspace::{Page, Workspace};
use crate::engine::Status;
use crate::widgets::Tone;
use crate::{settings, theme, title_bar, tray, widgets};

impl Workspace {
    /// The title bar, which is also the site's navigation: the name, the
    /// pages, the server's state, its main action, the window's buttons.
    fn render_title_bar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let engine = self.engine.read(cx);
        let status = engine.status().clone();
        let running = status.is_running();

        let nav = div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(2.))
            .ml(px(28.))
            .children(Page::ALL.map(|page| {
                let selected = self.page == page;
                div()
                    .id(id(&["page", page.title()]))
                    .occlude()
                    .flex()
                    .items_center()
                    .h(px(32.))
                    .px(px(12.))
                    .rounded(px(theme::CONTROL_RADIUS))
                    .cursor_pointer()
                    .text_size(px(theme::TEXT_MD))
                    .when(selected, |item| {
                        item.bg(theme::control())
                            .text_color(theme::ink())
                            .font_weight(theme::WEIGHT_LABEL)
                    })
                    .when(!selected, |item| {
                        item.text_color(theme::ink_muted())
                            .hover(|style| style.text_color(theme::ink()))
                    })
                    .child(page.title())
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.page = page;
                        this.menu_open = false;
                        cx.notify();
                    }))
            }));

        let state = div()
            .flex()
            .flex_none()
            .items_center()
            .gap_2()
            .h(px(28.))
            .px(px(10.))
            .rounded_full()
            .border_1()
            .border_color(theme::hairline())
            .bg(theme::surface())
            .child(widgets::dot(status_color(&status)))
            .child(
                div()
                    .text_size(px(theme::TEXT_SM))
                    .text_color(theme::ink_body())
                    .child(status.label()),
            );

        let actions = div()
            .flex()
            .gap_2()
            .when(running, |row| {
                row.child(
                    widgets::button("restart", "Restart", Tone::Secondary, true)
                        .occlude()
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.restart(cx))),
                )
                .child(
                    widgets::button(
                        "stop",
                        "Stop server",
                        Tone::Danger,
                        status != Status::Stopping,
                    )
                    .occlude()
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.stop(cx))),
                )
            })
            .when(!running, |row| {
                row.child(
                    widgets::button("start", "Start server", Tone::Primary, true)
                        .occlude()
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.start(cx))),
                )
            });
        let menu = self.render_menu(cx);

        let captions = title_bar::caption_buttons(window);
        let has_captions = captions.is_some();
        div()
            .id("title-bar")
            .flex()
            .flex_none()
            .items_center()
            .w_full()
            .h(px(theme::TITLE_BAR_HEIGHT))
            .pl(title_bar::leading_inset() + px(4.))
            .bg(theme::canvas())
            .border_b_1()
            .border_color(theme::hairline_soft())
            .window_control_area(WindowControlArea::Drag)
            .when(title_bar::MOVES_WINDOW, |bar| {
                bar.on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, _| this.should_move = true),
                )
                .on_mouse_up(
                    MouseButton::Left,
                    cx.listener(|this, _, _, _| this.should_move = false),
                )
                .on_mouse_move(cx.listener(|this, _, window, _| {
                    if std::mem::take(&mut this.should_move) {
                        window.start_window_move();
                    }
                }))
                .on_click(|event, window, _| {
                    if event.click_count() == 2 {
                        window.titlebar_double_click();
                    }
                })
            })
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap(px(10.))
                    .child(mark())
                    .child(
                        div()
                            .text_size(px(theme::TEXT_LG))
                            .font_weight(theme::WEIGHT_TITLE)
                            .text_color(theme::ink())
                            .child("llmcuda"),
                    ),
            )
            .child(nav)
            .child(div().flex_1().min_w_0().h_full())
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap(px(10.))
                    .child(state)
                    .child(actions)
                    .child(menu),
            )
            .when_some(captions, |bar, captions| {
                bar.child(div().ml_4().h_full().child(captions))
            })
            .when(!has_captions, |bar| bar.pr_6())
    }

    /// The gear in the header and the menu it opens: the palette, the
    /// tray, where settings are kept.
    fn render_menu(&mut self, cx: &mut Context<Self>) -> Div {
        let open = self.menu_open;
        let tray_available = tray::available(cx);
        let dark = theme::is_dark();
        let gear = div()
            .id("menu-toggle")
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .size(px(theme::CONTROL_HEIGHT))
            .rounded(px(theme::CONTROL_RADIUS))
            .cursor_pointer()
            .text_color(theme::ink_muted())
            .when(open, |gear| {
                gear.bg(theme::control()).text_color(theme::ink())
            })
            .hover(|style| style.bg(theme::control()).text_color(theme::ink()))
            .map(|gear| match theme::icon_font() {
                // The settings gear of Segoe Fluent Icons / MDL2 Assets.
                Some(font) => gear.font_family(font).text_size(px(15.)).child("\u{e713}"),
                None => gear.text_size(px(theme::TEXT_LG)).child("⋯"),
            })
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                this.menu_open = !this.menu_open;
                cx.notify();
            }));
        let settings_path = settings::path()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not saved: no configuration directory".to_owned());
        let section = |label: &'static str| {
            div()
                .flex()
                .flex_col()
                .gap(px(10.))
                .px(px(16.))
                .py(px(14.))
                .child(widgets::overline(label))
        };
        let panel = div()
            .id("menu")
            .occlude()
            .absolute()
            .top(px(theme::CONTROL_HEIGHT + 10.))
            .right_0()
            .w(px(320.))
            .flex()
            .flex_col()
            .rounded(px(theme::CARD_RADIUS))
            .border_1()
            .border_color(theme::hairline())
            .bg(theme::surface())
            .shadow_lg()
            .overflow_hidden()
            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                this.menu_open = false;
                cx.notify();
            }))
            .child(
                section("Appearance").child(
                    widgets::segments()
                        .child(widgets::segment("theme-dark", "Dark", dark).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.set_theme(true, cx)),
                        ))
                        .child(widgets::segment("theme-light", "Light", !dark).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.set_theme(false, cx)),
                        )),
                ),
            )
            .child(
                section("Window")
                    .border_t_1()
                    .border_color(theme::hairline_soft())
                    .when(tray_available, |column| {
                        column
                            .child(
                                widgets::toggle(
                                    "close-to-tray",
                                    self.settings.close_to_tray,
                                    "Closing the window hides it to the tray",
                                )
                                .on_click(cx.listener(
                                    |this, _: &ClickEvent, _, cx| {
                                        this.settings.close_to_tray = !this.settings.close_to_tray;
                                        this.save(cx);
                                        cx.notify();
                                    },
                                )),
                            )
                            .child(widgets::link("hide-to-tray", "Hide to tray now").on_click(
                                cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.menu_open = false;
                                    this.hide_to_tray(window, cx)
                                }),
                            ))
                    })
                    .when(!tray_available, |column| {
                        column.child(widgets::muted("No tray: closing the window quits."))
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .px(px(16.))
                    .py(px(12.))
                    .border_t_1()
                    .border_color(theme::hairline_soft())
                    .bg(theme::sunken())
                    .text_size(px(theme::TEXT_XS))
                    .text_color(theme::ink_muted())
                    .child(format!("llmcuda-gui {}", env!("CARGO_PKG_VERSION")))
                    .child(
                        div()
                            .font_family(theme::mono())
                            .child(format!("Settings: {settings_path}")),
                    ),
            );
        div()
            .relative()
            .flex_none()
            .child(gear)
            .when(open, |menu| menu.child(deferred(panel).with_priority(1)))
    }

    /// The console as one card filling the page.
    fn render_console(&mut self, _cx: &mut Context<Self>) -> AnyElement {
        div()
            .size_full()
            .flex()
            .justify_center()
            .px(px(32.))
            .pt(px(28.))
            .pb(px(32.))
            .child(
                widgets::card()
                    .size_full()
                    .max_w(px(theme::CONTENT_WIDTH + 220.))
                    .child(self.console.clone()),
            )
            .into_any_element()
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let page = match self.page {
            Page::Launch => self.form.clone().into_any_element(),
            Page::Models => self.render_models(cx),
            Page::Console => self.render_console(cx),
            Page::Monitor => self.render_monitor(cx),
        };
        div()
            .track_focus(&self.focus_handle)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::canvas())
            .font_family(theme::sans())
            .text_size(px(theme::TEXT_MD))
            .text_color(theme::ink_body())
            .child(self.render_title_bar(window, cx))
            .child(div().flex_1().min_h_0().child(page))
    }
}
