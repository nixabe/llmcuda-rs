//! The Console page: the server's output, one row a line, selectable with
//! the mouse like a terminal's.
//!
//! Drag selects from character to character across lines; a double click
//! selects the run of non-blank characters under it (a path, a URL, a
//! number with its unit), a triple click the whole line, and a shift-click
//! extends the selection. Ctrl+C (⌘C) copies it and Ctrl+A (⌘A) selects
//! every line kept. Line numbers are not part of a selection.
//!
//! A selection is held as absolute line numbers — counted from the first
//! line the engine ever printed — so it stays on the same text while new
//! lines arrive and old ones are dropped from the front.

use gpui::{
    App, Bounds, ClickEvent, ContentMask, Context, CursorStyle, Entity, FocusHandle,
    GlobalElementId, Hitbox, HitboxBehavior, Hsla, KeyBinding, LayoutId, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, ScrollStrategy, ShapedLine, SharedString,
    Style, Subscription, TextRun, UniformListScrollHandle, Window, actions, div, fill, point,
    prelude::*, px, relative, uniform_list,
};
use std::collections::VecDeque;
use std::ops::Range;

use crate::engine::{Engine, Level, LogLine};
use crate::scrollbar;
use crate::theme;
use crate::widgets::{self, Tone};

actions!(console, [CopySelection, SelectAllLines]);

/// The key context the bindings below are scoped to.
const CONTEXT: &str = "Console";

/// Height of one row.
const ROW_HEIGHT: f32 = 18.;

/// How far the highlight runs past the end of a line whose line break is
/// selected, so a selection over blank lines still shows.
const NEWLINE_WIDTH: f32 = 6.;

pub fn key_bindings() -> Vec<KeyBinding> {
    let primary = |mac: &'static str, other: &'static str| {
        if cfg!(target_os = "macos") {
            mac
        } else {
            other
        }
    };
    vec![
        KeyBinding::new(primary("cmd-c", "ctrl-c"), CopySelection, Some(CONTEXT)),
        KeyBinding::new(primary("cmd-a", "ctrl-a"), SelectAllLines, Some(CONTEXT)),
    ]
}

/// A place in the log: an absolute line number and a byte offset in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Spot {
    line: usize,
    offset: usize,
}

pub struct Console {
    engine: Entity<Engine>,
    scroll: UniformListScrollHandle,
    drag: scrollbar::Drag,
    /// Keep the newest line in view.
    pub follow: bool,
    /// Lines ever printed when the view last scrolled, to scroll only on news.
    seen: usize,
    anchor: Option<Spot>,
    head: Spot,
    /// The left button went down on a line and has not come up.
    dragging: bool,
    focus_handle: FocusHandle,
    _subscription: Subscription,
}

impl Console {
    pub fn new(engine: Entity<Engine>, follow: bool, cx: &mut Context<Self>) -> Self {
        let subscription = cx.observe(&engine, |_, _, cx| cx.notify());
        Self {
            engine,
            scroll: UniformListScrollHandle::new(),
            drag: scrollbar::Drag::default(),
            follow,
            seen: 0,
            anchor: None,
            head: Spot { line: 0, offset: 0 },
            dragging: false,
            focus_handle: cx.focus_handle(),
            _subscription: subscription,
        }
    }

    /// Turn following back on, as a new launch does.
    pub fn follow_output(&mut self, cx: &mut Context<Self>) {
        self.follow = true;
        self.seen = 0;
        cx.notify();
    }

    /// The selection, start first; `None` when nothing is selected.
    fn selection(&self) -> Option<(Spot, Spot)> {
        let anchor = self.anchor?;
        let (start, end) = if anchor <= self.head {
            (anchor, self.head)
        } else {
            (self.head, anchor)
        };
        (start != end).then_some((start, end))
    }

    fn selected_text(&self, cx: &App) -> Option<String> {
        let (start, end) = self.selection()?;
        let engine = self.engine.read(cx);
        let text = selected_text(engine.lines(), engine.evicted(), start, end);
        (!text.is_empty()).then_some(text)
    }

    fn copy(&mut self, _: &CopySelection, _: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = self.selected_text(cx) {
            cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
        }
    }

    fn select_all(&mut self, _: &SelectAllLines, _: &mut Window, cx: &mut Context<Self>) {
        let engine = self.engine.read(cx);
        let Some(last) = engine.lines().back() else {
            return;
        };
        let evicted = engine.evicted();
        self.anchor = Some(Spot {
            line: evicted,
            offset: 0,
        });
        self.head = Spot {
            line: evicted + engine.lines().len() - 1,
            offset: last.text.len(),
        };
        cx.notify();
    }

    fn press(&mut self, spot: Spot, event: &MouseDownEvent, cx: &mut Context<Self>) {
        let text = self.line_text(spot.line, cx);
        match event.click_count {
            _ if event.modifiers.shift && self.anchor.is_some() => {
                self.head = spot;
            }
            1 => {
                self.anchor = Some(spot);
                self.head = spot;
            }
            2 => {
                let word = word_at(&text, spot.offset);
                self.anchor = Some(Spot {
                    line: spot.line,
                    offset: word.start,
                });
                self.head = Spot {
                    line: spot.line,
                    offset: word.end,
                };
            }
            _ => {
                self.anchor = Some(Spot {
                    line: spot.line,
                    offset: 0,
                });
                self.head = Spot {
                    line: spot.line,
                    offset: text.len(),
                };
            }
        }
        self.dragging = event.click_count == 1 || event.modifiers.shift;
        cx.notify();
    }

    fn drag_to(&mut self, spot: Spot, cx: &mut Context<Self>) {
        if self.dragging && self.head != spot {
            self.head = spot;
            cx.notify();
        }
    }

    fn release(&mut self, cx: &mut Context<Self>) {
        if self.dragging {
            self.dragging = false;
            cx.notify();
        }
    }

    fn line_text(&self, line: usize, cx: &App) -> SharedString {
        let engine = self.engine.read(cx);
        line.checked_sub(engine.evicted())
            .and_then(|index| engine.lines().get(index))
            .map(|line| line.text.clone())
            .unwrap_or_default()
    }

    fn clear(&mut self, cx: &mut Context<Self>) {
        self.anchor = None;
        self.dragging = false;
        self.engine.update(cx, |engine, cx| engine.clear_log(cx));
    }
}

/// The text from `start` to `end`, lines joined by `\n`. Lines no longer
/// kept are skipped; offsets past a line's end or inside a character are
/// moved back to the nearest boundary.
fn selected_text(lines: &VecDeque<LogLine>, evicted: usize, start: Spot, end: Spot) -> String {
    let mut out = String::new();
    for number in start.line.max(evicted)..=end.line {
        let Some(line) = lines.get(number - evicted) else {
            break;
        };
        let text = line.text.as_ref();
        let from = if number == start.line {
            floor_boundary(text, start.offset)
        } else {
            0
        };
        let to = if number == end.line {
            floor_boundary(text, end.offset)
        } else {
            text.len()
        };
        if number > start.line.max(evicted) {
            out.push('\n');
        }
        out.push_str(&text[from..to.max(from)]);
    }
    out
}

fn floor_boundary(text: &str, offset: usize) -> usize {
    let mut offset = offset.min(text.len());
    while !text.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

/// What a double click at `offset` selects: the run of non-blank characters
/// around it, or the run of blanks if it landed on one.
fn word_at(text: &str, offset: usize) -> Range<usize> {
    let offset = floor_boundary(text, offset);
    // A click past the end of a line lands on its last character.
    let probe = if offset == text.len() {
        match text.char_indices().next_back() {
            Some((index, _)) => index,
            None => return 0..0,
        }
    } else {
        offset
    };
    let blank = text[probe..]
        .chars()
        .next()
        .is_some_and(char::is_whitespace);
    let same = |c: char| c.is_whitespace() == blank;
    let start = text[..probe]
        .char_indices()
        .rev()
        .find(|&(_, c)| !same(c))
        .map_or(0, |(index, c)| index + c.len_utf8());
    let end = text[probe..]
        .char_indices()
        .find(|&(_, c)| !same(c))
        .map_or(text.len(), |(index, _)| probe + index);
    start..end
}

impl Render for Console {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let engine = self.engine.read(cx);
        let count = engine.lines().len();
        let seen = engine.evicted() + count;
        // Not while a drag is selecting: the rows would move under it.
        if self.follow && !self.dragging && seen != self.seen && count > 0 {
            self.scroll
                .scroll_to_item(count - 1, ScrollStrategy::Bottom);
            self.seen = seen;
        }
        let selection = self.selection();
        let has_selection = selection.is_some();
        let list = uniform_list(
            "console",
            count,
            cx.processor(move |this, range: Range<usize>, _window, cx| {
                let console = cx.entity();
                let engine = this.engine.read(cx);
                let evicted = engine.evicted();
                let visible = range.clone();
                range
                    .filter_map(|index| {
                        let line = engine.lines().get(index)?;
                        let number = evicted + index;
                        let color = match line.level {
                            Level::Info => theme::ink_body(),
                            Level::Debug => theme::ink_muted(),
                            Level::Warn => theme::amber(),
                            Level::Error => theme::red(),
                            Level::Gui => theme::link(),
                        };
                        let selected = selection.and_then(|(start, end)| {
                            if number < start.line || number > end.line {
                                return None;
                            }
                            let len = line.text.len();
                            let from = if number == start.line {
                                start.offset.min(len)
                            } else {
                                0
                            };
                            let to = if number == end.line {
                                end.offset.min(len)
                            } else {
                                len
                            };
                            Some(Selected {
                                range: from..to.max(from),
                                newline: number < end.line,
                            })
                        });
                        Some(row(LineText {
                            console: console.clone(),
                            number,
                            text: line.text.clone(),
                            color: color.into(),
                            selected,
                            first: index == visible.start,
                            last: index + 1 == visible.end,
                        }))
                    })
                    .collect::<Vec<_>>()
            }),
        )
        .track_scroll(&self.scroll)
        .size_full()
        .font_family(theme::mono())
        .text_size(px(theme::TEXT_XS));
        let list = div()
            .relative()
            .flex_1()
            .min_h_0()
            .child(list)
            .child(scrollbar::overlay(
                &self.scroll.0.borrow().base_handle,
                &self.drag,
            ));

        div()
            .key_context(CONTEXT)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(Self::copy))
            .on_action(cx.listener(Self::select_all))
            .size_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap_4()
                    .px(px(20.))
                    .py(px(12.))
                    .border_b_1()
                    .border_color(theme::hairline_soft())
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(widgets::title("Server output"))
                            .child(
                                div()
                                    .text_size(px(theme::TEXT_SM))
                                    .text_color(theme::ink_muted())
                                    .child(format!(
                                        "{count} {}",
                                        if count == 1 { "line" } else { "lines" }
                                    )),
                            ),
                    )
                    .child(div().flex_1())
                    .child(
                        widgets::toggle("follow", self.follow, "Follow output").on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.follow = !this.follow;
                                this.seen = 0;
                                cx.notify();
                            }),
                        ),
                    )
                    .child(
                        widgets::button(
                            "copy-log",
                            if has_selection {
                                "Copy selection"
                            } else {
                                "Copy all"
                            },
                            Tone::Secondary,
                            count > 0,
                        )
                        .on_click(cx.listener(
                            |this, _: &ClickEvent, _, cx| {
                                let text = this
                                    .selected_text(cx)
                                    .unwrap_or_else(|| this.engine.read(cx).log_text());
                                cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
                            },
                        )),
                    )
                    .child(
                        widgets::button("clear-log", "Clear", Tone::Secondary, count > 0)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.clear(cx))),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .py_2()
                    .bg(theme::sunken())
                    .when(count == 0, |area| {
                        area.child(
                            div()
                                .px(px(20.))
                                .py_4()
                                .text_size(px(theme::TEXT_SM))
                                .text_color(theme::ink_muted())
                                .child("The server's output appears here once it starts."),
                        )
                    })
                    .when(count > 0, |area| area.child(list)),
            )
    }
}

/// One row of the list: the line's number, then its text over the rest of
/// the list's width.
fn row(text: LineText) -> gpui::Div {
    // The list lays a row out as a root, and a flex root is as wide as its
    // content: the text asks for no width of its own, so without the list's
    // width the row ends at its number.
    div()
        .flex()
        .w_full()
        .gap_4()
        .px(px(20.))
        .h(px(ROW_HEIGHT))
        .child(
            div()
                .w(px(52.))
                .flex_none()
                .text_color(theme::ink_faint())
                .child(format!("{:>6}", text.number + 1)),
        )
        .child(text)
}

/// The part of one line inside the selection.
#[derive(Clone)]
struct Selected {
    range: Range<usize>,
    /// The selection continues onto the next line.
    newline: bool,
}

/// One line's text: shaped, painted with its share of the selection, and
/// taking the mouse for selecting.
struct LineText {
    console: Entity<Console>,
    number: usize,
    text: SharedString,
    color: Hsla,
    selected: Option<Selected>,
    /// The first and last rows in view, which also take a drag that leaves
    /// the list above or below.
    first: bool,
    last: bool,
}

#[cfg(test)]
thread_local! {
    /// Where the last line's text was laid out.
    static TEXT_BOUNDS: std::cell::Cell<Option<Bounds<Pixels>>> =
        const { std::cell::Cell::new(None) };
}

impl Element for LineText {
    type RequestLayoutState = ();
    type PrepaintState = (ShapedLine, Hitbox);

    fn id(&self) -> Option<gpui::ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style {
            flex_grow: 1.,
            ..Style::default()
        };
        style.min_size.width = px(0.).into();
        style.size.height = relative(1.).into();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        _cx: &mut App,
    ) -> Self::PrepaintState {
        #[cfg(test)]
        TEXT_BOUNDS.set(Some(bounds));
        let style = window.text_style();
        let run = TextRun {
            len: self.text.len(),
            font: style.font(),
            color: self.color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let font_size = style.font_size.to_pixels(window.rem_size());
        let line = window
            .text_system()
            .shape_line(self.text.clone(), font_size, &[run], None);
        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);
        (line, hitbox)
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        (line, hitbox): &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        window.set_cursor_style(CursorStyle::IBeam, hitbox);
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            if let Some(selected) = &self.selected {
                let from = bounds.left() + line.x_for_index(selected.range.start);
                let mut to = bounds.left() + line.x_for_index(selected.range.end);
                if selected.newline {
                    to += px(NEWLINE_WIDTH);
                }
                if to > from {
                    window.paint_quad(fill(
                        Bounds::from_corners(point(from, bounds.top()), point(to, bounds.bottom())),
                        theme::selection(),
                    ));
                }
            }
            let _ = line.paint(
                bounds.origin,
                bounds.size.height,
                gpui::TextAlign::Left,
                None,
                window,
                cx,
            );
        });

        // Where in this line a pointer at `x` falls.
        let offset_at = {
            let line = line.clone();
            move |x: Pixels| line.closest_index_for_x(x - bounds.left())
        };
        let len = self.text.len();
        let number = self.number;
        let (first, last) = (self.first, self.last);

        let console = self.console.clone();
        let hitbox = hitbox.clone();
        let offset = offset_at.clone();
        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, cx| {
            if !phase.bubble() || event.button != MouseButton::Left || !hitbox.is_hovered(window) {
                return;
            }
            let focus = console.read(cx).focus_handle.clone();
            window.focus(&focus, cx);
            let spot = Spot {
                line: number,
                offset: offset(event.position.x),
            };
            console.update(cx, |console, cx| console.press(spot, event, cx));
            cx.stop_propagation();
        });

        let console = self.console.clone();
        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _window, cx| {
            if !phase.bubble() || event.pressed_button != Some(MouseButton::Left) {
                return;
            }
            let y = event.position.y;
            let spot = if y >= bounds.top() && y < bounds.bottom() {
                offset_at(event.position.x)
            } else if first && y < bounds.top() {
                0
            } else if last && y >= bounds.bottom() {
                len
            } else {
                return;
            };
            if !console.read(cx).dragging {
                return;
            }
            console.update(cx, |console, cx| {
                console.drag_to(
                    Spot {
                        line: number,
                        offset: spot,
                    },
                    cx,
                )
            });
        });

        let console = self.console.clone();
        window.on_mouse_event(move |event: &MouseUpEvent, phase, _window, cx| {
            if phase.bubble() && event.button == MouseButton::Left && console.read(cx).dragging {
                console.update(cx, |console, cx| console.release(cx));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(texts: &[&str]) -> VecDeque<LogLine> {
        texts
            .iter()
            .map(|text| LogLine {
                text: SharedString::from(text.to_string()),
                level: Level::Info,
            })
            .collect()
    }

    fn spot(line: usize, offset: usize) -> Spot {
        Spot { line, offset }
    }

    /// A row is laid out by the list as a root with the list's width to
    /// fill. Shown only its number, the text clipped to no width, is what
    /// a row as wide as its content looks like.
    #[test]
    fn a_rows_text_takes_the_width_its_number_leaves() {
        use gpui::{AvailableSpace, TestAppContext, VisualTestContext, size};
        let mut cx = TestAppContext::single();
        let engine = cx.new(Engine::new);
        let window = cx.add_window(|_, cx| Console::new(engine, true, cx));
        let console = window.root(&mut cx).expect("the window's view");
        let mut cx = VisualTestContext::from_window(window.into(), &cx);
        TEXT_BOUNDS.set(None);
        cx.draw(
            point(px(0.), px(0.)),
            size(
                AvailableSpace::Definite(px(800.)),
                AvailableSpace::Definite(px(ROW_HEIGHT)),
            ),
            |_, _| {
                row(LineText {
                    console,
                    number: 0,
                    text: "loading the model".into(),
                    color: theme::ink_body().into(),
                    selected: None,
                    first: true,
                    last: true,
                })
            },
        );
        let bounds = TEXT_BOUNDS.take().expect("the text was laid out");
        // 800 less the row's padding, the number's column and the gap.
        assert_eq!(bounds.size.width, px(800. - 40. - 52. - 16.));
        assert_eq!(bounds.size.height, px(ROW_HEIGHT));
    }

    #[test]
    fn a_selection_spans_lines_from_character_to_character() {
        let log = lines(&["alpha beta", "gamma", "delta epsilon"]);
        assert_eq!(selected_text(&log, 0, spot(0, 6), spot(0, 10)), "beta");
        assert_eq!(
            selected_text(&log, 0, spot(0, 6), spot(2, 5)),
            "beta\ngamma\ndelta"
        );
        // Offsets past the end are clamped; a line break is part of it.
        assert_eq!(selected_text(&log, 0, spot(1, 0), spot(1, 99)), "gamma");
        assert_eq!(selected_text(&log, 0, spot(1, 5), spot(2, 0)), "\n");
    }

    #[test]
    fn lines_dropped_from_the_front_are_skipped() {
        // Lines 0 and 1 were evicted; the log now holds lines 2..5.
        let log = lines(&["two", "three", "four"]);
        assert_eq!(selected_text(&log, 2, spot(0, 1), spot(3, 3)), "two\nthr");
    }

    #[test]
    fn offsets_inside_a_character_move_to_its_start() {
        let log = lines(&["a → b"]);
        // The arrow is bytes 2..5; 3 and 4 are inside it.
        assert_eq!(selected_text(&log, 0, spot(0, 3), spot(0, 99)), "→ b");
    }

    #[test]
    fn a_double_click_takes_the_run_of_non_blank_characters() {
        let text = "loading    E:\\models\\a.gguf done";
        let path = text.find('E').unwrap();
        assert_eq!(&text[word_at(text, path + 4)], "E:\\models\\a.gguf");
        assert_eq!(&text[word_at(text, 8)], "    ");
        assert_eq!(&text[word_at(text, 0)], "loading");
        assert_eq!(&text[word_at(text, text.len())], "done");
        assert_eq!(word_at("", 0), 0..0);
    }
}
