//! A vertical scrollbar for a scrolling element, which GPUI does not draw
//! itself: a thumb sized by how much of the content is in view, that can be
//! dragged, and a track that pages to where it is clicked.
//!
//! It reads the [`ScrollHandle`] the scrolling element tracks while it is
//! painted, so it follows wheel scrolling on the same frame. Place it after
//! that element, in a parent the bar is laid over (see [`overlay`]).

use gpui::{
    App, Bounds, CursorStyle, Element, GlobalElementId, Hitbox, HitboxBehavior, InspectorElementId,
    IntoElement, LayoutId, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels,
    ScrollHandle, Style, Window, div, fill, point, prelude::*, px, relative, size,
};
use std::cell::Cell;
use std::rc::Rc;

use crate::theme;

/// Width of the strip the bar takes at the right edge.
const TRACK_WIDTH: f32 = 12.;
/// Shortest the thumb gets, so it stays easy to grab.
const MIN_THUMB: f32 = 28.;

/// Where in the thumb a drag took hold of it; kept by the bar's owner so a
/// drag survives re-rendering.
#[derive(Clone, Default)]
pub struct Drag(Rc<Cell<Option<Pixels>>>);

/// The bar laid over the right edge of its parent, which must be
/// `relative()` and hold the scrolling element.
pub fn overlay(handle: &ScrollHandle, drag: &Drag) -> impl IntoElement {
    div()
        .absolute()
        .top_0()
        .right_0()
        .bottom_0()
        .w(px(TRACK_WIDTH))
        .child(Scrollbar {
            handle: handle.clone(),
            drag: drag.clone(),
        })
}

struct Scrollbar {
    handle: ScrollHandle,
    drag: Drag,
}

/// The thumb's place in the track, from the handle's last layout.
struct Geometry {
    track: Bounds<Pixels>,
    thumb: Bounds<Pixels>,
    /// How far the content scrolls.
    max: Pixels,
}

impl Scrollbar {
    fn geometry(&self, track: Bounds<Pixels>) -> Option<Geometry> {
        let max = self.handle.max_offset().y;
        let viewport = self.handle.bounds().size.height;
        if max <= px(0.) || viewport <= px(0.) {
            return None;
        }
        let content = viewport + max;
        let length = (track.size.height * (viewport / content)).max(px(MIN_THUMB));
        let travel = track.size.height - length;
        let scrolled = (-self.handle.offset().y).clamp(px(0.), max);
        let top = track.top() + travel * (scrolled / max);
        Some(Geometry {
            track,
            thumb: Bounds::new(point(track.left(), top), size(track.size.width, length)),
            max,
        })
    }
}

/// Scroll so the thumb's top sits at `thumb_top`.
fn scroll_to(handle: &ScrollHandle, geometry: &Geometry, thumb_top: Pixels) {
    let travel = geometry.track.size.height - geometry.thumb.size.height;
    if travel <= px(0.) {
        return;
    }
    let fraction = ((thumb_top - geometry.track.top()) / travel).clamp(0., 1.);
    let offset = handle.offset();
    handle.set_offset(point(offset.x, -(geometry.max * fraction)));
}

impl Element for Scrollbar {
    type RequestLayoutState = ();
    type PrepaintState = Option<(Geometry, Hitbox)>;

    fn id(&self) -> Option<gpui::ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.size.width = relative(1.).into();
        style.size.height = relative(1.).into();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        _cx: &mut App,
    ) -> Self::PrepaintState {
        let geometry = self.geometry(bounds)?;
        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::BlockMouse);
        Some((geometry, hitbox))
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        state: &mut Self::PrepaintState,
        window: &mut Window,
        _cx: &mut App,
    ) {
        let Some((geometry, hitbox)) = state.take() else {
            return;
        };
        let dragging = self.drag.0.get().is_some();
        let hovered = hitbox.is_hovered(window);
        window.set_cursor_style(CursorStyle::Arrow, &hitbox);

        // A slim thumb that widens under the pointer, inset from the edge.
        let width = if hovered || dragging { px(8.) } else { px(5.) };
        let thumb = Bounds::new(
            point(
                geometry.thumb.right() - width - px(2.),
                geometry.thumb.top() + px(2.),
            ),
            size(width, geometry.thumb.size.height - px(4.)),
        );
        let color = if hovered || dragging {
            theme::ink_faint()
        } else {
            theme::hairline_strong()
        };
        window.paint_quad(fill(thumb, color).corner_radii(width / 2.));

        let handle = self.handle.clone();
        let drag = self.drag.clone();
        let thumb_bounds = geometry.thumb;
        let track = geometry.track;
        let max = geometry.max;
        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, cx| {
            if !phase.bubble() || event.button != MouseButton::Left || !hitbox.is_hovered(window) {
                return;
            }
            let y = event.position.y;
            let grab = if thumb_bounds.contains(&event.position) {
                y - thumb_bounds.top()
            } else {
                // A click on the track brings the thumb's middle there.
                let grab = thumb_bounds.size.height / 2.;
                let geometry = Geometry {
                    track,
                    thumb: thumb_bounds,
                    max,
                };
                scroll_to(&handle, &geometry, y - grab);
                window.refresh();
                grab
            };
            drag.0.set(Some(grab));
            cx.stop_propagation();
        });

        let handle = self.handle.clone();
        let drag = self.drag.clone();
        window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, _cx| {
            if !phase.bubble() {
                return;
            }
            let Some(grab) = drag.0.get() else {
                return;
            };
            if event.pressed_button != Some(MouseButton::Left) {
                drag.0.set(None);
                window.refresh();
                return;
            }
            let geometry = Geometry {
                track,
                thumb: thumb_bounds,
                max,
            };
            scroll_to(&handle, &geometry, event.position.y - grab);
            window.refresh();
        });

        let drag = self.drag.clone();
        window.on_mouse_event(move |event: &MouseUpEvent, phase, window, _cx| {
            if phase.bubble() && event.button == MouseButton::Left && drag.0.get().is_some() {
                drag.0.set(None);
                window.refresh();
            }
        });
    }
}
