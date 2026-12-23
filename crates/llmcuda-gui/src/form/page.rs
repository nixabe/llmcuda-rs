//! The page: its cards, in order.

use gpui::prelude::*;
use gpui::{AnyElement, ClickEvent, Context, Div, Window, div, px};

use super::labels::{collapsible_header, element_id};
use super::state::LaunchForm;
use crate::schema::Section;
use crate::{theme, widgets};

/// Where a card sits on the page, for the page's own navigation.
pub(super) struct Anchor {
    pub(super) title: &'static str,
    item: usize,
}

impl LaunchForm {
    fn render_section(
        &self,
        section: Section,
        spec_type: &str,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        let target = self.target();
        let rows: Vec<Div> = self
            .fields
            .iter()
            .filter(|s| s.field.section == section && s.field.applies(spec_type))
            .map(|state| match state.field.incompatible(&target) {
                Some(why) => self.render_incompatible(state, why, cx),
                None => self.render_field(state, &target, cx),
            })
            .collect();
        if rows.is_empty() {
            return None;
        }
        Some(
            widgets::card()
                .child(widgets::card_header(section.title(), section.description()))
                .children(rows)
                .when(
                    section == Section::Speculative && spec_type == "none",
                    |card| {
                        card.child(widgets::card_footer(
                            "Choose a decoder to see its settings. draft-mtp needs a GGUF with \
                             a complete MTP head; spec-dflash needs a drafter file.",
                        ))
                    },
                ),
        )
    }

    /// The card that opens and closes the advanced settings.
    fn render_disclosure(&self, spec_type: &str, cx: &mut Context<Self>) -> Div {
        let changed = self.advanced_changes(spec_type, cx);
        widgets::card().child(
            collapsible_header(
                "advanced-toggle",
                "Advanced settings",
                (changed > 0)
                    .then(|| widgets::badge(format!("{changed} changed"), theme::accent())),
                "Memory and scheduling, drafter tuning, prompt templates, integrations, the \
                 engine binary and logging. The defaults suit most launches.",
                self.show_advanced,
            )
            .on_click(cx.listener(|form, _: &ClickEvent, _, cx| {
                form.show_advanced = !form.show_advanced;
                cx.notify();
            })),
        )
    }

    /// The page's own navigation, left of the cards: one link a card,
    /// the one in view marked.
    fn render_contents(&self, anchors: &[Anchor], cx: &mut Context<Self>) -> Div {
        let top = self.scroll.top_item();
        let current = anchors
            .iter()
            .rposition(|anchor| anchor.item <= top)
            .unwrap_or(0);
        div()
            .w(px(CONTENTS_WIDTH))
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(widgets::overline("On this page").pb(px(8.)).pl(px(12.)))
            .children(anchors.iter().enumerate().map(|(index, anchor)| {
                let item = anchor.item;
                let selected = index == current;
                div()
                    .id(element_id(&["contents", anchor.title]))
                    .flex()
                    .items_center()
                    .h(px(32.))
                    .px(px(12.))
                    .rounded(px(theme::CONTROL_RADIUS))
                    .cursor_pointer()
                    .text_size(px(theme::TEXT_MD))
                    .when(selected, |link| {
                        link.bg(theme::control())
                            .text_color(theme::ink())
                            .font_weight(theme::WEIGHT_LABEL)
                    })
                    .when(!selected, |link| {
                        link.text_color(theme::ink_muted())
                            .hover(|style| style.text_color(theme::ink()))
                    })
                    .child(anchor.title)
                    .on_click(cx.listener(move |form, _: &ClickEvent, _, cx| {
                        form.scroll.scroll_to_top_of_item(item);
                        cx.notify();
                    }))
            }))
    }
}

/// Width of the page's own navigation, and the room left for it.
const CONTENTS_WIDTH: f32 = 180.;

const CONTENTS_GUTTER: f32 = 220.;

/// Width of the cards.
const PAGE_WIDTH: f32 = 780.;

impl Render for LaunchForm {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let spec_type = self.spec_type(cx);
        let mut items: Vec<AnyElement> = Vec::new();
        let mut anchors = Vec::new();
        if let Some(notice) = self.notice.clone() {
            items.push(widgets::callout(format!("Cannot start: {notice}")).into_any_element());
        }
        anchors.push(Anchor {
            title: "Profile",
            item: items.len(),
        });
        items.push(self.render_profiles(cx).into_any_element());
        anchors.push(Anchor {
            title: "Command line",
            item: items.len(),
        });
        items.push(self.render_command(cx).into_any_element());
        for section in Section::ESSENTIAL {
            if let Some(card) = self.render_section(section, &spec_type, cx) {
                anchors.push(Anchor {
                    title: section.title(),
                    item: items.len(),
                });
                items.push(card.into_any_element());
            }
        }
        anchors.push(Anchor {
            title: "Advanced settings",
            item: items.len(),
        });
        items.push(self.render_disclosure(&spec_type, cx).into_any_element());
        if self.show_advanced {
            for section in Section::ADVANCED {
                if let Some(card) = self.render_section(section, &spec_type, cx) {
                    items.push(card.into_any_element());
                }
            }
            items.push(self.render_runtime(cx).into_any_element());
        }
        let contents = self.render_contents(&anchors, cx);
        div()
            .relative()
            .size_full()
            .child(widgets::scroll_page(
                "launch-page",
                &self.scroll,
                &self.drag,
                PAGE_WIDTH,
                CONTENTS_GUTTER,
                items,
            ))
            // The navigation stays put while the cards scroll: it is laid
            // over the page, in the gutter the cards leave.
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .right_0()
                    .flex()
                    .justify_center()
                    .px(px(32.))
                    .pt(px(28.))
                    .child(
                        div()
                            .w_full()
                            .max_w(px(PAGE_WIDTH + CONTENTS_GUTTER))
                            .child(contents),
                    ),
            )
    }
}
