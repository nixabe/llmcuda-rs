//! A reply as the output items of a response, and the events that stream
//! them.

use serde_json::{Value, json};

use super::super::generate::Chunk;
use super::respond::Envelope;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Message,
}

/// Follows one reply. Whole responses and streamed ones are both made here,
/// so the items of the one are the items of the other, in the order the
/// model wrote them.
#[derive(Default)]
pub(super) struct Items {
    /// The finished items. The one being written has the next index.
    output: Vec<Value>,
    /// The item being written, and its text so far.
    open: Option<(Kind, String)>,
    calls: usize,
}

impl Items {
    /// Take the next piece of the reply. Returns the events it makes.
    pub(super) fn push(&mut self, envelope: &Envelope, chunk: Chunk) -> Vec<Value> {
        let mut events = Vec::new();
        let (kind, delta) = match chunk {
            Chunk::Reasoning(text) => (Kind::Reasoning, text),
            Chunk::Text(text) => (Kind::Message, text),
            Chunk::ToolCall(call) => {
                self.close(envelope, "completed", &mut events);
                // A call parses only once its block is complete, so its item
                // streams as one added/delta/done/done group.
                let at = self.output.len();
                let id = envelope.function_call_item_id(self.calls);
                let arguments = call.arguments_json();
                let item = envelope.function_call_item(self.calls, &call, "completed");
                events.extend([
                    json!({
                        "type": "response.output_item.added",
                        "output_index": at,
                        "item": envelope.function_call_item(self.calls, &call, "in_progress"),
                    }),
                    json!({
                        "type": "response.function_call_arguments.delta",
                        "item_id": id,
                        "output_index": at,
                        "delta": arguments,
                    }),
                    json!({
                        "type": "response.function_call_arguments.done",
                        "item_id": id,
                        "output_index": at,
                        "arguments": arguments,
                    }),
                    json!({
                        "type": "response.output_item.done",
                        "output_index": at,
                        "item": item,
                    }),
                ]);
                self.output.push(item);
                self.calls += 1;
                return events;
            }
        };
        if self.open.as_ref().is_none_or(|(open, _)| *open != kind) {
            self.close(envelope, "completed", &mut events);
            self.begin(envelope, kind, &mut events);
        }
        let (_, text) = self.open.as_mut().expect("one was just opened");
        text.push_str(&delta);
        let mut event = json!({
            "type": match kind {
                Kind::Reasoning => "response.reasoning_text.delta",
                Kind::Message => "response.output_text.delta",
            },
            "item_id": envelope.item_id(kind == Kind::Reasoning, self.output.len()),
            "output_index": self.output.len(),
            "content_index": 0,
            "delta": delta,
        });
        if kind == Kind::Message {
            event["logprobs"] = json!([]);
        }
        events.push(event);
        events
    }

    /// The reply is over; `cut` is whether that was before the model ended
    /// it, which the item it was writing then says.
    pub(super) fn finish(&mut self, envelope: &Envelope, cut: bool) -> Vec<Value> {
        let mut events = Vec::new();
        // A response has an item, whatever the model made of the prompt.
        if self.output.is_empty() && self.open.is_none() {
            self.begin(envelope, Kind::Message, &mut events);
        }
        let status = if cut { "incomplete" } else { "completed" };
        self.close(envelope, status, &mut events);
        events
    }

    pub(super) fn into_output(self) -> Vec<Value> {
        self.output
    }

    fn begin(&mut self, envelope: &Envelope, kind: Kind, events: &mut Vec<Value>) {
        let at = self.output.len();
        let (mut item, part) = match kind {
            Kind::Reasoning => (
                envelope.reasoning_item(at, "", "in_progress"),
                reasoning(""),
            ),
            Kind::Message => (envelope.message_item(at, "", "in_progress"), message("")),
        };
        item["content"] = json!([]);
        events.extend([
            json!({ "type": "response.output_item.added", "output_index": at, "item": item }),
            json!({
                "type": "response.content_part.added",
                "item_id": item["id"],
                "output_index": at,
                "content_index": 0,
                "part": part,
            }),
        ]);
        self.open = Some((kind, String::new()));
    }

    fn close(&mut self, envelope: &Envelope, status: &str, events: &mut Vec<Value>) {
        let Some((kind, text)) = self.open.take() else {
            return;
        };
        let at = self.output.len();
        let (item, part, done) = match kind {
            Kind::Reasoning => (
                envelope.reasoning_item(at, &text, status),
                reasoning(&text),
                "response.reasoning_text.done",
            ),
            Kind::Message => (
                envelope.message_item(at, &text, status),
                message(&text),
                "response.output_text.done",
            ),
        };
        let mut done = json!({
            "type": done,
            "item_id": item["id"],
            "output_index": at,
            "content_index": 0,
            "text": text,
        });
        if kind == Kind::Message {
            done["logprobs"] = json!([]);
        }
        events.extend([
            done,
            json!({
                "type": "response.content_part.done",
                "item_id": item["id"],
                "output_index": at,
                "content_index": 0,
                "part": part,
            }),
            json!({ "type": "response.output_item.done", "output_index": at, "item": item }),
        ]);
        self.output.push(item);
    }
}

/// The content of a reasoning item.
pub(super) fn reasoning(text: &str) -> Value {
    json!({ "type": "reasoning_text", "text": text })
}

/// The content of a message.
pub(super) fn message(text: &str) -> Value {
    json!({ "type": "output_text", "text": text, "annotations": [], "logprobs": [] })
}
