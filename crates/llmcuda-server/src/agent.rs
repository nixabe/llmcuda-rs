//! A bounded generate/call/resume loop, independent of CUDA and HTTP framing.
use crate::sandbox::{ToolCall, ToolOutput};
use llmcuda_mcp::{CancelToken, RegisteredTool, Session};
use serde::{Deserialize, Serialize};
use std::{future::Future, sync::Arc, time::Duration};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize, Default)]
pub struct ModelTurn {
    pub reasoning: String,
    pub text: String,
    pub calls: Vec<ToolCall>,
    pub input_tokens: usize,
    /// Those of them computed for an earlier request.
    pub cached_tokens: usize,
    pub output_tokens: u32,
    /// Those of them inside the reasoning.
    pub reasoning_tokens: usize,
    /// Only a normal end-of-turn permits executing the generated calls.
    pub complete: bool,
}
#[derive(Debug, Clone, Serialize)]
pub struct Step {
    pub turn: ModelTurn,
    pub results: Vec<ToolOutput>,
}
#[derive(Debug, Default, Serialize)]
pub struct RunResult {
    pub steps: Vec<Step>,
    pub stop_reason: &'static str,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: u32,
    pub reasoning_tokens: usize,
}
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    ModelTurn {
        iteration: usize,
        turn: ModelTurn,
    },
    ToolStarted {
        iteration: usize,
        index: usize,
        call: ToolCall,
    },
    ToolCompleted {
        iteration: usize,
        index: usize,
        result: ToolOutput,
    },
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub session_id: String,
    pub max_iterations: Option<u32>,
    pub timeout_ms: Option<u64>,
}
#[derive(Clone, Copy)]
pub struct Limits {
    pub max_iterations: u32,
    pub max_tokens: u32,
    pub timeout_ms: u64,
    pub max_output_bytes: usize,
    pub max_calls_per_turn: usize,
}
pub trait Model {
    fn generate(
        &mut self,
        history: &[Step],
        remaining_tokens: u32,
    ) -> impl Future<Output = Result<ModelTurn, String>> + Send;
}
pub trait Tools {
    fn definitions(&self) -> Vec<RegisteredTool>;
    fn call(
        &self,
        call: &ToolCall,
        cancel: &CancelToken,
    ) -> impl Future<Output = Result<ToolOutput, String>> + Send;
}
impl Tools for Arc<Session> {
    fn definitions(&self) -> Vec<RegisteredTool> {
        self.tools()
    }
    async fn call(&self, call: &ToolCall, cancel: &CancelToken) -> Result<ToolOutput, String> {
        Session::call(self, &call.name, call.arguments.clone(), cancel)
            .await
            .map(|result| ToolOutput::from_mcp(&result))
            .map_err(|e| e.to_string())
    }
}
async fn emit(events: &Option<mpsc::Sender<Event>>, event: Event) -> Result<(), String> {
    if let Some(events) = events {
        events
            .send(event)
            .await
            .map_err(|_| "agent stream disconnected")?;
    }
    Ok(())
}

/// Calls run serially within a stateful session. The registry bounds execution
/// across sessions. No inference future remains live while a tool executes.
pub async fn run<M: Model, T: Tools>(
    model: &mut M,
    tools: &T,
    limits: Limits,
    cancel: &CancelToken,
    events: Option<mpsc::Sender<Event>>,
) -> Result<RunResult, String> {
    if limits.max_iterations == 0 || limits.max_tokens == 0 || limits.timeout_ms == 0 {
        return Err("agent limits must be positive".into());
    }
    let work = async {
        let names: std::collections::HashSet<_> =
            tools.definitions().into_iter().map(|t| t.name).collect();
        let mut result = RunResult {
            stop_reason: "max_iterations",
            ..RunResult::default()
        };
        let mut output_bytes = 0;
        for iteration in 0..limits.max_iterations as usize {
            let remaining = limits.max_tokens.saturating_sub(result.output_tokens);
            if remaining == 0 {
                result.stop_reason = "max_output_tokens";
                break;
            }
            let turn = model.generate(&result.steps, remaining).await?;
            result.input_tokens = result.input_tokens.saturating_add(turn.input_tokens);
            result.output_tokens = result.output_tokens.saturating_add(turn.output_tokens);
            result.cached_tokens += turn.cached_tokens;
            result.reasoning_tokens += turn.reasoning_tokens;
            output_bytes += llmcuda_mcp::json_size(
                &turn,
                limits.max_output_bytes.saturating_sub(output_bytes),
                "agent turn",
            )
            .map_err(|e| e.to_string())?;
            emit(
                &events,
                Event::ModelTurn {
                    iteration,
                    turn: turn.clone(),
                },
            )
            .await?;
            let complete = turn.complete;
            let empty = turn.calls.is_empty();
            result.steps.push(Step {
                turn,
                results: Vec::new(),
            });
            if !complete || result.output_tokens > limits.max_tokens {
                result.stop_reason = "max_output_tokens";
                break;
            }
            if empty {
                result.stop_reason = "end_turn";
                break;
            }
            if result.output_tokens >= limits.max_tokens {
                result.stop_reason = "max_output_tokens";
                break;
            }
            if iteration + 1 == limits.max_iterations as usize {
                break;
            }
            let step = result.steps.last_mut().expect("turn just inserted");
            if step.turn.calls.len() > limits.max_calls_per_turn {
                return Err("too many tool calls in one turn".into());
            }
            // Validate the whole batch before any side effects occur.
            if step
                .turn
                .calls
                .iter()
                .any(|call| !names.contains(&call.name))
            {
                return Err("model returned a tool outside the session catalog".into());
            }
            for (index, call) in step.turn.calls.iter().enumerate() {
                emit(
                    &events,
                    Event::ToolStarted {
                        iteration,
                        index,
                        call: call.clone(),
                    },
                )
                .await?;
                let output = tools.call(call, cancel).await?;
                output_bytes += llmcuda_mcp::json_size(
                    &output,
                    limits.max_output_bytes.saturating_sub(output_bytes),
                    "agent tool result",
                )
                .map_err(|e| e.to_string())?;
                emit(
                    &events,
                    Event::ToolCompleted {
                        iteration,
                        index,
                        result: output.clone(),
                    },
                )
                .await?;
                step.results.push(output);
            }
            llmcuda_mcp::check_size(&result, limits.max_output_bytes, "agent transcript")
                .map_err(|e| e.to_string())?;
        }
        llmcuda_mcp::check_size(&result, limits.max_output_bytes, "agent transcript")
            .map_err(|e| e.to_string())?;
        Ok(result)
    };
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err("agent cancelled".into()),
        result = tokio::time::timeout(Duration::from_millis(limits.timeout_ms), work) => result.map_err(|_| "agent deadline exceeded; a tool may have executed".to_owned())?,
    }
}

#[cfg(test)]
mod tests;
