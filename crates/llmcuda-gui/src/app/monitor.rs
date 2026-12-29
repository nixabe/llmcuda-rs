//! The monitor page.

use gpui::prelude::*;
use gpui::{AnyElement, App, Context, Div, div, px};

use super::parts::{fact, gib, panel, status_color};
use super::workspace::Workspace;
use crate::monitor::GpuSample;
use crate::{engine, monitor, theme, widgets};

impl Workspace {
    /// One GPU as a card: what it is, then its utilisation and memory side
    /// by side, then the smaller facts.
    fn render_gpu(&self, index: usize, gpu: &GpuSample, cx: &App) -> Div {
        let monitor = self.monitor.read(cx);
        let history = monitor.history(index);
        let util = gpu.util.unwrap_or(0.0) / 100.0;
        let mem = gpu.mem_fraction();
        let mut facts: Vec<(&str, String)> = Vec::new();
        if let Some(t) = gpu.temp_c {
            facts.push(("Temperature", format!("{t} °C")));
        }
        if let Some(p) = gpu.power_w {
            facts.push((
                "Power",
                match gpu.power_limit_w {
                    Some(limit) => format!("{p:.0} W of {limit:.0} W"),
                    None => format!("{p:.0} W"),
                },
            ));
        }
        if let Some(c) = gpu.sm_clock_mhz {
            facts.push(("Core clock", format!("{c} MHz")));
        }
        if let Some(m) = gpu.mem_clock_mhz {
            facts.push(("Memory clock", format!("{m} MHz")));
        }
        if let Some(f) = gpu.fan_pct {
            facts.push(("Fan", format!("{f}%")));
        }
        if let Some(bytes) = gpu.engine_mem {
            facts.push(("Engine holds", format!("{:.2} GiB", gib(bytes))));
        }
        let header = div()
            .flex()
            .items_center()
            .gap_3()
            .px(px(24.))
            .pt(px(20.))
            .pb(px(16.))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(widgets::overline(format!("GPU {index}")))
                    .child(widgets::title(gpu.name.clone())),
            )
            .child(widgets::badge(gpu.source, theme::ink_muted()));
        let utilisation = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap_3()
            .child(widgets::stat(
                match gpu.util {
                    Some(u) => format!("{u:.0}%"),
                    None => "—".to_owned(),
                },
                "Utilisation",
            ))
            .child(widgets::sparkline(
                history.map(|h| &h.0),
                monitor::HISTORY,
                theme::load_color(util),
                64.,
            ));
        let memory = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap_3()
            .child(widgets::stat(
                match gpu.mem_used {
                    Some(used) => format!("{:.2} GiB", gib(used)),
                    None => "—".to_owned(),
                },
                match gpu.mem_total {
                    Some(total) => format!(
                        "Memory, of {:.2} GiB ({:.0}%)",
                        gib(total),
                        100.0 * mem.unwrap_or(0.0)
                    ),
                    None => "Memory".to_owned(),
                },
            ))
            .child(widgets::sparkline(
                history.map(|h| &h.1),
                monitor::HISTORY,
                theme::load_color(mem.unwrap_or(0.0)),
                64.,
            ));
        widgets::card()
            .child(header)
            .child(
                widgets::row()
                    .gap(px(32.))
                    .pb(px(20.))
                    .child(utilisation)
                    .child(memory),
            )
            .when(!facts.is_empty(), |card| {
                card.child(
                    widgets::row()
                        .flex_wrap()
                        .gap_x(px(36.))
                        .gap_y(px(12.))
                        .bg(theme::sunken())
                        .children(facts.into_iter().map(|(label, value)| fact(label, value))),
                )
            })
    }

    pub(super) fn render_monitor(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let snapshot = self.monitor.read(cx).latest().clone();
        let sampled = self.monitor.read(cx).has_sampled();
        let mut items: Vec<AnyElement> = Vec::new();
        let engine = self.engine.read(cx);
        let status = engine.status().clone();

        // The headline numbers, each in a small card.
        let host = &snapshot.host;
        let memory = host.memory;
        let host_fraction = memory.map(|m| m.used() as f32 / m.total.max(1) as f32);
        let mut stats = vec![widgets::stat(status.label(), "Server")];
        for (i, gpu) in snapshot.gpus.iter().enumerate() {
            stats.push(widgets::stat(
                match gpu.util {
                    Some(u) => format!("{u:.0}%"),
                    None => "—".to_owned(),
                },
                format!("GPU {i} busy"),
            ));
        }
        stats.push(widgets::stat(
            match host_fraction {
                Some(used) => format!("{:.0}%", 100.0 * used),
                None => "—".to_owned(),
            },
            "Host memory",
        ));
        if let Some(endpoint) = &snapshot.endpoint {
            stats.push(widgets::stat(
                match &endpoint.health {
                    Ok(latency) => format!("{:.0} ms", latency.as_secs_f64() * 1000.0),
                    Err(_) => "—".to_owned(),
                },
                "Health check",
            ));
        }
        items.push(
            div()
                .flex()
                .gap_4()
                .children(stats.into_iter().map(|stat| {
                    widgets::card()
                        .flex_1()
                        .min_w_0()
                        .px(px(20.))
                        .py(px(16.))
                        .child(stat)
                }))
                .into_any_element(),
        );

        for (i, gpu) in snapshot.gpus.iter().enumerate() {
            items.push(self.render_gpu(i, gpu, cx).into_any_element());
        }
        if snapshot.gpus.is_empty() {
            items.push(
                widgets::card()
                    .child(
                        div()
                            .flex()
                            .justify_center()
                            .py(px(28.))
                            .child(widgets::muted(if sampled {
                                "No GPU reported by any source."
                            } else {
                                "Sampling…"
                            })),
                    )
                    .into_any_element(),
            );
        }

        let mut engine_rows = div().flex().flex_col().child(widgets::kv(
            "Status",
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(status_color(&status)))
                .child(status.label()),
        ));
        if let Some(launch) = engine.launch() {
            engine_rows = engine_rows.child(widgets::kv(
                "Binary",
                div()
                    .truncate()
                    .font_family(theme::mono())
                    .text_size(px(theme::TEXT_XS))
                    .child(launch.binary.to_string_lossy().into_owned()),
            ));
        }
        if let Some(pid) = engine.pid() {
            engine_rows = engine_rows.child(widgets::kv("Process", format!("pid {pid}")));
        }
        if let Some(uptime) = engine.uptime() {
            engine_rows = engine_rows.child(widgets::kv("Uptime", engine::format_duration(uptime)));
        }
        if let Some(process) = &snapshot.process {
            engine_rows = engine_rows
                .child(widgets::kv(
                    "Host memory",
                    format!("{:.2} GiB resident", gib(process.rss)),
                ))
                .child(widgets::kv(
                    "CPU",
                    match process.cpu {
                        Some(cpu) => {
                            format!("{cpu:.0}% of one core ({} cores)", snapshot.host.cpus)
                        }
                        None => "—".to_owned(),
                    },
                ));
        }
        if let Some(endpoint) = &snapshot.endpoint {
            engine_rows = engine_rows
                .child(widgets::kv(
                    "Endpoint",
                    div().text_color(theme::link()).child(endpoint.url.clone()),
                ))
                .child(widgets::kv(
                    "Health",
                    match &endpoint.health {
                        Ok(latency) => div()
                            .text_color(theme::success())
                            .child(format!("ok in {:.1} ms", latency.as_secs_f64() * 1000.0)),
                        Err(error) => div()
                            .text_color(theme::ink_muted())
                            .child(format!("not answering ({error})")),
                    },
                ));
            if let Some(model) = &endpoint.model {
                engine_rows = engine_rows
                    .child(widgets::kv("Serving", model.id.clone()))
                    .child(widgets::kv(
                        "Modalities",
                        format!("{} → {}", model.input.join(", "), model.output.join(", ")),
                    ));
            }
        }

        let host_body = div()
            .flex()
            .flex_col()
            .gap_3()
            .pt(px(12.))
            .child(widgets::stat(
                match memory {
                    Some(memory) => format!("{:.1} GiB", gib(memory.used())),
                    None => "—".to_owned(),
                },
                match memory {
                    Some(memory) => format!("In use, of {:.1} GiB", gib(memory.total)),
                    None => "In use".to_owned(),
                },
            ))
            .child(widgets::meter(
                host_fraction.unwrap_or(0.0),
                theme::load_color(host_fraction.unwrap_or(0.0)),
            ))
            .child(widgets::muted(
                "The prefix cache's snapshots are pinned host memory: --cache-ram, by default \
                 a quarter of what is available at startup.",
            ));
        items.push(
            div()
                .flex()
                .items_start()
                .gap_4()
                .child(div().flex_1().min_w_0().child(panel("Engine", engine_rows)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(panel("Host memory", host_body)),
                )
                .into_any_element(),
        );

        let mut note = "Sampled every second, two minutes kept. A value a source does not \
                        report is shown as —, not as zero."
            .to_owned();
        if !snapshot.gpu_errors.is_empty() {
            note = format!(
                "{note} Unavailable sources: {}.",
                snapshot.gpu_errors.join("; ")
            );
        }
        items.push(
            div()
                .px(px(4.))
                .child(widgets::muted(note))
                .into_any_element(),
        );

        widgets::scroll_page(
            "monitor-page",
            &self.monitor_scroll,
            &self.drag,
            theme::CONTENT_WIDTH,
            0.,
            items,
        )
        .into_any_element()
    }
}
