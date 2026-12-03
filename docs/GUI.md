# The desktop GUI

`llmcuda-gui` launches the server, shows its console, and monitors the GPUs it
runs on. It is drawn with [GPUI](https://github.com/zed-industries/zed/tree/main/crates/gpui),
Zed's GPU-rendered UI framework, taken from Zed's repository at a pinned
revision because the crates.io release trails it.

```sh
cargo build --release -p llmcuda-gui -p llmcuda-server       # CUDA host
cargo build --release -p llmcuda-gui -p llmcuda-server-hip   # AMD host (inkling2_loop only)
./target/release/llmcuda-gui
```

The crate is outside `default-members`, like the HIP packages: a bare
`cargo build` or `cargo test` does not compile GPUI. Its prerequisites are
GPUI's: on Windows, the Windows SDK (a release build compiles its shaders with
`fxc.exe`); on Linux, the X11 and Wayland development headers.

## The server runs as a child process

The GUI does not link the engine. It runs the `llmcuda` (or `llmcuda-hip`)
binary that sits beside it, with the arguments the form produces, and reads
both of its output streams. That was chosen over building the engine into the
GUI's executable for these reasons:

- **A failure stays in the server.** Preflight refusals, driver faults and
  panics end the server process with its log on screen; the GUI survives them
  and can start it again.
- **Stopping frees everything.** The engine has no in-process shutdown that
  returns its VRAM and pinned host memory; ending the process does.
- **Both backends from one GUI.** The HIP server is a separate package because
  a Cargo feature cannot rename a dependency (see AGENTS.md). Linking would
  mean two GUI builds; launching means one GUI that runs either binary.
- **The console is the real console.** What the GUI shows is exactly what
  `llmcuda` prints in a terminal, through `llmcuda_log`'s own formatting.

What linking would have bought — the form can never disagree with the server
about its flags — is kept another way: the server's command line lives in its
library (`llmcuda_server::cli`, feature `cli`), and the GUI builds its form
from that definition. Every flag, default, choice, help text and environment
variable comes from the server's own `clap` definition; a flag added to the
server shows up in the GUI on the next build, in the "Other" section until
`schema.rs` places it. Before a launch the command line is checked by the
server's own parser.

The child is tied to the GUI's lifetime: on Windows it runs in a job object
that is killed when the GUI exits, however it exits; on Linux it receives
`SIGTERM` when its parent dies.

## Pages

- **Launch** — which binary (Auto, CUDA, HIP, or a custom path), the working
  directory relative paths resolve against, `--log-level`, then every server
  flag grouped as Model, Vision, Speculative decoding, Server, Context/cache
  and Generation defaults. Speculative settings show only for the chosen
  `--spec-type`. Model, projector and drafter paths are opened and described
  under the field (architecture, size, layers, an MTP head). The command line
  the launch will run is shown at the top, or the parser's objection to it.
- **Models** — scans a folder (four levels deep) for `.gguf` files and says
  what each one is from its own `general.architecture`: a model the engine
  serves, an unsupported model, a vision projector (`clip`) for `--mmproj`, or
  a DFlash/DSpark drafter for `--spec-dflash`. "Use" puts the path in the
  right field, and for a drafter also selects `--spec-type spec-dflash`.
- **Console** — the server's output, colour-coded by level, with the GUI's
  own lines (the command, the exit status) in blue. Keeps the last 100,000
  lines. Text selects as in a terminal: drag across lines, double-click for
  a run of non-blank characters (a path, a URL), triple-click for a line,
  shift-click to extend; Ctrl+C (⌘C) copies and Ctrl+A (⌘A) selects
  everything kept. Line numbers are left out of a selection. Following
  pauses while a drag is in progress.
- **Monitor** — per GPU: utilisation and memory with two minutes of history,
  and where the source has them, temperature, power, clocks, fan, and the
  memory the engine process holds. For the engine: status, PID, uptime,
  resident host memory, CPU, `/health` latency, and the served model and
  modalities from `/v1/models`. Host memory, since `--cache-ram` pins it.

A status bar shows every GPU's utilisation and memory on every page.

## Where the GPU numbers come from

| Platform | GPUs | Source | Has |
| --- | --- | --- | --- |
| any | NVIDIA | NVML, loaded from the driver at run time | utilisation, memory, temperature, power, clocks, fan, engine's memory (not under Windows' WDDM) |
| Windows | others | The `GPU Engine` / `GPU Adapter Memory` / `GPU Process Memory` performance counters, matched to DXGI adapters by LUID | utilisation (as Task Manager computes it), memory, engine's memory |
| Linux | AMD | amdgpu sysfs and hwmon | utilisation, memory, temperature, power |

A value a source does not have is shown as missing, not as zero.

## Environment and secrets

- `LLMCUDA_*` variables in the GUI's own environment are **not** passed to the
  server, nor is `RUST_LOG`: the form is the whole configuration, and a stray
  variable would otherwise change a launch invisibly.
- `--api-key` is passed as `LLMCUDA_API_KEY` rather than on the command line,
  for the reason CLI.md gives, and is never written to the settings file.

## The tray

Closing the window hides it to the notification area while the server keeps
running ("Close to tray" in the sidebar turns that off); "Hide to tray" in
the header does it on demand. The tray menu shows the window, starts or
stops the server, and quits. Quitting stops the server.

On Linux the icon is a StatusNotifierItem: KDE and most other desktops show
it; GNOME needs the AppIndicator extension. Without the `tray` feature
(`--no-default-features`) closing the window quits.

## Settings

The form, the chosen binary, the model folder and the window preferences are
saved as JSON to `%APPDATA%\llmcuda\gui.json` on Windows,
`~/Library/Application Support/llmcuda/gui.json` on macOS, and
`$XDG_CONFIG_HOME/llmcuda/gui.json` (or `~/.config/…`) on Linux.

## What has been verified

On Windows 11 with a Radeon RX 9070, in a release build: the window renders;
the form lists the server's flags and resolves `llmcuda-hip.exe` under Auto;
the Models page classified a real model folder (two `inkling2_loop` models, a
`clip` projector, a DSpark drafter); a launch ran `llmcuda-hip.exe` with the
chosen model, streamed its preflight to the Console, and reported its exit
(the preflight refused the default 393,216-token context as not fitting in
16 GiB). GPU utilisation and memory from the Windows counters appear in the
status bar.

Since then the form has been filled in by hand and a launch has reached
serving, with status, PID, uptime and the model name from `/v1/models` in
the header. Not yet exercised: the Monitor page, selecting in the Console, hiding to and
restoring from the tray. The Linux and macOS paths (amdgpu sysfs, the SNI
tray, `PR_SET_PDEATHSIG`) are selected by `cfg` and have not been compiled
or run; NVML has not been run against a live NVIDIA driver.
