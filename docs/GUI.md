# The desktop GUI

`llmcuda-gui` launches the server, shows its console, and monitors the GPUs it
runs on. It is drawn with [GPUI](https://github.com/zed-industries/zed/tree/main/crates/gpui),
Zed's GPU-rendered UI framework, as published on crates.io (`gpui` and
`gpui_platform` 0.3.0).

```sh
cargo build --release -p llmcuda-gui
cargo build --release -p llmcuda-server
./target/release/llmcuda-gui
```

The crate is outside `default-members`: a bare
`cargo build` or `cargo test` does not compile GPUI. Its prerequisites are
GPUI's: on Windows, the Windows SDK (a release build compiles its shaders with
`fxc.exe`); on Linux, the X11 and Wayland development headers.

## The server runs as a child process

The GUI does not link the engine. It runs the `llmcuda` binary
that sits beside it, with the arguments the form produces, and reads
both of its output streams. That was chosen over building the engine into the
GUI's executable for these reasons:

- **A failure stays in the server.** Preflight refusals, driver faults and
  panics end the server process with its log on screen; the GUI survives them
  and can start it again.
- **Stopping frees everything.** The engine has no in-process shutdown that
  returns its VRAM and pinned host memory; ending the process does.
- **One GUI for every build of the server**, whichever backends it holds:
  what the GUI chooses is `--backend`.
- **The console is the real console.** What the GUI shows is exactly what
  `llmcuda` prints in a terminal, through `llmcuda_log`'s own formatting.

What linking would have bought — the form can never disagree with the server
about its flags — is kept another way: the server's command line lives in its
library (`llmcuda_server::cli`, feature `cli`), and the GUI builds its form
from that definition. Every flag, default, choice, help text and environment
variable comes from the server's own `clap` definition; a flag added to the
server shows up in the GUI on the next build, in the advanced "Other"
section until `schema.rs` places it. Before a launch the command line is checked by the
server's own parser.

The child is tied to the GUI's lifetime: on Windows it runs in a job object
that is killed when the GUI exits, however it exits; on Linux it receives
`SIGTERM` when its parent dies.

## The window

The window is laid out as a website rather than a desktop application. The
header is the site's navigation and also the title bar: the mark, the four
pages as links (the current one underlined), the server's state in a pill,
Start server — or Restart and Stop server while it runs — and a gear that
opens a menu. On Windows it also holds the minimise, maximise and close
buttons. There the system caption is hidden and the header answers the
system's hit test (GPUI's `WindowControlArea`), so dragging, snapping and
double-click to maximise are Windows' own. On macOS the traffic lights stay
and the header leaves room for them; on Linux the window manager keeps its
decorations and the header is the window's first row.

The look and the rules behind it (colours, type sizes, spacing, which
control to use when) are in
[crates/llmcuda-gui/STYLE.md](../crates/llmcuda-gui/STYLE.md).

The pages have no opening banner and no footer: each begins with its
content, rounded cards centred on a quiet background, and scrolls with a
scrollbar at the window's right edge that can be dragged or clicked (GPUI
draws none of its own; `scrollbar.rs` reads the page's scroll handle). The
Launch page keeps an "On this page" list of its cards at the left, which
marks the card in view and scrolls to one when clicked. Inside a card each
setting is a row: its name, flag and help on the left and a compact control
on the right, or the control under the label when it needs the width
(paths, long lists of choices). Every text is one of five sizes
(`theme::TEXT_*`). Blue marks the main action, focus and selection; green
is kept for what is healthy (serving, a health check answered, a model the
engine serves). Flags, paths and values are set in a monospace face.
Settings that are on or off are switches; a choice of four or fewer is a
segmented control.

The gear's menu holds the palette (black, the default, or white; saved),
"Closing the window hides it to the tray", "Hide to tray now", the GUI's
version and where its settings are saved. The faces are chosen at startup
from what is installed: Mona Sans and Mona Sans Mono if present, else
Segoe UI Variable and Cascadia Mono on Windows, and the platform's usual
faces elsewhere.

The mark — a blue tile with a lighter stem and bar — is drawn in code
(`icon.rs`): the tray draws it, the header draws it, and on Windows
`build.rs` writes it into an `.ico` that is linked into the executable as
icon resource 1, which the window, the taskbar and Explorer show. Linking
it needs the Windows SDK's `rc.exe`, which a release build already needs
the SDK for.

## Pages

- **Incompatible settings.** The Launch page reads the model file's
  architecture and knows which build it will run, and a setting the server
  would refuse or pass over for that pair is greyed out, tagged
  `incompatible` with the reason beside it, and out of reach: Inkling's host
  embeddings, ring cache type and drafter context for any other model; the
  projector for a model that takes no images; sharing a copy between cards
  for any but hy_v4_flash; the n-gram table's placement, its preload and its
  lock for anything but qwen4exp and hy_v4_flash; its replacement, the host
  expert layers and how many experts each of them caches on the device for
  anything but qwen4exp on the HIP build; for qwen4exp every decoder but
  `draft-mtp` and, on the HIP build, `spec-dflash` with its DFlash2 drafter
  file;
  `--no-jinja` for a model that needs its template. One value of a choice
  can be greyed on its own — `draft-mtp` for a file with no MTP head
  (NemoChonk's is a second file, so there it stays and asks for that one),
  `q8_0` for a model that reads its cache as f16. What such a setting was
  set to stays in the profile and is left off the command line, so a
  profile made for one model starts another. Until the file is read
  nothing is greyed. The rules restate the server's preflight
  (`schema.rs`, `Field::incompatible`) and have to follow it.
- **Launch** — first a "Profile" card: a profile is a named set of
  everything on the page but the API key (the model and its files, the
  context, the cache types, the decoder, the binary, the working directory,
  the log level), so that each model keeps its own. The saved profiles are
  listed to choose from; a change to the page is kept in the profile in
  use; "Save as new" keeps the page under another name and uses that,
  "Rename" and "Delete" act on the one in use, and the last one cannot be
  deleted. Choosing a profile changes the page, not a running server, which
  keeps the settings it started with until it is restarted. Then a "Command line" card that names the binary and how
  many flags it is passed, or the parser's objection to them; opened, it
  shows the whole command and a copy button. Then the server's flags, each under a plain name with
  the flag itself beside it. Four sections are open: **Model** (the model
  file, vision projector, served name, context size, slots, K/V cache types,
  embeddings in host memory), **Speculative decoding** (the decoder, and for
  it the drafter file, drafter context and draft tokens per step),
  **Server** (address, port, API key) and **Generation defaults** (max
  output tokens, temperature, top-p, top-k, min-p, reasoning). Everything
  else is behind **Advanced settings**, which says how many of its settings
  differ from their defaults: memory and scheduling (`--cache-ram`, token
  budget, prefill chunk and slice, admission headroom, image and decision
  limits), the chosen decoder's finer settings, prompt templates, MCP, and
  the engine binary (Auto, CUDA, HIP, or a custom path), working directory
  and `--log-level`. A flag added to the server lands in an advanced "Other"
  section until `schema.rs` places it. Speculative settings show only for
  the chosen `--spec-type`. Model, projector and drafter paths are opened
  and described under the field (architecture, size, layers, an MTP head).
- **Models** — scans a folder (four levels deep) for `.gguf` files and says
  what each one is from its own `general.architecture`: a model the engine
  serves, an unsupported model, a vision projector (`clip`) for `--mmproj`, or
  a drafter for `--spec-draft-model`: DFlash, DSpark or an MTP block in a file
  of its own. "Use" puts the path in the right field, and for a drafter also
  selects `--spec-type spec-dflash`, or `draft-mtp` for an MTP block.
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

## Where the GPU numbers come from

| Platform | GPUs | Source | Has |
| --- | --- | --- | --- |
| any | NVIDIA | NVML, loaded from the driver at run time | utilisation, memory, temperature, power, clocks, fan, engine's memory (not under Windows' WDDM) |
| Windows | others | The `GPU Engine` / `GPU Adapter Memory` / `GPU Process Memory` performance counters, matched to DXGI adapters by LUID | utilisation (as Task Manager computes it), memory, engine's memory |
| Linux | AMD | amdgpu sysfs and hwmon | utilisation, memory, temperature, power |

A value a source does not have is shown as missing, not as zero. The server
reports the same numbers at [`GET /v1/status`](API.md#status), but leaves out
cards that `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` hides from it, which
are shown here.

## Environment and secrets

- `LLMCUDA_*` variables in the GUI's own environment are **not** passed to the
  server, nor is `RUST_LOG`: the form is the whole configuration, and a stray
  variable would otherwise change a launch invisibly.
- `--api-key` is passed as `LLMCUDA_API_KEY` rather than on the command line,
  for the reason CLI.md gives, and is never written to the settings file.

## The tray

Closing the window hides it to the notification area while the server keeps
running (a switch in the gear's menu turns that off); "Hide to tray now"
in the same menu does it on demand. The tray menu shows the window,
starts or stops the server, and quits. Quitting stops the server.

On Linux the icon is a StatusNotifierItem: KDE and most other desktops show
it; GNOME needs the AppIndicator extension. Without the `tray` feature
(`--no-default-features`) closing the window quits.

## Settings

The form, the chosen binary, the model folder, the palette and the window
preferences are saved as JSON to `%APPDATA%\llmcuda\gui.json` on Windows,
`~/Library/Application Support/llmcuda/gui.json` on macOS, and
`$XDG_CONFIG_HOME/llmcuda/gui.json` (or `~/.config/…`) on Linux.

The form's settings are kept twice in that file: at the top level as the
profile in use has them, where a file written before profiles has the
same keys, and under `profiles` by name, with `profile` naming the one in
use. A file from before profiles opens as one profile, `Default`.

## What has been verified

On Windows 11 with a Radeon RX 9070, in a release build, when the HIP server
was still a binary of its own (`llmcuda-hip.exe`; the GUI has not been run
since it became `llmcuda.exe --backend hip`): the window renders;
the form lists the server's flags and resolves the binary under Auto;
the Models page classified a real model folder (two `inkling2_loop` models, a
`clip` projector, a DSpark drafter); a launch ran it with the
chosen model, streamed its preflight to the Console, and reported its exit
(the preflight refused the default 393,216-token context as not fitting in
16 GiB). GPU utilisation and memory from the Windows counters appear in the
status bar.

Since then the form has been filled in by hand and a launch has reached
serving, with status, PID, uptime and the model name from `/v1/models`
shown. The window was later redrawn as described above; that version has
been opened and its Launch page seen (the header, the page list, the
collapsed command line, the Model card and the scrollbar rendering), and
the executable's icon read back from the built file. Not yet exercised:
dragging the scrollbar and the page list's links, the drawn title bar's
dragging, snapping and caption buttons, the gear's menu and the palette
switch, the Models, Console and Monitor pages in this layout, selecting
in the Console, hiding to and restoring from the tray. The Console showed
each line's number and no text: a row was laid out as wide as its content,
which left the text no width. That is fixed and held by a test that lays a
row out in a test window; the Console with a server's output in it, and
the Profile card and the greyed-out settings, have still not been seen in a
running window (that a greyed setting stays off the command line is held by
a test). The Linux and macOS paths (amdgpu sysfs,
the SNI tray, `PR_SET_PDEATHSIG`) are selected by `cfg` and have not been
compiled or run; NVML has not been run against a live NVIDIA driver.
