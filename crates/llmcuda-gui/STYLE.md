# llmcuda-gui style

How the launcher looks, and the rules that keep it looking that way. The
values live in `src/theme.rs` and the building blocks in `src/widgets.rs`:
change them there, and change this file with them. What the GUI *does* is
in [docs/GUI.md](../../docs/GUI.md).

## The idea

The GUI should feel like a well-made settings website, not a desktop
application. In practice:

- **No application chrome.** The header is the site's navigation and also
  the window's title bar. There is no toolbar, status bar, page banner or
  footer. A page starts with its content.
- **Cards on a quiet page.** Content sits in rounded cards, centred on a
  plain background, at most 1,040 px wide. Inside a card, hairlines divide
  rows; cards never nest.
- **One accent.** Blue is the only colour that means "act here" or "this
  one". Other colours carry state only: green for healthy, amber for
  warnings, red for errors.
- **Machine text looks like machine text.** Flags, paths, values,
  environment variables, numbers and the console are set in monospace.
  Everything a person reads (names, help, buttons) is sans.
- **The defaults should be enough.** Settings most launches need are on the
  page. The rest sit behind "Advanced settings", and the command line is
  collapsed, until someone asks for them.

## Colour

Two palettes over one layout. Dark is the default; the choice is saved.
Every colour is a function in `theme.rs` that reads the current palette,
so never write a literal colour in a view.

| Role | Function | Light | Dark |
| --- | --- | --- | --- |
| Page background | `canvas` | `#f6f7f9` | `#0b0c0e` |
| Cards, menus | `surface` | `#ffffff` | `#131418` |
| Fields, code, console, chart trays | `sunken` | `#f4f5f7` | `#0d0e11` |
| Secondary buttons, selected tab | `control` | `#eff1f4` | `#1c1e23` |
| Dividers inside a card | `hairline_soft` | `#ebedf0` | `#1e2025` |
| Card and control borders | `hairline` | `#e0e3e8` | `#272a30` |
| Hovered borders, scrollbar thumb | `hairline_strong` | `#c8cdd5` | `#3a3e46` |
| Titles, labels | `ink` | `#0d1014` | `#f3f4f6` |
| Body text, values | `ink_body` | `#2b3038` | `#d5d8de` |
| Help, descriptions | `ink_muted` | `#5d6470` | `#989fab` |
| Placeholders, env names, line numbers | `ink_faint` | `#969daa` | `#646a75` |
| Main button | `primary` | `#2f6fde` | `#6aa2ff` |
| Focus, selection, charts | `accent` | `#1f62d6` | `#6aa2ff` |
| Selected or in-use fill | `accent_wash` | `#e8f0fd` | `#1f3050` |
| Healthy | `success` | `#1a7f37` | `#4cc38a` |
| Warning | `amber` | `#9a6700` | `#d29922` |
| Error | `red` | `#cf222e` | `#f85149` |

Rules:

- **One primary button per screen.** That is Start server in the header.
  Everything else is secondary. Stop server is secondary with red text.
- **Green means healthy and nothing else.** It marks the server serving, a
  health check answered, and a model the engine can serve. It is never
  decoration.
- **Meters change colour only near their limit:** blue below 85%, amber
  below 95%, red above (`load_color`).
- **Badges are tinted, not filled:** the colour at 14% behind text in the
  full colour.

## Type

Five sizes. Every piece of text uses one of them, through the `TEXT_*`
constants; never pass a size directly.

| Constant | Size | Used for |
| --- | --- | --- |
| `TEXT_XS` | 12 | Flags, env names, badges, overlines, console lines |
| `TEXT_SM` | 13 | Help, descriptions, field values, captions |
| `TEXT_MD` | 14 | Labels, buttons, navigation, body |
| `TEXT_LG` | 16 | Card titles, the name in the header |
| `TEXT_STAT` | 26 | The large numbers on Monitor |

Three weights: regular for text, `WEIGHT_LABEL` (medium) for labels,
buttons and the selected tab, and `WEIGHT_TITLE` (semibold) for titles.
Overlines ("GPU 0", "Appearance") are `TEXT_XS`, medium and uppercase.

The faces are chosen at startup from what is installed, in this order:

- **Sans:** Mona Sans, Segoe UI Variable Text, Segoe UI, SF Pro Text,
  Inter, Cantarell, DejaVu Sans.
- **Mono:** Mona Sans Mono, JetBrains Mono, IBM Plex Mono, Cascadia Mono,
  Consolas, SF Mono, Menlo, DejaVu Sans Mono.
- **Icons:** Segoe Fluent Icons or Segoe MDL2 Assets, for the caption
  buttons, the gear and the chevrons. Each glyph has a plain-text fallback
  for when neither is installed.

## Shape and space

| Constant | Value | Used for |
| --- | --- | --- |
| `TITLE_BAR_HEIGHT` | 56 | The header |
| `CONTROL_HEIGHT` | 34 | Buttons and single-line fields |
| `CONTROL_RADIUS` | 8 | Buttons, fields, segmented controls, tabs |
| `CARD_RADIUS` | 12 | Cards and the header's menu |
| `CONTENT_WIDTH` | 1040 | The widest a page's cards get |

Spacing:

- **Inside a card:** 24 px left and right, rows 16 px top and bottom, card
  titles 20 px from the top.
- **Between cards:** 20 px.
- **Page edges:** 32 px at the sides and 28 px at the top. 56 px are left
  under the last card so the page never ends flush against the window.
- **Launch:** the cards are 780 px wide, with a 220 px gutter on the left
  for the "On this page" list.

Pills, badges, switches, dots and the status pill are fully rounded.
Everything else uses one of the two radii above.

## Components

All in `widgets.rs` unless noted. Reach for these before writing a new
`div()` chain. If a new pattern is needed twice, it becomes a widget here.

- **`card`, `card_header`, `row`, `card_footer`.** The unit every page is
  built from. A footer is a sunken strip for notes about the whole card.
- **Setting rows** (`form.rs`):
  - **`beside`:** the label block on the left and a compact control on the
    right. Use it for switches, short fields and segmented controls.
  - **`below`:** the control under the label. Use it for paths and long
    lists of choices.
  - **The label block:** the name in `ink`, then the `--flag` in mono
    `ink_muted`, the env variable in mono `ink_faint`, and the help under
    them.
- **Collapsible card** (`form.rs`, `collapsible_header`): a title, a
  one-line summary and a chevron in a small square on the right. The whole
  header is the click target. Use it for things most people never open.
- **`button`.** Primary, Secondary or Danger. The label is a short verb
  ("Start server", "Browse…", "Copy command").
- **Choosing one option:**
  - four options or fewer: a segmented control (`segments`, `segment`);
  - more than four: wrapping `pill`s;
  - server values in either are set in mono.
- **On or off:** a `switch`, or a `toggle` (a switch with its label). Never
  a button that changes its own label.
- **Numbers:** `stat` (a caption over large mono numerals), `meter`,
  `sparkline`, and `kv` for label and value lines.
- **Scrolling pages:** `scroll_page` centres the cards and lays a
  `scrollbar` over the right edge. Every scrolling area gets one, the
  console included.
- **Errors:** `callout`, tinted red, placed above the content it is about.

## Writing

- **Sentence case** for titles, labels and buttons: "Advanced settings",
  not "Advanced Settings".
- **Say what will happen or what is true.** "Runs llmcuda-hip.exe with 12
  flags". "Cannot start: --model is required". Not "Ready" or "Error".
- **Help text comes from the server's own `--help`**, so the form and the
  command line never disagree. The GUI adds names ("Context size") and card
  descriptions, not new explanations of flags.
- **Count with the right plural:** "1 line", "4 GGUF files".
- **Missing values:** a value a source does not report is shown as "—",
  never as 0.

## Checking a change

Build it, open it, and look at all four pages in both palettes before
calling a visual change done. The pages share these widgets, so a change
made for one page lands on the others too.
