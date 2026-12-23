//! The window, laid out as a website: a header that is the title bar and
//! the site's navigation, and under it pages of rounded cards centred on a
//! quiet background, each scrolling with a scrollbar at the right edge.

mod models;
mod monitor;
mod parts;
mod shell;
mod workspace;

pub use workspace::Workspace;
