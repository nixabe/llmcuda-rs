//! On Windows, give the executable its icon: GPUI's window class loads icon
//! resource 1 from the executable, and the taskbar and Explorer show it.
//! The `.ico` is drawn from `src/icon.rs` at build time, so no image file
//! is kept in the repository.

#[allow(dead_code)]
#[path = "src/icon.rs"]
mod icon;

use std::path::PathBuf;

/// The sizes Windows asks for across DPI settings and views.
const SIZES: [u32; 8] = [16, 20, 24, 32, 40, 48, 64, 256];

fn main() {
    println!("cargo:rerun-if-changed=src/icon.rs");
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let ico = out.join("llmcuda.ico");
    std::fs::write(&ico, ico_file()).expect("writing the icon");
    let rc = out.join("llmcuda.rc");
    let path = ico.to_string_lossy().replace('\\', "\\\\");
    std::fs::write(&rc, format!("1 ICON \"{path}\"\n")).expect("writing the resource script");
    embed_resource::compile(&rc, embed_resource::NONE)
        .manifest_optional()
        .expect("compiling the icon resource (needs the Windows SDK's rc.exe)");
}

/// An `.ico` holding the mark at every size in `SIZES`, each a 32-bit DIB.
fn ico_file() -> Vec<u8> {
    let images: Vec<(u32, Vec<u8>)> = SIZES.iter().map(|&size| (size, dib(size))).collect();
    let mut file = Vec::new();
    // ICONDIR: reserved, type 1 (icon), count.
    file.extend_from_slice(&0u16.to_le_bytes());
    file.extend_from_slice(&1u16.to_le_bytes());
    file.extend_from_slice(&(images.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * images.len() as u32;
    for (size, data) in &images {
        // ICONDIRENTRY; a dimension of 256 is written as 0.
        let dimension = if *size >= 256 { 0 } else { *size as u8 };
        file.extend_from_slice(&[dimension, dimension, 0, 0]);
        file.extend_from_slice(&1u16.to_le_bytes()); // planes
        file.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u32;
    }
    for (_, data) in images {
        file.extend_from_slice(&data);
    }
    file
}

/// One image of an `.ico`: a BITMAPINFOHEADER, BGRA rows bottom to top,
/// then an all-clear AND mask (the alpha channel does the masking).
fn dib(size: u32) -> Vec<u8> {
    let rgba = icon::rgba(size);
    let mask_row = size.div_ceil(32) * 4;
    let pixels = size * size * 4;
    let mut data = Vec::new();
    data.extend_from_slice(&40u32.to_le_bytes());
    data.extend_from_slice(&(size as i32).to_le_bytes());
    // Twice the height: the colour image and the mask.
    data.extend_from_slice(&(2 * size as i32).to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&32u16.to_le_bytes());
    data.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    data.extend_from_slice(&(pixels + mask_row * size).to_le_bytes());
    data.extend_from_slice(&[0; 16]); // resolution, palette
    for y in (0..size).rev() {
        for x in 0..size {
            let i = ((y * size + x) * 4) as usize;
            data.extend_from_slice(&[rgba[i + 2], rgba[i + 1], rgba[i], rgba[i + 3]]);
        }
    }
    data.extend(std::iter::repeat_n(0u8, (mask_row * size) as usize));
    data
}
