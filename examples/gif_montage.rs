//! Puts GIFs side by side in one GIF, in step: a montage.
//!
//! ```bash
//! cargo run --release --example gif_montage -- out.gif \
//!     once.gif=ONCE replan.gif="REPLAN EVERY 1 S" still.gif="COSTMAP" \
//!     [--cols 3] [--width 360] [--fps 5] [--title "..."] [--loop] [--hold 1.5]
//! ```
//!
//! - Each input is `path.gif`, or `path.gif=LABEL` for a label over its
//!   tile (5x7 bitmap capitals, digits and `.+-:/=*,()`).
//! - All tiles play from the same start at their own frame times; one that
//!   ends first holds its last frame (or, with `--loop`, starts again). The
//!   montage lasts as long as the longest input, then holds `--hold`
//!   seconds.
//! - Tiles are scaled to `--width` (default: the narrowest input, at most
//!   480 px) and laid out `--cols` to a row (default: all in one row up to
//!   three, else a square-ish grid). `--fps` defaults to the inputs' own
//!   frame rate (the fastest, up to 25).
//! - The GIF keeps its size down: one palette, and each frame only what
//!   changed since the last.

use std::fs::File;
use std::io::BufWriter;

/// One input: its frames (RGB, full size) and when each starts (s).
struct Clip {
    width: usize,
    height: usize,
    frames: Vec<Vec<[u8; 3]>>,
    starts_s: Vec<f64>,
    length_s: f64,
    label: String,
}

impl Clip {
    fn read(path: &str, label: String) -> Self {
        let file = File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut opts = gif::DecodeOptions::new();
        opts.set_color_output(gif::ColorOutput::RGBA);
        let mut dec = opts
            .read_info(file)
            .unwrap_or_else(|e| panic!("{path}: {e}"));
        let (width, height) = (usize::from(dec.width()), usize::from(dec.height()));
        let mut canvas = vec![[0u8; 3]; width * height];
        let (mut frames, mut starts_s, mut t) = (Vec::new(), Vec::new(), 0.0);
        while let Some(f) = dec
            .read_next_frame()
            .unwrap_or_else(|e| panic!("{path}: {e}"))
        {
            let saved = (f.dispose == gif::DisposalMethod::Previous).then(|| canvas.clone());
            let (fw, fl, ft) = (
                usize::from(f.width),
                usize::from(f.left),
                usize::from(f.top),
            );
            for (k, px) in f.buffer.chunks(4).enumerate() {
                let (x, y) = (fl + k % fw, ft + k / fw);
                if px[3] > 0 && x < width && y < height {
                    canvas[y * width + x] = [px[0], px[1], px[2]];
                }
            }
            frames.push(canvas.clone());
            starts_s.push(t);
            // A delay of 0 plays as 0.1 s in browsers.
            t += if f.delay == 0 {
                0.1
            } else {
                f64::from(f.delay) / 100.0
            };
            match f.dispose {
                gif::DisposalMethod::Background => {
                    for y in ft..(ft + usize::from(f.height)).min(height) {
                        for x in fl..(fl + fw).min(width) {
                            canvas[y * width + x] = [0; 3];
                        }
                    }
                }
                gif::DisposalMethod::Previous => canvas = saved.expect("saved"),
                _ => {}
            }
        }
        assert!(!frames.is_empty(), "{path}: no frames");
        Self {
            width,
            height,
            frames,
            starts_s,
            length_s: t,
            label,
        }
    }

    /// The frame showing at `t`.
    fn at(&self, t: f64, looped: bool) -> &[[u8; 3]] {
        let t = if looped { t % self.length_s } else { t };
        let k = self.starts_s.partition_point(|s| *s <= t + 1e-9).max(1) - 1;
        &self.frames[k]
    }
}

/// `src` (`sw` x `sh`) scaled into `dst` at (`x0`, `y0`), `dw` x `dh`, by
/// averaging the source pixels under each output pixel.
fn blit(
    dst: &mut [[u8; 3]],
    stride: usize,
    (x0, y0, dw, dh): (usize, usize, usize, usize),
    src: &[[u8; 3]],
    sw: usize,
    sh: usize,
) {
    let (fx, fy) = (sw as f64 / dw as f64, sh as f64 / dh as f64);
    for y in 0..dh {
        let (ya, yb) = (
            (y as f64 * fy) as usize,
            (((y + 1) as f64 * fy) as usize).min(sh),
        );
        let yb = yb.max(ya + 1);
        for x in 0..dw {
            let (xa, xb) = (
                (x as f64 * fx) as usize,
                (((x + 1) as f64 * fx) as usize).min(sw),
            );
            let xb = xb.max(xa + 1);
            let mut sum = [0u32; 3];
            for sy in ya..yb {
                for sx in xa..xb {
                    for (c, v) in sum.iter_mut().zip(src[sy * sw + sx]) {
                        *c += u32::from(v);
                    }
                }
            }
            let n = ((yb - ya) * (xb - xa)) as u32;
            dst[(y0 + y) * stride + x0 + x] = sum.map(|c| (c / n) as u8);
        }
    }
}

/// `s` in 5x7 capitals at `scale`, from (`x`, `y`).
fn text(dst: &mut [[u8; 3]], stride: usize, x: usize, y: usize, s: &str, scale: usize) {
    let height = dst.len() / stride;
    for (i, ch) in s.chars().enumerate() {
        for (r, bits) in glyph(ch.to_ascii_uppercase()).iter().enumerate() {
            for col in 0..5 {
                if bits >> (4 - col) & 1 == 0 {
                    continue;
                }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let (px, py) = (x + (6 * i + col) * scale + dx, y + r * scale + dy);
                        if px < stride && py < height {
                            dst[py * stride + px] = [235, 238, 245];
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let cols_arg: Option<usize> = opt("--cols").and_then(|v| v.parse().ok());
    let width_arg: Option<usize> = opt("--width").and_then(|v| v.parse().ok());
    let fps_arg: Option<f64> = opt("--fps").and_then(|v| v.parse().ok());
    let hold_s: f64 = opt("--hold").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let title = opt("--title");
    let looped = args.iter().any(|a| a == "--loop");
    // Positional arguments: the output, then the inputs.
    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cols" | "--width" | "--fps" | "--hold" | "--title" => i += 2,
            "--loop" => i += 1,
            a => {
                positional.push(a.to_string());
                i += 1;
            }
        }
    }
    if positional.len() < 2 {
        eprintln!(
            "usage: gif_montage OUT.gif IN.gif[=LABEL]... [--cols N] [--width PX] [--fps F] \
             [--title TEXT] [--loop] [--hold S]"
        );
        std::process::exit(2);
    }
    let out = positional.remove(0);
    let clips: Vec<Clip> = positional
        .iter()
        .map(|a| match a.split_once(".gif=") {
            Some((p, l)) => Clip::read(&format!("{p}.gif"), l.to_string()),
            None => Clip::read(a, String::new()),
        })
        .collect();

    // Default: as often as the most frequent input changes frame, at most
    // 25 a second.
    let fps = fps_arg.unwrap_or_else(|| {
        let shortest = clips
            .iter()
            .flat_map(|c| c.starts_s.windows(2).map(|w| w[1] - w[0]))
            .filter(|d| *d > 0.0)
            .fold(f64::INFINITY, f64::min);
        if shortest.is_finite() {
            (1.0 / shortest).min(25.0)
        } else {
            10.0
        }
    });
    let n = clips.len();
    let cols = cols_arg
        .unwrap_or(if n <= 3 {
            n
        } else {
            (n as f64).sqrt().ceil() as usize
        })
        .clamp(1, n);
    let rows = n.div_ceil(cols);
    let tile_w = width_arg
        .unwrap_or_else(|| clips.iter().map(|c| c.width).min().unwrap_or(1).min(480))
        .max(16);
    let tile_h = clips
        .iter()
        .map(|c| (c.height * tile_w).div_ceil(c.width))
        .max()
        .unwrap_or(1);
    let gap = 6;
    let label_h = if clips.iter().any(|c| !c.label.is_empty()) {
        26
    } else {
        0
    };
    let title_h = if title.is_some() { 34 } else { 0 };
    let width = cols * tile_w + (cols + 1) * gap;
    let height = title_h + rows * (label_h + tile_h) + (rows + 1) * gap;
    assert!(width <= 65_535 && height <= 65_535, "montage too large");

    let length_s = clips.iter().map(|c| c.length_s).fold(0.0, f64::max) + hold_s;
    let count = (length_s * fps).ceil() as usize;
    let background = [18u8, 20, 26];
    let images: Vec<Vec<[u8; 3]>> = (0..count)
        .map(|k| {
            let t = k as f64 / fps;
            let mut img = vec![background; width * height];
            if let Some(title) = &title {
                text(&mut img, width, gap + 4, gap + 6, title, 3);
            }
            for (j, c) in clips.iter().enumerate() {
                let (col, row) = (j % cols, j / cols);
                let x = gap + col * (tile_w + gap);
                let y = title_h + gap + row * (label_h + tile_h + gap);
                text(&mut img, width, x + 2, y + 5, &c.label, 2);
                let h = (c.height * tile_w).div_ceil(c.width);
                let top = y + label_h + (tile_h - h) / 2;
                let frame = c.at(t, looped);
                blit(
                    &mut img,
                    width,
                    (x, top, tile_w, h),
                    frame,
                    c.width,
                    c.height,
                );
            }
            img
        })
        .collect();
    write_gif(&out, width, height, &images, fps);
    println!(
        "{out}: {n} tiles, {cols}x{rows}, {width}x{height} px, {count} frames, {length_s:.1} s"
    );
}

/// Writes `images` at `fps`: a 255-colour palette shared by all frames;
/// each frame only the box that changed, its unchanged pixels transparent,
/// and a frame that changes nothing folded into the one before.
fn write_gif(path: &str, width: usize, height: usize, images: &[Vec<[u8; 3]>], fps: f64) {
    let step = (images.len() * width * height / 400_000).max(1);
    let sample: Vec<u8> = images
        .iter()
        .flat_map(|img| {
            img.iter()
                .step_by(step)
                .flat_map(|c| [c[0], c[1], c[2], 255])
        })
        .collect();
    let quant = color_quant::NeuQuant::new(10, 255, &sample);
    let mut palette = quant.color_map_rgb();
    palette.resize(256 * 3, 0);
    const CLEAR: u8 = 255;
    let mut lut = vec![u16::MAX; 1 << 18];
    let mut index = |c: &[u8; 3]| {
        let key =
            (usize::from(c[0] >> 2) << 12) | (usize::from(c[1] >> 2) << 6) | usize::from(c[2] >> 2);
        if lut[key] == u16::MAX {
            lut[key] = quant.index_of(&[c[0], c[1], c[2], 255]) as u16;
        }
        lut[key] as u8
    };
    let tick = 100.0 / fps;
    // Each frame: the box that changed (x, y, w, h), its pixels, and how
    // long it shows (1/100 s).
    type Box4 = (usize, usize, usize, usize);
    let mut frames: Vec<(Box4, Vec<u8>, f64)> = Vec::new();
    let mut shown: Option<Vec<u8>> = None;
    for img in images {
        let now: Vec<u8> = img.iter().map(&mut index).collect();
        let Some(prev) = &shown else {
            frames.push(((0, 0, width, height), now.clone(), tick));
            shown = Some(now);
            continue;
        };
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for (k, (a, b)) in now.iter().zip(prev).enumerate() {
            if a != b {
                let (x, y) = (k % width, k / width);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
        if x0 == usize::MAX {
            frames.last_mut().expect("first frame").2 += tick;
            continue;
        }
        let mut pixels = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            for x in x0..x1 {
                let k = y * width + x;
                pixels.push(if now[k] == prev[k] { CLEAR } else { now[k] });
            }
        }
        frames.push(((x0, y0, x1 - x0, y1 - y0), pixels, tick));
        shown = Some(now);
    }
    let file = File::create(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut enc = gif::Encoder::new(BufWriter::new(file), width as u16, height as u16, &palette)
        .expect("gif");
    enc.set_repeat(gif::Repeat::Infinite).expect("repeat");
    let mut late = 0.0;
    for ((x, y, w, h), pixels, delay) in frames {
        let mut frame = gif::Frame::from_indexed_pixels(w as u16, h as u16, pixels, Some(CLEAR));
        frame.left = x as u16;
        frame.top = y as u16;
        frame.dispose = gif::DisposalMethod::Keep;
        // Whole hundredths, carrying the rounding on.
        let d = (delay + late).round().max(2.0);
        late += delay - d;
        frame.delay = d as u16;
        enc.write_frame(&frame).expect("frame");
    }
}

fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '*' => [
            0b00000, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0b00000,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        _ => [0; 7],
    }
}
