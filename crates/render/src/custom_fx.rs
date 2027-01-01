//! CPU raster renderers for the 12 custom layer effects (premultiplied RGBA `tiny_skia::Pixmap`).
//! Every function is panic-free, safe Rust, and respects the layer's local-to-pixmap transform
//! `lxf`, local box `size`, and viewport `scale`.

use figcraft_color::Color;
use figcraft_doc::{
    AlphaOutline, ChromaticAberration, EffectKind, Glitch, GradientMap, Halftone, InnerGlow, MotionBlur, OuterGlow, Pixelate, Sharpen, Vignette,
    ZoomBlur,
};
use figcraft_geom::{Affine, Point};
use tiny_skia::Pixmap;

use crate::fx;

/// Dispatch a custom effect onto `layer`.
pub fn apply(layer: &mut Pixmap, kind: &EffectKind, size: (f64, f64), lxf: Affine, scale: f64) {
    let sc = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    match kind {
        EffectKind::OuterGlow(g) => outer_glow(layer, g, sc),
        EffectKind::InnerGlow(g) => inner_glow(layer, g, sc),
        EffectKind::Vignette(v) => vignette(layer, v, size, lxf),
        EffectKind::AlphaOutline(o) => alpha_outline(layer, o, sc),
        EffectKind::ZoomBlur(z) => zoom_blur(layer, z, size, lxf),
        EffectKind::MotionBlur(m) => motion_blur(layer, m, lxf, sc),
        EffectKind::ChromaticAberration(c) => chromatic_aberration(layer, c, size, lxf, sc),
        EffectKind::Halftone(h) => halftone(layer, h, lxf, sc),
        EffectKind::Glitch(g) => glitch(layer, g, lxf, sc),
        EffectKind::Pixelate(p) => pixelate(layer, p, sc),
        EffectKind::Sharpen(s) => sharpen(layer, s, sc),
        EffectKind::GradientMap(g) => gradient_map(layer, g),
        _ => {}
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round() as u8
}

#[inline]
fn clamp_premul(r: f32, g: f32, b: f32, a: f32) -> [u8; 4] {
    let af = a.clamp(0.0, 255.0);
    [to_u8(r.clamp(0.0, af)), to_u8(g.clamp(0.0, af)), to_u8(b.clamp(0.0, af)), to_u8(af)]
}

#[inline]
fn color_rgb(c: Color) -> (f32, f32, f32, f32) {
    (c.r.clamp(0.0, 1.0), c.g.clamp(0.0, 1.0), c.b.clamp(0.0, 1.0), c.a.clamp(0.0, 1.0))
}

#[inline]
fn read_px(src: &[u8], w: usize, h: usize, x: i32, y: i32) -> [f32; 4] {
    if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
        return [0.0; 4];
    }
    let idx = (y as usize * w + x as usize) * 4;
    let Some(px) = src.get(idx..idx + 4) else { return [0.0; 4] };
    [f32::from(px[0]), f32::from(px[1]), f32::from(px[2]), f32::from(px[3])]
}

fn sample_bilinear(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let c00 = read_px(src, w, h, x0, y0);
    let c10 = read_px(src, w, h, x0 + 1, y0);
    let c01 = read_px(src, w, h, x0, y0 + 1);
    let c11 = read_px(src, w, h, x0 + 1, y0 + 1);
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
    ]
}

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 || out.len() < n || v.len() < n || z.len() <= n {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let denom = 2.0 * (q as f32 - vk as f32);
            let s = ((fq + (q * q) as f32) - (fvk + (vk * vk) as f32)) / denom;
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dq = q as f32 - v[k] as f32;
        out[q] = dq * dq + f[v[k]];
    }
}

/// Compute 2D Euclidean distance (in pixels) from every pixel to the nearest pixel where `mask` is true.
fn distance_transform_2d(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let total = w.saturating_mul(h);
    let mut grid = vec![INF; total];
    for i in 0..total {
        if mask.get(i).copied().unwrap_or(false) {
            grid[i] = 0.0;
        }
    }
    let max_dim = w.max(h);
    let mut col_in = vec![0.0f32; max_dim];
    let mut col_out = vec![0.0f32; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f32; max_dim + 1];

    // Pass 1: columns
    for x in 0..w {
        for y in 0..h {
            col_in[y] = grid[y * w + x];
        }
        edt_1d(&col_in[..h], &mut col_out[..h], &mut v[..h], &mut z[..=h]);
        for y in 0..h {
            grid[y * w + x] = col_out[y];
        }
    }
    // Pass 2: rows
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            col_in[x] = grid[row + x];
        }
        edt_1d(&col_in[..w], &mut col_out[..w], &mut v[..w], &mut z[..=w]);
        for x in 0..w {
            grid[row + x] = col_out[x].max(0.0).sqrt();
        }
    }
    grid
}

/// 1. Outer Glow / Bloom
fn outer_glow(layer: &mut Pixmap, g: &OuterGlow, scale: f64) {
    let g = g.sanitized();
    let (cr, cg, cb, ca) = color_rgb(g.color);
    if ca <= 0.0 || g.intensity <= 0.0 {
        return;
    }
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let Some(mut glow) = Pixmap::new(layer.width(), layer.height()) else { return };
    let src = layer.data();
    let spread_px = (g.spread * scale) as f32;

    if spread_px > 0.25 {
        let mask: Vec<bool> = (0..w * h).map(|i| src.get(i * 4 + 3).copied().unwrap_or(0) >= 128).collect();
        let dist = distance_transform_2d(&mask, w, h);
        let gd = glow.data_mut();
        for i in 0..w * h {
            let orig_a = f32::from(src.get(i * 4 + 3).copied().unwrap_or(0)) / 255.0;
            let d = dist.get(i).copied().unwrap_or(1e6);
            let dilated = (spread_px + 0.5 - d).clamp(0.0, 1.0);
            let a = orig_a.max(dilated);
            let aa = to_u8(a * 255.0);
            if let Some(px) = gd.get_mut(i * 4..i * 4 + 4) {
                px[0] = aa;
                px[1] = aa;
                px[2] = aa;
                px[3] = aa;
            }
        }
    } else {
        let gd = glow.data_mut();
        for i in 0..w * h {
            let aa = src.get(i * 4 + 3).copied().unwrap_or(0);
            if let Some(px) = gd.get_mut(i * 4..i * 4 + 4) {
                px[0] = aa;
                px[1] = aa;
                px[2] = aa;
                px[3] = aa;
            }
        }
    }

    let sigma = (g.radius * 0.5 * scale).min(fx::MAX_SIGMA);
    if sigma > 0.05 {
        fx::blur(&mut glow, sigma);
    }

    let intensity = g.intensity as f32;
    let gd = glow.data();
    let dst = layer.data_mut();
    for i in 0..w * h {
        let idx = i * 4;
        let ga_raw = f32::from(gd.get(idx + 3).copied().unwrap_or(0)) / 255.0;
        let ga = (ga_raw * ca * intensity).clamp(0.0, 1.0);
        if ga <= 0.0 {
            continue;
        }
        let Some(px) = dst.get_mut(idx..idx + 4) else { continue };
        let sr = f32::from(px[0]);
        let sg = f32::from(px[1]);
        let sb = f32::from(px[2]);
        let sa = f32::from(px[3]) / 255.0;

        let gr = cr * ga * 255.0;
        let gg = cg * ga * 255.0;
        let gb = cb * ga * 255.0;

        // Composite original layer OVER the glow, plus a subtle additive bloom halo.
        let inv_sa = 1.0 - sa;
        let out_a = (sa + ga * inv_sa) * 255.0;
        let out_r = sr + gr * inv_sa;
        let out_g = sg + gg * inv_sa;
        let out_b = sb + gb * inv_sa;
        let out = clamp_premul(out_r, out_g, out_b, out_a);
        px.copy_from_slice(&out);
    }
}

/// 2. Inner Glow
fn inner_glow(layer: &mut Pixmap, g: &InnerGlow, scale: f64) {
    let g = g.sanitized();
    let (cr, cg, cb, ca) = color_rgb(g.color);
    if ca <= 0.0 || g.intensity <= 0.0 {
        return;
    }
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let Some(mut inv_mask) = Pixmap::new(layer.width(), layer.height()) else { return };
    {
        let src = layer.data();
        let md = inv_mask.data_mut();
        for i in 0..w * h {
            let a = src.get(i * 4 + 3).copied().unwrap_or(0);
            let inv = 255u8.saturating_sub(a);
            if let Some(px) = md.get_mut(i * 4..i * 4 + 4) {
                px[0] = inv;
                px[1] = inv;
                px[2] = inv;
                px[3] = inv;
            }
        }
    }
    let sigma = (g.radius * 0.5 * scale).min(fx::MAX_SIGMA);
    if sigma > 0.05 {
        fx::blur(&mut inv_mask, sigma);
    }

    let choke = g.choke as f32;
    let intensity = g.intensity as f32;
    let md = inv_mask.data();
    let dst = layer.data_mut();
    for i in 0..w * h {
        let idx = i * 4;
        let Some(px) = dst.get_mut(idx..idx + 4) else { continue };
        let sa = f32::from(px[3]) / 255.0;
        if sa <= 0.0 {
            continue;
        }
        let mut edge = f32::from(md.get(idx + 3).copied().unwrap_or(0)) / 255.0;
        if choke > 0.0 {
            let denom = (1.0 - choke).max(0.05);
            edge = (edge / denom).clamp(0.0, 1.0);
        }
        let ga = (edge * ca * intensity).clamp(0.0, 1.0);
        if ga <= 0.0 {
            continue;
        }
        // Composite inner glow OVER the layer, masked by original alpha `sa`.
        let g_eff = ga * sa;
        let inv_g = 1.0 - ga;
        let out_r = f32::from(px[0]) * inv_g + cr * g_eff * 255.0;
        let out_g = f32::from(px[1]) * inv_g + cg * g_eff * 255.0;
        let out_b = f32::from(px[2]) * inv_g + cb * g_eff * 255.0;
        let out = clamp_premul(out_r, out_g, out_b, sa * 255.0);
        px.copy_from_slice(&out);
    }
}

/// 3. Vignette
fn vignette(layer: &mut Pixmap, v: &Vignette, size: (f64, f64), lxf: Affine) {
    let v = v.sanitized();
    let (cr, cg, cb, ca) = color_rgb(v.color);
    let strength = (v.intensity as f32) * ca;
    if strength <= 0.0 || size.0 <= 1e-6 || size.1 <= 1e-6 {
        return;
    }
    let inv = lxf.inverse();
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let dst = layer.data_mut();
    let inner = (v.size as f32) * 0.72;
    let feather = (v.feather as f32).max(0.01) * 0.72;

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let Some(px) = dst.get_mut(idx..idx + 4) else { continue };
            let sa = f32::from(px[3]) / 255.0;
            if sa <= 0.0 {
                continue;
            }
            let p = inv * Point::new(x as f64 + 0.5, y as f64 + 0.5);
            let u = (p.x / size.0) as f32 - 0.5;
            let vv = (p.y / size.1) as f32 - 0.5;
            let dist = (u * u + vv * vv).sqrt() * std::f32::consts::SQRT_2;
            let t = ((dist - inner) / feather).clamp(0.0, 1.0);
            let smooth = t * t * (3.0 - 2.0 * t);
            let va = (smooth * strength).clamp(0.0, 1.0);
            if va <= 0.0 {
                continue;
            }
            let inv_va = 1.0 - va;
            let out_r = f32::from(px[0]) * inv_va + cr * va * sa * 255.0;
            let out_g = f32::from(px[1]) * inv_va + cg * va * sa * 255.0;
            let out_b = f32::from(px[2]) * inv_va + cb * va * sa * 255.0;
            let out = clamp_premul(out_r, out_g, out_b, sa * 255.0);
            px.copy_from_slice(&out);
        }
    }
}

/// 4. Alpha Outline (Sticker Stroke) using exact 2D Euclidean distance transform.
fn alpha_outline(layer: &mut Pixmap, o: &AlphaOutline, scale: f64) {
    let o = o.sanitized();
    let (cr, cg, cb, ca) = color_rgb(o.color);
    let width_px = (o.width * scale) as f32;
    if ca <= 0.0 || width_px <= 0.0 {
        return;
    }
    let soft_px = (o.softness * scale).max(0.75) as f32;
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let src = layer.data();
    let mask: Vec<bool> = (0..w * h).map(|i| src.get(i * 4 + 3).copied().unwrap_or(0) >= 128).collect();
    let dist = distance_transform_2d(&mask, w, h);

    let dst = layer.data_mut();
    for i in 0..w * h {
        let d = dist.get(i).copied().unwrap_or(1e6);
        let t = ((width_px + soft_px * 0.5 - d) / soft_px).clamp(0.0, 1.0);
        let oa = t * ca;
        if oa <= 0.0 {
            continue;
        }
        let idx = i * 4;
        let Some(px) = dst.get_mut(idx..idx + 4) else { continue };
        let sr = f32::from(px[0]);
        let sg = f32::from(px[1]);
        let sb = f32::from(px[2]);
        let sa = f32::from(px[3]) / 255.0;

        // Original layer OVER the sticker outline.
        let inv_sa = 1.0 - sa;
        let out_a = (sa + oa * inv_sa) * 255.0;
        let out_r = sr + cr * oa * 255.0 * inv_sa;
        let out_g = sg + cg * oa * 255.0 * inv_sa;
        let out_b = sb + cb * oa * 255.0 * inv_sa;
        let out = clamp_premul(out_r, out_g, out_b, out_a);
        px.copy_from_slice(&out);
    }
}

/// 5. Zoom / Radial Blur
fn zoom_blur(layer: &mut Pixmap, z: &ZoomBlur, size: (f64, f64), lxf: Affine) {
    let z = z.sanitized();
    if z.strength <= 0.001 {
        return;
    }
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let center = lxf * Point::new(z.center_x * size.0, z.center_y * size.1);
    let cx = center.x as f32;
    let cy = center.y as f32;
    let src = layer.data().to_vec();
    let dst = layer.data_mut();
    let samples = z.samples as usize;
    let strength = z.strength as f32;
    let inv_n = 1.0 / samples as f32;

    for y in 0..h {
        let fy = y as f32;
        for x in 0..w {
            let fx = x as f32;
            let dx = fx - cx;
            let dy = fy - cy;
            let mut acc = [0.0f32; 4];
            for s in 0..samples {
                let t = (s as f32) * inv_n * strength;
                let sx = fx - dx * t;
                let sy = fy - dy * t;
                let c = sample_bilinear(&src, w, h, sx, sy);
                acc[0] += c[0];
                acc[1] += c[1];
                acc[2] += c[2];
                acc[3] += c[3];
            }
            let out = clamp_premul(acc[0] * inv_n, acc[1] * inv_n, acc[2] * inv_n, acc[3] * inv_n);
            let idx = (y * w + x) * 4;
            if let Some(px) = dst.get_mut(idx..idx + 4) {
                px.copy_from_slice(&out);
            }
        }
    }
}

/// 6. Directional Motion Blur
fn motion_blur(layer: &mut Pixmap, m: &MotionBlur, lxf: Affine, scale: f64) {
    let m = m.sanitized();
    let dist_px = (m.distance * scale) as f32;
    if dist_px <= 0.25 {
        return;
    }
    let rad = m.angle.to_radians();
    let p0 = lxf * Point::new(0.0, 0.0);
    let p1 = lxf * Point::new(rad.cos(), rad.sin());
    let dir_x = (p1.x - p0.x) as f32;
    let dir_y = (p1.y - p0.y) as f32;
    let len = (dir_x * dir_x + dir_y * dir_y).sqrt().max(1e-6);
    let ux = dir_x / len;
    let uy = dir_y / len;

    let steps = ((dist_px * 0.75).ceil() as usize).clamp(5, 41);
    let half = (steps - 1) as f32 * 0.5;
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let src = layer.data().to_vec();
    let dst = layer.data_mut();

    for y in 0..h {
        let fy = y as f32;
        for x in 0..w {
            let fx = x as f32;
            let mut acc = [0.0f32; 4];
            let mut wsum = 0.0f32;
            for s in 0..steps {
                let u = if half > 0.0 { (s as f32 - half) / half } else { 0.0 };
                let wt = 1.0 - 0.35 * u.abs();
                let off = u * dist_px * 0.5;
                let c = sample_bilinear(&src, w, h, fx + ux * off, fy + uy * off);
                acc[0] += c[0] * wt;
                acc[1] += c[1] * wt;
                acc[2] += c[2] * wt;
                acc[3] += c[3] * wt;
                wsum += wt;
            }
            let inv_w = if wsum > 0.0 { 1.0 / wsum } else { 1.0 };
            let out = clamp_premul(acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w, acc[3] * inv_w);
            let idx = (y * w + x) * 4;
            if let Some(px) = dst.get_mut(idx..idx + 4) {
                px.copy_from_slice(&out);
            }
        }
    }
}

/// 7. Chromatic Aberration (RGB Split)
fn chromatic_aberration(layer: &mut Pixmap, c: &ChromaticAberration, size: (f64, f64), lxf: Affine, scale: f64) {
    let c = c.sanitized();
    let shift = (c.amount * scale) as f32;
    if shift <= 0.1 {
        return;
    }
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let src = layer.data().to_vec();
    let dst = layer.data_mut();
    let rad = c.angle.to_radians();
    let p0 = lxf * Point::new(0.0, 0.0);
    let p1 = lxf * Point::new(rad.cos(), rad.sin());
    let dir_x = (p1.x - p0.x) as f32;
    let dir_y = (p1.y - p0.y) as f32;
    let len = (dir_x * dir_x + dir_y * dir_y).sqrt().max(1e-6);
    let ux = dir_x / len;
    let uy = dir_y / len;

    let center = lxf * Point::new(size.0 * 0.5, size.1 * 0.5);
    let cx = center.x as f32;
    let cy = center.y as f32;
    let max_r = ((size.0 * scale) as f32).hypot((size.1 * scale) as f32) * 0.5;
    let inv_max_r = if max_r > 1.0 { 1.0 / max_r } else { 0.0 };

    for y in 0..h {
        let fy = y as f32;
        for x in 0..w {
            let fx = x as f32;
            let (ox, oy) = if c.radial {
                let dx = fx - cx;
                let dy = fy - cy;
                let r = (dx * dx + dy * dy).sqrt();
                if r > 1e-4 {
                    let mag = shift * (r * inv_max_r).min(1.5);
                    (dx / r * mag, dy / r * mag)
                } else {
                    (0.0, 0.0)
                }
            } else {
                (ux * shift, uy * shift)
            };
            let pr = sample_bilinear(&src, w, h, fx + ox, fy + oy);
            let pg = read_px(&src, w, h, x as i32, y as i32);
            let pb = sample_bilinear(&src, w, h, fx - ox, fy - oy);
            let out_a = pr[3].max(pg[3]).max(pb[3]);
            let out = clamp_premul(pr[0], pg[1], pb[2], out_a);
            let idx = (y * w + x) * 4;
            if let Some(px) = dst.get_mut(idx..idx + 4) {
                px.copy_from_slice(&out);
            }
        }
    }
}

/// 8. Halftone (Manga / Pop-Art Screen Tone)
fn halftone(layer: &mut Pixmap, ht: &Halftone, lxf: Affine, scale: f64) {
    let ht = ht.sanitized();
    let cell = (ht.size * scale).max(2.0) as f32;
    let (dr, dg, db, _) = color_rgb(ht.color);
    let (sr, sg, sb, _) = color_rgb(ht.secondary);
    let inv = lxf.inverse();
    let rad = ht.angle.to_radians() as f32;
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let contrast = ht.contrast as f32;

    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let dst = layer.data_mut();
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let Some(px) = dst.get_mut(idx..idx + 4) else { continue };
            let sa = f32::from(px[3]) / 255.0;
            if sa <= 0.0 {
                continue;
            }
            let r = (f32::from(px[0]) / (sa * 255.0)).clamp(0.0, 1.0);
            let g = (f32::from(px[1]) / (sa * 255.0)).clamp(0.0, 1.0);
            let b = (f32::from(px[2]) / (sa * 255.0)).clamp(0.0, 1.0);
            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
            let darkness = ((1.0 - luma) * contrast).clamp(0.0, 1.0);

            let lp = inv * Point::new(x as f64 + 0.5, y as f64 + 0.5);
            let sx = (lp.x * scale) as f32;
            let sy = (lp.y * scale) as f32;
            let rx = (sx * cos_a - sy * sin_a) / cell;
            let ry = (sx * sin_a + sy * cos_a) / cell;
            let fx = rx - rx.floor() - 0.5;
            let fy = ry - ry.floor() - 0.5;
            let dist = (fx * fx + fy * fy).sqrt();
            let radius = darkness.sqrt() * 0.68;
            let aa = (1.0 / cell).clamp(0.02, 0.2);
            let dot = ((radius + aa - dist) / (2.0 * aa)).clamp(0.0, 1.0);

            let (out_r, out_g, out_b) = if ht.monochrome {
                (sr + (dr - sr) * dot, sg + (dg - sg) * dot, sb + (db - sb) * dot)
            } else {
                // Colored pop-art halftone: dots carry rich layer color on secondary paper tint.
                let k = 0.25 + 0.75 * dot;
                (sr * (1.0 - k) + r * k, sg * (1.0 - k) + g * k, sb * (1.0 - k) + b * k)
            };
            let out = clamp_premul(out_r * sa * 255.0, out_g * sa * 255.0, out_b * sa * 255.0, sa * 255.0);
            px.copy_from_slice(&out);
        }
    }
}

/// Deterministic fast hash for glitch bands.
#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

/// 9. Cyber Glitch & CRT Scanlines
fn glitch(layer: &mut Pixmap, g: &Glitch, lxf: Affine, scale: f64) {
    let g = g.sanitized();
    if g.intensity <= 0.0 && g.scanlines <= 0.0 {
        return;
    }
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let src = layer.data().to_vec();
    let dst = layer.data_mut();
    let inv = lxf.inverse();
    let block = g.block_size.max(2.0);
    let max_shift = (g.intensity * 40.0 * scale) as f32;
    let rgb_split = (g.intensity * 10.0 * scale) as f32;
    let scan = g.scanlines as f32;

    for y in 0..h {
        let lp = inv * Point::new(0.0, y as f64 + 0.5);
        let band = (lp.y / block).floor() as i32;
        let h1 = hash_u32((band as u32).wrapping_mul(73_856_093) ^ g.seed.wrapping_mul(19_349_663));
        let h2 = hash_u32((band as u32).wrapping_mul(83_492_791) ^ g.seed.wrapping_mul(2_654_435_761));
        let shift = if h1 > (1.0 - g.intensity as f32 * 0.65) { (h2 * 2.0 - 1.0) * max_shift } else { 0.0 };
        let scan_mul = if scan > 0.0 && (y % 3 == 0) { 1.0 - scan * 0.65 } else { 1.0 };

        for x in 0..w {
            let fx = x as f32 + shift;
            let fy = y as f32;
            let (r, gr, b, a) = if rgb_split > 0.25 {
                let pr = sample_bilinear(&src, w, h, fx + rgb_split, fy);
                let pg = sample_bilinear(&src, w, h, fx, fy);
                let pb = sample_bilinear(&src, w, h, fx - rgb_split, fy);
                (pr[0], pg[1], pb[2], pr[3].max(pg[3]).max(pb[3]))
            } else {
                let p = sample_bilinear(&src, w, h, fx, fy);
                (p[0], p[1], p[2], p[3])
            };
            let out = clamp_premul(r * scan_mul, gr * scan_mul, b * scan_mul, a);
            let idx = (y * w + x) * 4;
            if let Some(px) = dst.get_mut(idx..idx + 4) {
                px.copy_from_slice(&out);
            }
        }
    }
}

/// 10. Pixelate / Mosaic
fn pixelate(layer: &mut Pixmap, p: &Pixelate, scale: f64) {
    let p = p.sanitized();
    let step = ((p.size * scale).round() as usize).max(1);
    if step <= 1 {
        return;
    }
    let (w, h) = (layer.width() as usize, layer.height() as usize);
    let dst = layer.data_mut();
    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + step).min(h);
        let mut x0 = 0usize;
        while x0 < w {
            let x1 = (x0 + step).min(w);
            let mut sum = [0u64; 4];
            let mut count = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = (y * w + x) * 4;
                    if let Some(px) = dst.get(idx..idx + 4) {
                        sum[0] += u64::from(px[0]);
                        sum[1] += u64::from(px[1]);
                        sum[2] += u64::from(px[2]);
                        sum[3] += u64::from(px[3]);
                        count += 1;
                    }
                }
            }
            if count > 0 {
                let avg = [
                    (sum[0] / count) as u8,
                    (sum[1] / count) as u8,
                    (sum[2] / count) as u8,
                    (sum[3] / count) as u8,
                ];
                for y in y0..y1 {
                    for x in x0..x1 {
                        let idx = (y * w + x) * 4;
                        if let Some(px) = dst.get_mut(idx..idx + 4) {
                            px.copy_from_slice(&avg);
                        }
                    }
                }
            }
            x0 = x1;
        }
        y0 = y1;
    }
}

/// 11. Sharpen (Unsharp Mask)
fn sharpen(layer: &mut Pixmap, s: &Sharpen, scale: f64) {
    let s = s.sanitized();
    if s.amount <= 0.001 {
        return;
    }
    let mut blurred = layer.clone();
    let sigma = (s.radius * 0.5 * scale).clamp(0.4, fx::MAX_SIGMA);
    fx::blur(&mut blurred, sigma);

    let amt = s.amount as f32;
    let bd = blurred.data();
    let dst = layer.data_mut();
    for (px, bpx) in dst.chunks_exact_mut(4).zip(bd.chunks_exact(4)) {
        let a = f32::from(px[3]);
        if a <= 0.0 {
            continue;
        }
        let r = f32::from(px[0]) + amt * (f32::from(px[0]) - f32::from(bpx[0]));
        let g = f32::from(px[1]) + amt * (f32::from(px[1]) - f32::from(bpx[1]));
        let b = f32::from(px[2]) + amt * (f32::from(px[2]) - f32::from(bpx[2]));
        let out = clamp_premul(r, g, b, a);
        px.copy_from_slice(&out);
    }
}

/// 12. Gradient Map / Duotone
fn gradient_map(layer: &mut Pixmap, g: &GradientMap) {
    let g = g.sanitized();
    let mix = g.intensity as f32;
    if mix <= 0.0 {
        return;
    }
    let (r0, g0, b0, _) = color_rgb(g.color);
    let (r1, g1, b1, _) = color_rgb(g.secondary);
    let inv_mix = 1.0 - mix;

    for px in layer.data_mut().chunks_exact_mut(4) {
        let sa = f32::from(px[3]) / 255.0;
        if sa <= 0.0 {
            continue;
        }
        let inv_sa = 1.0 / (sa * 255.0);
        let r = (f32::from(px[0]) * inv_sa).clamp(0.0, 1.0);
        let gr = (f32::from(px[1]) * inv_sa).clamp(0.0, 1.0);
        let b = (f32::from(px[2]) * inv_sa).clamp(0.0, 1.0);
        let luma = (0.2126 * r + 0.7152 * gr + 0.0722 * b).clamp(0.0, 1.0);

        let mr = r0 + (r1 - r0) * luma;
        let mg = g0 + (g1 - g0) * luma;
        let mb = b0 + (b1 - b0) * luma;

        let out_r = (r * inv_mix + mr * mix) * sa * 255.0;
        let out_g = (gr * inv_mix + mg * mix) * sa * 255.0;
        let out_b = (b * inv_mix + mb * mix) * sa * 255.0;
        let out = clamp_premul(out_r, out_g, out_b, sa * 255.0);
        px.copy_from_slice(&out);
    }
}
