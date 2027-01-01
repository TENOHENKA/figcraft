//! Custom visual effects for graphic design and thumbnail workflows: glows, vignette, alpha
//! sticker outline, directional/radial blurs, chromatic aberration, halftone, glitch/CRT,
//! pixelate, sharpen, and gradient map.

use figcraft_color::Color;
use serde::{Deserialize, Serialize};

fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() { v.clamp(lo, hi) } else { fallback }
}

/// Luminous outer glow / bloom around a layer's silhouette.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OuterGlow {
    pub color: Color,
    pub radius: f64,
    pub spread: f64,
    pub intensity: f64,
}

impl Default for OuterGlow {
    fn default() -> Self {
        Self { color: Color { r: 1.0, g: 0.92, b: 0.55, a: 0.95 }, radius: 24.0, spread: 4.0, intensity: 1.2 }
    }
}

impl OuterGlow {
    pub fn sanitized(&self) -> Self {
        Self {
            color: self.color,
            radius: finite_clamp(self.radius, 0.0, 500.0, 24.0),
            spread: finite_clamp(self.spread, 0.0, 200.0, 4.0),
            intensity: finite_clamp(self.intensity, 0.0, 5.0, 1.2),
        }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { radius: self.radius * k, spread: self.spread * k, ..self.clone() }
    }

    pub fn reach(&self) -> f64 {
        let s = self.sanitized();
        s.radius * 1.5 + s.spread
    }
}

/// Glowing rim inside a layer's edges (works on transparent PNG silhouettes, text, and shapes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InnerGlow {
    pub color: Color,
    pub radius: f64,
    pub choke: f64,
    pub intensity: f64,
}

impl Default for InnerGlow {
    fn default() -> Self {
        Self { color: Color { r: 0.0, g: 0.9, b: 1.0, a: 0.85 }, radius: 16.0, choke: 0.0, intensity: 1.2 }
    }
}

impl InnerGlow {
    pub fn sanitized(&self) -> Self {
        Self {
            color: self.color,
            radius: finite_clamp(self.radius, 0.0, 500.0, 16.0),
            choke: finite_clamp(self.choke, 0.0, 0.95, 0.0),
            intensity: finite_clamp(self.intensity, 0.0, 5.0, 1.2),
        }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { radius: self.radius * k, ..self.clone() }
    }
}

/// Softly darkened or tinted vignette framing the layer's edges.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Vignette {
    pub color: Color,
    pub intensity: f64,
    pub size: f64,
    pub feather: f64,
}

impl Default for Vignette {
    fn default() -> Self {
        Self { color: Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }, intensity: 0.65, size: 0.55, feather: 0.5 }
    }
}

impl Vignette {
    pub fn sanitized(&self) -> Self {
        Self {
            color: self.color,
            intensity: finite_clamp(self.intensity, 0.0, 1.0, 0.65),
            size: finite_clamp(self.size, 0.0, 1.0, 0.55),
            feather: finite_clamp(self.feather, 0.01, 1.0, 0.5),
        }
    }
}

/// Smooth sticker-style outline tracing a layer's actual alpha silhouette.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AlphaOutline {
    pub color: Color,
    pub width: f64,
    pub softness: f64,
}

impl Default for AlphaOutline {
    fn default() -> Self {
        Self { color: Color::WHITE, width: 8.0, softness: 1.0 }
    }
}

impl AlphaOutline {
    pub fn sanitized(&self) -> Self {
        Self {
            color: self.color,
            width: finite_clamp(self.width, 0.0, 200.0, 8.0),
            softness: finite_clamp(self.softness, 0.0, 50.0, 1.0),
        }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { width: self.width * k, softness: self.softness * k, ..self.clone() }
    }

    pub fn reach(&self) -> f64 {
        let s = self.sanitized();
        s.width + s.softness * 1.5
    }
}

/// Radial zoom blur streaking outward from a configurable center point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ZoomBlur {
    pub strength: f64,
    pub center_x: f64,
    pub center_y: f64,
    pub samples: u32,
}

impl Default for ZoomBlur {
    fn default() -> Self {
        Self { strength: 0.15, center_x: 0.5, center_y: 0.5, samples: 16 }
    }
}

impl ZoomBlur {
    pub fn sanitized(&self) -> Self {
        Self {
            strength: finite_clamp(self.strength, 0.0, 1.0, 0.15),
            center_x: finite_clamp(self.center_x, 0.0, 1.0, 0.5),
            center_y: finite_clamp(self.center_y, 0.0, 1.0, 0.5),
            samples: self.samples.clamp(4, 64),
        }
    }
}

/// Directional motion blur along an angle in degrees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MotionBlur {
    pub distance: f64,
    pub angle: f64,
}

impl Default for MotionBlur {
    fn default() -> Self {
        Self { distance: 24.0, angle: 0.0 }
    }
}

impl MotionBlur {
    pub fn sanitized(&self) -> Self {
        Self { distance: finite_clamp(self.distance, 0.0, 400.0, 24.0), angle: finite_clamp(self.angle, -180.0, 180.0, 0.0) }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { distance: self.distance * k, ..self.clone() }
    }

    pub fn reach(&self) -> f64 {
        self.sanitized().distance * 0.6
    }
}

/// Chromatic aberration (RGB channel split), linear or radial from center.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChromaticAberration {
    pub amount: f64,
    pub angle: f64,
    pub radial: bool,
}

impl Default for ChromaticAberration {
    fn default() -> Self {
        Self { amount: 8.0, angle: 0.0, radial: false }
    }
}

impl ChromaticAberration {
    pub fn sanitized(&self) -> Self {
        Self {
            amount: finite_clamp(self.amount, 0.0, 200.0, 8.0),
            angle: finite_clamp(self.angle, -180.0, 180.0, 0.0),
            radial: self.radial,
        }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { amount: self.amount * k, ..self.clone() }
    }

    pub fn reach(&self) -> f64 {
        self.sanitized().amount
    }
}

/// Manga / print halftone dot screen effect.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Halftone {
    pub size: f64,
    pub angle: f64,
    pub contrast: f64,
    pub color: Color,
    pub secondary: Color,
    pub monochrome: bool,
}

impl Default for Halftone {
    fn default() -> Self {
        Self {
            size: 8.0,
            angle: 45.0,
            contrast: 1.0,
            color: Color { r: 0.07, g: 0.07, b: 0.07, a: 1.0 },
            secondary: Color::WHITE,
            monochrome: false,
        }
    }
}

impl Halftone {
    pub fn sanitized(&self) -> Self {
        Self {
            size: finite_clamp(self.size, 2.0, 100.0, 8.0),
            angle: finite_clamp(self.angle, -180.0, 180.0, 45.0),
            contrast: finite_clamp(self.contrast, 0.1, 3.0, 1.0),
            color: self.color,
            secondary: self.secondary,
            monochrome: self.monochrome,
        }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { size: (self.size * k).clamp(2.0, 100.0), ..self.clone() }
    }
}

/// Cyber glitch slice displacement and CRT scanlines.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Glitch {
    pub intensity: f64,
    pub scanlines: f64,
    pub block_size: f64,
    pub seed: u32,
}

impl Default for Glitch {
    fn default() -> Self {
        Self { intensity: 0.45, scanlines: 0.35, block_size: 16.0, seed: 1 }
    }
}

impl Glitch {
    pub fn sanitized(&self) -> Self {
        Self {
            intensity: finite_clamp(self.intensity, 0.0, 1.0, 0.45),
            scanlines: finite_clamp(self.scanlines, 0.0, 1.0, 0.35),
            block_size: finite_clamp(self.block_size, 2.0, 200.0, 16.0),
            seed: self.seed,
        }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { block_size: (self.block_size * k).clamp(2.0, 200.0), ..self.clone() }
    }

    pub fn reach(&self) -> f64 {
        self.sanitized().intensity * 40.0
    }
}

/// Pixelate / mosaic block averaging effect.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pixelate {
    pub size: f64,
}

impl Default for Pixelate {
    fn default() -> Self {
        Self { size: 12.0 }
    }
}

impl Pixelate {
    pub fn sanitized(&self) -> Self {
        Self { size: finite_clamp(self.size, 1.0, 256.0, 12.0) }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { size: (self.size * k).clamp(1.0, 256.0) }
    }
}

/// Unsharp mask sharpening for crisp anime / thumbnail details.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sharpen {
    pub amount: f64,
    pub radius: f64,
}

impl Default for Sharpen {
    fn default() -> Self {
        Self { amount: 1.0, radius: 1.5 }
    }
}

impl Sharpen {
    pub fn sanitized(&self) -> Self {
        Self { amount: finite_clamp(self.amount, 0.0, 5.0, 1.0), radius: finite_clamp(self.radius, 0.5, 20.0, 1.5) }
    }

    pub fn scaled(&self, k: f64) -> Self {
        Self { radius: (self.radius * k).clamp(0.5, 20.0), ..self.clone() }
    }
}

/// Two-color duotone / gradient map remapping luminance to shadow and highlight colors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GradientMap {
    pub color: Color,
    pub secondary: Color,
    pub intensity: f64,
}

impl Default for GradientMap {
    fn default() -> Self {
        Self {
            color: Color { r: 0.07, g: 0.02, b: 0.14, a: 1.0 },
            secondary: Color { r: 1.0, g: 0.18, b: 0.42, a: 1.0 },
            intensity: 1.0,
        }
    }
}

impl GradientMap {
    pub fn sanitized(&self) -> Self {
        Self { color: self.color, secondary: self.secondary, intensity: finite_clamp(self.intensity, 0.0, 1.0, 1.0) }
    }
}
