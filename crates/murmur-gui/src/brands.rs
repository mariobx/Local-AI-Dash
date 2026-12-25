#![forbid(unsafe_code)]

use std::collections::HashMap;

use murmur_core::BackendKind;
use rust_glass::Painter;
use rust_glass::prelude::*;

use crate::theme::BG_BLACK;

/// Official full-color dark-mode AI vendor, engine, and orchestrator brand icons
/// bundled offline (64x64 RGBA PNGs from MIT-licensed `@lobehub/icons` + official press assets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrandIconKey {
    Antigravity,
    Claude,
    Gemini,
    Colab,
    Vertex,
    OpenAi,
    Kimi,
    Nous,
    OpenRouter,
    DeepSeek,
    Groq,
    Xai,
    Mistral,
    Together,
    Fireworks,
    Cerebras,
    Cursor,
    Copilot,
    Ollama,
    LmStudio,
    Vllm,
    HuggingFace,
}

const BRAND_PNGS: &[(BrandIconKey, &[u8])] = &[
    (
        BrandIconKey::Antigravity,
        include_bytes!("../../../assets/brands/antigravity.png"),
    ),
    (
        BrandIconKey::Claude,
        include_bytes!("../../../assets/brands/claude.png"),
    ),
    (
        BrandIconKey::Gemini,
        include_bytes!("../../../assets/brands/gemini.png"),
    ),
    (
        BrandIconKey::Colab,
        include_bytes!("../../../assets/brands/colab.png"),
    ),
    (
        BrandIconKey::Vertex,
        include_bytes!("../../../assets/brands/vertex.png"),
    ),
    (
        BrandIconKey::OpenAi,
        include_bytes!("../../../assets/brands/openai.png"),
    ),
    (
        BrandIconKey::Kimi,
        include_bytes!("../../../assets/brands/kimi.png"),
    ),
    (
        BrandIconKey::Nous,
        include_bytes!("../../../assets/brands/nous.png"),
    ),
    (
        BrandIconKey::OpenRouter,
        include_bytes!("../../../assets/brands/openrouter.png"),
    ),
    (
        BrandIconKey::DeepSeek,
        include_bytes!("../../../assets/brands/deepseek.png"),
    ),
    (
        BrandIconKey::Groq,
        include_bytes!("../../../assets/brands/groq.png"),
    ),
    (
        BrandIconKey::Xai,
        include_bytes!("../../../assets/brands/xai.png"),
    ),
    (
        BrandIconKey::Mistral,
        include_bytes!("../../../assets/brands/mistral.png"),
    ),
    (
        BrandIconKey::Together,
        include_bytes!("../../../assets/brands/together.png"),
    ),
    (
        BrandIconKey::Fireworks,
        include_bytes!("../../../assets/brands/fireworks.png"),
    ),
    (
        BrandIconKey::Cerebras,
        include_bytes!("../../../assets/brands/cerebras.png"),
    ),
    (
        BrandIconKey::Cursor,
        include_bytes!("../../../assets/brands/cursor.png"),
    ),
    (
        BrandIconKey::Copilot,
        include_bytes!("../../../assets/brands/copilot.png"),
    ),
    (
        BrandIconKey::Ollama,
        include_bytes!("../../../assets/brands/ollama.png"),
    ),
    (
        BrandIconKey::LmStudio,
        include_bytes!("../../../assets/brands/lmstudio.png"),
    ),
    (
        BrandIconKey::Vllm,
        include_bytes!("../../../assets/brands/vllm.png"),
    ),
    (
        BrandIconKey::HuggingFace,
        include_bytes!("../../../assets/brands/huggingface.png"),
    ),
];

/// Decodes a bundled PNG byte slice into RGBA8 pixels cleanly (zero unsafe).
pub fn decode_png_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let buf_len = reader.output_buffer_size()?;
    let mut buf = vec![0u8; buf_len];
    let info = reader.next_frame(&mut buf).ok()?;
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => return None,
    };
    Some((info.width, info.height, rgba))
}

/// GPU-resident atlas of official full-color brand icons uploaded once during `App::setup`.
#[derive(Debug, Clone, Default)]
pub struct BrandTextureAtlas {
    map: HashMap<BrandIconKey, ImageId>,
}

impl BrandTextureAtlas {
    pub fn load(ctx: &mut Context) -> Self {
        let mut map = HashMap::with_capacity(BRAND_PNGS.len());
        for &(key, bytes) in BRAND_PNGS {
            if let Some((w, h, rgba)) = decode_png_rgba(bytes) {
                map.insert(key, ctx.add_image(w, h, rgba));
            }
        }
        Self { map }
    }

    pub fn is_loaded(&self) -> bool {
        !self.map.is_empty()
    }

    pub fn get(&self, key: BrandIconKey) -> Option<ImageId> {
        self.map.get(&key).copied()
    }

    /// Infers the best full-color brand icon from any node/orchestrator/model/url/backend combo.
    pub fn infer(
        name: &str,
        model: &str,
        url: Option<&str>,
        backend: Option<BackendKind>,
    ) -> Option<BrandIconKey> {
        let hay = format!(
            "{} {} {}",
            name.trim().to_ascii_lowercase(),
            model.trim().to_ascii_lowercase(),
            url.unwrap_or("").trim().to_ascii_lowercase()
        );
        let m = model.trim().to_ascii_lowercase();

        if hay.contains("antigravity") {
            return Some(BrandIconKey::Antigravity);
        }
        if hay.contains("colab") {
            return Some(BrandIconKey::Colab);
        }
        if hay.contains("vertex") || hay.contains("aiplatform.googleapis") {
            return Some(BrandIconKey::Vertex);
        }
        if hay.contains("claude") || hay.contains("anthropic") {
            return Some(BrandIconKey::Claude);
        }
        if hay.contains("gemini") || hay.contains("generativelanguage.googleapis") {
            return Some(BrandIconKey::Gemini);
        }
        if hay.contains("cursor") {
            return Some(BrandIconKey::Cursor);
        }
        if hay.contains("copilot") || hay.contains("githubcopilot") {
            return Some(BrandIconKey::Copilot);
        }
        if hay.contains("kimi") || hay.contains("moonshot") {
            return Some(BrandIconKey::Kimi);
        }
        if hay.contains("nous") || hay.contains("hermes-3") || hay.contains("hermes-4") {
            return Some(BrandIconKey::Nous);
        }
        if hay.contains("openrouter") {
            return Some(BrandIconKey::OpenRouter);
        }
        if hay.contains("deepseek") {
            return Some(BrandIconKey::DeepSeek);
        }
        if hay.contains("groq") {
            return Some(BrandIconKey::Groq);
        }
        if hay.contains("xai") || hay.contains("x.ai") || hay.contains("grok") {
            return Some(BrandIconKey::Xai);
        }
        if hay.contains("mistral") || hay.contains("codestral") || hay.contains("devstral") {
            return Some(BrandIconKey::Mistral);
        }
        if hay.contains("together") {
            return Some(BrandIconKey::Together);
        }
        if hay.contains("fireworks") {
            return Some(BrandIconKey::Fireworks);
        }
        if hay.contains("cerebras") {
            return Some(BrandIconKey::Cerebras);
        }
        if hay.contains("openai")
            || hay.contains("chatgpt")
            || hay.contains("codex")
            || m.starts_with("gpt-")
            || m.starts_with("o3")
            || m.starts_with("o4")
        {
            return Some(BrandIconKey::OpenAi);
        }
        if hay.contains("ollama") || backend == Some(BackendKind::Ollama) {
            return Some(BrandIconKey::Ollama);
        }
        if hay.contains("lmstudio") || hay.contains("lm studio") || backend == Some(BackendKind::LmStudio) {
            return Some(BrandIconKey::LmStudio);
        }
        if hay.contains("vllm") || backend == Some(BackendKind::Vllm) {
            return Some(BrandIconKey::Vllm);
        }
        if hay.contains("huggingface") || hay.contains("hf.co") {
            return Some(BrandIconKey::HuggingFace);
        }
        None
    }

    pub fn image_for(
        &self,
        name: &str,
        model: &str,
        url: Option<&str>,
        backend: Option<BackendKind>,
    ) -> Option<ImageId> {
        Self::infer(name, model, url, backend).and_then(|k| self.get(k))
    }
}

/// Paints a crisp dark OLED medallion disc containing a full-color brand GPU texture.
pub fn draw_brand_texture_medallion(
    p: &mut Painter<'_>,
    center: Vec2,
    radius: f32,
    img: ImageId,
    rim_color: Color,
) {
    let r = radius.max(5.0);
    let med = Rect::from_center_size(center, Vec2::splat(r * 2.0));
    p.fill(med, Corner::Capsule, BG_BLACK.lerp(rim_color, 0.12).alpha(0.90));
    p.stroke(med, Corner::Capsule, 1.0, rim_color.alpha(0.68));
    let icon_side = (r * 1.46).max(7.0);
    let icon_r = Rect::from_center_size(center, Vec2::splat(icon_side));
    p.image(
        icon_r,
        Corner::Radius(2.0),
        img,
        rect(0.0, 0.0, 1.0, 1.0),
        Color::WHITE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_22_bundled_brand_pngs_decode_to_64x64_rgba() {
        assert_eq!(BRAND_PNGS.len(), 22);
        for &(key, bytes) in BRAND_PNGS {
            let (w, h, rgba) =
                decode_png_rgba(bytes).unwrap_or_else(|| panic!("failed decoding {key:?}"));
            assert_eq!(w, 64, "{key:?} width");
            assert_eq!(h, 64, "{key:?} height");
            assert_eq!(rgba.len(), 64 * 64 * 4, "{key:?} rgba len");
        }
    }

    #[test]
    fn infer_brand_icon_matches_major_orchestrators_and_vendors() {
        assert_eq!(
            BrandTextureAtlas::infer("Antigravity · Local-AI-Dash", "", None, None),
            Some(BrandIconKey::Antigravity)
        );
        assert_eq!(
            BrandTextureAtlas::infer("Claude Code · FuzzerLLM", "", None, None),
            Some(BrandIconKey::Claude)
        );
        assert_eq!(
            BrandTextureAtlas::infer("colab", "Qwen3-32B", None, Some(BackendKind::Remote)),
            Some(BrandIconKey::Colab)
        );
        assert_eq!(
            BrandTextureAtlas::infer("nous", "Hermes-4-70B", None, Some(BackendKind::Remote)),
            Some(BrandIconKey::Nous)
        );
        assert_eq!(
            BrandTextureAtlas::infer("vertex", "gemini-2.5-pro", Some("https://us-central1-aiplatform.googleapis.com"), None),
            Some(BrandIconKey::Vertex)
        );
        assert_eq!(
            BrandTextureAtlas::infer("local", "qwen3:8b", None, Some(BackendKind::Ollama)),
            Some(BrandIconKey::Ollama)
        );
    }
}
