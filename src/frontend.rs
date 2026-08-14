//! M4: Python 前端子服务客户端（/text /ref）
use anyhow::Result;
use serde::Deserialize;

#[derive(Deserialize, Clone)]
pub struct TextFeature {
    pub phones_id: Vec<i64>,
    pub word2ph: Vec<i64>,
    pub norm_text: String,
    pub bert: Vec<Vec<f32>>, // [1024, N]
}

#[derive(Deserialize, Clone)]
pub struct RefFeature {
    pub prompt_semantic: Vec<i64>,
    pub refer_spec: Vec<Vec<f32>>, // [1025, T]
    pub sv_emb: Vec<f32>,            // [20480]
    pub sr: i64,
}

#[derive(Clone)]
pub struct FrontendClient {
    base: String,
}

impl FrontendClient {
    pub fn new(base: &str) -> Self {
        Self { base: base.to_string() }
    }
    pub async fn text(&self, text: &str, lang: &str, version: &str) -> Result<TextFeature> {
        let resp = reqwest::Client::new()
            .post(format!("{}/text", self.base))
            .json(&serde_json::json!({"text": text, "lang": lang, "version": version}))
            .send().await?
            .error_for_status()?
            .json::<TextFeature>().await.map_err(|e| anyhow::anyhow!("text json: {e}"))?;
        Ok(resp)
    }
    pub async fn export_ar(&self, weights_path: &str) -> Result<String> {
        let resp = reqwest::Client::new()
            .post(format!("{}/export_ar", self.base))
            .json(&serde_json::json!({"weights_path": weights_path}))
            .send().await?
            .error_for_status().map_err(|e| anyhow::anyhow!("export_ar http: {e}"))?
            .json::<serde_json::Value>().await
            .map_err(|e| anyhow::anyhow!("export_ar json: {e}"))?;
        resp["dir"].as_str().map(|s| s.to_string())
            .ok_or_else(|| anyhow::anyhow!("export_ar 失败: {resp}"))
    }
    pub async fn export_sovits(&self, weights_path: &str) -> Result<String> {
        let resp = reqwest::Client::new()
            .post(format!("{}/export_sovits", self.base))
            .json(&serde_json::json!({"weights_path": weights_path}))
            .send().await?
            .error_for_status().map_err(|e| anyhow::anyhow!("export_sovits http: {e}"))?
            .json::<serde_json::Value>().await
            .map_err(|e| anyhow::anyhow!("export_sovits json: {e}"))?;
        resp["dir"].as_str().map(|s| s.to_string())
            .ok_or_else(|| anyhow::anyhow!("export_sovits 失败: {resp}"))
    }
    pub async fn ref_audio(&self, path: &str, version: &str) -> Result<RefFeature> {
        let resp = reqwest::Client::new()
            .post(format!("{}/ref", self.base))
            .json(&serde_json::json!({"audio_path": path, "version": version}))
            .send().await?
            .error_for_status()?
            .json::<RefFeature>().await.map_err(|e| anyhow::anyhow!("ref json: {e}"))?;
        Ok(resp)
    }
}
