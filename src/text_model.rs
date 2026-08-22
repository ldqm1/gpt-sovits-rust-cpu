//! Rust 文本特征模型：/text 全链路（归一化+音素化+BERT）
use crate::g2pw::G2PW;
use crate::jieba::Jieba;
use crate::text_norm;
use crate::text_proc::{CorrectDict, chinese2_g2p_rust, bert_feature_zh};
use crate::tokenizer::BertTokenizer;
use ort::session::Session;
use std::collections::HashMap;

pub struct TextModel {
    pub jieba: Jieba,
    pub g2pw: std::sync::Mutex<G2PW>,
    pub correct: CorrectDict,
    pub bert: std::sync::Mutex<Session>,
    pub tokenizer: BertTokenizer,
    pub symbols_id: HashMap<String, i64>,
    pub t2s: HashMap<char, char>,
}

impl TextModel {
    pub fn load(assets: &str, export: &str, tokenizer_path: &str, bert_onnx: &str) -> anyhow::Result<Self> {
        let jieba = Jieba::load(&format!("{export}/dict.json"), export)?;
        let g2pw = G2PW::load(assets, assets, tokenizer_path)?;
        let correct = CorrectDict::load(&format!("{export}/polyphonic_rep.json"));
        let tokenizer = BertTokenizer::from_tokenizer_json(tokenizer_path)?;
        let b = Session::builder().map_err(|e| anyhow::anyhow!("{:?}", e))?;
        let b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All).map_err(|e| anyhow::anyhow!("{:?}", e))?;
        let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|e| anyhow::anyhow!("{:?}", e))?;
        let bert = b.commit_from_file(bert_onnx).map_err(|e| anyhow::anyhow!("{:?}", e))?;
        let raw = std::fs::read_to_string(&format!("{export}/symbols2_id.json"))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let mut symbols_id = HashMap::new();
        if let Some(o) = v.as_object() { for (k, val) in o { symbols_id.insert(k.clone(), val.as_i64().unwrap_or(0)); } }
        let t2s = text_norm::make_t2s_from_source();
        Ok(Self { jieba, g2pw: std::sync::Mutex::new(g2pw), correct, bert: std::sync::Mutex::new(bert), tokenizer, symbols_id, t2s })
    }

    /// 全流程：raw text -> phones_id / word2ph / bert / norm
    pub fn extract(&self, text: &str) -> anyhow::Result<(Vec<i64>, Vec<i64>, Vec<f32>, String)> {
        // 1) 归一化 + 标点替换
        let sents = text_norm::normalize_zh(text, &self.t2s);
        let mut norm = sents.join("");
        norm = text_norm::replace_punctuation_zh(&norm);
        // 2) 音素化
        let mut g = self.g2pw.lock().unwrap();
        let (phones, w2ph) = chinese2_g2p_rust(&norm, &self.jieba, &mut g, &self.correct);
        drop(g);
        // 3) phones -> symbols2 id
        let phones_id: Vec<i64> = phones.iter().map(|s| *self.symbols_id.get(s).unwrap_or(&0)).collect();
        let w2ph_i: Vec<i64> = w2ph.iter().map(|&x| x as i64).collect();
        // 4) BERT
        let mut bs = self.bert.lock().unwrap();
        let bert = bert_feature_zh(&norm, &w2ph, &mut bs, &self.tokenizer)?;
        Ok((phones_id, w2ph_i, bert, norm))
    }
}