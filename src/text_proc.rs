//! chinese2 主流程（复刻：拼音→声母/韵母 → 变调 → 儿化 → phones+word2ph）
use crate::g2pw::G2PW;
use crate::jieba::Jieba;
use crate::tone_sandhi::ToneSandhi;

const INITIALS: [&str; 21] = [
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
];

const FINALS: [&str; 38] = [
    "i", "u", "ü", "a", "ia", "ua", "o", "uo", "e", "ie", "üe",
    "ai", "uai", "ei", "uei", "ao", "iao", "ou", "iou",
    "an", "ian", "uan", "üan", "en", "in", "uen", "ün",
    "ang", "iang", "uang", "eng", "ing", "ueng", "ong", "iong",
    "er", "ê", "v",
];

/// 韵母还原 + ü→v（复刻 pypinyin to_finals_tone3 语义：yu→v, jqx+u→v, nv/lv→v）
/// 输入可带声调数字（如 "yu2"），输出如 "v2"/"ve4"/"van2"/"vn1"（对拍 pypinyin）
pub fn convert_finals(pinyin: &str) -> String {
    let raw = pinyin.to_string();
    // 剥离尾部声调数字（0-5）——对拍 pypinyin：声调仅作后缀，不参与韵母匹配
    let (body, tone) = split_tone3(pinyin);
    // 零声母标志：raw 不含声母（bpmfdtnlgkhjqxzhchshrzcs+...）
    let has_initial = INITIALS.iter().any(|i| raw.starts_with(i));
    let mut p = body.to_string();

    // y 开头：yu->ü, yi->i, y->i（零声母）
    if p.starts_with('y') && p.chars().count() > 1 {
        let chars: Vec<char> = p.chars().collect();
        let first = chars[1];
        if "uūúǔù".contains(first) { p = "ü".to_string() + &chars[2..].iter().collect::<String>(); }
        else if "iīíǐì".contains(first) { p = chars[1..].iter().collect(); }
        else { p = "i".to_string() + &chars[1..].iter().collect::<String>(); }
    }
    if p.starts_with('w') && p.chars().count() > 1 {
        let chars: Vec<char> = p.chars().collect();
        let first = chars[1];
        if "uūúǔù".contains(first) { p = chars[1..].iter().collect(); }
        else { p = "u".to_string() + &chars[1..].iter().collect::<String>(); }
    }
    // jqx + u -> ü（须在 un/iu/ui 改写前：jun->jün 而非 juen，保证 jv 系列直通）
    // 覆盖 ju/qu/xu/jue/que/xue/juan/quan/xuan/jun/qun/xun
    let jqx_uv = if let Some(c0) = p.chars().next() {
        let c1 = p.chars().nth(1);
        (c0 == 'j' || c0 == 'q' || c0 == 'x') && c1 == Some('u')
    } else { false };
    if jqx_uv {
        let mut chars: Vec<char> = p.chars().collect();
        chars[1] = 'ü';
        p = chars.into_iter().collect();
    }
    // iou/uei/uen 还原（仅带声母时；零声母 yun->vn 不得变 yuen；
    // jqx 已换 ü，jün/jüe 等不再触发 un/ui/iu 改写）
    if has_initial {
        if p.ends_with("ui") { p = p.replace("ui", "uei"); }
        else if p.ends_with("iu") { p = p.replace("iu", "iou"); }
        else if p.ends_with("un") { p = p.replace("un", "uen"); }
    }
    // ü 系列 -> v 系列（pypinyin to_finals_tone3 用 v 表示 ü）
    let mut p2 = String::new();
    for ch in p.chars() {
        if ch == 'ü' { p2.push('v'); } else { p2.push(ch); }
    }
    // FINALS 检查（去声调后；FINALS 同时含 ü 与 v 两种写法）
    // 若带声母（如 ju->jv），剥离声母后韵母（v）也应匹配——故构造 韵母-only 候选
    let base_full: String = p2.chars().filter(|c| !c.is_ascii_digit()).collect();
    let fin_only: String = if let Some(f) = INITIALS.iter().find(|i| base_full.starts_with(**i)) {
        base_full[f.len()..].to_string()
    } else { base_full.clone() };
    let fin_alt = fin_only.replace('v', "ü");
    let ok = FINALS.contains(&base_full.as_str())
        || FINALS.contains(&fin_only.as_str())
        || FINALS.contains(&fin_alt.as_str());
    if !ok { return raw; }
    match tone {
        Some(n) => format!("{p2}{n}"),
        None => p2,
    }
}

fn get_initials(pinyin: &str, strict: bool) -> String {
    for i in INITIALS { if pinyin.starts_with(i) { return i.to_string(); } }
    String::new()
}

fn get_finals(pinyin: &str, _strict: bool) -> String {
    let p0 = pinyin.to_string();
    let p = convert_finals(&p0);
    let ini = get_initials(&p, true);
    let mut fin: String = p[ini.chars().count()..].to_string();
    // 韵母简写还原（Python convert_finals 的一部分）
    if fin.ends_with("ui") { fin = format!("{}uei", &fin[..fin.len() - 2]); }
    else if fin.ends_with("iu") { fin = format!("{}iou", &fin[..fin.len() - 2]); }
    else if fin.ends_with("un") { fin = format!("{}uen", &fin[..fin.len() - 2]); }
    fin
}

/// TONE3 转 finals_tone3（复刻 to_finals_tone3）
/// 输入 TONE3 如 "ni3"、"de5"
pub fn to_finals_tone3(pinyin: &str) -> String {
    // 提取尾部数字（调号）
    let (base, number) = split_tone3(pinyin);
    // 韵母（去声母）
    let finals = get_finals(&base, true);
    if finals.is_empty() { return String::new(); }
    match number {
        Some(n) => format!("{finals}{n}"),
        None => {
            // 无数字：若是轻声 5 补上（neutral_tone_with_five）
            if pinyin.ends_with('5') { format!("{finals}5") }
            else { finals }
        }
    }
}

/// 拆分 TONE3 拼音的声调数字
fn split_tone3(pinyin: &str) -> (String, Option<char>) {
    let chars: Vec<char> = pinyin.chars().collect();
    if let Some(&c) = chars.last() {
        if c.is_ascii_digit() {
            let base: String = chars[..chars.len() - 1].iter().collect();
            return (base, Some(c));
        }
    }
    (pinyin.to_string(), None)
}

pub fn to_initials(pinyin: &str) -> String {
    get_initials(pinyin, true)
}

/// 多音字纠正（复刻 correct_pronunciation + pp_dict）
pub struct CorrectDict { pub map: std::collections::HashMap<String, Vec<String>> }
impl CorrectDict {
    pub fn load(path: &str) -> Self {
        let raw = std::fs::read_to_string(path).unwrap_or_default();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap_or(serde_json::Value::Null);
        let mut map = std::collections::HashMap::new();
        if let Some(o) = v.as_object() {
            for (k, arr) in o {
                let vals: Vec<String> = arr.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                map.insert(k.clone(), vals);
            }
        }
        Self { map }
    }
    pub fn correct(&self, word: &str, pinyins: &[String]) -> Vec<String> {
        let mut result = pinyins.to_vec();
        if let Some(nps) = self.map.get(word) {
            if !nps.is_empty() { return nps.clone(); }
        }
        let chars: Vec<char> = word.chars().collect();
        for (i, ch) in chars.iter().enumerate() {
            if let Some(wp) = self.map.get(&ch.to_string()) {
                if !wp.is_empty() && i < result.len() { result[i] = wp[0].clone(); }
            }
        }
        result
    }
}

/// 儿化音（复刻 _merge_erhua：简化版，覆盖常用 - 完善版整合 erhua_sets）
fn merge_erhua(initials: &[String], finals: &[String], word: &str, pos: &str) -> (Vec<String>, Vec<String>) {
    let _ = pos;
    let mut nf = finals.to_vec();
    // fix er1 -> er2
    let wc: Vec<char> = word.chars().collect();
    for i in 0..nf.len() {
        let is_last = i == nf.len() - 1;
        let is_er = wc.get(i) == Some(&'儿');
        let is_er1 = nf[i] == "er1";
        if is_last && is_er && is_er1 { nf[i] = "er2".to_string(); }
    }
    // 儿化核心：末字 儿 + er2/er5 -> 与前字同韵
    if !wc.is_empty() && wc[wc.len() - 1] == '儿' && nf.len() == wc.len() {
        let last = nf.last().cloned().unwrap_or_default();
        if (last.starts_with("er2") || last.starts_with("er5")) && nf.len() >= 2 {
            let prev_last_char = nf[nf.len() - 2].chars().last().unwrap_or(' ').to_string();
            let lidx = nf.len() - 1;
            nf[lidx] = format!("er{}", prev_last_char);
        }
    }
    (initials.to_vec(), nf)
}
/// 句子拼音 -> phones+word2ph（复刻 chinese2._g2p 的 G2PW 路径 + 组装）
pub struct ZhText {
    pub phones: Vec<String>,
    pub word2ph: Vec<usize>,
}

/// 组装 phones（复刻 _g2p 后段：c+v -> pinyin -> symbol）
fn p2s_map() -> &'static std::collections::HashMap<&'static str, &'static str> {
    use std::sync::OnceLock;
    static P2S: OnceLock<std::collections::HashMap<&'static str, &'static str>> = OnceLock::new();
    P2S.get_or_init(|| crate::opencpop_map::OPENCPOP.iter().copied().collect())
}

fn assemble_phones(seg: &str, seg_cut: &[(String, String)], pinyins: &[String], correct: &CorrectDict) -> (Vec<String>, Vec<usize>) {
    let p2s: &std::collections::HashMap<&'static str, &'static str> = p2s_map();
    let mut phones_list: Vec<String> = Vec::new();
    let mut word2ph: Vec<usize> = Vec::new();
    let mut pre_word_length = 0usize;
    for (word, pos) in seg_cut {
        let wchars: Vec<char> = word.chars().collect();
        let now = pre_word_length + wchars.len();
        if pos == "eng" { pre_word_length = now; continue; }
        let word_pinyins: &[String] = &pinyins[pre_word_length..now.min(pinyins.len())];
        let word_pinyins = correct.correct(word, word_pinyins);
        let mut sub_initials: Vec<String> = Vec::new();
        let mut sub_finals: Vec<String> = Vec::new();
        for pinyin in &word_pinyins {
            if let Some(c0) = pinyin.chars().next() {
                if c0.is_alphabetic() {
                    sub_initials.push(to_initials(pinyin));
                    sub_finals.push(to_finals_tone3(pinyin));
                } else {
                    sub_initials.push(pinyin.clone());
                    sub_finals.push(pinyin.clone());
                }
            }
        }
        pre_word_length = now;
        // tone_sandhi（一/不/轻声/三声）
        static TS: std::sync::OnceLock<ToneSandhi> = std::sync::OnceLock::new();
        let ts = TS.get_or_init(ToneSandhi::new);
        ts.modified_tone(word, pos, &mut sub_finals);
        // 儿化
        let (si2, sf2) = merge_erhua(&sub_initials, &sub_finals, word, pos);
        for (c, v) in si2.iter().zip(sf2.iter()) {
            let raw_pinyin = format!("{c}{v}");
            if c == v {
                // 标点
                let phone = vec![c.clone()];
                phones_list.extend(phone);
                word2ph.push(1);
            } else {
                let vchars: Vec<char> = v.chars().collect();
                if vchars.is_empty() {
                    phones_list.push(c.clone());
                    word2ph.push(1);
                    continue;
                }
                let mut v_without_tone: String = vchars[..vchars.len() - 1].iter().collect();
                let tone = vchars.last().copied().unwrap_or(' ');
                let mut pinyin = format!("{c}{v_without_tone}");
                if c.is_empty() == false {
                    let v_rep = [("uei", "ui"), ("iou", "iu"), ("uen", "un")];
                    if let Some(r) = v_rep.iter().find(|(k, _)| *k == v_without_tone) {
                        v_without_tone = r.1.to_string();
                        pinyin = format!("{c}{}", r.1);
                    }
                } else {
                    let pinyin_rep = [("ing", "ying"), ("i", "yi"), ("in", "yin"), ("u", "wu")];
                    if pinyin_rep.iter().any(|(k, _)| *k == pinyin) {
                        let r = pinyin_rep.iter().find(|(k, _)| *k == pinyin).unwrap();
                        pinyin = r.1.to_string();
                    } else {
                        let single_rep = [("v", "yu"), ("e", "e"), ("i", "y"), ("u", "w")];
                        if let Some(p0) = pinyin.chars().next() {
                            if let Some(r) = single_rep.iter().find(|(k, _)| k.chars().next() == Some(p0)) {
                                pinyin = format!("{}{}", r.1, &pinyin[1..]);
                            }
                        }
                    }
                }
                let pinyin = pinyin;
                if let Some(sym) = p2s.get(pinyin.as_str()) {
                    let mut sp = sym.split(' ');
                    let new_c = sp.next().unwrap_or("").to_string();
                    let new_v = sp.next().unwrap_or("").to_string();
                    let new_v = new_v + &tone.to_string();
                    phones_list.push(new_c);
                    phones_list.push(new_v);
                    word2ph.push(2);
                } else {
                    // 拼音不在表（如 er 等）：直接输出
                    phones_list.push(pinyin.clone());
                    word2ph.push(1);
                }
            }
        }
    }
    (phones_list, word2ph)
}

/// 主入口（对齐 chinese2.g2p：text -> phones, word2ph）
/// 逐句：g2p(text) 分段 -> 每段 _g2p
pub fn chinese2_g2p_rust(
    text: &str,
    jieba: &Jieba,
    g2pw: &mut G2PW,
    correct: &CorrectDict,
) -> (Vec<String>, Vec<usize>) {
    // 简化分段：按标点切（g2p 的 pattern）
    let mut sentences = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if "!?…,.".contains(ch) {
            sentences.push(cur.clone());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() { sentences.push(cur); }
    let mut all_phones = Vec::new();
    let mut all_w2ph = Vec::new();
    for seg in sentences {
        // 去英文
        let seg: String = seg.chars().filter(|c| !c.is_ascii_alphabetic()).collect();
        // jieba 分词+词性
        let raw_cut = jieba.lcut(&seg);
        let ts = ToneSandhi::new();
        // g2pw 整句拼音
        let pinyins = g2pw.lazy_pinyin_raw(&seg);
        // word_finals（每词的 finals_tone3，供三声合并检测）
        let mut word_finals: Vec<Vec<String>> = Vec::new();
        {
            let mut pos = 0usize;
            for (w, _) in &raw_cut {
                let n = w.chars().count();
                let slice: &[String] = &pinyins[pos..(pos + n).min(pinyins.len())];
                let fins: Vec<String> = slice.iter().map(|p| to_finals_tone3(p)).collect();
                word_finals.push(fins);
                pos += n;
            }
        }
        let seg_cut: Vec<(String, String)> = ts.pre_merge_for_modify(&raw_cut, &word_finals);
        let (ph, w2p) = assemble_phones(&seg, &seg_cut, &pinyins, correct);
        all_phones.extend(ph);
        all_w2ph.extend(w2p);
    }
    (all_phones, all_w2ph)
}

/// BERT 特征提取（对齐 TextPreprocessor.get_bert_feature）
/// norm_text -> tokenize -> bert_zh.onnx -> features[1024, len(phones)] (word2ph repeat)
pub fn bert_feature_zh(
    norm_text: &str,
    word2ph: &[usize],
    session: &mut ort::session::Session,
    tokenizer: &crate::tokenizer::BertTokenizer,
) -> anyhow::Result<Vec<f32>> {
    use ndarray::Array;
    use ort::value::Tensor;
    // tokenize（含 [CLS]/[SEP]）
    let (ids, _tt, am) = tokenizer.encode(norm_text);
    let n = ids.len();
    let ids_t: ort::value::Tensor<i64> = Tensor::from_array(Array::from_shape_vec((1usize, n), ids)?)?;
    let am_t: ort::value::Tensor<i64> = Tensor::from_array(Array::from_shape_vec((1usize, n), am)?)?;
    let feed: Vec<(String, ort::session::SessionInputValue)> = vec![
        ("input_ids".into(), ids_t.into()),
        ("attention_mask".into(), am_t.into()),
    ];
    let out = session.run(feed).map_err(|e| anyhow::anyhow!("bert run: {:?}", e))?;
    let (_sh, feat) = out[0].try_extract_tensor::<f32>()?;
    // feat: bert_zh.onnx 输出 features[1024, seq]（已隐含 [1:-1] 去 CLS/SEP? 实测 seq=37==字符数）
    // C-order 内存线性索引：seq 在前 -> feat[seq_idx * 1024 + dim_idx]
    let dim = 1024usize;
    let seq = feat.len() / dim;
    if std::env::var("BERT_DBG").is_ok() { eprintln!("bert seq={} w2ph_len={} feat_len={}", seq, word2ph.len(), feat.len()); }
    // BERT 长度不足保护：seq（BERT 有效 token 数）应 >= word2ph（音素数）。
    // 若 BERT 因超长被截断（seq < word2ph），静默 `seq.min` 会生成长度不匹配/错位音素 → 报错暴露（对齐上游拒绝）。
    if seq < word2ph.len() {
        anyhow::bail!(
            "BERT 特征长度不足: seq={seq} < word2ph={}（文本过超 BERT 上下文被截断）。建议拆分文本。norm={:?}",
            word2ph.len(),
            norm_text.chars().take(60).collect::<String>()
        );
    }
    // phone-major 中间（每 phone = token i 的 1024 维重复）
    let mut phone_major: Vec<f32> = Vec::with_capacity(dim * word2ph.iter().sum::<usize>());
    for i in 0..seq {
        let rep = word2ph[i];
        for _ in 0..rep {
            for d in 0..dim {
                phone_major.push(feat[d * seq + i]);
            }
        }
    }
    // gold npz 是 [dim][phone] 列优先 -> 输出需 dim-major（[dim*nphone] 线性）
    let nphone = phone_major.len() / dim;
    let mut phone_feat: Vec<f32> = Vec::with_capacity(phone_major.len());
    for d in 0..dim {
        for p in 0..nphone {
            phone_feat.push(phone_major[p * dim + d]);
        }
    }
    Ok(phone_feat)
}
