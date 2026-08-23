//! 中文文本规范化（复刻 zh_normalization：日期/时间/电话/温度/量词/数学/数字）
use std::collections::HashMap;
use std::sync::OnceLock;
use regex::Regex;

const DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

// 正则一次性编译缓存（编译成本远高于匹配；保持原 `if let Ok(re)` 错误语义）
static RE_TEMPERATURE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_TIME_RANGE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_TIME: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_DATE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_PERCENT: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_DECIMAL: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_QUANT: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_DEFAULT_NUM: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_NUM_FALLBACK: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();

pub fn make_t2s_from_source() -> HashMap<char, char> {
    let src = std::fs::read_to_string("GPT_SoVITS/text/zh_normalization/char_convert.py").unwrap_or_default();
    let mut map = HashMap::new();
    let extract = |name: &str| -> String {
        let pat = format!("{name} = \"");
        if let Some(start) = src.find(&pat) {
            let s = start + pat.len();
            if let Some(end) = src[s..].find('\"') { return src[s..s + end].to_string(); }
        }
        String::new()
    };
    for (t, s) in extract("traditional_characters").chars().zip(extract("simplified_characters").chars()) {
        map.insert(t, s);
    }
    map
}

pub fn tranditional_to_simplified(text: &str, t2s: &HashMap<char, char>) -> String {
    text.chars().map(|c| *t2s.get(&c).unwrap_or(&c)).collect()
}

fn f2h(c: char) -> char {
    let code = c as u32;
    // F2H_ASCII_LETTERS + F2H_DIGITS + F2H_SPACE（只转字母数字，标点保留全角）
    if (0xFF21..=0xFF3A).contains(&code) || (0xFF41..=0xFF5A).contains(&code) || (0xFF10..=0xFF19).contains(&code) {
        char::from_u32(code - 0xFEE0).unwrap_or(c)
    } else if code == 0x3000 { ' ' } else { c }
}

fn _get_value(value: &str, use_zero: bool) -> Vec<String> {
    let stripped = value.trim_start_matches('0');
    if stripped.is_empty() { return vec![]; }
    let cnt = stripped.chars().count();
    if cnt == 1 {
        let d = stripped.chars().next().unwrap() as u32 - '0' as u32;
        if use_zero && stripped.len() < value.len() { return vec!["零".into(), DIGITS[d as usize].into()]; }
        return vec![DIGITS[d as usize].into()];
    }
    let units: [(usize, &str); 5] = [(1, "十"), (2, "百"), (3, "千"), (4, "万"), (8, "亿")];
    let mut largest = 1usize;
    for (p, _) in units.iter() { if *p < cnt { largest = *p; } }
    let first: String = stripped.chars().take(cnt - largest).collect();
    let second: String = stripped.chars().skip(cnt - largest).collect();
    let unit = units.iter().find(|(p, _)| *p == largest).map(|(_, u)| *u).unwrap_or("");
    let mut r = _get_value(&first, use_zero);
    r.push(unit.to_string());
    r.extend(_get_value(&second, use_zero));
    r
}

fn verbalize_cardinal(value: &str) -> String {
    if value.is_empty() { return String::new(); }
    let stripped = value.trim_start_matches('0');
    if stripped.is_empty() { return "零".into(); }
    let result = _get_value(stripped, true).join("");
    let chars: Vec<char> = result.chars().collect();
    if chars.len() >= 2 && chars[0] == '一' && chars[1] == '十' { chars[1..].iter().collect() } else { result }
}

fn verbalize_digit(value: &str, alt_one: bool) -> String {
    let mut r: String = value.chars().map(|c| DIGITS[c as usize - '0' as usize]).collect();
    if alt_one { r = r.replace('一', "幺"); }
    r
}

pub fn num2str(value: &str) -> String {
    let parts: Vec<&str> = value.split('.').collect();
    let (integer, mut decimal) = if parts.len() == 1 { (parts[0], String::new()) }
    else if parts.len() == 2 { (parts[0], parts[1].to_string()) } else { return value.into(); };
    let mut result = verbalize_cardinal(integer);
    if decimal.ends_with('0') { decimal = decimal.trim_end_matches('0').to_string() + "0"; }
    else { decimal = decimal.trim_end_matches('0').to_string(); }
    if !decimal.is_empty() {
        if result.is_empty() { result = "零".into(); }
        result += &format!("点{}", verbalize_digit(&decimal, false));
    }
    result
}

fn time_num2str(s: &str) -> String {
    let result = num2str(s.trim_start_matches('0'));
    if s.starts_with('0') { "零".to_string() + &result } else { result }
}

/// 温度
fn replace_temperature(m: &regex::Captures) -> String {
    let sign = m.get(1).map(|x| x.as_str()).unwrap_or("");
    let temp = m.get(2).map(|x| x.as_str()).unwrap_or("");
    let unit = m.get(3).map(|x| x.as_str()).unwrap_or("");
    let sign = if sign.is_empty() { "" } else { "零下" };
    let temp = num2str(temp);
    let unit = if unit == "摄氏度" { "摄氏度" } else { "度" };
    format!("{sign}{temp}{unit}")
}

/// 时间（含范围）
fn replace_time(m: &regex::Captures) -> String {
    let is_range = m.len() > 10;
    let h = m.get(1).map(|x| x.as_str()).unwrap_or("");
    let mi = m.get(2).map(|x| x.as_str()).unwrap_or("");
    let sec = m.get(4).map(|x| x.as_str()).unwrap_or("");
    let mut result = format!("{}点", num2str(h));
    if !mi.trim_start_matches('0').is_empty() {
        if mi.trim_start_matches('0') == "30" { result += "半"; }
        else { result += &format!("{}分", time_num2str(mi)); }
    }
    if !sec.is_empty() && !sec.trim_start_matches('0').is_empty() { result += &format!("{}秒", time_num2str(sec)); }
    if is_range {
        let h2 = m.get(6).map(|x| x.as_str()).unwrap_or("");
        let mi2 = m.get(7).map(|x| x.as_str()).unwrap_or("");
        let sec2 = m.get(9).map(|x| x.as_str()).unwrap_or("");
        result += "至";
        result += &format!("{}点", num2str(h2));
        if !mi2.trim_start_matches('0').is_empty() {
            if mi2.trim_start_matches('0') == "30" { result += "半"; }
            else { result += &format!("{}分", time_num2str(mi2)); }
        }
        if !sec2.is_empty() && !sec2.trim_start_matches('0').is_empty() { result += &format!("{}秒", time_num2str(sec2)); }
    }
    result
}

/// 手机号/固话替换（对齐 Python：手机号首位1+后缀，固话0开头或400；数字逐位幺读音，-读"减"）
fn replace_phones(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if c.is_ascii_digit() {
            // 收集数字串
            let mut j = i;
            let mut digits = String::new();
            while j < n && (chars[j].is_ascii_digit() || chars[j] == '-') {
                digits.push(chars[j]);
                j += 1;
            }
            // 判断是否电话
            let pure_digits: String = digits.chars().filter(|x| *x != '-').collect();
            let is_mobile = pure_digits.len() == 11 && pure_digits.starts_with('1');
            let is_tel = pure_digits.len() >= 7 && pure_digits.len() <= 12 &&
                (pure_digits.starts_with('0') || pure_digits == "400");
            if is_mobile || is_tel {
                let mut conv = String::new();
                for dch in digits.chars() {
                    if dch == '-' { conv.push('减'); }
                    else { conv.push_str(DIGITS[dch as usize - '0' as usize]); }
                }
                // 电话/手机号均用 alt_one（幺）
                conv = conv.replace('一', "幺");
                out.push_str(&conv);
                i = j;
                continue;
            }
            // 非电话：保留原字符
            out.push(c);
            i += 1;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// 主入口（对标 TextNormalizer.normalize 的 zh 路径）
pub fn normalize_zh(text: &str, t2s: &HashMap<char, char>) -> Vec<String> {
    // 1) _split
    let mut t = text.replace(' ', "");
    let filter: &[char] = &['—', '《', '》', '【', '】', '<', '>', '{', '}', '(', ')', '（', '）', '#', '&', '@', '“', '”', '^', '_', '|', '\\'];
    let cleaned: String = t.chars().filter(|c| !filter.contains(c)).collect();
    let mut sents = Vec::new();
    let mut cur = String::new();
    for ch in cleaned.chars() {
        cur.push(ch);
        if matches!(ch, '：' | '、' | '，' | '；' | '。' | '？' | '！' | ',' | ';' | '?' | '!') {
            sents.push(cur.clone()); cur.clear();
        }
    }
    if !cur.trim().is_empty() { sents.push(cur); }
    sents.iter().map(|s| normalize_sentence(s, t2s)).collect()
}

pub fn normalize_sentence(sentence: &str, t2s: &HashMap<char, char>) -> String {
    let mut s = tranditional_to_simplified(sentence, t2s);
    s = s.chars().map(f2h).collect();
    // 温度
    if let Ok(re) = RE_TEMPERATURE.get_or_init(|| Regex::new(crate::norm_re::RE_TEMPERATURE)) {
        s = re.replace_all(&s, replace_temperature).to_string();
    }
    // 时间范围 + 时间
    if let Ok(re) = RE_TIME_RANGE.get_or_init(|| Regex::new(crate::norm_re::RE_TIME_RANGE)) {
        s = re.replace_all(&s, replace_time).to_string();
    }
    if let Ok(re) = RE_TIME.get_or_init(|| Regex::new(crate::norm_re::RE_TIME)) {
        s = re.replace_all(&s, replace_time).to_string();
    }
    // 日期（年/月/日）—— 在通用数字前
    if let Ok(re) = RE_DATE.get_or_init(|| Regex::new(crate::norm_re::RE_DATE)) {
        s = re.replace_all(&s, |caps: &regex::Captures| {
            let year = caps.get(1).map(|x| x.as_str()).unwrap_or("");
            let month = caps.get(3).map(|x| x.as_str()).unwrap_or("");
            let day = caps.get(5).map(|x| x.as_str()).unwrap_or("");
            let suf = caps.get(9).map(|x| x.as_str()).unwrap_or("");
            let mut r = String::new();
            if !year.is_empty() { r += &verbalize_digit(year, false); r += "年"; }
            if !month.is_empty() {
                let m = month.trim_start_matches('0');
                r += &format!("{}月", verbalize_cardinal(m));
            }
            if !day.is_empty() {
                let d = day.trim_start_matches('0');
                r += &format!("{}{}", verbalize_cardinal(d), suf);
            }
            r
        }).to_string();
    }
    // 百分号
    if let Ok(re) = RE_PERCENT.get_or_init(|| Regex::new(r"(-?)(\d+(\.\d+)?)%")) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            let sign = m.get(1).map(|x| x.as_str()).unwrap_or("");
            let pct = m.get(2).map(|x| x.as_str()).unwrap_or("");
            let sign = if sign.is_empty() { "" } else { "负" };
            format!("{sign}百分之{}", num2str(pct))
        }).to_string();
    }
    // 手机号 + 固话（手动扫描数字串，避免 lookbehind；匹配 Python RE_MOBILE_PHONE/RE_TELEPHONE 语义）
    s = replace_phones(&s);
    // 小数（RE_DECIMAL）
    if let Ok(re) = RE_DECIMAL.get_or_init(|| Regex::new(crate::norm_re::RE_DECIMAL)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            let pure = m.get(5).map(|x| x.as_str()).unwrap_or("");
            if !pure.is_empty() { return num2str(pure); }
            let sign = m.get(1).map(|x| x.as_str()).unwrap_or("");
            let number = m.get(2).map(|x| x.as_str()).unwrap_or("");
            let sign = if sign.is_empty() { "" } else { "负" };
            format!("{sign}{}", num2str(number))
        }).to_string();
    }
    // 量词（RE_QUANT: 数字+量词 -> 中文数词+量词，二->两）
    if let Ok(re) = RE_QUANT.get_or_init(|| Regex::new(crate::norm_re::RE_QUANT)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            let num = m.get(1).map(|x| x.as_str()).unwrap_or("");
            let extra = m.get(2).map(|x| x.as_str()).unwrap_or("");
            let q = m.get(3).map(|x| x.as_str()).unwrap_or("");
            let extra = if extra == "+" { "多".to_string() } else { extra.to_string() };
            let mut number = num2str(num);
            if number == "二" { number = "两".to_string(); }
            format!("{number}{extra}{q}")
        }).to_string();
    }
    // 三位以上数字逐位读（RE_DEFAULT_NUM）
    if let Ok(re) = RE_DEFAULT_NUM.get_or_init(|| Regex::new(crate::norm_re::RE_DEFAULT_NUM)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            verbalize_digit(m.get(0).unwrap().as_str(), true)
        }).to_string();
    }
    // 通用数字转汉字（fallback：连续数字串）
    if let Ok(re) = Regex::new(r"(\d+)(\.\d+)?") {
        s = re.replace_all(&s, |m: &regex::Captures| num2str(m.get(0).unwrap().as_str())).to_string();
    }
    s
}
/// chinese2 标点替换（rep_map：全角->半角）
pub fn replace_punctuation_zh(text: &str) -> String {
    let rep = [
        ("：", ","), ("；", ","), ("，", ","), ("。", "."), ("！", "!"), ("？", "?"),
        ("\n", "."), ("·", ","), ("、", ","), ("...", "…"), ("$", "."), ("/", ","),
        ("—", "-"), ("~", "…"), ("～", "…"),
    ];
    let mut s = text.to_string();
    for (k, v) in rep { s = s.replace(k, v); }
    s
}
