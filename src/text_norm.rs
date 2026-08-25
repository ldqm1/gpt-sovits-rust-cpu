//! 中文文本规范化（复刻 zh_normalization：日期/时间/电话/温度/量词/数学/数字）
//!
//! 已知上游怪癖（忠实复刻、非本实现缺陷；若上游修复需同步）：
//! - `5mm` → `五米米`（单位 mm 先替换为 米，后续 m 再替换一次）
//! - `2024/5/1` → `五分之二千零二十四每一`（RE_DATE2 与 RE_FRAC 竞争，`/` 后处理为 每）
use std::collections::HashMap;
use std::sync::OnceLock;
use regex::Regex;

const DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

// 正则一次性编译缓存（编译成本远高于匹配；保持原 `if let Ok(re)` 错误语义）
static RE_TEMPERATURE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_TIME_RANGE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_TIME: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_DATE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_DATE2: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_TO_RANGE: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_ASMD: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_POWER: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_FRAC: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_PERCENT: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_INTEGER: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
static RE_VERSION_NUM: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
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
    // 对齐上游：first/second 取「原始串」（含前导零），递归时 use_zero 补"零"（如 3004 -> 三千零四）
    let vchars: Vec<char> = value.chars().collect();
    let first: String = vchars[..vchars.len() - largest].iter().collect();
    let second: String = vchars[vchars.len() - largest..].iter().collect();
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

/// 分数（对齐上游 replace_frac: 分母分之分子）
fn replace_frac(m: &regex::Captures) -> String {
    let sign = m.get(1).map(|x| x.as_str()).unwrap_or("");
    let sign = if sign.is_empty() { "" } else { "负" };
    let nominator = num2str(m.get(2).map(|x| x.as_str()).unwrap_or(""));
    let denominator = num2str(m.get(3).map(|x| x.as_str()).unwrap_or(""));
    format!("{sign}{denominator}分之{nominator}")
}

/// 上标（对齐上游 replace_power: 的{N}次方）
fn replace_power_sup(m: &regex::Captures) -> String {
    const PMAP: &[(&str, &str); 13] = &[
        ("⁰", "0"), ("¹", "1"), ("²", "2"), ("³", "3"), ("⁴", "4"), ("⁵", "5"),
        ("⁶", "6"), ("⁷", "7"), ("⁸", "8"), ("⁹", "9"),
        ("ˣ", "x"), ("ʸ", "y"), ("ⁿ", "n"),
    ];
    let mut num = String::new();
    for ch in m.get(0).unwrap().as_str().chars() {
        if let Some((_, d)) = PMAP.iter().find(|(k, _)| k.chars().next() == Some(ch)) {
            num.push_str(d);
        }
    }
    format!("的{num}次方")
}

/// 版本号（对齐上游 replace_vrsion_num: 逐点分段 num2str）
fn replace_version_num(m: &regex::Captures) -> String {
    let v = m.get(1).map(|x| x.as_str()).unwrap_or("");
    v.split('.').map(num2str).collect::<Vec<_>>().join("点")
}

/// 单位换算（对齐上游 replace_measure：combine_quantifiers 前先做 m²→平方米 等）
/// 覆盖 RE_TO_RANGE 的 measure 单位 + 常见长度/重量/容量/面积单位。
fn replace_measure(s: &str) -> String {
    let t = [
        ("cm2", "平方厘米"), ("cm²", "平方厘米"), ("cm3", "立方厘米"), ("cm³", "立方厘米"),
        ("cm", "厘米"), ("db", "分贝"), ("ds", "毫秒"), ("kg", "千克"), ("km", "千米"),
        ("m2", "平方米"), ("m²", "平方米"), ("m³", "立方米"), ("m3", "立方米"),
        ("ml", "毫升"), ("m", "米"), ("mm", "毫米"), ("s", "秒"),
    ];
    let mut out = s.to_string();
    for (k, v) in t {
        if out.contains(k) {
            out = out.replace(k, v);
        }
    }
    out
}

/// 数字范围（对齐上游 RE_RANGE：`3~5` → `三到五`；lookbehind 用扫描替代）
/// 手动扫描 `数字[-~]数字`（数字可为负/小数），替换为 `A到B`
fn replace_ranges(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut out = String::new();
    let mut i = 0usize;
    while i < n {
        // 尝试从 i 起解析 [数字][-或~][数字]
        let c = chars[i];
        if c.is_ascii_digit() || c == '-' && i + 1 < n && chars[i + 1].is_ascii_digit() {
            // 解析第一个数字（含负号/小数）
            let mut j = i;
            if chars[j] == '-' { j += 1; }
            while j < n && (chars[j].is_ascii_digit() || chars[j] == '.') { j += 1; }
            let num1: String = chars[i..j].iter().collect();
            // 分隔符
            if j < n && (chars[j] == '~' || chars[j] == '～') {
                let mut k = j + 1;
                let mut num2_start = k;
                if k < n && chars[k] == '-' && k + 1 < n && chars[k + 1].is_ascii_digit() { k += 1; }
                while k < n && (chars[k].is_ascii_digit() || chars[k] == '.') { k += 1; }
                if k > num2_start {
                    let num2: String = chars[num2_start..k].iter().collect();
                    // 前向检测：前置不能是数字/算符（对齐 lookbehind），后置不能是数字（对齐 lookahead）
                    let prev_ok = i == 0 || !chars[i - 1].is_ascii_digit();
                    let next_ok = k >= n || !(chars[k].is_ascii_digit());
                    if prev_ok && next_ok {
                        out.push_str(&format!("{}到{}", num2str(&num1), num2str(&num2)));
                        i = k;
                        continue;
                    }
                }
            }
            // 未被范围匹配：前缀数字串原样输出
            let num1_s: String = chars[i..j].iter().collect();
            out.push_str(&num1_s);
            i = j;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// 运算式（对齐上游 replace_asmd + RE_TO_RANGE 的 ~ → 至）
fn replace_asmd_op(m: &regex::Captures) -> String {
    let lhs = m.get(1).map(|x| x.as_str()).unwrap_or("");
    let op = m.get(8).map(|x| x.as_str()).unwrap_or("");
    let rhs = m.get(9).map(|x| x.as_str()).unwrap_or("");
    let op_zh = match op { "+" => "加", "-" => "减", "×" => "乘", "÷" => "除", "=" => "等于", _ => op };
    format!("{lhs}{op_zh}{rhs}")
}

/// 归一化单句（对齐上游 normalize_sentence 全步骤顺序 + 尾部 _post_replace）
pub fn normalize_sentence(sentence: &str, t2s: &HashMap<char, char>) -> String {
    let mut s = tranditional_to_simplified(sentence, t2s);
    s = s.chars().map(f2h).collect();
    // 1) 日期（年月日 + 斜杠/点分隔 DATE2）
    if let Ok(re) = RE_DATE.get_or_init(|| Regex::new(crate::norm_re::RE_DATE)) {
        s = re.replace_all(&s, |caps: &regex::Captures| {
            let year = caps.get(1).map(|x| x.as_str()).unwrap_or("");
            let month = caps.get(3).map(|x| x.as_str()).unwrap_or("");
            let day = caps.get(5).map(|x| x.as_str()).unwrap_or("");
            let suf = caps.get(9).map(|x| x.as_str()).unwrap_or("");
            let mut r = String::new();
            if !year.is_empty() { r += &verbalize_digit(year, false); r += "年"; }
            if !month.is_empty() {
                let mm = month.trim_start_matches('0');
                r += &format!("{}月", num2str(mm));
            }
            if !day.is_empty() {
                let dd = day.trim_start_matches('0');
                r += &format!("{}{}", num2str(dd), suf);
            }
            r
        }).to_string();
    }
    if let Ok(re) = RE_DATE2.get_or_init(|| Regex::new(crate::norm_re::RE_DATE2)) {
        // 2024/5/1 或 2024-5-1：按 Python 用 num2str 逐段 + 连接符
        s = re.replace_all(&s, |caps: &regex::Captures| {
            let a = caps.get(1).map(|x| x.as_str()).unwrap_or("");
            let sep = caps.get(2).map(|x| x.as_str()).unwrap_or("/");
            let b = caps.get(3).map(|x| x.as_str()).unwrap_or("");
            let c = caps.get(4).map(|x| x.as_str()).unwrap_or("");
            let sep_zh = if sep == "/" { "每" } else { "减" };
            format!("{} {sep_zh} {} {sep_zh} {}", num2str(a), num2str(b), num2str(c)).replace(' ', "")
        }).to_string();
    }
    // 2) 时间范围 + 时间（对齐：3:30→三点半, 12:00:30→十二点三十秒）
    if let Ok(re) = RE_TIME_RANGE.get_or_init(|| Regex::new(crate::norm_re::RE_TIME_RANGE)) {
        s = re.replace_all(&s, replace_time).to_string();
    }
    if let Ok(re) = RE_TIME.get_or_init(|| Regex::new(crate::norm_re::RE_TIME)) {
        s = re.replace_all(&s, replace_time).to_string();
    }
    // 3) 波浪号范围 ~ → 至（对齐 RE_TO_RANGE，仅数字+单位）
    if let Ok(re) = RE_TO_RANGE.get_or_init(|| Regex::new(crate::norm_re::RE_TO_RANGE)) {
        s = re.replace_all(&s, |caps: &regex::Captures| {
            let a = caps.get(0).map(|x| x.as_str()).unwrap_or("").to_string();
            a.replace('~', "至").replace('～', "至")
        }).to_string();
    }
    // 4) 温度
    if let Ok(re) = RE_TEMPERATURE.get_or_init(|| Regex::new(crate::norm_re::RE_TEMPERATURE)) {
        s = re.replace_all(&s, replace_temperature).to_string();
    }
    // 5) 单位换算（m²→平方米 等，在百分比/量词前）
    s = replace_measure(&s);
    // 6) 运算式（+ - × ÷ = 循环）
    if let Ok(re) = RE_ASMD.get_or_init(|| Regex::new(crate::norm_re::RE_ASMD)) {
        while re.is_match(&s) {
            s = re.replace_all(&s, replace_asmd_op).to_string();
        }
    }
    // 7) 上标次方
    if let Ok(re) = RE_POWER.get_or_init(|| Regex::new(crate::norm_re::RE_POWER)) {
        s = re.replace_all(&s, replace_power_sup).to_string();
    }
    // 8) 分数（在百分号前，保证 1/2 不被后续处理破坏）
    if let Ok(re) = RE_FRAC.get_or_init(|| Regex::new(crate::norm_re::RE_FRAC)) {
        s = re.replace_all(&s, replace_frac).to_string();
    }
    // 9) 百分号
    if let Ok(re) = RE_PERCENT.get_or_init(|| Regex::new(crate::norm_re::RE_PERCENTAGE)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            let sign = m.get(1).map(|x| x.as_str()).unwrap_or("");
            let sign = if sign.is_empty() { "" } else { "负" };
            let pct = m.get(2).map(|x| x.as_str()).unwrap_or("");
            format!("{sign}百分之{}", num2str(pct))
        }).to_string();
    }
    // 10) 手机号 + 固话
    s = replace_phones(&s);
    // 10.5) 数字范围（3~5 → 三到五；对齐上游 RE_RANGE，在负整数/量词前）
    s = replace_ranges(&s);
    // 11) 负整数 / 版本号 / 小数 / 量词 / 默认数（对齐上游顺序）
    if let Ok(re) = RE_INTEGER.get_or_init(|| Regex::new(crate::norm_re::RE_INTEGER)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            let n = m.get(2).map(|x| x.as_str()).unwrap_or("");
            format!("负{}", num2str(n))
        }).to_string();
    }
    if let Ok(re) = RE_VERSION_NUM.get_or_init(|| Regex::new(crate::norm_re::RE_VERSION_NUM)) {
        s = re.replace_all(&s, replace_version_num).to_string();
    }
    if let Ok(re) = RE_DECIMAL.get_or_init(|| Regex::new(crate::norm_re::RE_DECIMAL)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            // 0.1 → 零点一（当前 num2str 处理 decimal，需保留 0）
            let whole = m.get(0).map(|x| x.as_str()).unwrap_or("");
            num2str(whole)
        }).to_string();
    }
    // 量词（二→两）
    if let Ok(re) = RE_QUANT.get_or_init(|| Regex::new(crate::norm_re::RE_QUANT)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            let num = m.get(1).map(|x| x.as_str()).unwrap_or("");
            let extra = m.get(2).map(|x| x.as_str()).unwrap_or("");
            let q = m.get(3).map(|x| x.as_str()).unwrap_or("");
            let extra = if extra == "+" { "多" } else { extra };
            let mut number = num2str(num);
            if number == "二" { number = "两".to_string(); }
            format!("{number}{extra}{q}")
        }).to_string();
    }
    // 默认数（≥3位 逐位幺）
    if let Ok(re) = RE_DEFAULT_NUM.get_or_init(|| Regex::new(crate::norm_re::RE_DEFAULT_NUM)) {
        s = re.replace_all(&s, |m: &regex::Captures| {
            verbalize_digit(m.get(0).unwrap().as_str(), true)
        }).to_string();
    }
    if let Ok(re) = RE_NUM_FALLBACK.get_or_init(|| Regex::new(r"(\d+)(\.\d+)?")) {
        s = re.replace_all(&s, |m: &regex::Captures| num2str(m.get(0).unwrap().as_str())).to_string();
    }
    // 12) _post_replace：圈码 / 希腊 / 算符
    s = post_replace(&s);
    s
}

/// 尾部后处理（对齐上游 _post_replace：/ → 每、圈码、希腊、算符）
fn post_replace(s: &str) -> String {
    let repl = [
        ("①", "一"), ("②", "二"), ("③", "三"), ("④", "四"), ("⑤", "五"),
        ("⑥", "六"), ("⑦", "七"), ("⑧", "八"), ("⑨", "九"), ("⑩", "十"),
        ("α", "阿尔法"), ("β", "贝塔"), ("γ", "伽玛"), ("Γ", "伽玛"),
        ("δ", "德尔塔"), ("Δ", "德尔塔"), ("ε", "艾普西龙"), ("ζ", "捷塔"),
        ("η", "依塔"), ("θ", "西塔"), ("Θ", "西塔"), ("ι", "艾欧塔"),
        ("κ", "喀帕"), ("λ", "拉姆达"), ("Λ", "拉姆达"), ("μ", "缪"),
        ("ν", "拗"), ("ξ", "克西"), ("Ξ", "克西"), ("ο", "欧米克伦"),
        ("π", "派"), ("Π", "派"), ("ρ", "肉"), ("ς", "西格玛"),
        ("Σ", "西格玛"), ("σ", "西格玛"), ("τ", "套"), ("υ", "宇普西龙"),
        ("φ", "服艾"), ("Φ", "服艾"), ("χ", "器"), ("ψ", "普赛"),
        ("Ψ", "普赛"), ("ω", "欧米伽"), ("Ω", "欧米伽"),
        ("/", "每"),
    ];
    let mut out = s.to_string();
    for (k, v) in repl {
        out = out.replace(k, v);
    }
    out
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
