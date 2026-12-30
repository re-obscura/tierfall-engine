use super::*;

pub(super) fn json_arg(v: &Json) -> Option<String> {
    match v {
        Json::Null => None,
        Json::Str(s) => Some(s.clone()),
        Json::Bool(b) => Some(b.to_string()),
        Json::Num(n) if n.fract() == 0.0 && n.abs() < 1e15 => Some(format!("{}", *n as i64)),
        other => Some(other.to_string()),
    }
}

pub(super) fn json_calls(j: &Json, out: &mut Vec<tokenizer::ToolCall>) {
    match j {
        Json::Arr(items) => items.iter().for_each(|i| json_calls(i, out)),
        Json::Obj(_) => {
            let f = j.get("function").filter(|f| matches!(f, Json::Obj(_))).unwrap_or(j);
            let Some(name) = f.str_of("name") else { return };
            let mut args = Vec::new();
            let a = f.get("arguments").or_else(|| f.get("parameters")).or_else(|| f.get("args"));
            let parsed = match a {
                Some(Json::Str(s)) => crate::json::parse(s).ok(),
                Some(other) => Some(other.clone()),
                None => None,
            };
            if let Some(Json::Obj(kv)) = parsed {
                for (k, v) in kv {
                    if let Some(s) = json_arg(&v) {
                        args.push((k, s));
                    }
                }
            }
            out.push(tokenizer::ToolCall { name: name.to_string(), args });
        }
        _ => {}
    }
}

pub(super) struct Py<'a> {
    pub(super) b: &'a [u8],
    pub(super) i: usize,
}

impl Py<'_> {
    pub(super) fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    pub(super) fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.i += 1;
        }
    }
    pub(super) fn ident(&mut self) -> String {
        let s = self.i;
        while matches!(self.peek(), Some(c) if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'-') {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.b[s..self.i]).into_owned()
    }
    pub(super) fn string(&mut self) -> Option<String> {
        let q = self.peek()?;
        let triple = self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..]);
        self.i += if triple { 3 } else { 1 };
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = self.peek()?;
            if c == q && (!triple || self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..])) {
                self.i += if triple { 3 } else { 1 };
                return Some(String::from_utf8_lossy(&out).into_owned());
            }
            if c == b'\\' {
                self.i += 1;
                let e = self.peek()?;
                self.i += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'0' => out.push(0),
                    b'\\' | b'\'' | b'"' => out.push(e),
                    b'\n' => {}
                    b'u' | b'x' => {
                        let n = if e == b'u' { 4 } else { 2 };
                        let hex = self.b.get(self.i..self.i + n).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok());
                        match hex.and_then(char::from_u32) {
                            Some(ch) => {
                                self.i += n;
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            None => out.extend_from_slice(&[b'\\', e]),
                        }
                    }
                    other => out.extend_from_slice(&[b'\\', other]),
                }
                continue;
            }
            out.push(c);
            self.i += 1;
        }
    }
    pub(super) fn bracket(&mut self) -> Option<String> {
        let s = self.i;
        let mut depth = 0i32;
        while let Some(c) = self.peek() {
            match c {
                b'\'' | b'"' => {
                    self.string()?;
                    continue;
                }
                b'[' | b'{' | b'(' => depth += 1,
                b']' | b'}' | b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i += 1;
                        break;
                    }
                }
                _ => {}
            }
            self.i += 1;
        }
        let raw = String::from_utf8_lossy(&self.b[s..self.i]).into_owned();
        let fixed = raw.replace('\'', "\"").replace("True", "true").replace("False", "false").replace("None", "null");
        Some(crate::json::parse(&fixed).map(|j| j.to_string()).unwrap_or(raw))
    }
    pub(super) fn value(&mut self) -> Option<Option<String>> {
        let c = self.peek()?;
        if c == b'\'' || c == b'"' {
            return self.string().map(Some);
        }
        if matches!(c, b'r' | b'R' | b'f' | b'F' | b'b' | b'B') && matches!(self.b.get(self.i + 1), Some(b'\'' | b'"')) {
            self.i += 1;
            return self.string().map(Some);
        }
        if c == b'[' || c == b'{' {
            return self.bracket().map(Some);
        }
        let s = self.i;
        while matches!(self.peek(), Some(c) if !matches!(c, b',' | b')' | b']')) {
            self.i += 1;
        }
        let w = String::from_utf8_lossy(&self.b[s..self.i]).trim().to_string();
        Some(match w.as_str() {
            "None" | "null" => None,
            "True" | "true" => Some("true".into()),
            "False" | "false" => Some("false".into()),
            _ => Some(w),
        })
    }
}

pub fn parse_lfm_calls(s: &str) -> Vec<tokenizer::ToolCall> {
    let t = s.trim();
    let mut out = Vec::new();
    let body = t.trim_start_matches('[').trim_start();
    if body.starts_with('{') {
        if let Ok(j) = crate::json::parse(t) {
            json_calls(&j, &mut out);
            return out;
        }
    }
    let mut p = Py { b: t.as_bytes(), i: 0 };
    p.ws();
    if p.peek() == Some(b'[') {
        p.i += 1;
    }
    loop {
        p.ws();
        match p.peek() {
            None | Some(b']') => break,
            Some(b',') => {
                p.i += 1;
                continue;
            }
            _ => {}
        }
        let name = p.ident();
        p.ws();
        if name.is_empty() || p.peek() != Some(b'(') {
            break;
        }
        p.i += 1;
        let mut args: Vec<(String, String)> = Vec::new();
        let mut pos = 0usize;
        let mut closed = false;
        loop {
            p.ws();
            match p.peek() {
                None => break,
                Some(b')') => {
                    p.i += 1;
                    closed = true;
                    break;
                }
                Some(b',') => {
                    p.i += 1;
                    continue;
                }
                _ => {}
            }
            let save = p.i;
            let key = p.ident();
            p.ws();
            let key = if !key.is_empty() && p.peek() == Some(b'=') {
                p.i += 1;
                p.ws();
                key
            } else {
                p.i = save;
                let k = positional(&name, pos).unwrap_or("value").to_string();
                pos += 1;
                k
            };
            let before = p.i;
            match p.value() {
                Some(Some(v)) => args.push((key, v)),
                Some(None) => {}
                None => break,
            }
            if p.i == before {
                p.i += 1;
            }
        }
        out.push(tokenizer::ToolCall { name, args });
        if !closed {
            break;
        }
    }
    out
}

pub(super) fn loose_args(body: &str) -> Vec<(String, String)> {
    let known = |k: &str| !k.is_empty() && k.len() <= 24 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if let Some(Json::Obj(o)) = body.find('{').and_then(|a| body.rfind('}').filter(|b| *b > a).and_then(|b| crate::json::parse(&body[a..=b]).ok())) {
        let v: Vec<(String, String)> = o.iter().filter(|(k, _)| known(k)).map(|(k, v)| (k.to_string(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))).collect();
        if !v.is_empty() {
            return v;
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    let mut rest = body;
    while let Some(a) = rest.find('<') {
        let r = &rest[a + 1..];
        let Some(e) = r.find('>') else { break };
        let tag = &r[..e];
        let after = &r[e + 1..];
        let named = tag.find("name=").map(|p| tag[p + 5..].trim_start_matches(['"', '\'']).split(['"', '\'', ' ', '>']).next().unwrap_or("")).or_else(|| tag.split_once('=').map(|x| x.1.trim_matches(['"', '\'', ' '])));
        let bare = tag.trim();
        let key = named.unwrap_or(bare);
        let end = if named.is_some() { ["</parameter", "<parameter "].iter().filter_map(|m| after.find(m)).min().or_else(|| after.rfind("</")) } else { after.find(&format!("</{bare}>")) };
        match end.filter(|_| !tag.starts_with('/') && known(key) && !tag.contains("invoke") && !tag.contains("function")) {
            Some(end) => {
                out.push((key.to_string(), after[..end].to_string()));
                rest = &after[end..];
            }
            None => rest = after,
        }
    }
    out
}

pub fn parse_call(s: &str) -> Option<tokenizer::ToolCall> {
    let f = s.find("<function=")?;
    let rest = &s[f + 10..];
    let e = rest.find('>')?;
    let name = rest[..e].trim().to_string();
    let mut body = &rest[e + 1..];
    let mut args = Vec::new();
    while let Some(p) = body.find("<parameter=") {
        let r = &body[p + 11..];
        let Some(e) = r.find('>') else { break };
        let key = r[..e].trim().to_string();
        let r2 = &r[e + 1..];
        let end = r2.find("</parameter>").or_else(|| r2.find("<parameter=")).or_else(|| r2.find("</function>")).unwrap_or(r2.len());
        let mut v = &r2[..end];
        if let Some(x) = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')) {
            v = x;
        }
        if let Some(x) = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')) {
            v = x;
        }
        args.push((key, v.to_string()));
        body = &r2[end..];
    }
    if args.is_empty() {
        args = loose_args(rest[e + 1..].split("</function>").next().unwrap_or(""));
    }
    (!name.is_empty()).then_some(tokenizer::ToolCall { name, args })
}

pub(super) fn client_order(tools: &str) -> Vec<(String, Vec<String>)> {
    tools
        .lines()
        .filter_map(|l| crate::json::parse(l).ok())
        .filter_map(|j| {
            let f = j.get("function")?;
            let keys = match f.get("parameters").and_then(|p| p.get("properties")) {
                Some(Json::Obj(props)) => props.iter().map(|p| p.0.clone()).collect(),
                _ => Vec::new(),
            };
            Some((f.str_of("name")?.to_string(), keys))
        })
        .collect()
}

pub(super) fn strict_calls(s: &str) -> Option<Vec<tokenizer::ToolCall>> {
    let mut out = Vec::new();
    let mut s = s.trim_start();
    while !s.is_empty() {
        let (name, mut body) = s.strip_prefix("<function=")?.split_once('>')?;
        let mut args: Vec<(String, String)> = Vec::new();
        loop {
            body = body.trim_start();
            if let Some(r) = body.strip_prefix("</function>") {
                s = r.trim_start();
                break;
            }
            let (key, r) = body.strip_prefix("<parameter=")?.split_once('>')?;
            let (at, after) = r.match_indices("</parameter>").map(|m| (m.0, &r[m.0 + m.1.len()..])).find(|m| (!r.starts_with(['\r', '\n']) || r[..m.0].ends_with('\n')) && ["<parameter=", "</function>"].iter().any(|t| m.1.trim_start().starts_with(t)))?;
            let v = &r[..at];
            let v = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')).unwrap_or(v);
            let v = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')).unwrap_or(v);
            let key = key.trim();
            if key.is_empty() || args.iter().any(|a| a.0 == key) {
                return None;
            }
            args.push((key.to_string(), v.to_string()));
            body = after;
        }
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        out.push(tokenizer::ToolCall { name: name.to_string(), args });
    }
    (!out.is_empty()).then_some(out)
}

#[derive(Clone)]
pub(super) enum Lit {
    Str(String),
    Word(String),
    List(Vec<Lit>),
    Dict(Vec<(String, Lit)>),
}

impl Lit {
    pub(super) fn json(&self) -> String {
        match self {
            Lit::Str(s) => Json::from(s).to_string(),
            Lit::Word(w) => w.clone(),
            Lit::List(v) => format!("[{}]", v.iter().map(Lit::json).collect::<Vec<_>>().join(", ")),
            Lit::Dict(v) => format!("{{{}}}", v.iter().map(|(k, v)| format!("{}: {}", Json::from(k), v.json())).collect::<Vec<_>>().join(", ")),
        }
    }

    pub(super) fn get(&self, key: &str) -> Option<&Lit> {
        match self {
            Lit::Dict(v) => v.iter().find(|x| x.0 == key).map(|x| &x.1),
            _ => None,
        }
    }
}

pub(super) fn plain_number(s: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let s = s.strip_prefix('-').unwrap_or(s);
    let (s, e) = s.split_once(['e', 'E']).map(|(s, e)| (s, Some(e))).unwrap_or((s, None));
    let (s, f) = s.split_once('.').map(|(s, f)| (s, Some(f))).unwrap_or((s, None));
    digits(s) && (s == "0" || !s.starts_with('0')) && f.map(digits).unwrap_or(true) && e.map(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e))).unwrap_or(true)
}

pub(super) struct Strict<'a> {
    pub(super) p: Py<'a>,
    pub(super) json: bool,
}

impl Strict<'_> {
    pub(super) fn eat(&mut self, c: u8) -> bool {
        self.p.ws();
        let hit = self.p.peek() == Some(c);
        self.p.i += hit as usize;
        hit
    }

    pub(super) fn next(&mut self, end: u8) -> Option<()> {
        (self.eat(b',') || self.p.peek() == Some(end)).then_some(())
    }

    pub(super) fn hex(&self, at: usize, n: usize) -> Option<u32> {
        let h = self.p.b.get(at..at + n).filter(|h| h.iter().all(u8::is_ascii_hexdigit))?;
        u32::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok()
    }

    pub(super) fn escape(&mut self, out: &mut Vec<u8>) -> Option<()> {
        let e = self.p.peek()?;
        self.p.i += 1;
        match e {
            b'n' => out.push(b'\n'),
            b't' => out.push(b'\t'),
            b'r' => out.push(b'\r'),
            b'\\' | b'\'' | b'"' => out.push(e),
            b'\n' => {}
            b'/' if self.json => out.push(b'/'),
            b'b' if self.json => out.push(8),
            b'f' if self.json => out.push(12),
            b'0' => {
                let mut v = 0;
                for _ in 0..2 {
                    let Some(d) = self.p.peek().filter(|d| (b'0'..=b'7').contains(d)) else { break };
                    v = v * 8 + d - b'0';
                    self.p.i += 1;
                }
                out.push(v);
            }
            b'x' | b'u' | b'U' => {
                let n = match e {
                    b'x' => 2,
                    b'u' => 4,
                    _ => 8,
                };
                let i = self.p.i;
                let hi = self.hex(i, n);
                let lo = hi.filter(|h| n == 4 && (0xD800..0xDC00).contains(h) && self.p.b[i + 4..].starts_with(b"\\u")).and_then(|_| self.hex(i + 6, 4)).filter(|l| (0xDC00..0xE000).contains(l));
                let (code, n) = match (hi, lo) {
                    (Some(h), Some(l)) => (Some(0x10000 + ((h - 0xD800) << 10) + (l - 0xDC00)), 10),
                    _ => (hi, n),
                };
                match code.and_then(char::from_u32) {
                    Some(c) => {
                        self.p.i += n;
                        out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                    None => out.extend_from_slice(&[b'\\', e]),
                }
            }
            _ => out.extend_from_slice(&[b'\\', e]),
        }
        Some(())
    }

    pub(super) fn string(&mut self) -> Option<String> {
        let raw = matches!(self.p.peek()?, b'r' | b'R');
        self.p.i += raw as usize;
        let q = [self.p.peek().filter(|c| matches!(c, b'\'' | b'"'))?; 3];
        let q = if self.p.b[self.p.i..].starts_with(&q) { &q[..] } else { &q[..1] };
        self.p.i += q.len();
        let mut out = Vec::new();
        loop {
            let c = self.p.peek()?;
            if self.p.b[self.p.i..].starts_with(q) {
                self.p.i += q.len();
                return String::from_utf8(out).ok();
            }
            self.p.i += 1;
            if c != b'\\' {
                out.push(c);
            } else if raw {
                out.extend([c, self.p.peek()?]);
                self.p.i += 1;
            } else {
                self.escape(&mut out)?;
            }
        }
    }

    pub(super) fn value(&mut self, depth: usize) -> Option<Lit> {
        if depth > 60 {
            return None;
        }
        self.p.ws();
        let c = self.p.peek()?;
        if matches!(c, b'\'' | b'"') || matches!(c, b'r' | b'R') && matches!(self.p.b.get(self.p.i + 1), Some(b'\'' | b'"')) {
            return self.string().map(Lit::Str);
        }
        if self.eat(b'[') {
            let mut list = Vec::new();
            while !self.eat(b']') {
                list.push(self.value(depth + 1)?);
                self.next(b']')?;
            }
            return Some(Lit::List(list));
        }
        if self.eat(b'{') {
            let mut dict: Vec<(String, Lit)> = Vec::new();
            while !self.eat(b'}') {
                self.p.ws();
                let key = self.string()?;
                if !self.eat(b':') || dict.iter().any(|d| d.0 == key) {
                    return None;
                }
                dict.push((key, self.value(depth + 1)?));
                self.next(b'}')?;
            }
            return Some(Lit::Dict(dict));
        }
        let from = self.p.i;
        while matches!(self.p.peek(), Some(c) if c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.' | b'_')) {
            self.p.i += 1;
        }
        let word = std::str::from_utf8(&self.p.b[from..self.p.i]).ok()?;
        Some(Lit::Word(match word {
            "True" | "true" => "true".to_string(),
            "False" | "false" => "false".to_string(),
            "None" | "null" => "null".to_string(),
            n if plain_number(n) => n.to_string(),
            _ => return None,
        }))
    }

    pub(super) fn call(&mut self, order: &[(String, Vec<String>)]) -> Option<tokenizer::ToolCall> {
        self.p.ws();
        let name = self.p.ident();
        if name.is_empty() || !self.eat(b'(') {
            return None;
        }
        let keys = order.iter().find(|t| t.0 == name).map(|t| &t.1[..]).unwrap_or(&[]);
        let mut args: Vec<(String, Lit)> = Vec::new();
        let mut named = false;
        while !self.eat(b')') {
            let save = self.p.i;
            let mut key = self.p.ident();
            if !key.is_empty() && self.eat(b'=') {
                named = true;
            } else {
                self.p.i = save;
                key = keys.get(args.len()).filter(|_| !named)?.clone();
            }
            if args.iter().any(|a| a.0 == key) {
                return None;
            }
            args.push((key, self.value(0)?));
            self.next(b')')?;
        }
        Some(tokenizer::ToolCall { name, args: lit_args(args) })
    }
}

pub(super) fn lit_args(args: Vec<(String, Lit)>) -> Vec<(String, String)> {
    args.into_iter()
        .filter_map(|(k, v)| match v {
            Lit::Str(s) => Some((k, s)),
            Lit::Word(w) if w == "null" => None,
            v => Some((k, v.json())),
        })
        .collect()
}

pub(super) fn lit_call(v: &Lit) -> Option<tokenizer::ToolCall> {
    let f = v.get("function").filter(|f| matches!(f, Lit::Dict(_))).unwrap_or(v);
    let Some(Lit::Str(name)) = f.get("name").filter(|n| !matches!(n, Lit::Str(s) if s.is_empty())) else { return None };
    let own;
    let args = match f.get("arguments").or_else(|| f.get("parameters")).or_else(|| f.get("args")) {
        Some(Lit::Str(s)) => {
            own = strict_json(s)?;
            Some(&own)
        }
        a => a,
    };
    let args = match args {
        Some(Lit::Dict(d)) => d.clone(),
        Some(_) => return None,
        None => Vec::new(),
    };
    Some(tokenizer::ToolCall { name: name.clone(), args: lit_args(args) })
}

pub(super) fn strict_json(s: &str) -> Option<Lit> {
    let mut p = Strict { p: Py { b: s.as_bytes(), i: 0 }, json: true };
    let v = p.value(0)?;
    p.p.ws();
    p.p.peek().is_none().then_some(v)
}

pub(super) fn strict_lfm(s: &str, order: &[(String, Vec<String>)]) -> Option<Vec<tokenizer::ToolCall>> {
    let s = s.trim();
    if s.strip_prefix('[').unwrap_or(s).trim_start().starts_with('{') {
        return match strict_json(s)? {
            Lit::List(v) => v.iter().map(lit_call).collect(),
            v => Some(vec![lit_call(&v)?]),
        };
    }
    let mut p = Strict { p: Py { b: s.as_bytes(), i: 0 }, json: false };
    let listed = p.eat(b'[');
    let mut out = vec![p.call(order)?];
    while p.eat(b',') {
        p.p.ws();
        if p.p.peek().map(|c| c == b']').unwrap_or(true) {
            break;
        }
        out.push(p.call(order)?);
    }
    let shut = !listed || p.eat(b']');
    (shut && p.p.i == s.len()).then_some(out)
}

#[cfg(test)]
pub mod client_tests {
    use super::*;
    use crate::tokenizer::{fake, ChatStyle};

    pub const TOOLS: &str = "{\"type\": \"function\", \"function\": {\"name\": \"write\", \"parameters\": {\"type\": \"object\", \"properties\": {\"filePath\": {\"type\": \"string\"}, \"content\": {\"type\": \"string\"}}, \"required\": [\"filePath\", \"content\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"todoread\"}}\n{\"type\": \"function\", \"function\": {\"name\": \"save\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"content\": {\"type\": \"string\"}}, \"required\": [\"path\", \"content\"]}}}\n";
    const QWEN: (ChatStyle, bool) = (ChatStyle::Qwen4, false);
    const LFM: (ChatStyle, bool) = (ChatStyle::QwenPlain, true);

    fn ids(tok: &tokenizer::Tokenizer, text: &str) -> Vec<u32> {
        let marks = ["<tool_call>", "</tool_call>", "<|tool_call_start|>", "<|tool_call_end|>"];
        let mut out = Vec::new();
        let mut rest = text;
        while let Some((at, m, id)) = marks.iter().filter_map(|m| Some((rest.find(m)?, m, tok.special(m)?))).min() {
            out.extend(tok.encode(&rest[..at]));
            out.push(id);
            rest = &rest[at + m.len()..];
        }
        out.extend(tok.encode(rest));
        out
    }

    fn params(tools: &str) -> GenParams {
        let mut p = GenParams::for_effort(Effort::Off, 100);
        p.no_tools = true;
        p.plain = true;
        p.client_tools = Some(tools.into());
        client_params(&mut p);
        p
    }

    pub fn done_of((style, lfm): (ChatStyle, bool), tools: &str, text: &str) -> Json {
        let tok = fake(style, lfm);
        let mut out = Out::new("x", &tok, &params(tools), &[]);
        ids(&tok, text).into_iter().for_each(|t| out.push(t));
        out.finish();
        let (calls, cut) = out.end().unwrap();
        client_done(Json::obj().set("type", "done").set("stats", Json::obj().set("tokens", 5usize)), &out.raw, &calls, cut)
    }

    fn shown(calls: &[tokenizer::ToolCall]) -> String {
        calls.iter().map(|c| format!("{}({})", c.name, c.args.iter().map(|a| format!("{}={:?}", a.0, a.1)).collect::<Vec<_>>().join(", "))).collect::<Vec<_>>().join(" ")
    }

    fn got(family: (ChatStyle, bool), text: &str) -> (String, bool) {
        let j = done_of(family, TOOLS, text);
        let calls = j.get("calls").and_then(|c| c.as_arr()).unwrap().iter().map(|c| {
            let args = c.get("args").and_then(|a| a.as_arr()).unwrap().iter().map(|a| match a.as_arr() {
                Some([Json::Str(k), Json::Str(v)]) => (k.clone(), v.clone()),
                _ => panic!("{c}"),
            }).collect();
            tokenizer::ToolCall { name: c.str_of("name").unwrap().to_string(), args }
        }).collect::<Vec<_>>();
        (shown(&calls), j.bool_of("cut").unwrap())
    }

    fn check(family: (ChatStyle, bool), text: &str, calls: &str, cut: bool) {
        assert_eq!(got(family, text), (calls.to_string(), cut), "{text}");
    }

    fn qwen(body: &str) -> String {
        format!("<tool_call>\n{body}\n</tool_call>")
    }

    fn write(content: &str) -> String {
        format!("<function=write>\n<parameter=filePath>\na\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>")
    }

    fn lfm(body: &str) -> String {
        format!("<|tool_call_start|>{body}<|tool_call_end|>")
    }

    const NASTY: [&str; 11] = ["", "f(\"</parameter><parameter=x>\");\nb", "f(\"</parameter></function>\");\nb", "\n", "\n  x\r\ny\n\n", "it's \"here\", and more", "a\\nb \\d+ \\\\ \\", "s.push_str(\"</parameter>\\n\");\nlet b = 2;", "x </function> y", "</parameter> </parameter>", "[('True', None)], b=1)]"];

    #[test]
    fn client_values_survive_unchanged() {
        for v in NASTY {
            let want = format!("write(filePath=\"a\", content={v:?})");
            check(QWEN, &qwen(&write(v)), &want, false);
            let call = tokenizer::ToolCall { name: "write".into(), args: vec![("filePath".into(), "a".into()), ("content".into(), v.into())] };
            check(LFM, &lfm(&tokenizer::lfm_call_text(&[call])), &want, false);
        }
    }

    #[test]
    fn client_calls_of_qwen() {
        let todo = "<function=todoread>\n</function>";
        check(QWEN, "Hi", "", false);
        check(QWEN, &format!("Hi\n{}\n{}", qwen(todo), qwen(&write("x"))), "todoread() write(filePath=\"a\", content=\"x\")", false);
        check(QWEN, &qwen(&format!("{}\n{todo}", write("x"))), "write(filePath=\"a\", content=\"x\") todoread()", false);
        for bad in ["<function=write>\n<parameter=content>\nhalf a fi", "{\"name\": \"write\", \"arguments\": {}}", "", "write a file", "<function=>\n</function>", "<function=write>\n<parameter=content>\nx\n</parameter>", &write("x\n</parameter>\n</function>\ny"), "<function=write>\nx\n</function>", "<function=write>\n<parameter=content>\na\n</parameter>\n<parameter=content>\nb\n</parameter>\n</function>"] {
            check(QWEN, &qwen(bad), "", true);
            check(QWEN, &format!("{}{}{}", qwen(todo), qwen(bad), qwen(todo)), "todoread()", true);
        }
        for open in ["<tool_call>", "<tool_call>\n<function=write>\n<parameter=content>\nha", &format!("<tool_call>\n{todo}\n")] {
            check(QWEN, &format!("{}{open}", qwen(todo)), "todoread()", true);
        }
        check(QWEN, &format!("<tool_call>\n{}", qwen(todo)), "", true);
    }

    #[test]
    fn client_calls_of_lfm() {
        check(LFM, &lfm("[write('a', 'b'), todoread(), write(content='x', filePath=\"\"\"y\"\"\",)]"), "write(filePath=\"a\", content=\"b\") todoread() write(content=\"x\", filePath=\"y\")", false);
        check(LFM, &lfm("write('a', content='b')"), "write(filePath=\"a\", content=\"b\")", false);
        check(LFM, &lfm("[f(a=['True story', 'None of it', 'it\\'s done', None, True], b={'n': 9007199254740993, 'x': [1.50, -2e+5,]}, c=12345678901234567890, d=None, e=False)]"), "f(a=\"[\\\"True story\\\", \\\"None of it\\\", \\\"it's done\\\", null, true]\", b=\"{\\\"n\\\": 9007199254740993, \\\"x\\\": [1.50, -2e+5]}\", c=\"12345678901234567890\", e=\"false\")", false);
        check(LFM, &lfm("[f(a='\\x41\\u00e9\\ud83d\\ude00\\033[1m\\d\\u+041', b=r'\\bfoo\\n')]"), &format!("f(a={:?}, b={:?})", "Aé😀\u{1b}[1m\\d\\u+041", "\\bfoo\\n"), false);
        for json in ["{\"name\": \"write\", \"arguments\": {\"filePath\": \"a\\/b\", \"n\": 9007199254740993, \"z\": null}}", "[{\"type\": \"function\", \"function\": {\"name\": \"write\", \"arguments\": \"{\\\"filePath\\\": \\\"a/b\\\", \\\"n\\\": 9007199254740993}\"}}]"] {
            check(LFM, &lfm(json), "write(filePath=\"a/b\", n=\"9007199254740993\")", false);
        }
        for bad in ["[write(filePath='a.txt', content='it's here, and more')]", "[write(filePath='a.txt', content='half a fi", "[write(filePath='a.txt'", "[write(filePath='a.txt')", "write filePath a", "", "[]", "[write(filePath='a', 'b')]", "[write('a', filePath='b')]", "[write('a', 'b', 'c')]", "[todoread('a')]", "[nope('a')]", "[write(filePath='a' 'b')]", "[write(filePath='a'), b')]", "[write(filePath='a')] x", "[write(filePath=a b)]", "[write(filePath='a',, content='b')]", "[write(content=[1, 2)]", "[write(content={'a': 1, 'a': 2})]", "{\"name\": \"write\", \"arguments\": {\"a\": 1}", "{\"arguments\": {}}", "{\"name\": \"write\", \"arguments\": [1]}"] {
            check(LFM, &lfm(bad), "", true);
            check(LFM, &format!("{}{}{}", lfm("[todoread()]"), lfm(bad), lfm("[todoread()]")), "todoread()", true);
        }
        check(LFM, "<|tool_call_start|>[todoread()]", "", true);
        assert!(strict_lfm(&format!("[f(a={})]", "[".repeat(100_000)), &[]).is_none());
    }

    #[test]
    fn client_params_turn_tools_on() {
        let p = params(TOOLS);
        assert!(p.tools && !p.no_tools && !p.plain);
        let mut p = GenParams::for_effort(Effort::Off, 100);
        p.no_tools = true;
        assert!(client_params(&mut p).is_none() && p.no_tools && !p.tools);
    }

    #[test]
    fn client_free_turns_keep_the_lenient_calls() {
        for ((style, lfm), text, calls) in [(QWEN, "<tool_call>\n<function=write>\n<parameter=content>\nhalf a fi", "write(content=\"half a fi\")"), (LFM, "<|tool_call_start|>[read('a.txt', 5), shell('ls'), write(content='x', path='b", "read(path=\"a.txt\", offset=\"5\") shell(command=\"ls\") write(content=\"x\")")] {
            let tok = fake(style, lfm);
            let mut out = Out::new("x", &tok, &GenParams::for_effort(Effort::Off, 100), &[]);
            ids(&tok, text).into_iter().for_each(|t| out.push(t));
            assert!(out.end().is_none() && out.blocks.is_empty());
            assert_eq!(shown(&out.calls), calls);
        }
    }
}

#[cfg(test)]
mod spec_tests {
    use super::*;

    /// The copy scan must not walk the whole prompt when a window is set, but a
    /// repeat close enough to the tail still has to be found.
    #[test]
    fn seen_before_stays_inside_the_window() {
        let mut near: Vec<u32> = vec![1, 2, 3, 4];
        near.extend(std::iter::repeat(0u32).take(100));
        near.extend([1, 2, 3, 4]);
        assert_eq!(seen_before_win(&near, 6, 8192), vec![0, 0, 0, 0, 0, 0]);

        let mut far: Vec<u32> = vec![1, 2, 3, 4];
        far.extend(std::iter::repeat(0u32).take(9000));
        far.extend([1, 2, 3, 4]);
        assert!(seen_before_win(&far, 6, 8192).is_empty(), "an old repeat is out of the window");
        assert_eq!(seen_before_win(&far, 6, 0), vec![0, 0, 0, 0, 0, 0], "window 0 scans the whole history");
        assert!(seen_before_win(&[], 4, 8192).is_empty());
    }

    /// Both speculative paths draw from the model restricted to `bans`, which is
    /// what the plain path does: a banned token can never come out of either.
    #[test]
    fn bans_hold_in_the_speculative_paths() {
        let mut lg: Vec<f32> = (0..64).map(|i| -(i as f32) * 0.1).collect();
        lg[3] = 10.0; // the best token, but banned
        let bans = [3u32];
        let p = dist_but(&lg, &bans, 1.0, 8, 1.0);
        assert!(p.iter().all(|&(t, _)| t != 3), "{p:?}");
        let sum: f32 = p.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-4, "{sum}");
        assert_eq!(p[0].0, 0, "the best allowed token still leads: {p:?}");

        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..200 {
            assert_ne!(draw_but(&lg, &bans, 1.0, 8, 1.0, &mut rng), 3);
        }
        // Without bans the plain draw is used, byte for byte.
        let (mut a, mut b) = (42u64, 42u64);
        for _ in 0..200 {
            assert_eq!(draw_but(&lg, &[], 1.0, 8, 1.0, &mut a), model::sample(&lg, 1.0, 8, 1.0, &mut b));
        }
        assert_eq!(dist_but(&lg, &[], 1.0, 8, 1.0), model::sample_dist(&lg, 1.0, 8, 1.0));
        // An out-of-range ban is ignored, exactly as the plain path ignores it.
        assert_eq!(dist_but(&lg, &[9999u32], 1.0, 8, 1.0), model::sample_dist(&lg, 1.0, 8, 1.0));
    }

    /// Greedy argmax acceptance must equal the old verify+argmax loop for every
    /// prefix length, including k=0 and the final token from row `k`.
    #[test]
    fn greedy_accept_matches_argmax_verify() {
        let logits_of = |toks: &[u32]| -> Vec<f32> {
            toks.iter().flat_map(|&t| {
                let mut row = vec![-1.0f32; 32];
                row[t as usize] = 5.0;
                row
            }).collect()
        };
        let old = |lg: &[f32], d: &[u32], k: usize| -> (usize, u32) {
            let mut acc = 0;
            let next = loop {
                let row = &lg[acc * 32..(acc + 1) * 32];
                if acc == k {
                    break draw_but(row, &[], 0.0, 0, 1.0, &mut 42);
                }
                let t = draw_but(row, &[], 0.0, 0, 1.0, &mut 42);
                if t == d[acc] {
                    acc += 1;
                    continue;
                }
                break t;
            };
            (acc, next)
        };
        for (t, d, k) in [
            (vec![7, 8, 9, 11], vec![7, 8, 9], 3), // full match, next from row k
            (vec![7, 12, 9, 11], vec![7, 8, 9], 3), // partial match
            (vec![3, 8, 9, 11], vec![7, 8, 9], 3), // mismatch at 0
            (vec![4, 5], vec![4], 1), // full match, k=1
            (vec![5], vec![], 0), // k=0: only the anchor row
        ] {
            let lg = logits_of(&t);
            assert_eq!(greedy_accept(&t, &d, k), old(&lg, &d, k), "t={t:?} d={d:?} k={k}");
        }
        // dmax.comp breaks ties toward the smallest index, as does model::argmax.
        let mut tie = vec![-1.0f32; 32];
        tie[3] = 2.0;
        tie[9] = 2.0;
        assert_eq!(model::argmax(&tie), 3);
        assert_eq!(draw_but(&tie, &[], 0.0, 0, 1.0, &mut 42), 3);
    }

    /// `Fit::many` picks the full 4-row verify when the selector's chances are
    /// calibrated high, and falls back to k=1 when acceptance is low. It must
    /// never exceed the number of candidates.
    #[test]
    fn fit_many_scales_k_with_calibrated_confidence() {
        let mut fit = Fit::new();
        // Calibrate bins near 0.95 and 0.05 with 400 samples each.
        for _ in 0..400 {
            fit.learn(&[0.95, 0.95, 0.95, 0.95], 4, 4);
            fit.learn(&[0.05, 0.05, 0.05, 0.05], 4, 0);
        }
        for _ in 0..40 {
            fit.time(5, 0.0006);
        }
        let hi = vec![0.95f32; 4];
        let lo = vec![0.05f32; 4];
        assert_eq!(fit.many(&hi, 4, 0.00215), 4, "high confidence should use all 4 candidates");
        assert_eq!(fit.many(&lo, 4, 0.00215), 1, "low confidence should verify only 1 token");
        assert_eq!(fit.many(&hi, 2, 0.00215), 2, "k is capped by the candidate count");
        assert_eq!(fit.conf_k(&hi, 4, 0.8), 4, "high-confidence chain passes a strict conf cap");
        assert_eq!(fit.conf_k(&lo, 4, 0.8), 1, "conf_k always keeps at least 1 token");
    }

    /// The cheap pre-gate only skips after the real gate has measured a low
    /// chance, probes periodically, and resets once confidence recovers.
    #[test]
    fn fit_pre_gate_skips_then_probes() {
        let mut fit = Fit::new();
        assert!(!fit.pre_gate(0.0, 2), "disabled with gate=0");
        assert!(!fit.pre_gate(0.7, 0), "disabled with LMX_DPRE=0");
        fit.prev_chance = 0.2;
        assert!(fit.pre_gate(0.7, 2));
        assert!(fit.pre_gate(0.7, 2));
        assert!(!fit.pre_gate(0.7, 2), "third call must probe the real drafter");
        fit.prev_chance = 0.9;
        assert!(!fit.pre_gate(0.7, 2), "recovered confidence resets skipping");
        assert!(!fit.pre_gate(0.7, 2));
    }

    /// Greedy MTP verify with no bans accepts the same prefix and next token
    /// whether it reads GPU argmax rows (`greedy_accept`) or scans full logits
    /// with the old `draw_but` loop, even with top_k/top_p set (ignored at temp 0).
    #[test]
    fn mtp_greedy_fast_path_matches_logits_scan() {
        let vocab = 64usize;
        let rows = |toks: &[u32]| -> Vec<f32> {
            toks.iter().flat_map(|&t| {
                let mut row: Vec<f32> = (0..vocab).map(|i| ((i * 37 + t as usize * 11) % 23) as f32 * -0.25).collect();
                row[t as usize] = 9.5;
                row
            }).collect()
        };
        let old = |lg: &[f32], d: &[u32], k: usize, rng: &mut u64| -> (usize, u32) {
            let mut acc = 0usize;
            let next = loop {
                let row = &lg[acc * vocab..(acc + 1) * vocab];
                let t = draw_but(row, &[], 0.0, 40, 0.95, rng);
                if acc < k && t == d[acc] {
                    acc += 1;
                    continue;
                }
                break t;
            };
            (acc, next)
        };
        let cases = [
            (vec![5, 17, 42, 3], vec![5, 17, 42], 3), // full match, next from last row
            (vec![5, 17, 9, 3], vec![5, 17, 42], 3),  // mismatch at 2
            (vec![9, 17, 42, 3], vec![5, 17, 42], 3), // mismatch at 0
            (vec![8, 4], vec![8], 1),                 // k=1 full match
        ];
        for (t, d, k) in cases {
            let lg = rows(&t);
            let mut rng = 7u64;
            assert_eq!(greedy_accept(&t, &d, k), old(&lg, &d, k, &mut rng), "t={t:?} d={d:?} k={k}");
        }
    }

    #[test]
    fn argmax_but_respects_bans_and_empty_candidates() {
        let lg = [-2.0f32, 0.5, 0.5, 3.0];
        assert_eq!(argmax_but(&lg, &[]), Some(3));
        assert_eq!(argmax_but(&lg, &[3]), Some(1), "ties prefer the lowest index");
        assert_eq!(argmax_but(&lg, &[1, 2, 3]), Some(0));
        assert_eq!(argmax_but(&lg, &[0, 1, 2, 3]), None);
        assert_eq!(argmax_but(&[f32::NEG_INFINITY; 4], &[]), None);
    }
}
