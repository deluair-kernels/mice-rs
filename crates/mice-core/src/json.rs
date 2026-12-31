//! Minimal pure-`std` RFC 8259 JSON parser and formatter for zero-dependency CLI & interop.

use crate::error::{MiceError, Result};
use std::collections::BTreeMap;
use std::fmt::Write;

/// JSON value AST.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (`f64`).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic sorted key order.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parse JSON string into `JsonValue`.
    pub fn parse(src: &str) -> Result<Self> {
        let mut p = Parser {
            bytes: src.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos < p.bytes.len() {
            return Err(MiceError::ParseError(format!(
                "trailing characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Borrow as object map.
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Ok(m),
            _ => Err(MiceError::ParseError("expected JSON object".to_string())),
        }
    }

    /// Borrow as array slice.
    pub fn as_array(&self) -> Result<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Ok(a),
            _ => Err(MiceError::ParseError("expected JSON array".to_string())),
        }
    }

    /// Borrow as `&str`.
    pub fn as_str(&self) -> Result<&str> {
        match self {
            JsonValue::String(s) => Ok(s),
            _ => Err(MiceError::ParseError("expected JSON string".to_string())),
        }
    }

    /// Extract as `f64`.
    pub fn as_f64(&self) -> Result<f64> {
        match self {
            JsonValue::Number(v) => Ok(*v),
            _ => Err(MiceError::ParseError("expected JSON number".to_string())),
        }
    }

    /// Extract as `Option<f64>` (`Null` -> `None`).
    pub fn as_opt_f64(&self) -> Result<Option<f64>> {
        match self {
            JsonValue::Null => Ok(None),
            JsonValue::Number(v) => Ok(Some(*v)),
            _ => Err(MiceError::ParseError(
                "expected JSON number or null".to_string(),
            )),
        }
    }

    /// Extract as `usize`.
    pub fn as_usize(&self) -> Result<usize> {
        match self {
            JsonValue::Number(v)
                if *v >= 0.0
                    && *v < usize::MAX as f64
                    && *v < 9007199254740992.
                    && v.fract() == 0. =>
            {
                Ok(*v as usize)
            }
            _ => Err(MiceError::ParseError(
                "expected non-negative integer JSON number".to_string(),
            )),
        }
    }

    /// Extract as `u64`.
    pub fn as_u64(&self) -> Result<u64> {
        match self {
            JsonValue::Number(v)
                if *v >= 0.0
                    && *v < u64::MAX as f64
                    && *v < 9007199254740992.
                    && v.fract() == 0. =>
            {
                Ok(*v as u64)
            }
            _ => Err(MiceError::ParseError(
                "expected non-negative integer JSON number".to_string(),
            )),
        }
    }

    /// Extract as `bool`.
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            JsonValue::Bool(b) => Ok(*b),
            _ => Err(MiceError::ParseError("expected JSON boolean".to_string())),
        }
    }

    /// Serialize to compact JSON string.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serialize to pretty-printed JSON string.
    pub fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    let _ = write!(out, "{n}");
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::String(s) => write_escaped_str(out, s),
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(out, k);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) | JsonValue::String(_) => {
                self.write_compact(out);
            }
            JsonValue::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                // Compact primitive arrays onto one line if short
                if arr.len() <= 20
                    && arr.iter().all(|v| {
                        matches!(
                            v,
                            JsonValue::Null
                                | JsonValue::Bool(_)
                                | JsonValue::Number(_)
                                | JsonValue::String(_)
                        )
                    })
                {
                    out.push('[');
                    for (i, item) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        item.write_compact(out);
                    }
                    out.push(']');
                    return;
                }
                out.push_str("[\n");
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    item.write_pretty(out, indent + 2);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    write_escaped_str(out, k);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_null(),
            Some(b't') | Some(b'f') => self.parse_bool(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(MiceError::ParseError(format!(
                "unexpected byte '{}' at {}",
                b as char, self.pos
            ))),
            None => Err(MiceError::ParseError("unexpected EOF in JSON".to_string())),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(MiceError::ParseError(
                "invalid literal near 'n'".to_string(),
            ))
        }
    }

    fn parse_bool(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(MiceError::ParseError("invalid boolean literal".to_string()))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(MiceError::ParseError("expected '\"'".to_string()));
        }
        self.pos += 1;
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(s);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(MiceError::ParseError("unterminated escape".to_string()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\u{0008}'),
                    b'f' => s.push('\u{000c}'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err(MiceError::ParseError("invalid \\u escape".to_string()));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| MiceError::ParseError("invalid UTF-8".to_string()))?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| MiceError::ParseError("invalid hex in \\u".to_string()))?;
                        let ch = char::from_u32(code).ok_or_else(|| {
                            MiceError::ParseError("invalid unicode scalar".to_string())
                        })?;
                        s.push(ch);
                    }
                    _ => return Err(MiceError::ParseError("unknown escape sequence".to_string())),
                }
            } else if b < 0x80 {
                s.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence starting at `self.pos - 1`
                let start = self.pos - 1;
                let rest = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|_| MiceError::ParseError("invalid UTF-8 in string".to_string()))?;
                if let Some(ch) = rest.chars().next() {
                    s.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(MiceError::ParseError("unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || b == b'.' || b == b'e' || b == b'E' || b == b'+' || b == b'-' {
                if (b == b'+' || b == b'-')
                    && self.pos > start
                    && self.bytes[self.pos - 1] != b'e'
                    && self.bytes[self.pos - 1] != b'E'
                {
                    break;
                }
                self.pos += 1;
            } else {
                break;
            }
        }
        let num_str = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| MiceError::ParseError("invalid UTF-8 in number".to_string()))?;
        let val = num_str
            .parse::<f64>()
            .map_err(|_| MiceError::ParseError(format!("invalid JSON number '{num_str}'")))?;
        if !val.is_finite() {
            return Err(MiceError::ParseError("nonfinite JSON number".into()));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(MiceError::ParseError("expected ',' or ']'".to_string())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(MiceError::ParseError(
                    "expected ':' after object key".to_string(),
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(MiceError::ParseError(format!("duplicate JSON key '{key}'")));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(MiceError::ParseError("expected ',' or '}'".to_string())),
            }
        }
    }
}
