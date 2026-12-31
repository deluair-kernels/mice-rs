//! Expression parser and evaluator for derived / passive variables in chained imputation.

use crate::error::{MiceError, Result};
use std::collections::HashMap;

/// Compiled expression AST for passive variable evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Numeric literal.
    Lit(f64),
    /// Column variable reference (bound to column index if compiled with schema).
    Var(String),
    /// Bound column variable reference.
    Col(usize),
    /// Unary negation or logical not.
    Unary(UnaryOp, Box<Expr>),
    /// Binary arithmetic, power, comparison, or logical operator.
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    /// Built-in math/conditional function call.
    Call(String, Vec<Expr>),
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation `-x`.
    Neg,
    /// Logical negation `!x`.
    Not,
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// Addition `+`.
    Add,
    /// Subtraction `-`.
    Sub,
    /// Multiplication `*`.
    Mul,
    /// Division `/`.
    Div,
    /// Power `^` or `**`.
    Pow,
    /// Equality `==`.
    Eq,
    /// Inequality `!=`.
    Ne,
    /// Less than `<`.
    Lt,
    /// Less than or equal `<=`.
    Le,
    /// Greater than `>`.
    Gt,
    /// Greater than or equal `>=`.
    Ge,
    /// Logical AND `&&` or `&`.
    And,
    /// Logical OR `||` or `|`.
    Or,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Bang,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

fn tokenize(input: &str) -> Result<Vec<Token>> {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < n {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit()
            || (ch == '.' && i + 1 < n && (bytes[i + 1] as char).is_ascii_digit())
        {
            let start = i;
            let mut has_dot = ch == '.';
            i += 1;
            while i < n {
                let c = bytes[i] as char;
                if c.is_ascii_digit() {
                    i += 1;
                } else if c == '.' && !has_dot {
                    has_dot = true;
                    i += 1;
                } else if c == 'e' || c == 'E' {
                    i += 1;
                    if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            let num_str = &input[start..i];
            let val = num_str.parse::<f64>().map_err(|_| {
                MiceError::ExpressionError(format!("invalid numeric literal '{num_str}'"))
            })?;
            tokens.push(Token::Num(val));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < n {
                let c = bytes[i] as char;
                if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                    i += 1;
                } else {
                    break;
                }
            }
            tokens.push(Token::Ident(input[start..i].to_string()));
            continue;
        }
        match ch {
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '*' => {
                if i + 1 < n && bytes[i + 1] == b'*' {
                    tokens.push(Token::Caret);
                    i += 2;
                } else {
                    tokens.push(Token::Star);
                    i += 1;
                }
            }
            '/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            '^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            '=' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    tokens.push(Token::EqEq);
                    i += 2;
                } else {
                    return Err(MiceError::ExpressionError(
                        "unexpected '='; use '==' for comparison".to_string(),
                    ));
                }
            }
            '!' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    tokens.push(Token::BangEq);
                    i += 2;
                } else {
                    tokens.push(Token::Bang);
                    i += 1;
                }
            }
            '<' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    tokens.push(Token::Le);
                    i += 2;
                } else {
                    tokens.push(Token::Lt);
                    i += 1;
                }
            }
            '>' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    tokens.push(Token::Ge);
                    i += 2;
                } else {
                    tokens.push(Token::Gt);
                    i += 1;
                }
            }
            '&' => {
                if i + 1 < n && bytes[i + 1] == b'&' {
                    i += 2;
                } else {
                    i += 1;
                }
                tokens.push(Token::And);
            }
            '|' => {
                if i + 1 < n && bytes[i + 1] == b'|' {
                    i += 2;
                } else {
                    i += 1;
                }
                tokens.push(Token::Or);
            }
            other => {
                return Err(MiceError::ExpressionError(format!(
                    "unexpected character '{other}' in expression"
                )));
            }
        }
    }
    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(Token::Or)) {
            self.next();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary(BinaryOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        while matches!(self.peek(), Some(Token::And)) {
            self.next();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary(BinaryOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(Token::EqEq) => BinaryOp::Eq,
                Some(Token::BangEq) => BinaryOp::Ne,
                Some(Token::Lt) => BinaryOp::Lt,
                Some(Token::Le) => BinaryOp::Le,
                Some(Token::Gt) => BinaryOp::Gt,
                Some(Token::Ge) => BinaryOp::Ge,
                _ => break,
            };
            self.next();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinaryOp::Add,
                Some(Token::Minus) => BinaryOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinaryOp::Mul,
                Some(Token::Slash) => BinaryOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Token::Minus) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::Neg, Box::new(self.parse_unary()?)))
            }
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Bang) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::Not, Box::new(self.parse_unary()?)))
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<Expr> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.next();
            let exp = self.parse_unary()?;
            Ok(Expr::Binary(BinaryOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        match self.next() {
            Some(Token::Num(v)) => Ok(Expr::Lit(v)),
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_or()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return Err(MiceError::ExpressionError(format!(
                            "expected ')' after arguments to '{name}'"
                        )));
                    }
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Some(Token::LParen) => {
                let inner = self.parse_or()?;
                if !matches!(self.next(), Some(Token::RParen)) {
                    return Err(MiceError::ExpressionError("expected ')'".to_string()));
                }
                Ok(inner)
            }
            other => Err(MiceError::ExpressionError(format!(
                "unexpected token {other:?} in expression"
            ))),
        }
    }
}

impl Expr {
    /// Parse a passive variable formula string into an AST.
    pub fn parse(source: &str) -> Result<Self> {
        let tokens = tokenize(source)?;
        if tokens.is_empty() {
            return Err(MiceError::ExpressionError(
                "empty expression string".to_string(),
            ));
        }
        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
        };
        let ast = parser.parse_or()?;
        if parser.pos < tokens.len() {
            return Err(MiceError::ExpressionError(
                "unexpected trailing tokens in expression".to_string(),
            ));
        }
        Ok(ast)
    }

    /// Bind variable names to column indices using `col_map` (`name -> col_idx`).
    pub fn bind(&self, col_map: &HashMap<String, usize>) -> Result<Self> {
        match self {
            Expr::Lit(v) => Ok(Expr::Lit(*v)),
            Expr::Col(idx) => Ok(Expr::Col(*idx)),
            Expr::Var(name) => {
                let idx = col_map.get(name).copied().ok_or_else(|| {
                    MiceError::ExpressionError(format!(
                        "unknown variable '{name}' in passive expression"
                    ))
                })?;
                Ok(Expr::Col(idx))
            }
            Expr::Unary(op, inner) => Ok(Expr::Unary(*op, Box::new(inner.bind(col_map)?))),
            Expr::Binary(op, l, r) => Ok(Expr::Binary(
                *op,
                Box::new(l.bind(col_map)?),
                Box::new(r.bind(col_map)?),
            )),
            Expr::Call(name, args) => {
                let mut bound = Vec::with_capacity(args.len());
                for a in args {
                    bound.push(a.bind(col_map)?);
                }
                Ok(Expr::Call(name.clone(), bound))
            }
        }
    }

    /// Collect all bound column indices referenced by this expression.
    pub fn referenced_columns(&self, out: &mut Vec<usize>) {
        match self {
            Expr::Lit(_) | Expr::Var(_) => {}
            Expr::Col(idx) => {
                if !out.contains(idx) {
                    out.push(*idx);
                }
            }
            Expr::Unary(_, e) => e.referenced_columns(out),
            Expr::Binary(_, l, r) => {
                l.referenced_columns(out);
                r.referenced_columns(out);
            }
            Expr::Call(_, args) => {
                for a in args {
                    a.referenced_columns(out);
                }
            }
        }
    }

    /// Evaluate a bound expression for row `row` across column-major `columns`.
    pub fn eval_row(&self, columns: &[Vec<f64>], row: usize) -> Result<f64> {
        match self {
            Expr::Lit(v) => Ok(*v),
            Expr::Col(idx) => Ok(columns[*idx][row]),
            Expr::Var(name) => Err(MiceError::ExpressionError(format!(
                "unbound variable '{name}'"
            ))),
            Expr::Unary(op, inner) => {
                let v = inner.eval_row(columns, row)?;
                if v.is_nan() {
                    return Ok(f64::NAN);
                }
                Ok(match op {
                    UnaryOp::Neg => -v,
                    UnaryOp::Not => {
                        if v == 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                })
            }
            Expr::Binary(op, l, r) => {
                let lv = l.eval_row(columns, row)?;
                let rv = r.eval_row(columns, row)?;
                if lv.is_nan() || rv.is_nan() {
                    return Ok(f64::NAN);
                }
                Ok(match op {
                    BinaryOp::Add => lv + rv,
                    BinaryOp::Sub => lv - rv,
                    BinaryOp::Mul => lv * rv,
                    BinaryOp::Div => {
                        if rv == 0.0 {
                            f64::NAN
                        } else {
                            lv / rv
                        }
                    }
                    BinaryOp::Pow => lv.powf(rv),
                    BinaryOp::Eq => {
                        if (lv - rv).abs() <= 1e-12 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Ne => {
                        if (lv - rv).abs() > 1e-12 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Lt => {
                        if lv < rv {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Le => {
                        if lv <= rv {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Gt => {
                        if lv > rv {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Ge => {
                        if lv >= rv {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::And => {
                        if lv != 0.0 && rv != 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Or => {
                        if lv != 0.0 || rv != 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                })
            }
            Expr::Call(name, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(a.eval_row(columns, row)?);
                }
                if name == "if" || name == "ifelse" || name == "cond" {
                    if vals.len() != 3 {
                        return Err(MiceError::ExpressionError(format!(
                            "{name}() expects 3 arguments"
                        )));
                    }
                    if vals[0].is_nan() {
                        return Ok(f64::NAN);
                    }
                    return Ok(if vals[0] != 0.0 { vals[1] } else { vals[2] });
                }
                if vals.iter().any(|v| v.is_nan()) {
                    return Ok(f64::NAN);
                }
                match (name.as_str(), vals.as_slice()) {
                    ("log" | "ln", [x]) => Ok(if *x > 0.0 { x.ln() } else { f64::NAN }),
                    ("log10", [x]) => Ok(if *x > 0.0 { x.log10() } else { f64::NAN }),
                    ("exp", [x]) => Ok(x.exp()),
                    ("sqrt", [x]) => Ok(if *x >= 0.0 { x.sqrt() } else { f64::NAN }),
                    ("abs", [x]) => Ok(x.abs()),
                    ("sin", [x]) => Ok(x.sin()),
                    ("cos", [x]) => Ok(x.cos()),
                    ("floor", [x]) => Ok(x.floor()),
                    ("ceil", [x]) => Ok(x.ceil()),
                    ("round", [x]) => Ok(x.round()),
                    ("pow", [a, b]) => Ok(a.powf(*b)),
                    ("min", [a, b]) => Ok(a.min(*b)),
                    ("max", [a, b]) => Ok(a.max(*b)),
                    _ => Err(MiceError::ExpressionError(format!(
                        "unsupported function '{name}' with {} args",
                        vals.len()
                    ))),
                }
            }
        }
    }
}
